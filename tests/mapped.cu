#include "mapped.h"
#include "shape.h"
#include <charconv>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef __linux__
#include <bit>
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

using fastnano::cuda::MappedHostBuffer;

static void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

// Like the expert kernels, access the mapped span directly. CUDA runtime
// copy/memset APIs can reject ranges crossing separate registrations.
__global__ void update(unsigned char *p, size_t bytes) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < bytes) p[i] ^= 0x31;
}

static void verify(const MappedHostBuffer &buf) {
    if (!buf.Host() || !buf.Device()) throw std::runtime_error("missing mapped alias");
    update<<<(buf.Size() + 255) / 256, 256>>>(static_cast<unsigned char *>(buf.Device()), buf.Size());
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "mapped access");
    const auto *p = static_cast<const unsigned char *>(buf.Host());
    for (size_t i = 0; i < buf.Size(); ++i)
        if (p[i] != 0x63) throw std::runtime_error("non-contiguous host mapping");
}

// Optional Linux check for hosts with a known CPU/memory cpuset. Request
// zero for ordinary allocation, or the expected number of interleaved nodes.
static void checkPolicy(void *ptr, const char *arg) {
#if defined(__linux__) && defined(SYS_get_mempolicy)
    int expected = 0;
    auto [end, err] = std::from_chars(arg, arg + std::strlen(arg), expected);
    if (err != std::errc{} || *end || expected < 0 || expected == 1)
        throw std::runtime_error("expected 0 or at least two NUMA nodes");
    unsigned long mask[1024 / (8 * sizeof(unsigned long))]{};
    int mode = -1, count = 0;
    if (syscall(SYS_get_mempolicy, &mode, mask, 1024UL, ptr, MPOL_F_ADDR))
        throw std::runtime_error("cannot inspect NUMA policy");
    for (auto word : mask) count += std::popcount(word);
    if (mode != (expected ? MPOL_INTERLEAVE : MPOL_DEFAULT) || count != expected)
        throw std::runtime_error("unexpected NUMA policy");
#else
    throw std::runtime_error("NUMA policy query requires Linux");
#endif
}

int main(int argc, char **argv) try {
    constexpr size_t bytes = 11 * fastnano::ExpertBytes + 17;
    MappedHostBuffer buf;
    if (buf.Allocate(0) != cudaErrorInvalidValue ||
        buf.Allocate(std::numeric_limits<size_t>::max()) != cudaErrorMemoryAllocation)
        throw std::runtime_error("invalid mapping size accepted");
    check(buf.Allocate(bytes, -1, 0, true), "deferred allocation");
    if (!buf.Host() || buf.Device() || buf.Size() != bytes)
        throw std::runtime_error("deferred allocation registered too early");
    if (argc > 1) checkPolicy(buf.Host(), argv[1]);
    // Deferred weights are already populated when CUDA registers them.
    std::memset(buf.Host(), 0x52, bytes);
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    check(buf.Register((8u << 20) + 17), "registration");
    if (buf.Register() != cudaErrorInvalidValue) throw std::runtime_error("duplicate registration");
    verify(buf);
    buf.Reset();
    buf.Reset();
    if (buf.Host() || buf.Device() || buf.Size()) throw std::runtime_error("incomplete reset");
    check(buf.Allocate(bytes), "immediate allocation");
    std::memset(buf.Host(), 0x52, bytes);
    verify(buf);
#ifdef __linux__
    int fd = memfd_create("fastnano-test", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, bytes)) throw std::runtime_error("memfd allocation failed");
    check(buf.Allocate(bytes, fd), "shared allocation");
    std::memset(buf.Host(), 0x52, bytes);
    verify(buf);
    unsigned char last = 0;
    auto n = pread(fd, &last, 1, bytes - 1);
    close(fd);
    if (n != 1 || last != 0x63) throw std::runtime_error("shared file lost mapped writes");
#endif
    std::puts("PASS mapped expert buffers");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
