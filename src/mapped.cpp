#include "mapped.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <fastllm_runtime/host.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace fastnano::cuda {
void MappedHostBuffer::Reset() {
    if (!host_) return;
    if (mappedBytes_) {
        for (void *ptr : registrations_) cudaHostUnregister(ptr);
        flrt::host::release(host_, mappedBytes_);
    } else cudaFreeHost(host_);
    host_ = device_ = nullptr;
    mappedBytes_ = size_ = 0;
    registrations_.clear();
}

cudaError_t MappedHostBuffer::allocatePinned(size_t bytes) {
    auto status = cudaHostAlloc(&host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (status == cudaSuccess) {
        status = cudaHostGetDevicePointer(&device_, host_, 0);
        if (status == cudaSuccess && device_) {
            size_ = bytes;
            return cudaSuccess;
        }
        Reset();
    }
    cudaGetLastError();
    host_ = nullptr;
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
}

cudaError_t MappedHostBuffer::Allocate(size_t bytes, int fd, size_t fileOffset, bool defer) {
    Reset();
    if (!bytes || (defer && fd >= 0)) return cudaErrorInvalidValue;
#ifdef _WIN32
    if (fd >= 0) return cudaErrorNotSupported; // Linux shared replica file
#endif
    const size_t page = flrt::host::pageSize();
    if (!page || bytes > std::numeric_limits<size_t>::max() - (page - 1)) return cudaErrorMemoryAllocation;
    const size_t extent = (bytes + page - 1) / page * page;
    const auto nodeCount = flrt::host::topology().nodes.size();
    // Only private, immediate buffers can fall back to cudaHostAlloc.
    // Try it first on a single node, last when we can place the pages.
    const bool canPin = !defer && fd < 0;
    if (canPin && nodeCount < 2 && allocatePinned(bytes) == cudaSuccess) return cudaSuccess;
    const bool tryPinnedLast = canPin && nodeCount > 1;
    void *mapping = nullptr;
#ifndef _WIN32
    if (fd >= 0) {
        mapping = mmap(nullptr, extent, PROT_READ | PROT_WRITE, MAP_SHARED, fd, fileOffset);
        if (mapping == MAP_FAILED) mapping = nullptr;
    } else
#endif
    {
        mapping = flrt::host::allocate(extent);
    }
    if (!mapping) return tryPinnedLast ? allocatePinned(bytes) : cudaErrorMemoryAllocation;
    host_ = mapping;
    mappedBytes_ = extent;
    size_ = bytes;
    flrt::host::distribute(mapping, extent);
#ifdef MADV_HUGEPAGE
    if (defer) madvise(mapping, extent, MADV_HUGEPAGE);
#endif
    if (defer) return cudaSuccess;
    auto state = Register(size_t(32) << 20);
    if (state != cudaSuccess && tryPinnedLast) return allocatePinned(bytes);
    return state;
}

// Bound the driver's page list. A successful prefix of registrations
// does not guarantee that the whole region has contiguous device VAs.
cudaError_t MappedHostBuffer::Register(size_t limit) {
    if (!mappedBytes_ || device_) return cudaErrorInvalidValue;
    const size_t extent = mappedBytes_;
    const size_t page = flrt::host::pageSize();
    limit = std::max(page, limit / page * page);
    for (size_t offset = 0; offset < extent;) {
        size_t count = std::min(limit, extent - offset);
        void *ptr = static_cast<uint8_t *>(host_) + offset;
        registrations_.push_back(ptr);
        auto state = cudaHostRegister(ptr, count, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (state != cudaSuccess) {
            registrations_.pop_back();
            cudaGetLastError();
            if (count > page && state != cudaErrorNotSupported) {
                limit = std::max(page, (count / 2 / page) * page);
                continue;
            }
            Reset();
            return state;
        }
        void *mapped = nullptr;
        state = cudaHostGetDevicePointer(&mapped, ptr, 0);
        if (offset == 0) device_ = mapped;
        if (state != cudaSuccess || !mapped ||
            reinterpret_cast<uintptr_t>(mapped) != reinterpret_cast<uintptr_t>(device_) + offset) {
            cudaGetLastError();
            Reset();
            return state == cudaSuccess ? cudaErrorInvalidValue : state;
        }
        offset += count;
    }
    return cudaSuccess;
}

} // namespace fastnano::cuda
