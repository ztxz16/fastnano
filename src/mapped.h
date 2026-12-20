#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

namespace fastnano { namespace cuda {

// Both allocation paths must expose one contiguous address range to CUDA.
class MappedHostBuffer {
    void *host_ = nullptr, *device_ = nullptr;
    size_t mappedBytes_ = 0, size_ = 0;
    std::vector<void *> registrations_;
public:
    MappedHostBuffer() = default;
    MappedHostBuffer(const MappedHostBuffer &) = delete;
    MappedHostBuffer &operator=(const MappedHostBuffer &) = delete;
    ~MappedHostBuffer() { Reset(); }
    void *Host() const { return host_; }
    void *Device() const { return device_; }
    size_t Size() const { return size_; }
    void Reset() {
        if (!host_) return;
        if (mappedBytes_) {
            for (void *ptr : registrations_) cudaHostUnregister(ptr);
            munmap(host_, mappedBytes_);
        } else cudaFreeHost(host_);
        host_ = device_ = nullptr;
        mappedBytes_ = size_ = 0;
        registrations_.clear();
    }
    cudaError_t Allocate(size_t bytes, int fd = -1, size_t fileOffset = 0, bool defer = false) {
        Reset();
        if (!bytes || (defer && fd >= 0)) return cudaErrorInvalidValue;
        if (fd < 0 && !defer) {
            auto state = cudaHostAlloc(&host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
            if (state == cudaSuccess) {
                state = cudaHostGetDevicePointer(&device_, host_, 0);
                if (state == cudaSuccess && device_) {
                    size_ = bytes;
                    return cudaSuccess;
                }
                Reset();
                cudaGetLastError();
                return state == cudaSuccess ? cudaErrorInvalidValue : state;
            }
            cudaGetLastError();
            host_ = nullptr;
        }
        const long pageSize = sysconf(_SC_PAGESIZE);
        if (pageSize <= 0) return cudaErrorMemoryAllocation;
        const size_t page = size_t(pageSize);
        if (bytes > std::numeric_limits<size_t>::max() - (page - 1)) return cudaErrorMemoryAllocation;
        const size_t extent = (bytes + page - 1) / page * page;
        void *mapping = mmap(nullptr, extent, PROT_READ | PROT_WRITE,
                             fd < 0 ? (MAP_PRIVATE | MAP_ANONYMOUS) : MAP_SHARED, fd, fileOffset);
        if (mapping == MAP_FAILED) return cudaErrorMemoryAllocation;
#ifdef MADV_HUGEPAGE
        // The reader threads will touch this private range in parallel.
        if (defer) madvise(mapping, extent, MADV_HUGEPAGE);
#endif
        host_ = mapping;
        mappedBytes_ = extent;
        size_ = bytes;
        return defer ? cudaSuccess : Register(size_t(32) << 20);
    }

    // Bound the driver's page list. A successful prefix of registrations
    // does not guarantee that the whole region has contiguous device VAs.
    cudaError_t Register(size_t limit = size_t(256) << 20) {
        if (!mappedBytes_ || device_) return cudaErrorInvalidValue;
        const size_t extent = mappedBytes_;
        const long pageSize = sysconf(_SC_PAGESIZE);
        if (pageSize <= 0) return cudaErrorMemoryAllocation;
        const size_t page = size_t(pageSize);
        limit = std::max(page, limit);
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
};

}} // namespace fastnano::cuda
