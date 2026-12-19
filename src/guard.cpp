// Linux allocation firewall. Link this object directly into each inference
// executable so C++ DSOs also resolve their glibc allocation calls here.
#include "fastnano.h"
#include <cerrno>
#include <malloc.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <link.h>
#include <cuda_runtime_api.h>

namespace {
std::atomic<bool> frozen{};
struct Range { uintptr_t lo, hi; const char *file; bool driver; };
Range modules[512];
int used=0;
int ranges(dl_phdr_info *obj, size_t, void *) {
    for (int i=0; i<obj->dlpi_phnum; ++i) {
        const auto &p=obj->dlpi_phdr[i];
        if(p.p_type!=PT_LOAD || !(p.p_flags & PF_X) || used>=512) continue;
        auto base=obj->dlpi_addr+p.p_vaddr;
        auto file=strrchr(obj->dlpi_name,'/');
        file=file?file+1:obj->dlpi_name;
        modules[used++]={base,base+p.p_memsz,file,!strncmp(file,"libcuda.so",10) ||
                         !strncmp(file,"libnvidia-",10)};
    }
    return 0;
}
void log(const char *s) { auto n=write(STDERR_FILENO,s,strlen(s)); (void)n; }
[[noreturn]] void fail(const char *op,const char *file,uintptr_t offset) {
    log("fastnano: forbidden allocation after warmup: "); log(op); log(" in ");
    log(*file?file:"application"); log(" + 0x");
    char digits[17]{};
    for(int i=15;i>=0;--i) { digits[i]="0123456789abcdef"[offset&15];offset>>=4; }
    log(digits); log("\n");
    _exit(86);
}
void guard(const char *operation,void *caller) {
    if (!frozen.load(std::memory_order_acquire)) return;
    auto pc=reinterpret_cast<uintptr_t>(caller);
    for(int i=0;i<used;++i) if(pc>=modules[i].lo && pc<modules[i].hi) {
        if(modules[i].driver) return;
        fail(operation,modules[i].file,pc-modules[i].lo);
    }
    fail(operation,"unknown",pc);
}
}
namespace fastnano {
bool sealed() {return frozen.load();}
void seal() {
    if(sealed()) return;
    used=0;
    dl_iterate_phdr(ranges,nullptr);
    frozen.store(true,std::memory_order_release);
}
void unseal() { frozen.store(false,std::memory_order_release); }
}
extern "C" {
void *__libc_malloc(size_t) noexcept;
void *__libc_calloc(size_t,size_t) noexcept;
void *__libc_realloc(void *,size_t) noexcept;
void *__libc_memalign(size_t,size_t) noexcept;
#define CHECK_ALLOC(op) guard(op,__builtin_return_address(0))
void *malloc(size_t n) noexcept {CHECK_ALLOC("malloc");return __libc_malloc(n);}
void *calloc(size_t n,size_t s) noexcept {CHECK_ALLOC("calloc");return __libc_calloc(n,s);}
void *realloc(void *p,size_t n) noexcept {CHECK_ALLOC("realloc");return __libc_realloc(p,n);}
void *reallocarray(void *p,size_t n,size_t s) noexcept {
    CHECK_ALLOC("reallocarray");
    if(s && n>SIZE_MAX/s) {errno=ENOMEM;return nullptr;}
    return __libc_realloc(p,n*s);
}
void *valloc(size_t n) noexcept {
    CHECK_ALLOC("valloc");
    return __libc_memalign(getpagesize(),n);
}
void *pvalloc(size_t n) noexcept {
    CHECK_ALLOC("pvalloc");
    size_t page=getpagesize();
    if(n>SIZE_MAX-page+1) {errno=ENOMEM;return nullptr;}
    return __libc_memalign(page,n?(n+page-1)&~(page-1):page);
}
void *memalign(size_t a,size_t n) noexcept {CHECK_ALLOC("memalign");return __libc_memalign(a,n);}
void *aligned_alloc(size_t a,size_t n) noexcept {CHECK_ALLOC("aligned_alloc");return __libc_memalign(a,n);}
int posix_memalign(void **p,size_t a,size_t n) noexcept {
    CHECK_ALLOC("posix_memalign");
    if(a<sizeof(void*) || (a&(a-1))) return EINVAL;
    void *v=__libc_memalign(a,n);
    if(!v) return ENOMEM;
    *p=v;
    return 0;
}
#define BLOCK_CUDA(op,signature,args) \
    cudaError_t __real_##op signature; \
    cudaError_t __wrap_##op signature { CHECK_ALLOC(#op); return __real_##op args; }
BLOCK_CUDA(cudaMalloc,(void **p,size_t n),(p,n))
BLOCK_CUDA(cudaMallocPitch,(void **p,size_t *pitch,size_t w,size_t h),(p,pitch,w,h))
BLOCK_CUDA(cudaMalloc3D,(cudaPitchedPtr *p,cudaExtent e),(p,e))
BLOCK_CUDA(cudaMallocFromPoolAsync,(void **p,size_t n,cudaMemPool_t m,cudaStream_t s),(p,n,m,s))
BLOCK_CUDA(cudaMallocFromPoolAsync_ptsz,(void **p,size_t n,cudaMemPool_t m,cudaStream_t s),(p,n,m,s))
BLOCK_CUDA(cudaMallocHost,(void **p,size_t n),(p,n))
BLOCK_CUDA(cudaHostAlloc,(void **p,size_t n,unsigned flags),(p,n,flags))
BLOCK_CUDA(cudaHostRegister,(void *p,size_t n,unsigned flags),(p,n,flags))
BLOCK_CUDA(cudaMallocManaged,(void **p,size_t n,unsigned flags),(p,n,flags))
BLOCK_CUDA(cudaMallocAsync,(void **p,size_t n,cudaStream_t s),(p,n,s))
BLOCK_CUDA(cudaMallocAsync_ptsz,(void **p,size_t n,cudaStream_t s),(p,n,s))
}
