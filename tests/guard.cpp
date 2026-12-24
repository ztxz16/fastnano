#include "fastnano.h"
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <sys/wait.h>
#include <unistd.h>
#include <thread>

static void *volatile sink;
int main() {
    using namespace fastnano;
    // Each forbidden call should exit before the allocator or CUDA runs.
    // Isolate failures in children so this also runs without a CUDA device.
    using Probe=void (*)();
    const Probe probes[]={
        [] { if(!sealed()) _exit(2); },
        [] { sink=malloc(16); },
        [] { sink=mmap(nullptr,4096,PROT_READ,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); },
        [] { CUdeviceptr p;cuMemAlloc(&p,4096); },
        [] { CUdeviceptr p;cuMemAddressReserve(&p,4096,0,0,0); },
        [] { sink=calloc(2,16); },
        [] { sink=realloc(sink,16); },
        [] { sink=reallocarray(nullptr,4,16); },
        [] { sink=aligned_alloc(64,64); },
        [] { void *p; if(!posix_memalign(&p,64,64)) sink=p; },
        [] { sink=::operator new(64); },
        [] { void *p;cudaMalloc(&p,64); },
        [] { void *p;cudaMallocHost(&p,64); },
        [] { void *p;cudaHostAlloc(&p,64,0); },
        [] { cudaHostRegister(nullptr,64,0); },
        [] { void *p;cudaMallocManaged(&p,64); },
        [] { void *p;cudaMallocAsync(&p,64,nullptr); },
        [] { void *p;size_t pitch;cudaMallocPitch(&p,&pitch,16,16); },
        [] { void *p;cudaMallocFromPoolAsync(&p,32,nullptr,nullptr); },
        [] { cudaPitchedPtr p;cudaMalloc3D(&p,{4,4,4}); }
    };
    for(auto probe:probes) {
        pid_t pid=fork();
        if(pid<0) return 2;
        if(!pid) {
            seal();
            probe();
            _exit(0);
        }
        int status;
        if(waitpid(pid,&status,0)!=pid || !WIFEXITED(status) ||
           WEXITSTATUS(status)!=(probe==probes[0]?0:86)) return 1;
    }
    pid_t pid=fork();
    if(pid<0) return 2;
    if(!pid) {
        std::thread worker([]{while(!sealed()) std::this_thread::yield();sink=malloc(8);});
        seal();
        worker.join();
        _exit(0);
    }
    int status;
    if(waitpid(pid,&status,0)!=pid || !WIFEXITED(status) || WEXITSTATUS(status)!=86) return 1;
    puts("PASS allocation guard across CPU, CUDA and background thread");
}
