#include "fastnano.h"
#include <cuda.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>

namespace fastnano { void watchDevice(); }
int main() {
    auto pid=fork();
    if(pid<0) return 2;
    if(!pid) {
        CUdevice dev;
        CUcontext ctx;
        if(cuInit(0)!=CUDA_SUCCESS || cuDeviceGet(&dev,0)!=CUDA_SUCCESS) _exit(77);
        if(cuDevicePrimaryCtxRetain(&ctx,dev)!=CUDA_SUCCESS || cuCtxSetCurrent(ctx)!=CUDA_SUCCESS) _exit(1);
        fastnano::watchDevice();
        CUdeviceptr ptr;
        if(cuMemAlloc(&ptr,128)!=CUDA_SUCCESS || cuMemFree(ptr)!=CUDA_SUCCESS) _exit(1);
        fastnano::seal();
        cuMemAlloc(&ptr,128);
        _exit(1);
    }
    int status;
    if(waitpid(pid,&status,0)!=pid || !WIFEXITED(status)) return 1;
    if(WEXITSTATUS(status)==77) return 77;
    if(WEXITSTATUS(status)!=86) return 1;
    puts("PASS direct CUDA driver allocation blocked");
}
