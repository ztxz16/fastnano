// Run the same model tests a second time, with driver callbacks instead of
// the host firewall. CUPTI itself calls malloc during graph replay.
#include "fastnano.h"
#include <cupti.h>
#include <cstdio>
#include <unistd.h>
#include <atomic>
#include <stdexcept>

namespace fastnano {
static std::atomic<bool> active{};
bool sealed() {return active.load();}
// Also catch public driver calls made privately by shared libraries.
// Only subscribe to allocation APIs. Driver-internal bookkeeping is exempt.
static void CUPTIAPI deviceAllocation(void *,CUpti_CallbackDomain,CUpti_CallbackId,const void *data) {
    auto *info=static_cast<const CUpti_CallbackData *>(data);
    if(sealed() && info->callbackSite==CUPTI_API_ENTER)
        { std::fprintf(stderr,"forbidden CUDA driver allocation: %s\n",info->functionName); _exit(86); }
}
struct DeviceMonitor {
    CUpti_SubscriberHandle handle{};
    DeviceMonitor() {
        if(cuptiSubscribe(&handle,deviceAllocation,nullptr)!=CUPTI_SUCCESS)
            throw std::runtime_error("cannot subscribe to CUPTI allocation checks");
        try {
            constexpr CUpti_CallbackId calls[]={
#define WATCH(api) CUPTI_DRIVER_TRACE_CBID_##api
                WATCH(cuMemAlloc),WATCH(cuMemAlloc_v2),WATCH(cuMemAllocHost),WATCH(cuMemAllocHost_v2),
                WATCH(cuMemAllocPitch),WATCH(cuMemAllocPitch_v2),WATCH(cuMemHostAlloc),
                WATCH(cuMemHostRegister),WATCH(cuMemHostRegister_v2),WATCH(cuMemAllocManaged),
                WATCH(cuMemAllocAsync),WATCH(cuMemAllocAsync_ptsz),WATCH(cuMemCreate),
                WATCH(cuMemAllocFromPoolAsync),WATCH(cuMemAllocFromPoolAsync_ptsz),
                WATCH(cuArrayCreate),WATCH(cuArrayCreate_v2),WATCH(cuArray3DCreate),
                WATCH(cuArray3DCreate_v2),WATCH(cuMipmappedArrayCreate),WATCH(cuGraphAddMemAllocNode),
                WATCH(cuMemAddressReserve),WATCH(cuMemPoolCreate)
#undef WATCH
            };
            for(auto cb:calls)
                if(cuptiEnableCallback(1,handle,CUPTI_CB_DOMAIN_DRIVER_API,cb)!=CUPTI_SUCCESS)
                    throw std::runtime_error("cannot enable CUPTI allocation checks");
        } catch(...) {cuptiUnsubscribe(handle);throw;}
    }
    ~DeviceMonitor() {cuptiUnsubscribe(handle);}
};
void watchDevice() {static DeviceMonitor monitor;}
void seal() {watchDevice();active.store(true);}
void unseal() {active.store(false);}
}
