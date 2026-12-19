#pragma once
#include "storage.cuh"
#include <algorithm>

namespace fastnano {
struct SamplingRows {
    float t[4]{}, p[4]{};
    int k[4]{};
    SamplingRows(const Sampling *params,int batch) {
        for(int i=0;i<batch;++i) {
            auto v=params[i];
            require(v.temperature>=0 && v.temperature<=100 && v.topK>=0 && v.topK<=Vocab &&
                    v.topP>0 && v.topP<=1, "invalid sampling parameters");
            t[i]=v.temperature>0 ? std::max(1.e-6f,v.temperature) : 1.f;
            k[i]=v.temperature==0 ? 1 : v.topK ? v.topK : Vocab;
            p[i]=v.topP;
        }
    }
};
struct Sampler {
    float2 *parts{};
    void *cuts{};
    float *p{}, *q{}, *tmp{}, *sorted{};
    int *ids{}, *indices{}, *order{}, *out{};
    uint64_t counter{};
    void *workspace{};
    size_t workspaceBytes{};
    void init(Storage &,int depth,int batch,uint64_t seed=0);
    void target(float *,const Sampling *,int,int,bool,cudaStream_t);
    void draw(float *,const Sampling *,int,int *,cudaStream_t);
    void propose(float *,int *,float *,const Sampling *,int,int,int,cudaStream_t);
    void verify(float *,int *,int *,const Sampling *,int,int,int,cudaStream_t);
};
} // namespace fastnano
