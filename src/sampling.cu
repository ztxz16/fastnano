#include "mtp_sampling.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <chrono>
#include <cmath>

#include <math_constants.h>
namespace fastnano {
namespace {
constexpr int threads = 512;
using Reduce = cub::BlockReduce<float, threads>;
using Scan = cub::BlockScan<float, threads>;

// A separate counter is reserved for every row, including the bonus row.
__device__ double uniform(uint64_t key) {
    uint64_t z = key + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return ((z ^ (z >> 31)) >> 12) * 0x1p-52 + 0x1p-53;
}

__global__ void initIndices(int *indices) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    indices[i]=i;
}

// A tile below the first 32 maxima already has 32 tokens ahead of it,
// including ties broken by token ID. Only sort the surviving tiles.
constexpr int Keep = 32, Block = 256, TileItems = Keep * Keep;
static_assert(Block * TileItems == Vocab);
__global__ void tileMax(const float *src, float *maxima) {
    using Max = cub::BlockReduce<float, Block>;
    __shared__ Max::TempStorage tmp;
    int base = blockIdx.y * Vocab;
    const float *tile = src + base + blockIdx.x * TileItems;
    float v = tile[threadIdx.x];
    for (int i = Block; i < TileItems; i += Block) v = fmaxf(v, tile[i + threadIdx.x]);
    float m = Max(tmp).Reduce(v, [] __device__ (float a, float b) { return fmaxf(a, b); });
    if (!threadIdx.x) maxima[base + blockIdx.x] = m;
}
__global__ void pickTiles(const float *maxima, int *ids) {
    using Sort = cub::BlockRadixSort<float, Block, 1, int>;
    __shared__ Sort::TempStorage scratch;
    int base = blockIdx.x * Vocab, t = threadIdx.x;
    float keys[] = {maxima[base + t]};
    int values[] = {t};
    Sort(scratch).SortDescending(keys, values);
    if (t < Keep) {
        // Restore token order before the stable merge, even if two
        // equal logits came from tiles with different maxima.
        int rank = 0;
        for (int i = 0; i < Keep; ++i) rank += __shfl_sync(0xffffffff, values[0], i) < values[0];
        ids[base + rank] = values[0];
    }
}
template<bool First>
__global__ void tileTop(const float *src, const int *ids, float *dst, int *order) {
    constexpr int Items = TileItems / Block;
    using Sort = cub::BlockRadixSort<float, Block, Items, int>;
    __shared__ typename Sort::TempStorage scratch;
    int base = blockIdx.y * Vocab;
    int first = (First ? ids[base + blockIdx.x] * TileItems : 0) + threadIdx.x * Items;
    float keys[Items];
    int values[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        keys[i] = src[base + first + i];
        values[i] = First ? first + i : ids[base + first + i];
    }
    Sort(scratch).SortDescendingBlockedToStriped(keys, values);
    if (threadIdx.x < Keep) {
        int j = base + blockIdx.x * Keep + threadIdx.x;
        dst[j] = keys[0];
        order[j] = values[0];
    }
}

// Split the vocabulary across CTAs. Reducing a full 262144-element
// distribution with a single block makes every draft step serial.
constexpr int tiles=Vocab/threads;
static_assert(tiles==threads);
struct Cut {float peak,inverse; int count;};
struct Distribution {
    const float *scores;
    const int *order;
    float *dst;
    float2 *parts;
    Cut *cuts;
    SamplingRows cfg;
    int width,depth,step;
    __device__ int length(int r) const {return step<0 ? cfg.k[r/width] : Vocab;}
    __device__ float weight(int r,int i,float peak) const {
        return expf((scores[r*Vocab+i]-peak)/cfg.t[r/width]);
    }
};
__device__ float maximum(float x) {
    __shared__ typename Reduce::TempStorage tmp;
    __shared__ float result;
    float m=Reduce(tmp).Reduce(x,[] __device__ (float a,float b){return fmaxf(a,b);});
    if(!threadIdx.x) result=m;
    __syncthreads();
    return result;
}
__global__ void partial(Distribution d) {
    int t=threadIdx.x,r=blockIdx.y,i=blockIdx.x*threads+t;
    float peak=maximum(i<d.length(r)?d.scores[r*Vocab+i]:-CUDART_INF_F);
    float x=i<d.length(r) && isfinite(peak) ? d.weight(r,i,peak) : 0.f;
    __shared__ typename Reduce::TempStorage tmp;
    float mass=Reduce(tmp).Sum(x);
    if(!t) d.parts[r*tiles+blockIdx.x]={peak,mass};
}
// Reject at the first failed proposal. Use the positive residual there,
// or the next target row if all proposals were accepted.
__global__ void residual(const float *p,const float *q,const int *ids,int *out,int width,
                         int depth,float *scratch,float2 *parts,uint64_t key) {
    int b=blockIdx.y, t=threadIdx.x, i=blockIdx.x*threads+t;
    int base=b*(width+1),accepted=0;
    for(;accepted<width;++accepted) {
        int row=b*depth+accepted,id=ids[row];
        if(uniform(key+row)*q[row*Vocab+id] > p[(base+accepted)*Vocab+id]) break;
        if(!i) out[base+accepted]=id;
    }
    if(!i) out[16+b]=accepted;
    float v=p[(base+accepted)*Vocab+i];
    if(accepted<width) v=fmaxf(0.f,v-q[(b*depth+accepted)*Vocab+i]);
    scratch[b*Vocab+i]=v;
    __shared__ typename Reduce::TempStorage tmp;
    float mass=Reduce(tmp).Sum(v);
    if(!t) parts[b*tiles+blockIdx.x]={0.f,mass};
}
// Locate a threshold by scanning tile masses, then just the selected
// tile. Clamp to the last nonzero bin in case of FP32 summation drift.
__device__ int locate(float x,float prefix,double key) {
    __shared__ int hit,last;
    int t=threadIdx.x;
    if(!t) {hit=threads;last=0;}
    __syncthreads();
    if(x>0) {
        if(prefix>=key) atomicMin(&hit,t);
        atomicMax(&last,t);
    }
    __syncthreads();
    int i=min(hit,last);
    __syncthreads();
    return i;
}
template<bool Residual>
__global__ void selectMass(Distribution d,float *peaks,int *draws,uint64_t key) {
    int t=threadIdx.x,r=blockIdx.x,lane=r/d.width;
    int n=Residual ? Vocab : d.length(r);
    float2 part=t*threads<n ? d.parts[r*tiles+t] : float2{-CUDART_INF_F,0.f};
    float peak=Residual ? 0.f : maximum(part.x);
    float tile=part.y;
    if(!Residual && tile>0.f) tile*=expf((part.x-peak)/d.cfg.t[lane]);
    __shared__ typename Scan::TempStorage temp;
    __shared__ float ends[tiles],local[threads];
    float prefix;
    Scan(temp).InclusiveSum(tile,prefix);
    ends[t]=prefix;
    __syncthreads();
    float mass=ends[tiles-1];
    float topP=!Residual && d.step<0?d.cfg.p[lane]:1.f;
    for(int pass=0;pass<2;++pass) {
        if(!pass && topP==1.f) continue;
        if(pass && !draws) break;
        double target=(pass ? uniform(key+r) : double(topP))*mass;
        int bin=locate(tile,prefix,target);
        int i=bin*threads+t;
        float before=bin ? ends[bin-1] : 0.f;
        float x=i>=n ? 0.f : Residual?d.scores[r*Vocab+i]:d.weight(r,i,peak);
        float value;
        Scan(temp).InclusiveSum(x,value);
        local[t]=value;
        __syncthreads();
        int pos=locate(x,value,target-before);
        int picked=bin*threads+pos;
        if(!pass) {
            mass=before+local[pos];
            n=picked+1;
        } else if(!t) {
            int dest=Residual?r*(d.width+1)+draws[16+r]:r;
            draws[dest]=d.order?d.order[r*Vocab+picked]:picked;
            if(peaks) peaks[r]=1.f/mass;
        }
        __syncthreads();
    }
    if(!Residual && !t) d.cuts[r]={peak,1.f/mass,n};
}
__global__ void storeProbabilities(Distribution d) {
    int r=blockIdx.y,i=blockIdx.x*threads+threadIdx.x;
    int row=d.step<0?r:r*d.depth+d.step;
    auto c=d.cuts[r];
    int id=d.order?d.order[r*Vocab+i]:i;
    d.dst[row*Vocab+id]=i<c.count?d.weight(r,i,c.peak)*c.inverse:0.f;
}
void distribution(Distribution d,int rows,float *peaks,int *draws,uint64_t key,cudaStream_t s, bool small=false) {
    dim3 grid(small ? 1 : tiles,rows);
    partial<<<grid,threads,0,s>>>(d);
    selectMass<false><<<rows,threads,0,s>>>(d,peaks,draws,key);
    if(d.dst) {
        if (small) check(cudaMemsetAsync(d.dst,0,size_t(rows)*Vocab*sizeof(float),s));
        storeProbabilities<<<grid,small ? Keep : threads,0,s>>>(d);
    }
    check(cudaGetLastError());
}
}

void Sampler::init(Storage &gpu,int depth,int batch,uint64_t seed) {
    int lanes=std::min(batch,4), rows=lanes*(depth+1);
    counter=seed ? seed : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    if(depth) {
        q=gpu.make<float>(lanes*depth*Vocab);
        ids=gpu.make<int>(lanes*depth);
    }
    out=gpu.make<int>(20);
    p=gpu.make<float>(rows*Vocab);
    tmp=gpu.make<float>(lanes*Vocab);
    parts=gpu.make<float2>(rows*tiles);
    cuts=gpu.make<Cut>(rows);
    sorted=gpu.make<float>(rows*Vocab);
    order=gpu.make<int>(rows*Vocab);
    indices=gpu.make<int>(Vocab);
    initIndices<<<Vocab/256,256>>>(indices);
    check(cudaGetLastError());
    check(cub::DeviceRadixSort::SortPairsDescending(nullptr,workspaceBytes,p,sorted,indices,order,Vocab));
    workspace=gpu.make<unsigned char>(workspaceBytes);
}

void Sampler::target(float *logits,const Sampling *params,int batch,int width,bool draw,cudaStream_t s) {
    SamplingRows cfg(params,batch);
    bool sort=false, small=true;
    for(int j=0;j<batch;++j) {
        sort |= cfg.k[j]!=Vocab || cfg.p[j]<1;
        small &= cfg.k[j]<=Keep;
    }
    int rows=batch*width;
    if (small) {
        // Reuse the tail of the preallocated sort planes as merge scratch.
        auto *tmpKeys = sorted + TileItems;
        auto *tmpIds = order + TileItems;
        tileMax<<<dim3(Block,rows),Block,0,s>>>(logits,sorted);
        pickTiles<<<rows,Block,0,s>>>(sorted,order);
        tileTop<true><<<dim3(Keep,rows),Block,0,s>>>(logits,order,tmpKeys,tmpIds);
        tileTop<false><<<dim3(1,rows),Block,0,s>>>(tmpKeys,tmpIds,sorted,order);
    } else if(sort) for(int row=0;row<rows;++row) {
        size_t bytes=workspaceBytes;
        int offset=row*Vocab;
        check(cub::DeviceRadixSort::SortPairsDescending(workspace,bytes,logits+offset,sorted+offset,
                                                        indices,order+offset,Vocab,0,32,s));
    }
    distribution({sort?sorted:logits,sort?order:nullptr,draw?nullptr:p,parts,static_cast<Cut *>(cuts),
                  cfg,width,0,-1},rows,nullptr,draw?out:nullptr,counter,s,small);
    counter+=rows;
}

void Sampler::draw(float *logits,const Sampling *params,int n,int *tokens,cudaStream_t s) {
    target(logits,params,n,1,true,s);
    check(cudaMemcpyAsync(tokens,out,n*sizeof(int),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
}
void Sampler::propose(float *logits,int *tokens,float *peaks,const Sampling *params,
                      int step,int depth,int batch,cudaStream_t s) {
    distribution({logits,nullptr,q,parts,static_cast<Cut *>(cuts),SamplingRows(params,batch),
                  1,depth,step},batch,peaks,tokens,counter,s);
    counter+=batch;
}
void Sampler::verify(float *logits,int *tokens,int *accepted,const Sampling *params,
                     int batch,int width,int depth,cudaStream_t s) {
    target(logits,params,batch,width+1,false,s);
    residual<<<dim3(tiles,batch),threads,0,s>>>(p,q,ids,out,width,depth,tmp,parts,counter);
    Distribution d{tmp,nullptr,nullptr,parts,nullptr,SamplingRows(params,batch),width,depth,0};
    selectMass<true><<<batch,threads,0,s>>>(d,nullptr,out,counter+16);
    check(cudaGetLastError());
    counter+=20;
    int result[20];
    check(cudaMemcpyAsync(result,out,sizeof(result),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    std::copy_n(result,batch*(width+1),tokens);
    std::copy_n(result+16,batch,accepted);
}
} // namespace fastnano
