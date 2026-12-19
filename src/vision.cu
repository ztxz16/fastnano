#include "vision.h"
#include "loader.h"
#include "storage.cuh"
#include <cuda_bf16.h>
#include <math_constants.h>
#include <mma.h>
#include <cmath>
#include <algorithm>

namespace fastnano {
namespace {
using B=__nv_bfloat16;
constexpr int D=2048,H=128,F=6144,Out=3072;
using namespace nvcuda;

// Each block computes 32 x 32 output values. Shared tiling also handles
// the 588-column patch projection and arbitrary image dimensions.
__global__ void linear(const B *x,const B *weight,B *y,int n,int k,int d) {
    int t=threadIdx.x,r=blockIdx.y*32,c=blockIdx.x*32;
#if __CUDA_ARCH__ < 800
    // Turing lacks BF16 WMMA. Reuse each BF16 tile and accumulate
    // directly in FP32, including the unaligned 588-column patch input.
    __shared__ float a[32][16], b[16][32];
    float acc[8] = {};
    for(int i=0;i<k;i+=16) {
        for(int j=t;j<512;j+=128) {
            int z=i+j%16, p=r+j/16;
            a[j/16][j%16]=p<n && z<k ? float(x[p*k+z]) : 0.f;
            b[j%16][j/16]=z<k ? float(weight[(c+j/16)*k+z]) : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for(int z=0;z<16;++z)
            #pragma unroll
            for(int j=0;j<8;++j) acc[j]=fmaf(a[t/32+4*j][z],b[z][t%32],acc[j]);
        __syncthreads();
    }
    for(int j=0;j<8;++j) if(r+t/32+4*j<n) y[(r+t/32+4*j)*d+c+t%32]=B(acc[j]);
#else
    int row=(t/64)*16,col=((t/32)%2)*16;
    __shared__ B a[32*16],b[32*16];
    __shared__ float result[32*32];
    wmma::fragment<wmma::matrix_a,16,16,16,B,wmma::row_major> A;
    wmma::fragment<wmma::matrix_b,16,16,16,B,wmma::col_major> W;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc,0.f);
    for(int i=0;i<k;i+=16) {
        for(int j=t;j<512;j+=128) {
            int z=i+j%16, p=r+j/16;
            a[j]=p<n && z<k ? x[p*k+z] : B(0.f);
            b[j]=z<k ? weight[(c+j/16)*k+z] : B(0.f);
        }
        __syncthreads();
        wmma::load_matrix_sync(A,a+row*16,16);
        wmma::load_matrix_sync(W,b+col*16,16);
        wmma::mma_sync(acc,A,W,acc);
        __syncthreads();
    }
    wmma::store_matrix_sync(result+row*32+col,acc,32,wmma::mem_row_major);
    __syncthreads();
    for(int j=t;j<1024;j+=128) if(r+j/32<n) y[(r+j/32)*d+c+j%32]=B(result[j]);
#endif
}
__global__ void patches(const uchar4 *src,int sw,int sh,int w,int h,B *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h*3) return;
    int patch=i/588, x=patch%(w/14)*14+i%14,y=patch/(w/14)*14+i/14%14,c=i/196%3;
    float x0=float(x)*sw/w,x1=float(x+1)*sw/w,y0=float(y)*sh/h,y1=float(y+1)*sh/h;
    float sum=0;
    for(int j=int(y0);j<min(int(ceilf(y1)),sh);++j)
        for(int k=int(x0);k<min(int(ceilf(x1)),sw);++k) {
            auto p=src[j*sw+k];
            float v=(c==0?p.x:c==1?p.y:p.z);
            float a=(fminf(k+1,x1)-fmaxf(k,x0))*(fminf(j+1,y1)-fmaxf(j,y0));
            sum+=a*(255.f+(v-255.f)*p.w/255.f);
        }
    float mean[]={.48145466f,.4578275f,.40821073f},sd[]={.26862954f,.26130258f,.27577711f};
    out[i]=B((sum/((x1-x0)*(y1-y0)*255.f)-mean[c])/sd[c]);
}

__device__ float sumWarp(float x) {
    for(int m=16;m;m/=2) x+=__shfl_xor_sync(0xffffffff,x,m);
    return x;
}
__global__ void norm(const B *x,const B *weight,B *out) {
    int t=threadIdx.x,i=blockIdx.x*D+t;
    float v[8],ss=0;
    for(int j=0;j<8;++j) { v[j]=float(x[i+j*256]);ss+=v[j]*v[j]; }
    ss=sumWarp(ss);
    __shared__ float part[8];
    if(!(t%32)) part[t/32]=ss;
    __syncthreads();
    float scale=rsqrtf(sumWarp(t%32<8?part[t%32]:0.f)/D+1.e-5f);
    for(int j=0;j<8;++j) out[i+j*256]=B(v[j]*scale*float(weight[t+j*256]));
}
__global__ void rotate(B *q,B *k,int width) {
    int i=blockIdx.x*D+threadIdx.x*2;
    int pair=threadIdx.x%64;
    int coord=pair<32 ? blockIdx.x/width : blockIdx.x%width;
    float angle=coord*powf(10000.f,-float(pair%32*2+int(pair>=32))/64.f);
    float c=cosf(angle),s=sinf(angle);
    for(int j=0;j<2;++j) {
        B *p=(j?k:q)+i;
        float x=float(p[0]), y=float(p[1]);
        p[0]=B(x*c-y*s); p[1]=B(x*s+y*c);
    }
}
// Online non-causal attention. Eight queries share a tile of K and V.
// No sequence-squared score matrix is allocated.
__global__ void attend(const B *q,const B *k,const B *v,B *out,int n) {
    int t=threadIdx.x,l=t%32,r=blockIdx.x*8+t/32,h=blockIdx.y*H;
    int base=min(r,n-1)*D+h+l;
    float Q[4],a[4]{},mx=-CUDART_INF_F,mass=0;
    for(int j=0;j<4;++j) Q[j]=float(q[base+j*32]);
    __shared__ B key[16][128],val[16][128];
    for(int start=0;start<n;start+=16) {
        for(int j=t;j<16*128;j+=256) {
            int pos=start+j/H;
            if(pos<n) {
                key[j/H][j%H]=k[pos*D+h+j%H];
                val[j/H][j%H]=v[pos*D+h+j%H];
            }
        }
        __syncthreads();
        for(int i=0;i<min(16,n-start);++i) {
            float dot=0;
            for(int j=0;j<4;++j) dot+=Q[j]*float(key[i][l+j*32]);
            dot=sumWarp(dot)*0.08838834765f;
            float m=fmaxf(mx,dot),e=expf(mx-m),p=expf(dot-m);
            mass=mass*e+p;
            for(int j=0;j<4;++j) a[j]=a[j]*e+p*float(val[i][l+j*32]);
            mx=m;
        }
        __syncthreads();
    }
    if(r<n) for(int j=0;j<4;++j) out[base+j*32]=B(a[j]/mass);
}
enum Act {Add,Gate,Merge,Gelu};
template<Act mode>
__global__ void apply(B *x,const B *y,int width) {
    int i=blockIdx.x*256+threadIdx.x;
    if constexpr(mode==Merge) {
        int p=i/(4*D), row=(p/width)*2+(i%4)/2, col=(p%width)*2+i%2;
        x[i]=y[(row*width*2+col)*D+(i/4)%D];
    } else {
        float v=float(x[i]);
        if constexpr(mode==Add) x[i]=B(v+float(y[i]));
        if constexpr(mode==Gate) x[i]=B(float(B(v/(1.f+expf(-v))))*float(y[i]));
        if constexpr(mode==Gelu) x[i]=B(.5f*v*(1+tanhf(.79788456f*(v+.044715f*v*v*v))));
    }
}
struct Block {
    B *pre,*q,*k,*v,*o,*post,*up,*gate,*down;
};
}
struct Vision {
    Storage gpu;
    int device,limit;
    Block layers[30];
    B *patch,*pre,*post,*merge,*in,*out;
    B *x,*y,*q,*k,*v,*a,*b,*result;
    uchar4 *pixels;
    void run(int sw,int sh,int w,int h,int offset) {
        int n=w*h*4;
        auto gemm=[](B *x,B *weight,B *out,int n,int k,int d){
            linear<<<dim3(d/32,(n+31)/32),128>>>(x,weight,out,n,k,d);
        };
        patches<<<(n*588+255)/256,256>>>(pixels,sw,sh,w*28,h*28,a);
        gemm(a,patch,y,n,588,D);
        norm<<<n,256>>>(y,pre,x);
        for(auto &l:layers) {
            norm<<<n,256>>>(x,l.pre,y);
            gemm(y,l.q,q,n,D,D);
            gemm(y,l.k,k,n,D,D);
            gemm(y,l.v,v,n,D,D);
            rotate<<<n,1024>>>(q,k,w*2);
            attend<<<dim3((n+7)/8,16),256>>>(q,k,v,y,n);
            gemm(y,l.o,q,n,D,D);
            apply<Add><<<n*D/256,256>>>(x,q,0);
            norm<<<n,256>>>(x,l.post,y);
            gemm(y,l.up,a,n,D,F);
            gemm(y,l.gate,b,n,D,F);
            apply<Gate><<<n*F/256,256>>>(a,b,0);
            gemm(a,l.down,q,n,F,D);
            apply<Add><<<n*D/256,256>>>(x,q,0);
        }
        norm<<<n,256>>>(x,post,y);
        apply<Merge><<<n*D/256,256>>>(a,y,w);
        gemm(a,merge,x,n/4,4*D,D);
        gemm(x,in,a,n/4,D,Out);
        apply<Gelu><<<n/4*Out/256,256>>>(a,nullptr,0);
        gemm(a,out,result+offset*Out,n/4,Out,Out);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(nullptr));
    }
};
Vision *loadVision(const Config &c) {
    require(c.visionRows>0 && c.visionRows<=c.maxTokens,"invalid image capacity");
    DeviceGuard guard(c.device);
    auto v=std::make_unique<Vision>();
    v->device=c.device;
    v->limit=c.visionRows;
    Reader reader(c.directory);
    auto load=[&](const std::string &name,int rows,int cols=0) {
        auto p=v->gpu.make<B>(size_t(rows)*(cols?cols:1));
        reader.tensor(name+".weight",p,"BF16",rows,cols,c.device);
        return p;
    };
    v->patch=load("vision_encoder.patch_conv",D,588);
    v->pre=load("vision_encoder.ln_pre",D);
    for(int i=0;i<30;++i) {
        std::string p="vision_encoder.transformer.layers."+std::to_string(i)+".";
        auto a=p+"attention.", f=p+"feed_forward.";
        v->layers[i]={load(p+"attention_norm",D),load(a+"wq",D,D),load(a+"wk",D,D),load(a+"wv",D,D),
            load(a+"wo",D,D),load(p+"ffn_norm",D),load(f+"w1",F,D),load(f+"w3",F,D),load(f+"w2",D,F)};
    }
    v->post=load("pre_mm_projector_norm",D);
    v->merge=load("patch_merger.merging_layer",D,D*4);
    v->in=load("vision_language_adapter.w_in",Out,D);
    v->out=load("vision_language_adapter.w_out",Out,Out);
    reader.finish(c.readers);
    int n=4*std::min(3025,c.visionRows);
    for(auto ptr:{&v->x,&v->y,&v->q,&v->k,&v->v}) *ptr=v->gpu.make<B>(n*D);
    v->a=v->gpu.make<B>(n*F);
    v->b=v->gpu.make<B>(n*F);
    v->result=v->gpu.make<B>(size_t(c.visionRows)*Out);
    v->pixels=v->gpu.make<uchar4>(16000000);
    Raster r{};
    decodeImage({},r);
    check(cudaMemset(v->pixels,0,4));
    v->run(1,1,1,1,0);
    return v.release();
}
void freeVision(Vision *v) {
    if(v) {DeviceGuard guard(v->device);delete v;}
}
const void *features(Vision *v) {return v?v->result:nullptr;}
int encodeImage(Vision *v,View url,int offset,int &width,int &height) {
    Raster r{};
    if(!v || offset<0 || !decodeImage(url,r)) return -1;
    double ratio=std::max(1.,std::max(r.width,r.height)/1540.);
    width=(std::max(1,int(std::nearbyint(r.width/ratio)))+27)/28;
    height=(std::max(1,int(std::nearbyint(r.height/ratio)))+27)/28;
    if(width*height>v->limit-offset) return -1;
    DeviceGuard guard(v->device);
    check(cudaMemcpy(v->pixels,r.rgba,size_t(r.width)*r.height*4,cudaMemcpyHostToDevice));
    v->run(r.width,r.height,width,height,offset);
    return width*height;
}
}
