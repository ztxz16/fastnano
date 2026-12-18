#include "nano.h"
#include <cstdio>
#include <vector>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <algorithm>
#include <cuda_runtime_api.h>
using namespace nano95;

static void expect(bool ok,const char *msg) {
    if(!ok) { fprintf(stderr, "FAIL %s\n",msg); std::_Exit(2); }
}
int main(int argc,char **argv) try {
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc<3) return 2;
    Config c{};
    c.directory=argv[1];
    c.batch=4; c.maxTokens=4096;
    c.prefix=true; c.records=3; c.prefixBytes=90ull<<20; c.seed=17;
    c.mtp=3;
    auto is=[&](const char *x){return strcmp(argv[2],x)==0;};
    if(is("many")) c.batch=7;
    if(is("pipe")) { c.pipeline=1; c.mtp=0; }
    if(is("tp") || is("nccl") || is("tp-elastic")) {c.tensor=1;c.backend=is("tp")?0:2;}
    if(is("hybrid")) { c.slots=160;c.residentTokens=64; }
    if(is("elastic") || is("tp-elastic")) {
        c.budget=(is("elastic")?59184ull:35512ull)<<20;
        c.maxTokens=13312;
        c.prefixBytes=256ull<<20; // must fit the long prefix to recycle it
    }
    if(is("cold")) c.residentTokens=128;
    if(is("plain")) c.mtp=0;
    std::vector<int> prompt(c.maxTokens);
    std::vector<float> logits(262144);
    std::vector<unsigned short> trace(40*3*3072);
    for(int i=0;i<c.maxTokens;++i) prompt[i]=1000+i%1000;
    std::unique_ptr<Nano,decltype(&nano95::close)> engine(open(c),nano95::close);
    Nano *m=engine.get();
    auto x=stats(m);
    printf("base=%lu max=%lu elastic=%lu backend=%lu host=%lu gpu=%lu\n",x.baseSlots,x.slots,x.elastic,x.backend,x.hostBytes,x.gpuBytes);
    warm(m);
    seal();
    int lanes[]={0,1,2,3},out[16]{},sizes[4]{};
    Sampling cfg[]={{},{.7f,1,.9f},{.8f,20,.95f},{1.f,0,.9f}};
    int first=step(m,0,prompt.data(),71,true,nullptr,nullptr,0,logits.data());
    expect(idleLane(m,prompt.data(),71)==1,"never claim a live lane");
    int repeat=step(m,1,prompt.data(),71,true);
    expect(first==repeat && stats(m).reused==64,"cross-lane prefix");
    printf("first=%d next=%d\n",first,step(m,0));
    for(int i=2;i<4;++i) step(m,i,prompt.data(),71,true);
    batch(m,4,lanes,out);
    expect(out[1]==out[2] && out[2]==out[3],"batch lanes");
    batch(m,4,lanes,out,cfg);
    for(int i=0;i<4;++i) expect(out[i]>=0 && out[i]<262144,"sampling");
    if(c.mtp) {
        for(int width=1;width<=3;++width) {
            int n=speculate(m,4,lanes,width,0,out,sizes,cfg);
            for(int i=0;i<4;++i) expect(sizes[i]>=1 && sizes[i]<=n+1,"MTP count");
        }
        speculate(m,4,lanes,3,-1,out,sizes);
        auto d=draftStats(m);
        expect(d.drafted>=24 && d.accepted<=d.drafted && d.batches[3][3]>0,"MTP statistics");
    }
    for(int i=0;i<4;++i) release(m,i);
    if (is("mtp")) {
        prompt[0]=1001;
        step(m,2,prompt.data(),193,true);
        release(m,2);
        expect(idleLane(m,prompt.data(),193)==2,"select the matching device prefix");
        prompt[192]++;
        expect(idleLane(m,prompt.data(),193)!=2,"include the MTP follow token");
        prompt[192]--;
        prompt[0]=1000;
    }
    puts("PASS prefix batch sampling");
    for(int i=0;i<5;++i) {
        prompt[3]=1004+i;
        step(m,0,prompt.data(),65+i*64,true);
    }
    if(!is("pipe")) {
        auto v=step(m,0,prompt.data(),37,true,nullptr,nullptr,0,nullptr,trace.data());
        expect(v==step(m,0,prompt.data(),37,true),"trace equality");
    }
    if(is("many")) {
        int late[]={0,2,4,6};
        for(int id:late) step(m,id,prompt.data(),93+id,true);
        batch(m,4,late,out,cfg);
        speculate(m,4,late,3,-1,out,sizes,cfg);
        for(int id:late) release(m,id);
        puts("PASS non-contiguous lanes outside captured graphs");
    }
    if(is("plain")) {
        for(int len:{1,2,3,4,7,9,17,33,39,63,64,65,129,313,1026,1629,2049,3110,4096}) {
            step(m,0,prompt.data(),len,true);
            release(m,0);
        }
        puts("PASS prompt boundaries");
    }
    if(c.budget) {
        expect(x.elastic && x.slots==512 && x.slots>x.baseSlots,"elastic plan");
        int n=c.maxTokens-(c.tensor>=0?1428:2856)+1;
        step(m,0,prompt.data(),n,true);
        printf("after prefill %lu slots",stats(m).slots);
        expect(stats(m).slots==x.baseSlots,"shrink");
        release(m,0);
        printf(" after release %lu slots\n",stats(m).slots);
        expect(stats(m).slots==x.slots,"return KV");
    } else if (!is("hybrid")) {
        step(m,0,prompt.data(),2050,true);
        step(m,0);
        release(m,0);
    }
    if(is("hybrid")) expect(stats(m).misses>0,"host experts");
    puts("PASS sealed runtime");
    unseal();
} catch(const std::exception &e) { unseal();fprintf(stderr,"error %s\n",e.what());return 1; }
