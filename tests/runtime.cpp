#include "fastnano.h"
#include "adaptive_draft.h"
#include <cinttypes>
#include <cstdio>
#include <vector>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <algorithm>
#include <cuda_runtime_api.h>
using namespace fastnano;

static void expect(bool ok,const char *msg) {
    if(!ok) { fprintf(stderr, "FAIL %s\n",msg); std::_Exit(2); }
}

static void checkSlices(Engine *m,int *ids,bool prefix,bool mtp) {
    // A mostly high-rank prompt exercises the draft candidate list. Use
    // different token prefixes for the reference and the in-flight lanes.
    for(int i=0;i<4096;++i) ids[i]=34000+(i*67)%217000;
    // Cross Top on the peer's half as well as on the owner. This also
    // checks that the peer index kernel was bound before seal().
    constexpr int len=3987;
    int expected[33];
    expected[0]=step(m,3,ids+19,len,true);
    for(int i=1;i<33;++i) expected[i]=step(m,3);
    release(m,3);
    // Evict the device checkpoint and the reference from the 90 MiB LRU.
    step(m,3,ids+90,len,true);
    release(m,3);
    Prompt cancel{ids+3,len,{},3};
    expect(!prefillSlice(m,cancel),"suspend incoming prompt");
    release(m,3);
    int lanes[]={0,1,2},out[16],sizes[4];
    for(int i:lanes) step(m,i,ids+80+i,281+i,true);
    expect(idleLane(m,ids,0)==3,"cancel incoming prompt");
    Prompt incoming{ids+19,len,{},3};
    int yields=0;
    while(!prefillSlice(m,incoming)) {
        expect(idleLane(m,nullptr,0)==-1,"paused lane not idle");
        if(mtp) {
            int n=yields==1?1:3;
            int width=speculate(m,n,lanes,3,yields==0?0:-1,out,sizes);
            expect(width==(yields==0?std::min(3,int(stats(m).baseSlots)/30-1):0),"preserve fixed drafts and bound interleaved auto decode");
            if(!width) for(int j=0;j<n;++j) expect(sizes[j]==1,"one committed token per active lane");
        } else batch(m,3,lanes,out);
        ++yields;
    }
    expect(yields>=2 && !incoming.reused,"long prefill must yield");
    int actual[33]={incoming.token};
    for(int i=1;i<33;++i) actual[i]=step(m,3);
    for(int i=0;i<4;++i) release(m,i);
    if(prefix) {
        Prompt hit{incoming.ids,len,{},3};
        expect(prefillSlice(m,hit) && hit.reused==(len-1)/64*64 && hit.token==actual[0],"sliced prefix hit");
        release(m,3);
    }
    expect(std::equal(actual,actual+33,expected),"sliced prefill continuation");
    puts("PASS prefill interleaved with decode and cancellation");
}

static void checkCachedBatch(Engine *m,const int *ids) {
    int lanes[]={0,1,2,3}, next[4], expected[4][2];
    Prompt rows[4];
    for (int i:lanes) {
        rows[i]={ids+111+13*i,1990+i,{},3-i};
        step(m,3-i,rows[i].ids,rows[i].count,true);
        release(m,3-i);
    }
    // A short extension crosses the sparse retrieval boundary. Replay at
    // the new snapshot, first greedy and then with mixed top-1 sampling.
    for (int i:lanes) rows[i].count=2133+7*i;
    for (int pass=0;pass<3;++pass) {
        if (pass==2) rows[1].sampling={.8f,1,.9f};
        expect(prefill(m,rows,4)==4,"pack cached continuations");
        batch(m,4,lanes,next);
        for (int i:lanes) {
            auto &p=rows[i];
            expect(p.reused==(pass ? 2112 : 1984),"cached batch hit length");
            if (!pass) {
                expected[i][0]=p.token;
                expected[i][1]=next[p.lane];
            } else {
                expect(p.token==expected[i][0] && next[p.lane]==expected[i][1],"no new checkpoint rows");
            }
            release(m,p.lane);
        }
    }
    // Restore the last snapshot into a different slot, after the copy
    // stream overlapped the forward pass and recycled the small host LRU.
    expect(step(m,2,rows[3].ids,rows[3].count,true)==expected[3][0] &&
           stats(m).reused==2112 && step(m,2)==expected[3][1],"migrate packed snapshot");
    release(m,2);
    for (int i:lanes) {
        auto &p=rows[i];
        // Rebuild the prefix from scratch with the same projection cut.
        step(m,p.lane,p.ids,1990+i,true);
        release(m,p.lane);
        int token=step(m,p.lane,p.ids,p.count,true);
        expect(token==expected[i][0] && step(m,p.lane)==expected[i][1],"cached vs serial");
        release(m,p.lane);
    }
    // Each snapshot ends right before the last input. Join all final
    // tokens and verify that the draft advances exactly once.
    for (int i:lanes) rows[i].count=2113;
    expect(prefill(m,rows,4)==4,"join cached final tokens");
    batch(m,4,lanes,next);
    for (auto &p:rows) {
        expect(p.reused==2112,"final token hit length");
        release(m,p.lane);
        expect(step(m,p.lane,p.ids,p.count,true)==p.token && step(m,p.lane)==next[p.lane],
               "cached final token vs serial");
        release(m,p.lane);
    }
    // A mixture of zero, one and longer rows keeps the serial suffix path.
    for (int i:lanes) rows[i].count=2113+i;
    expect(prefill(m,rows,4)==4,"pack short cached continuations");
    batch(m,4,lanes,next);
    for (auto &p:rows) {
        expect(p.reused==2112,"short suffix hit length");
        release(m,p.lane);
        expect(step(m,p.lane,p.ids,p.count,true)==p.token && step(m,p.lane)==next[p.lane],
               "short cached suffix vs serial");
        release(m,p.lane);
    }
    // Force a fresh GEMM in each lane. Build four independent references,
    // then replace the prompt starts to evict their device snapshots.
    int reference[4][4];
    for (int i:lanes) {
        rows[i]={ids+587+53*i,1025,{},i};
        reference[i][0]=step(m,i,rows[i].ids,1025,true);
        for(int j=1;j<4;++j) reference[i][j]=step(m,i);
        release(m,i);
    }
    for(int i:lanes) {
        step(m,i,ids+800+13*i,129,true);
        release(m,i);
    }
    for (int i=0;i<4;i+=2) {
        expect(prefill(m,rows+i,2)==2,"pack independent 1024-row projections");
        for(int j=0;j<2;++j)
            expect(!rows[i+j].reused && rows[i+j].token==reference[i+j][0],"fresh paired prefill");
        for(int t=1;t<4;++t) {
            batch(m,2,lanes+i,next);
            for(int j=0;j<2;++j) expect(next[j]==reference[i+j][t],"paired prefill vs serial");
        }
        for(int j=0;j<2;++j) release(m,i+j);
    }
    puts("PASS cached prefill across sparse boundary");
}

static void checkPrefill(Engine *m,const int *ids,bool prefix,bool mtp) {
    int lanes[]={0,1,2,3}, out[16], counts[4];
    // Uneven spans exercise scratch reuse, prefix tails and shifted draft KV.
    Prompt prompts[]={{ids,257,{},2},{ids+7,513,{},0},{ids+11,919,{},3},{ids+19,1050,{},1}};
    int expected[4][9];
    expect(prefill(m,prompts,4)==4,"pack four fresh prompts");
    for(auto &p:prompts) {
        expect(!p.reused,"unexpected prefix hit");
        expected[p.lane][0]=p.token;
    }
    for(int t=1;t<9;++t) {
        batch(m,4,lanes,out);
        for(int i:lanes) expected[i][t]=out[i];
    }
    for(int i:lanes) release(m,i);
    for(auto &p:prompts) {
        int token=step(m,p.lane,p.ids,p.count,true);
        expect(stats(m).reused==(prefix?(p.count-1)/64*64:0),"packed checkpoint");
        expect(token==expected[p.lane][0],"first token");
        for(int t=1;t<9;++t) expect(step(m,p.lane)==expected[p.lane][t],"prefill continuation");
        release(m,p.lane);
    }
    // Move to a fresh prefix, using the same prompt in all four lanes.
    for(auto &p:prompts) p={ids+33,1024};
    expect(prefill(m,prompts,4)==4,"auto assign four prompts");
    for(int i:lanes) {
        expect(prompts[i].token==prompts[0].token,"same first token");
        for(int j=0;j<i;++j) expect(prompts[i].lane!=prompts[j].lane,"distinct lanes");
    }
    if(mtp) for(int round=0;round<32;++round) {
        expect(speculate(m,4,lanes,1,0,out,counts)==1,"one-token draft");
        for(int i:lanes) {
            expect(counts[i]==counts[0],"batched draft residual stride");
            for(int k=0;k<counts[0];++k) expect(out[2*i+k]==out[k],"draft lane isolation");
        }
    }
    for(int i:lanes) release(m,i);
    Prompt pair[]={{ids+63,1536},{ids+74,1536,{.8f,1,.9f}},{ids+80,97}};
    expect(prefill(m,pair,3)==2 && pair[2].lane==-1,"leave incompatible prompts pending");
    for(int i=0;i<2;++i) release(m,pair[i].lane);
    if(prefix) {
        Prompt hit[]={{ids+74,1536},{ids+80,1536}};
        expect(prefill(m,hit,2)==1 && hit[0].reused==1472 && hit[0].token==pair[1].token,"reuse packed prefix");
        release(m,hit[0].lane);
    } else {
        // Begin at the sparse top-k boundary, then consume the index keys
        // written by Prefill on every Decode step.
        for(int len:{16,64,128,2048}) {
            Prompt two[]={{ids,len,{},1},{ids+34,len,{},0}};
            int ref[2][33];
            for(auto &p:two) {
                ref[p.lane][0]=step(m,p.lane,p.ids,len,true);
                for(int t=1;t<33;++t) ref[p.lane][t]=step(m,p.lane);
                release(m,p.lane);
            }
            expect(prefill(m,two,2)==2,"packed boundary");
            for(auto &p:two) expect(p.token==ref[p.lane][0],"packed first token");
            for(int t=1;t<33;++t) {
                batch(m,2,lanes,out);
                for(int j=0;j<2;++j) expect(out[j]==ref[j][t],"packed boundary continuation");
            }
            for(auto &p:two) release(m,p.lane);
        }
    }
    puts("PASS packed prefill and lane isolation");
}
static void checkBatchDraft() {
    const float weak[]={.1f,.2f,.3f,.1f};
    BatchDraft small(4);
    expect(!small.extend(0,weak) && small.width==1 && small.lengths[2]==1 &&
           !small.lengths[0] && !small.lengths[1] && !small.lengths[3],"weak draft fallback");
    const float first[]={.99f,.1f,.91f,.92f};
    const float next[]={.7f,1.f,.99f,.99f};
    BatchDraft mixed(4);
    expect(mixed.extend(0,first) && !mixed.extend(1,next),"bounded second draft");
    expect(mixed.width==2 && mixed.lengths[0]==1 && mixed.lengths[1]==0 &&
           mixed.lengths[2]==1 && mixed.lengths[3]==2,"prefix score and row budget");
    const float tied[]={.9f,.8f,.95f,.9f,.75f,.9f};
    BatchDraft wide(6);
    expect(!wide.extend(0,tied) && wide.width==1 && wide.lengths[0] && wide.lengths[2] &&
           wide.lengths[3] && !wide.lengths[1] && !wide.lengths[4] && !wide.lengths[5],"stable draft ties");
    BatchDraft balanced(12);
    int progress[12]{};
    float confidence[12];
    std::fill_n(confidence, 12, .9f);
    progress[0] = 100;
    confidence[11] = .5f;
    balanced.extend(0, confidence, progress);
    expect(!balanced.lengths[0] && balanced.lengths[8] && !balanced.lengths[11], "bounded draft balance");
    expect(BatchDraft::laneLimit(64) == 48 && BatchDraft::laneLimit(128) == 64, "draft workspace limit");
    expect(BatchDraft::rollbackRows(64, 0) == 0 && BatchDraft::rollbackRows(4, 3) == 12 &&
           BatchDraft::rollbackRows(6, 1) == 6, "uniform and small-batch rollback");
    int peakExtra = 0;
    for (int n = BatchDraft::SmallLanes + 1; n <= MaxDecodeBatch; ++n) {
        BatchDraft plan(n);
        float scores[MaxDecodeBatch];
        for (int i = 0; i < n; ++i) scores[i] = float(i + 1) / n;
        expect(!plan.extend(0, scores) && plan.width == 1, "one wide draft step");
        int extra = n > 24 ? 16 : std::min({n, n <= 14 ? 8 : 12, 32 - n});
        if (n > 48) extra = (n == 64 ? 96 : 80) - n;
        peakExtra = std::max(peakExtra, extra);
        for (int depth = 1; depth <= 3; ++depth)
            expect(BatchDraft::rollbackRows(n, depth) == std::max(4 * depth, peakExtra), "wide rollback capacity");
        for (int i = 0; i < n; ++i) expect(plan.lengths[i] == int(i >= n - extra), "ranked wide draft");
    }
}

static void checkWideDecode(Engine *m,const int *prompt) {
    if(decodeWidth(m)<MaxDecodeBatch) return;
    constexpr int limit=MaxDecodeBatch + 256;
    int ids[MaxDecodeBatch], pos[MaxDecodeBatch]{}, expected[MaxDecodeBatch][limit]{};
    Sampling top[MaxDecodeBatch]{};
    for(int j=0;j<MaxDecodeBatch;++j) ids[j]=j;
    for(int id:ids) {
        // Cross the sparse attention threshold at different steps.
        const int length=id%2 ? 2040+id : 95+id;
        step(m,id,prompt+id,length,true);
        for(int &token:expected[id]) token=step(m,id);
        release(m,id);
        if(id%2) top[id]={.8f,1,1.f};
    }
    for(int id:ids) step(m,id,prompt+id,id%2 ? 2040+id : 95+id,true);
    int lanes[]={0,2,3,4,5,6,7}, out[4*MaxDecodeBatch], counts[MaxDecodeBatch];
    auto check=[&](int id,int token) {
        expect(pos[id]<limit && token==expected[id][pos[id]++],"wide decode differs from serial greedy");
    };
    for(int n=MaxDecodeBatch;n>=8;--n) {
        auto before=draftStats(m);
        int width=speculate(m,n,ids,3,-1,out,counts);
        auto after=draftStats(m);
        expect(width<=1,"large batch width");
        auto drafted=after.drafted-before.drafted;
        expect(drafted==unsigned(width?BatchDraft::maxRows(n)-n:0),"large batch verification budget");
        for(int j=0;j<n;++j) {
            expect(counts[j]>=1 && counts[j]<=1+width,"large batch output count");
            for(int i=0;i<counts[j];++i) check(j,out[j*(width+1)+i]);
        }
    }
    // Run past the initial direct probes, then shrink below the paired
    // projection threshold. A broken draft can still emit exact tokens
    // through rejection, so check that real proposals are accepted too.
    {
        auto before=draftStats(m);
        for(int n:{64,63,49,48,33,32,25,24,16,7,4}) {
            for(int rep=0;rep<7;++rep) {
                int width=speculate(m,n,ids,3,-1,out,counts);
                for(int j=0;j<n;++j)
                    for(int k=0;k<counts[j];++k) check(j,out[j*(width+1)+k]);
            }
            auto after=draftStats(m);
            if(after.drafted>before.drafted)
                expect(after.accepted>before.accepted,"draft proposals never accepted");
            before=after;
        }
    }
    int sparse[MaxDecodeBatch], active=0;
    for(int id:ids) if(id%4) sparse[active++]=id;
    // Cross the draft tile boundary with nonconsecutive lane IDs.
    for(int rep=0;rep<6;++rep) {
        int width=speculate(m,active,sparse,3,-1,out,counts);
        for(int j=0;j<active;++j)
            for(int k=0;k<counts[j];++k) check(sparse[j],out[j*(width+1)+k]);
    }
    batch(m,active,sparse,out);
    for(int j=0;j<active;++j) check(sparse[j],out[j]);
    for(int rep=0;rep<2;++rep) {
        int width=rep?MaxDecodeBatch:11;
        batch(m,width,ids+MaxDecodeBatch-width,out,top+MaxDecodeBatch-width);
        for(int j=0;j<width;++j) check(MaxDecodeBatch-width+j,out[j]);
        for(int n:{7,6,5,4,3,2}) {
            auto before=draftStats(m);
            int width=speculate(m,n,lanes,3,-1,out,counts);
            auto after=draftStats(m);
            expect(width<=(n>4?1:2) && after.batches[n-1][width]==before.batches[n-1][width]+1,
                   "wide decode shape");
            expect(after.drafted-before.drafted<=unsigned(BatchDraft::maxRows(n)-n),"wide verification budget");
            for(int j=0;j<n;++j) {
                expect(counts[j]>=1 && counts[j]<=width+1,"wide verification length");
                for(int i=0;i<counts[j];++i) check(lanes[j],out[j*(width+1)+i]);
            }
        }
    }
    for(int id:ids) {
        check(id,step(m,id));
        release(m,id);
    }
    puts("PASS wide decode, partial verification and serial continuation");
}

int main(int argc,char **argv) try {
    checkBatchDraft();
    if (argc == 2 && !strcmp(argv[1], "draft")) return 0;
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc<3) return 2;
    Config c{};
    c.directory=argv[1];
    c.batch=4; c.maxTokens=4096;
    c.prefix=true; c.records=3; c.prefixBytes=90ull<<20; c.seed=17;
    c.mtp=3;
    auto is=[&](const char *x){return strcmp(argv[2],x)==0;};
    if(is("packed")) c.prefix=false;
    if(is("many")) c.batch=MaxDecodeBatch;
    if(is("pipe")) { c.pipeline=1; c.mtp=0; }
    const bool nccl=is("nccl") || is("tp-elastic") || is("tp-elastic-small");
    const bool p2p=is("p2p-elastic") || is("p2p-elastic-small") || is("tp-short");
    if(is("tp") || is("tp-cold") || nccl || p2p) c.tensor=1;
    if(nccl || p2p) c.backend=nccl?2:1;
    if(is("tp-cold")) { c.residentTokens=1024; c.prefillTokens=2048; }
    if(is("hybrid")) { c.slots=160;c.residentTokens=64; }
    if(is("elastic") || is("tp-elastic") || is("p2p-elastic")) {
        // Force a 512-slot transition even with whole experts on P2P.
        // SM7x has extra FP16 conversion scratch. The SM75 TP head
        // is compressed, so that configuration already has room.
        size_t mib=is("elastic")?59184:29256;
#ifdef FASTNANO_SM7X
        if(is("elastic") || FASTNANO_SM7X==70) mib+=64;
#endif
        c.budget=mib<<20;
        c.maxTokens=13312;
        c.prefixBytes=256ull<<20; // must fit the long prefix to recycle it
    }
    // Even when 512 experts cannot fit, KV must be able to reclaim
    // borrowed slots and restore them after the last request releases.
    const bool partial=is("elastic-small") || is("tp-elastic-small") || is("p2p-elastic-small");
    if(partial) {
        c.budget=22ull<<30;
        c.prefixBytes=128ull<<20;
    }
    const bool append = is("append") || is("tp-append") || is("hybrid-append");
    if (is("tp-append")) { c.tensor=1; c.backend=1; }
    if (is("hybrid-append")) c.budget=24ull<<30;
    if(is("cold") || append) c.residentTokens=128;
    if(append) {
        c.batch=1;
        c.maxTokens=is("tp-append") ? 524288 : 131072;
        c.records=0;
    }
    if(is("tp-short")) {
        c.batch=1; c.maxTokens=1088; c.prefillTokens=1024; c.mtp=0; c.prefix=false;
    }
    if(is("plain")) c.mtp=0;
    std::vector<int> prompt(c.maxTokens);
    std::vector<float> logits(262144);
    std::vector<float> reference(append || is("tp-short") ? logits.size() : 0);
    std::vector<unsigned short> trace(40*3*3072);
    for(int i=0;i<c.maxTokens;++i) prompt[i]=1000+i%1000;
    std::unique_ptr<Engine,decltype(&fastnano::close)> engine(open(c),fastnano::close);
    Engine *m=engine.get();
    auto x=stats(m);
    printf("base=%" PRIu64 " max=%" PRIu64 " elastic=%" PRIu64
           " backend=%" PRIu64 " host=%" PRIu64 " gpu=%" PRIu64 "\n",
           x.baseSlots,x.slots,x.elastic,x.backend,x.hostBytes,x.gpuBytes);
    warm(m);
    if (is("tp-elastic-small")) warm(m); // repeated warm-up must preserve the captured plans
    seal();
    if(is("tp-short")) {
        // The captured peer KV copy must stay inside a sub-Top allocation.
        step(m,0,prompt.data(),1025,true,nullptr,nullptr,0,reference.data(),trace.data());
        release(m,0);
        step(m,0,prompt.data(),1025,true,nullptr,nullptr,0,logits.data());
        expect(reference==logits,"short peer prefill logits");
        release(m,0);
        puts("PASS short peer prefill");
        unseal();
        return 0;
    }
    if(append) {
        // Trace uses the original two passes. Compare every logit with
        // a joined pass and again after restoring its intermediate state.
        for(int n:{131, 255, 2127, 2180, 4095}) {
            auto run=[&](float *out,unsigned short *dump=nullptr) {
                step(m,0,prompt.data(),n,true,nullptr,nullptr,0,out,dump);
                release(m,0);
            };
            prompt[0]=n;
            run(reference.data(),trace.data());
            step(m,0,prompt.data()+1,65,true);
            release(m,0);
            run(logits.data());
            expect(!stats(m).reused && reference==logits,"joined checkpoint logits");
            run(logits.data());
            expect(stats(m).reused==uint64_t((n-1)/64*64) && reference==logits,"restored checkpoint logits");
        }
        // The HTTP loop rebuilds the Prompt struct after each poll. A final
        // chunk ending exactly at the save point still needs its checkpoint.
        constexpr int n=8195;
        prompt[0]=12345;
        auto sliced=[&](int hit) {
            auto seed=[&] {
                if(hit) step(m,0,prompt.data(),hit+1,true);
                else step(m,0,prompt.data()+1,65,true);
                release(m,0);
            };
            seed();
            int expected=step(m,0,prompt.data(),n,true,nullptr,nullptr,0,reference.data());
            release(m,0);
            seed();
            Prompt p{prompt.data(),n};
            int yields=0;
            while(!prefillSlice(m,p)) {
                expect(p.lane==0 && ++yields<4,"single-lane yield");
                p=Prompt{prompt.data(),n,{},p.lane};
            }
            expect(yields==1 && p.reused==hit && p.token==expected,"sliced first token and hit");
            release(m,0);
            step(m,0,prompt.data(),n,true,nullptr,nullptr,0,logits.data());
            expect(stats(m).reused==uint64_t((n-1)/64*64) && reference==logits,"sliced restore");
            release(m,0);
        };
        Prompt cancel{prompt.data(),n};
        expect(!prefillSlice(m,cancel),"yield at a complete chunk");
        release(m,cancel.lane);
        sliced(0);
        sliced(128);
        puts("PASS sealed append and restore");
        unseal();
        return 0;
    }
    if(is("packed") || is("mtp") || is("plain") || is("tp") || is("nccl") || is("cold"))
        checkPrefill(m,prompt.data(),c.prefix,c.mtp);
    if(is("mtp") || is("plain") || is("tp") || is("tp-cold")) checkCachedBatch(m,prompt.data());
    if(is("packed") || is("mtp") || is("plain") || is("tp") || is("tp-cold")) {
        checkSlices(m,prompt.data(),c.prefix,c.mtp);
        for(int i=0;i<c.maxTokens;++i) prompt[i]=1000+i%1000;
    }
    if(is("packed")) { unseal(); return 0; }
    int lanes[]={0,1,2,3},out[16]{},sizes[4]{};
    Sampling cfg[]={{},{.7f,1,.9f},{.8f,20,.95f},{1.f,0,.9f}};
    int first=step(m,0,prompt.data(),71,true,nullptr,nullptr,0,logits.data());
    // A lane without a saved device prefix takes precedence over one
    // with history, regardless of lane number.
    int idle=idleLane(m,prompt.data(),71);
    expect(idle>0 && idle<c.batch,"never claim a live lane");
    int repeat=step(m,1,prompt.data(),71,true);
    expect(first==repeat && stats(m).reused==64,"cross-lane prefix");
    printf("first=%d next=%d\n",first,step(m,0));
    for(int i=2;i<4;++i) step(m,i,prompt.data(),71,true);
    batch(m,4,lanes,out);
    expect(out[1]==out[2] && out[2]==out[3],"batch lanes");
    batch(m,4,lanes,out,cfg);
    for(int i=0;i<4;++i) expect(out[i]>=0 && out[i]<262144,"sampling");
    if(c.mtp) {
        int lanesPerBatch=std::min(4,int(x.baseSlots)/20);
        int maximum=std::min(3,int(x.baseSlots)/(10*lanesPerBatch)-1);
        auto before=draftStats(m);
        for(int width=1;width<=3;++width) {
            int n=speculate(m,lanesPerBatch,lanes,width,0,out,sizes,cfg);
            expect(n==std::min(width,maximum),"fixed MTP width under memory pressure");
            for(int i=0;i<lanesPerBatch;++i) expect(sizes[i]>=1 && sizes[i]<=n+1,"MTP count");
        }
        auto d=draftStats(m);
        expect(d.drafted-before.drafted==uint64_t(lanesPerBatch*(1+std::min(2,maximum)+maximum)) &&
               d.accepted<=d.drafted && d.batches[lanesPerBatch-1][maximum]>before.batches[lanesPerBatch-1][maximum],
               "MTP statistics");
        speculate(m,lanesPerBatch,lanes,3,-1,out,sizes);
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
    if (c.mtp && is("tp")) {
        // Cross the sparse boundary with IDs on both shards. Exercise
        // single-lane plain probes followed by real adaptive verification.
        for (int i=0; i<2049; ++i) prompt[i]=34000+(i*67)%217000;
        int lane=2;
        step(m,lane,prompt.data(),2049,true);
        bool plain=false,verified=false;
        for (int i=0; i<8; ++i) {
            int width=speculate(m,1,&lane,3,-1,out,sizes);
            expect(sizes[0]>=1 && sizes[0]<=width+1,"adaptive single-lane count");
            plain |= width==0;
            verified |= width>0;
        }
        expect(plain && verified,"adaptive single-lane paths");
        Sampling top{1.f,20,.95f};
        verified=false;
        for (int i=0; i<8; ++i) {
            int width=speculate(m,1,&lane,3,-1,out,sizes,&top);
            expect(sizes[0]>=1 && sizes[0]<=width+1,"adaptive sampled count");
            verified |= width>0;
        }
        expect(verified,"adaptive sampled verification");
        release(m,lane);
    }
    puts("PASS prefix batch sampling");
    for(int i=0;i<5;++i) {
        prompt[3]=1004+i;
        step(m,0,prompt.data(),65+i*64,true);
    }
    if(is("pipe")) {
        // Replace the host records while one lane retains its own snapshot.
        // A new lane must compute from scratch after eviction.
        prompt[0] = 2024;
        int ref = step(m, 1, prompt.data(), 129, true);
        release(m, 1);
        for (int i = 0; i < 4; ++i) {
            prompt[0] = 3000 + i;
            step(m, 0, prompt.data(), 129, true);
        }
        prompt[0] = 2024;
        expect(step(m, 2, prompt.data(), 129, true) == ref && !stats(m).reused, "pipeline eviction");
        expect(step(m, 1, prompt.data(), 129, true) == ref && stats(m).reused == 128, "pipeline replay");
        release(m, 1);
        release(m, 2);
        puts("PASS pipeline eviction and replay");
    } else {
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
        checkWideDecode(m,prompt.data());
    }
    if(is("plain")) {
        for(int len:{1,2,3,4,7,9,17,33,39,63,64,65,129,313,1026,1629,2049,3110,4096}) {
            step(m,0,prompt.data(),len,true);
            release(m,0);
        }
        puts("PASS prompt boundaries");
    }
    if(c.budget) {
        expect(x.elastic && (partial ? x.slots<512 : x.slots==512) && x.slots>x.baseSlots,"elastic plan");
        int n=partial?c.maxTokens-64:c.maxTokens-2856+1;
        int token=step(m,0,prompt.data(),n,true);
        printf("after prefill %" PRIu64 " slots",stats(m).slots);
        expect(stats(m).slots==x.baseSlots,"shrink");
        release(m,0);
        printf(" after release %" PRIu64 " slots\n",stats(m).slots);
        expect(stats(m).slots==x.slots,"return KV");
        if(partial) {
            expect(step(m,2,prompt.data(),n,true)==token && stats(m).reused==uint64_t((n-1)/64*64),
                   "cross-lane restore after changing the expert span");
            release(m,2);
        }
    } else if (!is("hybrid")) {
        step(m,0,prompt.data(),2050,true);
        step(m,0);
        release(m,0);
    }
    if(is("hybrid")) expect(stats(m).misses>0,"host experts");
    puts("PASS sealed runtime");
    unseal();
} catch(const std::exception &e) { unseal();fprintf(stderr,"error %s\n",e.what());return 1; }
