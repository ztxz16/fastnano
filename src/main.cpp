#include "app.h"
#include <fastllm_runtime/paths.h>
#include "launch_policy.h"
#include "shape.h"
#include "replicas.h"
#include <rapidjson/document.h>
#include <cinttypes>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <fstream>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/prctl.h>
#endif

using namespace fastnano;
namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) {return std::chrono::duration<double>(Clock::now()-start).count();}
void valid(bool condition,const char *msg) {if(!condition) throw std::runtime_error(msg);}
int number(View s) {
    int n=0;
    auto [p,err]=std::from_chars(s.data(),s.data()+s.size(),n);
    valid(err==std::errc{} && p==s.data()+s.size() && n>=0,"expected non-negative integer");
    return n;
}
float real(View s) {
    float x=0;
    auto [p,err]=std::from_chars(s.data(),s.data()+s.size(),x);
    valid(err==std::errc{} && p==s.data()+s.size() && std::isfinite(x),"expected number");
    return x;
}
size_t memory(View s) {
    size_t unit=1;
    if(s.ends_with('g') || s.ends_with('G')) unit=1ull<<30;
    if(s.ends_with('m') || s.ends_with('M')) unit=1ull<<20;
    if(unit>1) s.remove_suffix(1);
    uint64_t n=0;
    auto [p,err]=std::from_chars(s.data(),s.data()+s.size(),n);
    valid(err==std::errc{} && p==s.data()+s.size() && n<=SIZE_MAX/unit,"invalid memory limit");
    return n*unit;
}

struct TieredKV {
    bool specified=false, enabled=false;
    int context=0, resident=0, prefill=0;
    size_t host=SIZE_MAX;
    void parse(View v) {
        valid(!specified,"repeated --kvmem");
        specified=enabled=true;
        while(!v.empty() && View(" \t\r\n").find(v.front())!=View::npos) v.remove_prefix(1);
        if(!v.starts_with('{')) {
            resident=number(v);
            valid(resident>0,"expected positive KVMem resident length");
            return;
        }
        rapidjson::Document d;
        d.Parse(v.data(),v.size());
        valid(!d.HasParseError() && d.IsObject(),"expected a KVMem object");
        for(auto &m:d.GetObject()) {
            View name(m.name.GetString(),m.name.GetStringLength());
            const auto &x=m.value;
            if(name=="enabled") {
                valid(x.IsBool(),"invalid KVMem enabled");
                enabled=x.GetBool();
            } else if(name=="host_mib") {
                if(x.IsString() && View(x.GetString(),x.GetStringLength())=="auto") continue;
                valid(x.IsUint64() && x.GetUint64() && x.GetUint64()<=(SIZE_MAX>>20),"invalid KVMem host budget");
                host=x.GetUint64()<<20;
            } else {
                valid(x.IsInt() && x.GetInt()>0,"expected a positive KVMem size");
                if(name=="max_tokens") context=x.GetInt();
                else if(name=="resident_tokens") resident=x.GetInt();
                else if(name=="prefill_tokens") prefill=x.GetInt();
                else throw std::runtime_error("unknown KVMem option");
            }
        }
    }
};

Options parse(int argc,char **argv) {
    Options o;
    auto &c=o.config;
    c.directory=argv[1];
    bool batchSet=false,prefixSet=false,recordsSet=false,bytesSet=false;
    TieredKV kv;
    int tokens=0, totalBatch=0;
    bool contextSet=false, tiersSet=false;
    for(int i=2;i<argc;++i) {
        if(!View(argv[i]).starts_with("--") && !o.prompt) {o.prompt=argv[i];continue;}
        std::string normalized=argv[i];
        std::replace(normalized.begin(),normalized.end(),'_','-');
        View key=normalized;
        if(key=="--path-stats") {o.pathStats=true;continue;}
        if(key=="--ids") {o.printIds=true;continue;}
        if(key=="--prefix" || key=="--no-prefix") {c.prefix=key=="--prefix";prefixSet=true;continue;}
        valid(++i<argc,"missing argument");
        auto a=argv[i];
        View v=a;
        if(key=="--device" || key=="--replicas" || key=="--tp" || key=="--pipeline" || key=="--tensor-device") {
            bool pipeline=key=="--pipeline" || (key=="--device" && v.starts_with("cudapp="));
            if(pipeline && v.starts_with("cudapp=")) v.remove_prefix(7);
            if(v.starts_with("cuda:")) v.remove_prefix(5);
            std::vector<int> ids;
            for(;;) {
                auto pos=v.find(',');
                int id=number(v.substr(0,pos));
                valid(std::find(ids.begin(),ids.end(),id)==ids.end(),"duplicate device");
                ids.push_back(id);
                if(pos==View::npos) break;
                v.remove_prefix(pos+1);
            }
            if(key=="--replicas" || (key=="--device" && !pipeline && ids.size()>1)) {
                valid(o.devices.empty(),"repeated replica list");
                o.devices=std::move(ids);
            } else if(key=="--device" && !pipeline) c.device=ids[0];
            else {
                valid(ids.size()<=2 && (!pipeline || key!="--device" || ids.size()==2),"expected two GPUs");
                if(ids.size()==2) c.device=ids[0];
                if(pipeline) c.pipeline=ids.back();
                else c.tensor=ids.back();
            }
        }
        else if(key=="--tp-backend") c.backend=v=="auto"?0:v=="nccl"?2:v=="p2p"?1:-1;
        else if(key=="--context" || key=="--max-context" || key=="--max-context-length") {
            c.maxTokens=number(v);contextSet=true;
        }
        else if(key=="--tokens") {tokens=number(v);valid(tokens>0,"expected a positive total token limit");}
        else if(key=="--batch") {c.batch=number(v);batchSet=true;}
        else if(key=="--max-batch") {totalBatch=number(v);valid(totalBatch>0,"invalid total batch");}
        else if(key=="--slots" || key=="--expert-slots") c.slots=number(v);
        else if(key=="--kvmem") kv.parse(v);
        else if(key=="--resident" || key=="--kv-resident") {c.residentTokens=number(v);tiersSet=true;}
        else if(key=="--prefill" || key=="--prefill-tokens") c.prefillTokens=number(v);
        else if(key=="--host-mib") {c.hostBytes=size_t(number(v))<<20;tiersSet=true;}
        else if(key=="--budget-mib" || key=="--gpu-budget-mib") c.budget=size_t(number(v))<<20;
        else if(key=="--auto-gpu-memory-limit") {
            c.budget=memory(v);valid(c.budget>=(1u<<20),"GPU budget below 1 MiB");
        }
        else if(key=="--prefix-cache") {
            valid(v=="true" || v=="false" || v=="1" || v=="0","invalid prefix cache flag");
            c.prefix=v=="true" || v=="1";prefixSet=true;
        }
        else if(key=="--prefix-mib") {c.prefixBytes=size_t(number(v))<<20;bytesSet=true;}
        else if(key=="--prefix-cache-l2-bytes") {c.prefixBytes=memory(v);bytesSet=true;}
        else if(key=="--records" || key=="--prefix-cache-snapshot-max-records") {c.records=number(v);recordsSet=true;}
        else if(key=="--readers") c.readers=number(v);
        else if(key=="--vision") c.visionRows=number(v);
        else if(key=="--image") o.image=a;
        else if(key=="--mtp") c.mtp=number(v);
        else if(key=="--draft-min-p" || key=="--mtp-min-p") o.draft=v=="auto"?-1:real(v);
        else if(key=="--seed") c.seed=number(v);
        else if(key=="--temperature") o.sampling.temperature=real(v);
        else if(key=="--top-k") o.sampling.topK=number(v);
        else if(key=="--top-p") o.sampling.topP=real(v);
        else if(key=="--max-tokens" || key=="--max-new-tokens") o.limit=number(v);
        else if(key=="--effort" || key=="--reasoning-effort") o.effort=a;
        else if(key=="--port") o.port=number(v);
        else if(key=="--host") o.host=a;
        else if(key=="--model-name") o.name=a;
        else throw std::runtime_error("unknown option");
    }
#ifdef _WIN32
    valid(!o.port && o.devices.empty(),"HTTP and process replicas require Linux");
    valid(c.backend!=2,"NCCL is unavailable on Windows");
#endif
    if(o.port) {
        if(!batchSet) c.batch=4;
        if(!prefixSet) c.prefix=true;
        if(c.prefix && !bytesSet) c.prefixBytes=512ull<<20;
        if(c.prefix && !recordsSet) c.records=8;
    }
    int replicas=std::max(1,int(o.devices.size()));
    if(totalBatch) {
        valid(!batchSet && totalBatch>=replicas && totalBatch<=128,"invalid aggregate --max-batch or conflicting --batch");
        c.batch=totalBatch/replicas;
        o.extraLanes=totalBatch%replicas;
    }
    valid(c.batch>0 && c.batch<=128 && replicas<=128,"invalid batch size or replica count");
    int lanes=c.batch*replicas+o.extraLanes;
    if(kv.enabled) {
        valid(!tiersSet,"choose --kvmem or --resident/--host-mib");
        if(contextSet && kv.context) valid(kv.context<=c.maxTokens,"KVMem exceeds context");
        if(kv.context) c.maxTokens=kv.context;
        else if(!contextSet) c.maxTokens=1048576;
        if(kv.prefill) c.prefillTokens=kv.prefill;
        c.hostBytes=kv.host;
    }
    if(tokens) c.maxTokens=std::min(c.maxTokens,tokens/lanes);
    if(kv.enabled) c.residentTokens=kv.resident?kv.resident:std::min(c.maxTokens,8192);
    valid(c.maxTokens>0 && c.maxTokens<=1048576 && c.residentTokens<=c.maxTokens,"invalid context or resident length");
    valid(c.prefillTokens>=ProjectionRows && c.prefillTokens<=MaxPrefill && c.prefillTokens%ProjectionRows==0,"invalid prefill length");
    if(c.residentTokens)
        valid(size_t(c.maxTokens-c.residentTokens)*KvRowBytes*lanes<=c.hostBytes,"host budget cannot hold all cold KV rows");
    valid(c.tensor<0 || (c.tensor!=c.device && c.pipeline<0),"TP needs two distinct devices without pipeline");
    valid(c.pipeline<0 || (c.pipeline!=c.device && !c.mtp),"pipeline needs distinct devices and MTP disabled");
    valid(!(o.port && (o.prompt || o.image || o.printIds)),"choose a CLI prompt or --port");
    valid(!c.backend || c.tensor>=0,"--tp-backend needs --tp");
    if(o.image && !c.visionRows) c.visionRows=std::min(3025,c.maxTokens);
    valid(o.devices.empty() || (o.port && c.pipeline<0 && c.tensor<0),"replicas require single-card server");
    valid(c.mtp<=3 &&
          c.backend>=0 && o.port<=65535 && o.limit>=1 && (!o.draft || c.mtp) &&
          (o.draft==-1 || (o.draft>=0 && o.draft<=1)),"invalid engine options");
    valid(o.sampling.temperature>=0 && o.sampling.temperature<=100 && o.sampling.topK<=Vocab &&
          o.sampling.topP>0 && o.sampling.topP<=1,"invalid sampling parameters");
    valid(View(o.effort)=="low" || View(o.effort)=="high" || View(o.effort)=="max","invalid reasoning effort");
    return o;
}
std::string imageFile(const char *name) {
    std::ifstream f(name,std::ios::binary|std::ios::ate);
    valid(f && f.tellg()>0 && f.tellg()<=12*1024*1024,"expected image up to 12 MiB");
    size_t size=f.tellg();
    f.seekg(0);
    std::string s="data:image/inline;base64,";
    s.reserve(size*4/3+64);
    constexpr View table="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    unsigned buf=0;int bits=0;
    for(int ch;(ch=f.get())!=EOF;) {
        buf=(buf<<8)|ch;bits+=8;
        while(bits>=6) s+=table[(buf>>(bits-=6))&63];
    }
    if(bits) s+=table[(buf<<(6-bits))&63];
    return s;
}
int app(const Options &o,int fd=-1,bool requireGpu=false) {
    Config c=o.config;
    auto t=Clock::now();
    Tekken tok(c.directory,c.maxTokens);
    std::vector<int> ids;
    ids.reserve(c.maxTokens);
    if(o.prompt) valid(tok.chat(o.prompt,o.effort,ids),"prompt too long");
    if(o.printIds) {
        for(auto id:ids) printf("%d ",id);
        puts("");return 0;
    }
    auto image=o.image?imageFile(o.image):std::string{};
    fprintf(stderr,"tokenizer %.3fs\n",elapsed(t));
    t=Clock::now();
    std::unique_ptr<Vision,decltype(&freeVision)> vision(c.visionRows?loadVision(c):nullptr,freeVision);
    if(vision) {fprintf(stderr,"vision %.3fs\n",elapsed(t));t=Clock::now();}
    std::unique_ptr<Engine,decltype(&fastnano::close)> model(openReplica(c,fd),fastnano::close);
#ifndef _WIN32
    if(fd>=0) ::close(fd);
#endif
    auto m=model.get();
    auto stats0=stats(m);
    valid(!requireGpu || stats0.baseSlots==Experts,"GPU-only expert placement does not fit");
    fprintf(stderr,"model %.3fs device %d experts %" PRIu64 "..%" PRIu64 " GPU %.2f GiB CPU %.2f GiB\n",
        elapsed(t),c.device,stats0.baseSlots,stats0.slots,stats0.gpuBytes/1073741824.,stats0.hostBytes/1073741824.);
    t=Clock::now();
    warm(m);
#ifndef _WIN32
    std::unique_ptr<Service,decltype(&destroyServer)> server(o.port?prepareServer(o,m,tok,vision.get()):nullptr,destroyServer);
#endif
    seal();
#ifdef _WIN32
    fprintf(stderr,"warm %.3fs ready\n",elapsed(t));
#else
    fprintf(stderr,"warm %.3fs ready (sealed)\n",elapsed(t));
    if(server) {
        int result=serve(server.get());
        unseal();return result;
    }
#endif
    if(o.pathStats) flrt_paths_begin();
    int imageRows=0;
    if(o.image) {
        int w,h;
        imageRows=encodeImage(vision.get(),image,0,w,h);
        if(imageRows<1 || ids.size()+imageRows+h>ids.capacity()) {
            unseal();fputs("invalid or oversized image\n",stderr);return 2;
        }
        size_t pos=std::find(ids.begin(),ids.end(),3)-ids.begin()+1;
        ids.insert(ids.begin()+pos,imageRows+h,0);
        int index=0;
        for(int r=0;r<h;++r) {
            for(int j=0;j<w;++j) ids[pos++]=--index;
            ids[pos++]=r+1==h?13:12;
        }
    }
    int limit=std::min(o.limit,c.maxTokens-int(ids.size())+1);
    auto start=Clock::now();
    int id=step(m,0,ids.data(),ids.size(),true,o.sampling.temperature?&o.sampling:nullptr,
                features(vision.get()),imageRows);
    double first=elapsed(start);
    int count=0;
    bool done=false;
    auto emit=[&](int token) {
        ++count;
        if(token==2) {done=true;return;}
        View s=token==34?"<think>":token==35?"</think>":tok.piece(token);
        if(!s.empty()) fwrite(s.data(),1,s.size(),stdout);
    };
    emit(id);
    while(!done && count<limit) {
        Batch b;
        b.push(0,limit-count,o.sampling);b.run(m,o);
        for(int i=0;i<b.sizes[0] && !done;++i) emit(b.tokens[i]);
    }
    double wall=elapsed(start);
    release(m,0);
    unseal();
    if(o.pathStats) flrt_paths_end();
    if(c.mtp) {
        auto d=draftStats(m);
        fprintf(stderr,"MTP accepted %" PRIu64 "/%" PRIu64 "\n",d.accepted,d.drafted);
    }
    printf("\n");
    fprintf(stderr,"input %zu output %d first %.1fms decode %.2f tok/s\n",ids.size(),count,first*1000,
            count>1?(count-1)/(wall-first):0);
    return 0;
}
}
int main(int argc,char **argv) try {
    fhlaunch::Args launch;
    if (launch.prepare<fhlaunch::Nano>(argc,argv)) return 0;
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc<2 || View(argv[1])=="--help") {
        puts("fastnano MODEL \"question\" [--image file] [--mtp 3 --draft-min-p auto] [--path-stats]\n"
#ifndef _WIN32
             "fastnano MODEL --port 8000 [--host 127.0.0.1 --batch 4 --vision 3025]\n"
             "       [--device 0 --tp 1 | --pipeline 1 | --replicas 0,1]\n"
#endif
             "       [--device 0] [--slots 256] [--budget-mib 32768]\n"
             "       [--context 8192 --resident 1024 | --kvmem 1024 --tokens 32768]\n"
             "See README.md for memory, sampling and multi-GPU options.");
        return argc<2?2:0;
    }
    auto o=parse(argc,argv);
    if(o.pathStats) {
        valid(o.prompt && !o.port && o.devices.size() <= 1,"--path-stats requires CLI inference without replicas");
        flrt_paths_configure(flrt::paths::Verification | flrt::paths::Experts | flrt::paths::Loan);
    }
#ifdef _WIN32
    valid(o.prompt,"supply a prompt");
    return app(o);
#else
    valid(o.prompt || o.port,"supply a prompt or --port");
    if(o.devices.empty()) return app(o,-1,launch.requireGpu);
    if(o.devices.size()==1) {o.config.device=o.devices[0];o.devices.clear();return app(o);}
    int weights=memfd_create("fastnano-experts",MFD_CLOEXEC);
    valid(weights>=0,"cannot create shared replica weights");
    const pid_t supervisor=getpid();
    std::vector<pid_t> pids;
    for(int device:o.devices) {
        auto pid=fork();
        if(pid<0) break;
        if(pid==0) {
            if(prctl(PR_SET_PDEATHSIG,SIGTERM)<0 || getppid()!=supervisor) return 1;
            o.config.device=device;
            if(int(pids.size())<o.extraLanes) ++o.config.batch;
            return app(o,weights);
        }
        pids.push_back(pid);
    }
    ::close(weights);
    int status=0;
    pid_t finished=-1;
    if(pids.size()==o.devices.size()) {
        do {finished=wait(&status);} while(finished<0 && errno==EINTR);
    }
    for(auto p:pids) if(p!=finished) kill(p,SIGTERM);
    while(wait(nullptr)>0) {}
    return finished>0 && WIFEXITED(status) && WEXITSTATUS(status)==0?0:1;
#endif
} catch(const std::exception &e) {
    unseal();
    fprintf(stderr,"%s\n",e.what());return 1;
}
