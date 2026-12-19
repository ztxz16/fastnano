#include "app.h"
#include "replicas.h"
#include <sys/mman.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <fstream>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/prctl.h>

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
Options parse(int argc,char **argv) {
    Options o;
    auto &c=o.config;
    c.directory=argv[1];
    bool batchSet=false,prefixSet=false,recordsSet=false,bytesSet=false;
    for(int i=2;i<argc;++i) {
        View key=argv[i];
        if(key=="--ids") {o.printIds=true;continue;}
        if(key=="--prefix" || key=="--no-prefix") {c.prefix=key=="--prefix";prefixSet=true;continue;}
        if(!key.starts_with("--") && !o.prompt) {o.prompt=argv[i];continue;}
        valid(++i<argc,"missing argument");
        auto a=argv[i];
        View v=a;
        if(key=="--device") c.device=number(v);
        else if(key=="--tp") c.tensor=number(v);
        else if(key=="--pipeline") c.pipeline=number(v);
        else if(key=="--replicas") {
            while(!v.empty()) {
                auto p=v.find(',');
                int id=number(v.substr(0,p));
                valid(std::find(o.devices.begin(),o.devices.end(),id)==o.devices.end(),"duplicate device");
                o.devices.push_back(id);
                if(p==View::npos) break;
                v.remove_prefix(p+1);
            }
        }
        else if(key=="--tp-backend") c.backend=v=="auto"?0:v=="nccl"?2:v=="p2p"?1:-1;
        else if(key=="--context") c.maxTokens=number(v);
        else if(key=="--batch") {c.batch=number(v);batchSet=true;}
        else if(key=="--slots") c.slots=number(v);
        else if(key=="--resident") c.residentTokens=number(v);
        else if(key=="--prefill") c.prefillTokens=number(v);
        else if(key=="--host-mib") c.hostBytes=size_t(number(v))<<20;
        else if(key=="--budget-mib") c.budget=size_t(number(v))<<20;
        else if(key=="--prefix-mib") {c.prefixBytes=size_t(number(v))<<20;bytesSet=true;}
        else if(key=="--records") {c.records=number(v);recordsSet=true;}
        else if(key=="--readers") c.readers=number(v);
        else if(key=="--vision") c.visionRows=number(v);
        else if(key=="--image") o.image=a;
        else if(key=="--mtp") c.mtp=number(v);
        else if(key=="--draft-min-p") o.draft=v=="auto"?-1:real(v);
        else if(key=="--seed") c.seed=number(v);
        else if(key=="--temperature") o.sampling.temperature=real(v);
        else if(key=="--top-k") o.sampling.topK=number(v);
        else if(key=="--top-p") o.sampling.topP=real(v);
        else if(key=="--max-tokens") o.limit=number(v);
        else if(key=="--effort") o.effort=a;
        else if(key=="--port") o.port=number(v);
        else if(key=="--host") o.host=a;
        else if(key=="--model-name") o.name=a;
        else throw std::runtime_error("unknown option");
    }
    if(o.port) {
        if(!batchSet) c.batch=4;
        if(!prefixSet) c.prefix=true;
        if(c.prefix && !bytesSet) c.prefixBytes=512ull<<20;
        if(c.prefix && !recordsSet) c.records=8;
    }
    valid(!(o.port && (o.prompt || o.image || o.printIds)),"choose a CLI prompt or --port");
    valid(!c.backend || c.tensor>=0,"--tp-backend needs --tp");
    if(o.image && !c.visionRows) c.visionRows=std::min(3025,c.maxTokens);
    valid(o.devices.empty() || (o.port && c.pipeline<0 && c.tensor<0),"replicas require single-card server");
    valid(c.maxTokens>0 && c.maxTokens<=1048576 && c.batch>=1 && c.batch<=128 && c.mtp<=3 &&
          c.backend>=0 && o.port<=65535 && o.limit>=1 && (!o.draft || c.mtp) &&
          (o.draft==-1 || (o.draft>=0 && o.draft<=1)),"invalid engine options");
    valid(o.sampling.temperature>=0 && o.sampling.temperature<=100 && o.sampling.topK<=262144 &&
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
int app(const Options &o,int fd=-1) {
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
    if(fd>=0) ::close(fd);
    auto m=model.get();
    auto stats0=stats(m);
    fprintf(stderr,"model %.3fs device %d experts %lu..%lu GPU %.2f GiB CPU %.2f GiB\n",
        elapsed(t),c.device,stats0.baseSlots,stats0.slots,stats0.gpuBytes/1073741824.,stats0.hostBytes/1073741824.);
    t=Clock::now();
    warm(m);
    std::unique_ptr<Service,decltype(&destroyServer)> server(o.port?prepareServer(o,m,tok,vision.get()):nullptr,destroyServer);
    seal();
    fprintf(stderr,"warm %.3fs ready (sealed)\n",elapsed(t));
    if(server) {
        int result=serve(server.get());
        unseal();return result;
    }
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
    if(c.mtp) {
        auto d=draftStats(m);
        fprintf(stderr,"MTP accepted %lu/%lu\n",d.accepted,d.drafted);
    }
    printf("\n");
    fprintf(stderr,"input %zu output %d first %.1fms decode %.2f tok/s\n",ids.size(),count,first*1000,
            count>1?(count-1)/(wall-first):0);
    return 0;
}
}
int main(int argc,char **argv) try {
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc<2 || View(argv[1])=="--help") {
        puts("fastnano MODEL \"question\" [--image file] [--mtp 3 --draft-min-p auto]\n"
             "fastnano MODEL --port 8000 [--host 127.0.0.1 --batch 4 --vision 3025]\n"
             "See README.md for memory, sampling and multi-GPU options.");
        return argc<2?2:0;
    }
    auto o=parse(argc,argv);
    valid(o.prompt || o.port,"supply a prompt or --port");
    if(o.devices.empty()) return app(o);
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
} catch(const std::exception &e) {
    unseal();
    fprintf(stderr,"%s\n",e.what());return 1;
}
