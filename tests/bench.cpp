#include "fastnano.h"
#include <rapidjson/document.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>
#include <cmath>
using namespace fastnano;
using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
struct Case {
    int len, count;
    int input[MaxDecodeBatch], output[MaxDecodeBatch];
    int ids[MaxDecodeBatch][4096];
    int answer[MaxDecodeBatch][193]{};
    double times[MaxDecodeBatch][193]{};
    void run(Engine *m, int depth, int rep) {
        auto before=draftStats(m);
        int pos[MaxDecodeBatch]{};
        auto start=Clock::now();
        Prompt prompts[MaxDecodeBatch];
        for (int i=0;i<count;++i) prompts[i]={ids[i],input[i],{},i};
        for (int first=0;first<count;) {
            int n=prefill(m,prompts+first,std::min(4,count-first));
            double stamp=seconds(start);
            for (int i=first;i<first+n;++i) {
                answer[i][0]=prompts[i].token;
                times[i][0]=stamp;
                ++pos[i];
            }
            first+=n;
        }
        while(true) {
            int n=0,remaining=193,lanes[MaxDecodeBatch],out[4*MaxDecodeBatch],sizes[MaxDecodeBatch],stride=1;
            for(int i=0;i<count;++i) if(pos[i]<output[i]) {
                sizes[n]=1;
                lanes[n++]=i;
                remaining=std::min(remaining,output[i]-pos[i]);
            }
            if(!n) break;
            if(depth && remaining>1)
                stride=1+speculate(m,n,lanes,std::min(depth,remaining-1),-1,out,sizes);
            else if(n==1) out[0]=step(m,lanes[0]);
            else batch(m,n,lanes,out);
            double stamp=seconds(start);
            for(int j=0;j<n;++j) {
                int i=lanes[j];
                for(int k=0;k<sizes[j];++k) {
                    answer[i][pos[i]]=out[j*stride+k];
                    times[i][pos[i]++]=stamp;
                }
            }
        }
        double wall=seconds(start), first=0,last=wall;
        auto after=draftStats(m);
        printf("draft %d %d %d %lu %lu",len,count,rep,after.drafted-before.drafted,after.accepted-before.accepted);
        for(int k=0;k<4;++k) printf(" %lu",after.batches[count-1][k]-before.batches[count-1][k]);
        puts("");
        int total=0,common=0;
        for(int i=0;i<count;++i) {
            first=std::max(first,times[i][0]);
            last=std::min(last,times[i][output[i]-1]);
            total+=pos[i];
            release(m,i);
        }
        for(int i=0;i<count;++i)
            for(int j=0;j<pos[i];++j)
                common+=times[i][j]>first && times[i][j]<=last;
        printf("measure %d %d %d %.6f %.6f %.6f %.6f\n",len,count,rep,
               first*1000,common/(last-first),total/wall,wall);
        if(rep>=0) for(int i=0;i<count;++i) {
            printf("tokens %d %d %d %d",len,count,i,rep);
            for(int j=0;j<pos[i];++j) printf(" %d",answer[i][j]);
            puts("");
        }
    }
};
int main(int argc,char **argv) try {
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc<3) { puts("fastnano_bench MODEL prompts.json [readers] [mtp] [rounds] [batch]");return 2; }
    Config cfg{};
    cfg.directory=argv[1]; cfg.batch=4; cfg.maxTokens=6144;
    if(argc>3) cfg.readers=atoi(argv[3]);
    if(argc>4) cfg.mtp=atoi(argv[4]);
    int reps=argc>5 ? atoi(argv[5]) : 5;
    if(argc>6) cfg.batch=atoi(argv[6]);
    if(cfg.batch<1 || cfg.batch>MaxDecodeBatch) throw std::runtime_error("invalid decode batch size");
    std::ifstream file(argv[2]);
    std::string blob((std::istreambuf_iterator<char>(file)),{});
    rapidjson::Document prompts;
    prompts.ParseInsitu(blob.data());
    if(!prompts.IsObject()) throw std::runtime_error("expected a JSON prompt map");
    std::vector<Case> cases;
    for(int c=argc>6?cfg.batch:1;c<=cfg.batch;++c) for(int s : {1024,4096,0}) {
        if(!s && c%4) continue;
        int lengths[]={1024,4096,2048,3072}, limits[]={65,193,129,129};
        Case &x=cases.emplace_back();
        x.len=s; x.count=c;
        for(int i=0;i<c;++i) {
            x.input[i]=s?s:lengths[i%4];
            x.output[i]=s?129:limits[i%4];
            auto col=prompts.FindMember(std::to_string(x.input[i]).c_str());
            if(col==prompts.MemberEnd() || !col->value.IsArray() || col->value.Size()<=unsigned(i))
                throw std::runtime_error("missing prompt");
            auto &row=col->value[i];
            if(!row.IsArray() || row.Size()!=unsigned(x.input[i])) throw std::runtime_error("invalid prompts");
            for(int k=0;k<x.input[i];++k) {
                if(!row[k].IsInt() || unsigned(row[k].GetInt())>=262144) throw std::runtime_error("invalid token");
                x.ids[i][k]=row[k].GetInt();
            }
        }
    }
    auto start=Clock::now();
    std::unique_ptr<Engine,decltype(&fastnano::close)> engine(open(cfg),fastnano::close);
    auto m=engine.get();
    if(cfg.batch>decodeWidth(m)) throw std::runtime_error("batch exceeds this engine's decode width");
    printf("load %.4f s readers %d gpuBytes %lu hostBytes %lu\n",seconds(start),cfg.readers,
           stats(m).gpuBytes,stats(m).hostBytes);
    start=Clock::now();
    warm(m);
    printf("warm %.4f s\n",seconds(start));
    seal();
    for(int rep=-1;rep<reps;++rep) {
        for(size_t i=0;i<cases.size();++i) {
            auto &x=cases[rep>=0 && rep%2 ? cases.size()-1-i : i];
            int saved[MaxDecodeBatch];
            if(rep<0) for(int j=0;j<x.count;++j) {saved[j]=x.output[j];x.output[j]=12;}
            x.run(m,cfg.mtp,rep);
            if(rep<0) for(int j=0;j<x.count;++j) x.output[j]=saved[j];
        }
    }
    puts("PASS sealed");
    unseal();
    return 0;
} catch(const std::exception &e) {
    unseal();fprintf(stderr,"error: %s\n",e.what());return 1;
}
