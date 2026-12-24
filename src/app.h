#pragma once
#include "fastnano.h"
#include "text.h"
#include "vision.h"
#include <array>
#include <charconv>
#include <string>
#include <vector>
#include <cstdio>
#include <cstring>
#include <algorithm>

namespace fastnano {
struct Options {
    bool pathStats = false;
    Config config;
    Sampling sampling;
    int port=0, limit=2048, extraLanes=0;
    float draft=0;
    const char *host="127.0.0.1",*name="fastnano",*prompt=nullptr,*effort="low";
    const char *image=nullptr;
    bool printIds=false;
    std::vector<int> devices;
};

// Fixed backing, check capacity before every append. Never reallocate
// because a client supplied more bytes than we planned for.
struct Buffer {
    std::unique_ptr<char[]> store;
    size_t n=0,cap=0;
    bool ok=true;
    void init(size_t size) {store.reset(new char[size+1]);cap=size;clear();}
    void clear() { n=0;ok=true;store[0]=0; }
    char *data() {return store.get();}
    View view() const {return {store.get(),n};}
    void add(View s) {
        if(s.size()>cap-n) {ok=false;return;}
        if(!s.empty()) memcpy(data()+n,s.data(),s.size());
        n+=s.size();data()[n]=0;
    }
    void num(int64_t v) {
        char tmp[32];
        auto [p,err]=std::to_chars(tmp,tmp+32,v);
        add({tmp,size_t(p-tmp)});
    }
    void quoted(View s) {
        add("\"");
        size_t p=0;
        for(size_t i=0;i<s.size();++i) {
            unsigned char c=s[i];
            if(c<32 || c=='"' || c=='\\') {
                add(s.substr(p,i-p));p=i+1;
                if(c>=32) add("\\"),add(s.substr(i,1));
                else {
                    constexpr View hex="0123456789abcdef";
                    char code[]={'\\','u','0','0',hex[c>>4],hex[c&15]};
                    add({code,6});
                }
            }
        }
        add(s.substr(p));add("\"");
    }
};

struct Batch {
    int lanes[MaxDecodeBatch]{},count=0,remaining=0,sizes[MaxDecodeBatch]{},stride=1;
    int tokens[MaxDecodeBatch * 4]{};
    Sampling params[MaxDecodeBatch]{};
    void push(int lane,int left,Sampling cfg) {
        remaining=count?std::min(left,remaining):left;
        lanes[count]=lane;params[count]=cfg;sizes[count]=1;++count;
    }
    void run(Engine *model,const Options &options) {
        auto sample=std::any_of(params,params+count,[](auto s){return s.temperature>0;}) ? params : nullptr;
        if(options.config.mtp && remaining>1 && (count<=MaxUniformDraftBatch || (!sample && options.draft<0))) {
            stride=1+speculate(model,count,lanes,std::min(options.config.mtp,remaining-1),
                               options.draft,tokens,sizes,sample);
        } else if(count==1) tokens[0]=step(model,lanes[0],nullptr,1,false,sample);
        else batch(model,count,lanes,tokens,sample);
    }
};
struct Service;
Service *prepareServer(const Options &,Engine *,Tekken &,Vision *);
int serve(Service *);
void destroyServer(Service *);
}
