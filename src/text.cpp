#include "text.h"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <algorithm>
#include <array>
#include <fstream>
#include <unordered_map>
#include <stdexcept>
#include <string>
#include <rapidjson/document.h>

namespace fastnano {
int decode64(View s,unsigned char *dst,size_t cap) {
    static constexpr auto table=[]{
        std::array<int,256> a{};
        a.fill(-1);
        View chars="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (unsigned i=0;i<64;++i) a[chars[i]]=i;
        return a;
    }();
    unsigned acc=0;
    size_t n=0;
    int bits=0;
    while(!s.empty() && s.back()=='=') s.remove_suffix(1);
    if (s.size()%4==1) return -1;
    for(unsigned char ch:s) {
        int v=table[ch];
        if(v<0) return -1;
        acc=(acc<<6)|unsigned(v);
        if((bits+=6)>=8) {
            if(n==cap) return -1;
            dst[n++]=acc>>(bits-=8);
        }
    }
    return int(n);
}
struct Tekken::Impl {
    struct Node { int prev,next; };
    struct Merge {
        int id,start,end;
        bool operator<(const Merge &o) const {
            return id!=o.id ? id>o.id : start>o.start;
        }
    };
    std::vector<std::string> vocab;
    std::unordered_map<View,int> rank;
    std::vector<Node> nodes;
    std::vector<Merge> queue;
    pcre2_code *regex=nullptr;
    pcre2_match_context *ctx=nullptr;
    pcre2_match_data *result=nullptr;
    pcre2_jit_stack *stack=nullptr;
    size_t maxPiece=0;
    ~Impl() {
        pcre2_match_data_free(result);
        pcre2_match_context_free(ctx);
        pcre2_jit_stack_free(stack);
        pcre2_code_free(regex);
    }
    void load(const char *path,size_t limit) {
        std::ifstream f(std::string(path)+"/tekken.json",std::ios::ate|std::ios::binary);
        if(!f || f.tellg()<=0 || f.tellg()>100000000) throw std::runtime_error("invalid tekken.json");
        std::string blob(f.tellg(),' ');
        f.seekg(0);
        if(!f.read(blob.data(),blob.size())) throw std::runtime_error("truncated tokenizer");
        rapidjson::Document doc;
        doc.ParseInsitu(blob.data());
        if(doc.HasParseError() || !doc.IsObject() || !doc.HasMember("vocab") || !doc.HasMember("config") ||
           !doc["vocab"].IsArray() || doc["vocab"].Size()<261144 || !doc["config"].HasMember("pattern") ||
           doc["config"]["default_num_special_tokens"].GetInt()!=1000)
            throw std::runtime_error("expected Nano Tekken v15");
        auto &pat=doc["config"]["pattern"];
        int error;
        PCRE2_SIZE offset;
        regex=pcre2_compile((PCRE2_SPTR)pat.GetString(),pat.GetStringLength(),PCRE2_UTF|PCRE2_UCP,&error,&offset,nullptr);
        if(!regex || pcre2_jit_compile(regex,PCRE2_JIT_COMPLETE)!=0) throw std::runtime_error("PCRE2 JIT unavailable");
        ctx=pcre2_match_context_create(nullptr);
        stack=pcre2_jit_stack_create(1<<20,1<<20,nullptr);
        result=pcre2_match_data_create_from_pattern(regex,nullptr);
        if(!ctx || !stack || !result) throw std::runtime_error("PCRE2 memory");
        pcre2_jit_stack_assign(ctx,nullptr,stack);
        vocab.resize(262144);
        rank.reserve(270000);
        unsigned char bytes[2048];
        for(unsigned i=0;i<261144;++i) {
            auto &v=doc["vocab"][i];
            if(!v.HasMember("rank") || v["rank"].GetUint()!=i || !v.HasMember("token_bytes"))
                throw std::runtime_error("invalid BPE rank");
            int n=decode64(v["token_bytes"].GetString(),bytes,sizeof(bytes));
            if(n<=0) throw std::runtime_error("invalid BPE token");
            auto &p=vocab[1000+i];
            p.assign((char *)bytes,n);
            rank.emplace(p,1000+i);
            maxPiece=std::max(maxPiece,p.size());
        }
        size_t work=std::min(limit*maxPiece,size_t(1)<<21);
        nodes.resize(work+1);
        queue.reserve(work*3);
    }
    bool bpe(View s,std::vector<int> &out) {
        if(out.size()==out.capacity()) return false;
        if(auto it=rank.find(s);it!=rank.end()) {out.push_back(it->second);return true;}
        int n=int(s.size());
        if(s.size()>=nodes.size()) return false;
        for(int i=0;i<=n;++i) nodes[i]={i-1,i+1};
        queue.clear();
        auto push=[&](int i){
            if(i<0 || nodes[i].next>=n) return;
            int end=nodes[nodes[i].next].next;
            if(size_t(end-i)>maxPiece) return;
            auto it=rank.find(s.substr(i,end-i));
            if(it!=rank.end()) {
                queue.push_back({it->second,i,end});
                std::push_heap(queue.begin(),queue.end());
            }
        };
        for(int i=0;i<n-1;++i) push(i);
        while(!queue.empty()) {
            std::pop_heap(queue.begin(),queue.end());
            auto [id,i,end]=queue.back();
            queue.pop_back();
            int j=nodes[i].next;
            if(j<0 || j>=n || nodes[j].next!=end) continue;
            nodes[j].next=-1;
            nodes[i].next=end;
            nodes[end].prev=i;
            push(nodes[i].prev);
            push(i);
        }
        for(int i=0;i<n;i=nodes[i].next) {
            auto it=rank.find(s.substr(i,nodes[i].next-i));
            if(it==rank.end() || out.size()==out.capacity()) return false;
            out.push_back(it->second);
        }
        return true;
    }
};
Tekken::Tekken(const char *directory,size_t limit):impl(new Impl) {impl->load(directory,limit);}
Tekken::~Tekken()=default;
View Tekken::piece(int id) const {return id>=1000 && id<262144?View(impl->vocab[id]):View{};}
bool Tekken::encode(View text,std::vector<int> &out) {
    size_t at=0;
    while(at<text.size()) {
        int found=pcre2_jit_match(impl->regex,(PCRE2_SPTR)text.data(),text.size(),at,0,impl->result,impl->ctx);
        if(found<1) return false;
        auto p=pcre2_get_ovector_pointer(impl->result);
        if(p[0]!=at || p[1]<=at || !impl->bpe(text.substr(at,p[1]-at),out)) return false;
        at=p[1];
    }
    return true;
}
bool Tekken::chat(View prompt,View effort,std::vector<int> &out) {
    out.clear();
    if(out.capacity()<6) return false;
    out.push_back(1);
    if(!effort.empty()) {
        out.push_back(36);
        if(!encode(effort=="low"?R"({"reasoning_effort": "low"})":
                  effort=="max"?R"({"reasoning_effort": "max"})":R"({"reasoning_effort": "high"})",out)
           || out.capacity()-out.size()<3) return false;
        out.push_back(37);
    }
    out.push_back(3);
    if(!encode(prompt,out) || out.size()==out.capacity()) return false;
    out.push_back(4);
    return true;
}
}
