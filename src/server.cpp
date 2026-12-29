#include "app.h"
#include "shape.h"
#include <rapidjson/document.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <ctime>
#include <stdexcept>

#include <fastllm_runtime/hub/fastllm_hub_v1.h>

namespace fastnano {
namespace {
constexpr size_t MiB=1u<<20;
constexpr View sse="HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
constexpr View http="HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n";
constexpr View invalid="HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"error\":{\"message\":\"Invalid request, unsupported option or capacity exceeded\"}}";
volatile sig_atomic_t ending=0;
void finishSignal(int) {ending=1;}
using Clock=std::chrono::steady_clock;
struct Arena {
    static constexpr bool kNeedFree=false;
    char *base=nullptr;
    size_t used=0,cap=0;
    void *Malloc(size_t n) {
        size_t size=(n+15)&~size_t(15);
        if(size>cap-used) std::abort(); // parse bounds checked before entering RapidJSON
        auto p=base+used;used+=size;return p;
    }
    void *Realloc(void *old,size_t n,size_t wanted) {
        if(!wanted) return nullptr;
        if(n>=wanted) return old;
        auto p=Malloc(wanted);if(old) std::memcpy(p,old,n);return p;
    }
    static void Free(void *) {}
};
using Doc=rapidjson::GenericDocument<rapidjson::UTF8<>,Arena,Arena>;
using Json=rapidjson::GenericValue<rapidjson::UTF8<>,Arena>;
const Json empty;
// Cap structural complexity independently of string length. Parsing is
// in-place. Image bytes and prompt text never have to fit on a JSON stack.
bool bounded(View s) {
    bool inside=false,escape=false;
    int level=0,items=0;
    for(char c:s) {
        if(!c) return false;
        if(inside) {
            if(escape) escape=false;
            else if(c=='\\') escape=true;
            else if(c=='"') inside=false;
        } else if(c=='"') inside=true;
        else if(c=='{' || c=='[') { if(++level>64) return false; ++items; }
        else if(c=='}' || c==']') {if(--level<0) return false;}
        else if(c==',' || c==':') ++items;
    }
    return level==0 && items<24000 && !inside;
}
bool parse(Doc &d,char *src,size_t len) {
    if(!bounded({src,len})) return false;
    d.ParseInsitu<rapidjson::kParseValidateEncodingFlag>(src);
    return !d.HasParseError();
}
const Json &field(const Json &j,const char *key) {
    if(!j.IsObject()) return empty;
    auto at=j.FindMember(key);
    return at==j.MemberEnd()?empty:at->value;
}
View str(const Json &j) {
    return j.IsString()?View(j.GetString(),j.GetStringLength()):View{};
}
View get(const Json &j,const char *k) {return str(field(j,k));}
bool flag(const Json &j,const char *k,bool def=false) {
    auto &v=field(j,k);return v.IsBool()?v.GetBool():def;
}
int integer(const Json &j,const char *k,int def) {
    auto &v=field(j,k);return v.IsNull()?def:v.IsInt()?v.GetInt():-1;
}
float real(const Json &j,const char *k,float def) {
    auto &v=field(j,k);return v.IsNull()?def:v.IsNumber()?float(v.GetDouble()):-1.f;
}
void json(Buffer &out,const Json &j) {
    if(j.IsString()) out.quoted(str(j));
    else if(j.IsObject()) {
        out.add("{");
        for(auto i=j.MemberBegin();i!=j.MemberEnd();++i) {
            if(i!=j.MemberBegin()) out.add(", ");
            out.quoted(str(i->name));out.add(": ");json(out,i->value);
        }
        out.add("}");
    } else if(j.IsArray()) {
        out.add("[");
        for(auto i=j.Begin();i!=j.End();++i) {
            if(i!=j.Begin()) out.add(", ");
            json(out,*i);
        }
        out.add("]");
    } else if(j.IsBool()) out.add(j.GetBool()?"true":"false");
    else if(j.IsInt64()) out.num(j.GetInt64());
    else if(j.IsNumber()) {
        char tmp[64];auto r=std::to_chars(tmp,tmp+64,j.GetDouble());
        out.add({tmp,size_t(r.ptr-tmp)});
    } else out.add("null");
}
struct Call {
    View name,args;
};
enum class Mode {Content,Think,Name,Args};
enum class Phase {Idle,Read,Received,Ready,Prefill,Generate,Write};
struct Client {
    int fd=-1;
    Phase phase=Phase::Idle;
    Clock::time_point stamp;
    fhv1::Timing timing{};
    bool tracked=false;
    Buffer input,output,content,thought,calls;
    size_t sent=0,body=0,size=0;
    std::vector<int> ids;
    int slot=0,lane=0,limit=0,generated=0,reused=0,images=0;
    Sampling sample{};
    uint64_t serial=0;
    bool responses=false,stream=false,streamStarted=false,tools=false,parallel=true;
    View stop[16]{};
    View allowed[64]{};
    int numStops=0,numAllowed=0;
    Mode mode=Mode::Content;
    size_t emitted=0,thinking=0,nameStart=0,argsStart=0;
    Call completed[32]{};
    int count=0;
    void init(int id,const Config &cfg) {
        slot=id;
        ids.reserve(cfg.maxTokens);
        input.init((cfg.visionRows?16:4)*MiB);
        output.init(8*MiB);
        content.init(2*MiB);thought.init(2*MiB);calls.init(MiB);
    }
    void begin(int socket,uint64_t id) {
        fd=socket;serial=id;phase=Phase::Read;stamp=Clock::now();
        input.clear();output.clear();content.clear();thought.clear();calls.clear();ids.clear();
        sent=body=size=0;
        generated=reused=images=numStops=numAllowed=count=0;
        responses=stream=streamStarted=tools=false;parallel=true;mode=Mode::Content;
        emitted=thinking=nameStart=argsStart=0;
    }
    void bad() {output.clear();output.add(invalid);phase=Phase::Write;}
    void beginStream() {
        if(!streamStarted) output.add(sse);
        streamStarted=true;
    }
    bool push(int id) {
        if(ids.size()>=ids.capacity()) return false;
        ids.push_back(id);return true;
    }
    void callId(Buffer &b,int index) {
        b.add("\"call_");b.num(serial);b.add("_");b.num(index);b.add("\"");
    }
    void function(Buffer &b,int index,bool delta) {
        auto c=completed[index];
        b.add("{\"id\":");callId(b,index);
        if(delta) {b.add(",\"index\":");b.num(index);}
        if(responses) {
            b.add(",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":");callId(b,index);
            b.add(",\"name\":");b.quoted(c.name);b.add(",\"arguments\":");b.quoted(c.args);b.add("}");
        } else {
            b.add(",\"type\":\"function\",\"function\":{\"name\":");b.quoted(c.name);
            b.add(",\"arguments\":");b.quoted(c.args);b.add("}}");
        }
    }
    void usage(Buffer &b) {
        b.add(",\"usage\":{");
        b.add(responses?"\"input_tokens\":":"\"prompt_tokens\":");b.num(ids.size());
        b.add(responses?",\"output_tokens\":":",\"completion_tokens\":");b.num(generated);
        b.add(",\"total_tokens\":");b.num(ids.size()+generated);
        b.add(responses?",\"input_tokens_details\":{\"cached_tokens\":":",\"prompt_tokens_details\":{\"cached_tokens\":");
        b.num(reused);
        if(!responses) {b.add(",\"missed_tokens\":");b.num(ids.size()-reused);}
        b.add("}}");
    }
    void chatHead(View model) {
        output.add("{\"id\":\"chatcmpl-");output.num(serial);
        output.add("\",\"model\":");output.quoted(model);
        output.add(",\"created\":");output.num(time(nullptr));
        output.add(stream?",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{":
                          ",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{");
    }
    void delta(View model,View field,View value,int tool=-1) {
        if(!stream) return;
        auto &b=output;
        if(responses) {
            if(field=="role") {
                b.add("event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_");
                b.num(serial);b.add("\",\"status\":\"in_progress\",\"output\":[]}}\n\n");return;
            }
            View event=tool>=0?"response.output_item.done":field=="content"?"response.output_text.delta":"response.reasoning_text.delta";
            b.add("event: ");b.add(event);b.add("\ndata: {\"type\":");b.quoted(event);
            b.add(",\"output_index\":");
            b.num(tool>=0?tool+int(thought.n!=0):field=="content"?int(thought.n!=0)+count:0);
            if(tool>=0) {b.add(",\"item\":");function(b,tool,false);}
            else {b.add(",\"content_index\":0,\"delta\":");b.quoted(value);}
            b.add("}\n\n");
        } else {
            b.add("data: ");chatHead(model);
            if(tool>=0) {b.add("\"tool_calls\":[");function(b,tool,true);b.add("]");}
            else {b.quoted(field);b.add(":");b.quoted(value);}
            b.add("},\"finish_reason\":null}]}\n\n");
        }
    }
    void complete(View model,View reason) {
        auto &b=output;
        if(!stream) b.add(http);
        if(responses) {
            bool truncated=reason=="length";
            if(stream) b.add(truncated?"event: response.incomplete\ndata: {\"type\":\"response.incomplete\",\"response\":":
                                      "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":");
            b.add("{\"id\":\"resp_");b.num(serial);
            b.add("\",\"object\":\"response\",\"model\":");b.quoted(model);
            b.add(",\"status\":");b.quoted(truncated?"incomplete":"completed");
            if(truncated) b.add(",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}");
            b.add(",\"output\":[");
            if(thought.n) {
                b.add("{\"id\":\"rs_");b.num(serial);
                b.add("\",\"type\":\"reasoning\",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":");
                b.quoted(thought.view());b.add("}]}");
            }
            for(int i=0;i<count;++i) {if(i || thought.n) b.add(",");function(b,i,false);}
            if(content.n || !count) {
                if(count || thought.n) b.add(",");
                b.add("{\"type\":\"message\",\"role\":\"assistant\",\"id\":\"msg_");b.num(serial);
                b.add("\",\"content\":[{\"type\":\"output_text\",\"annotations\":[],\"text\":");
                b.quoted(content.view());b.add("}]}");
            }
            b.add("]");usage(b);b.add("}");if(stream) b.add("}\n\n");
        } else {
            if(stream) b.add("data: ");
            chatHead(model);
            if(!stream) {
                b.add("\"role\":\"assistant\",\"content\":");b.quoted(content.view());
                if(thought.n) {b.add(",\"reasoning_content\":");b.quoted(thought.view());}
                if(count) {
                    b.add(",\"tool_calls\":[");
                    for(int i=0;i<count;++i) {if(i)b.add(",");function(b,i,false);}
                    b.add("]");
                }
            }
            b.add("},\"finish_reason\":");b.quoted(reason);b.add("}]");usage(b);b.add("}");
            if(stream) b.add("\n\ndata: [DONE]\n\n");
        }
        phase=Phase::Write;
    }
};
} // namespace
struct Service {
    fhv1::Meter meter;
    DraftStats baseline{};
    int lastBatch=-1;
    const Options &opt;
    Engine *model;
    Tekken &tok;
    Vision *vision;
    std::vector<Client> clients;
    Client *owner[128]{}; // engine lane -> generating connection
    std::vector<pollfd> fds;
    std::unique_ptr<char[]> scratch;
    Buffer temp,escaped;
    // Keep replicas in disjoint ID ranges even after hundreds of requests.
    uint64_t next=(uint64_t(getpid())<<40) | (uint64_t(time(nullptr))&0xfffff)<<20;
    int listener=-1,width=1,round=0;
    explicit Service(const Options &o,Engine *m,Tekken &t,Vision *v):opt(o),model(m),tok(t),vision(v) {
        // One spare HTTP connection, no additional model lane. It may serve a
        // normal request too if an earlier connection only reads metrics.
        clients.resize(o.config.batch+1);
        fds.resize(clients.size()+1);
        scratch.reset(new char[16*MiB]);
        temp.init(2*MiB);escaped.init(2*MiB);
        for(int i=0;i<=o.config.batch;++i) clients[i].init(i,o.config);
        baseline=draftStats(model);
        width=decodeWidth(model);
        if(width<=MaxUniformDraftBatch)
            width=std::min(width,int(stats(model).baseSlots)/(Selected*(o.config.mtp?2:1)));
    }
    ~Service() {if(listener>=0) ::close(listener);for(auto &c:clients) if(c.fd>=0) ::close(c.fd);}
    void listenOn() {
        listener=socket(AF_INET,SOCK_STREAM|SOCK_NONBLOCK|SOCK_CLOEXEC,0);
        int yes=1;
        if(listener<0 || setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes))<0 ||
           (!opt.devices.empty() && setsockopt(listener,SOL_SOCKET,SO_REUSEPORT,&yes,sizeof(yes))<0))
            throw std::runtime_error("server socket creation failed");
        sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(opt.port);
        if(inet_pton(AF_INET,opt.host,&addr.sin_addr)!=1 ||
           bind(listener,(sockaddr *)&addr,sizeof(addr))<0 || listen(listener,128)<0)
            throw std::runtime_error("cannot bind HTTP listener");
        signal(SIGINT,finishSignal);signal(SIGTERM,finishSignal);
        fprintf(stderr,"http://%s:%d/v1 model=%s lanes=%d\n",opt.host,opt.port,opt.name,opt.config.batch);
    }
    bool addContent(Client &c,const Json &content) {
        if(content.IsString()) return tok.encode(str(content),c.ids);
        if(!content.IsArray()) return content.IsNull();
        for(int pass=0;pass<2;++pass) for(auto &item:content.GetArray()) {
            View type=get(item,"type");
            if(type=="image_url" || type=="input_image") {
                if(pass) continue;
                auto &url=field(item,"image_url");
                int w=0,h=0;
                int n=encodeImage(vision,url.IsString()?str(url):get(url,"url"),c.images,w,h);
                if(n<=0) return false;
                for(int y=0;y<h;++y) {
                    for(int x=0;x<w;++x) if(!c.push(-(++c.images))) return false;
                    if(!c.push(y+1==h?13:12)) return false;
                }
            } else if(type=="text" || type=="input_text" || type=="output_text") {
                if(pass && !tok.encode(get(item,"text"),c.ids)) return false;
            } else return false;
        }
        return true;
    }
    bool configure(Client &c,const Json &j) {
        auto neutral=[&](const char *key,double value) {
            const auto &v=field(j,key);
            return v.IsNull() || (v.IsNumber() && v.GetDouble()==value);
        };
        if(!j.IsObject() || (!field(j,"model").IsNull() && !field(j,"model").IsString()) ||
           (!get(j,"model").empty() && get(j,"model")!=opt.name) ||
           integer(j,"n",1)!=1 || integer(j,"min_tokens",0)!=0 ||
           !neutral("frequency_penalty",0) || !neutral("presence_penalty",0) ||
           !neutral("repetition_penalty",1)) return false;
        if(auto fmt=get(field(j,"response_format"),"type");!fmt.empty() && fmt!="text") return false;
        c.stream=flag(j,"stream"); c.parallel=flag(j,"parallel_tool_calls",true);
        c.sample={real(j,"temperature",opt.sampling.temperature),integer(j,"top_k",opt.sampling.topK),
                  real(j,"top_p",opt.sampling.topP)};
        if(!flag(j,"do_sample",true)) c.sample={};
        if(c.sample.temperature<0 || c.sample.temperature>100 || c.sample.topK<0 ||
           c.sample.topK>Vocab || !(c.sample.topP>0 && c.sample.topP<=1)) return false;
        auto &stop=field(j,"stop");
        if(stop.IsString() && !str(stop).empty()) c.stop[c.numStops++]=str(stop);
        else if(stop.IsArray()) for(auto &v:stop.GetArray()) {
            if(c.numStops>=16 || str(v).empty()) return false;
            c.stop[c.numStops++]=str(v);
        }
        auto effort=get(j,"reasoning_effort");
        if(effort.empty()) effort=get(field(j,"reasoning"),"effort");
        if(effort.empty()) effort=opt.effort;
        if(effort!="low" && effort!="high" && effort!="max") return false;
        auto &choice=field(j,"tool_choice");
        bool required=str(choice)=="required" || choice.IsObject();
        View selected=get(field(choice,"function"),"name");
        if(selected.empty()) selected=get(choice,"name");
        if(choice.IsObject() && selected.empty()) return false;
        if(!choice.IsNull() && !choice.IsObject() && str(choice)!="auto" &&
           str(choice)!="none" && str(choice)!="required") return false;
        auto &tools=field(j,"tools");
        if(!tools.IsNull() && (!tools.IsArray() || tools.Size()>64)) return false;
        temp.clear();temp.add("[");
        if(tools.IsArray() && str(choice)!="none") for(auto &tool:tools.GetArray()) {
            auto &fn=field(tool,"function").IsObject()?field(tool,"function"):tool;
            auto name=get(fn,"name");
            if(name.empty() || get(tool,"type")!="function" || c.numAllowed>=64) return false;
            if(!selected.empty() && selected!=name) continue;
            if(std::find(c.allowed,c.allowed+c.numAllowed,name)!=c.allowed+c.numAllowed) return false;
            if(c.numAllowed) temp.add(", ");
            c.allowed[c.numAllowed++]=name;
            temp.add("{\"type\": \"function\", \"function\": {\"name\": ");
            temp.quoted(name);temp.add(", \"description\": ");temp.quoted(get(fn,"description"));
            temp.add(", \"parameters\": ");
            if(field(fn,"parameters").IsObject()) json(temp,field(fn,"parameters"));else temp.add("{}");
            temp.add("}}");
        }
        temp.add("]");
        c.tools=c.numAllowed>0;
        if(!temp.ok || (required && !c.tools)) return false;
        bool first=true;
        auto user=[&](const Json &body) {
            if(first) {
                if(c.tools && !(c.push(5) && tok.encode(temp.view(),c.ids) && c.push(6))) return false;
                View settings=effort=="low"?R"({"reasoning_effort": "low"})":
                              effort=="max"?R"({"reasoning_effort": "max"})":R"({"reasoning_effort": "high"})";
                if(!(c.push(36) && tok.encode(settings,c.ids) && c.push(37))) return false;
                first=false;
            }
            return c.push(3) && addContent(c,body) && c.push(4);
        };
        auto call=[&](const Json &fn) {
            View name=get(fn,"name");
            if(first || name.empty() || !c.push(9) || !tok.encode(name,c.ids) || !c.push(32)) return false;
            auto &args=field(fn,"arguments");
            // The first user turn already consumed the tool definitions.
            // Keep in-situ strings separate from the normalized JSON output.
            Arena mem{scratch.get()+8*MiB,0,8*MiB};
            Doc parsed(&mem,1024,&mem);
            if(args.IsString()) {
                temp.clear();temp.add(str(args));
                if(!temp.ok || !parse(parsed,temp.data(),temp.n) || !parsed.IsObject()) return false;
            } else if(!args.IsObject()) return false;
            escaped.clear();json(escaped,args.IsString()?static_cast<const Json &>(parsed):args);
            return escaped.ok && tok.encode(escaped.view(),c.ids);
        };
        if(!c.push(1)) return false;
        if(auto instr=get(j,"instructions");!instr.empty())
            if(!c.push(17) || !tok.encode(instr,c.ids) || !c.push(18)) return false;
        const auto &msgs=field(j,c.responses?"input":"messages");
        if(c.responses && msgs.IsString()) { if(!user(msgs)) return false; }
        else if(msgs.IsArray()) {
            // Tekken serializes parallel calls as a single assistant turn.
            // Results have no ID in the token stream, so restore call order.
            struct HistoryCall { View id; const Json *result=nullptr; };
            HistoryCall history[64];
            int used=0,begin=0;
            bool assistant=false,previousUser=false,hasText=false;
            auto flushTurn=[&] {
                if(assistant && !c.push(2)) return false;
                for(int i=begin;i<used;++i) {
                    auto result=history[i].result;
                    if(result && (!c.push(7) || !addContent(c,*result) || !c.push(8))) return false;
                }
                begin=used;assistant=hasText=false;
                return true;
            };
            auto addCall=[&](const Json &item,View id) {
                if(id.empty() || used==64) return false;
                for(int i=0;i<used;++i) if(history[i].id==id) return false;
                history[used++].id=id;
                return call(item);
            };
            bool results=false;
            for(auto &msg:msgs.GetArray()) {
                auto role=get(msg,"role"), type=get(msg,"type");
                auto &content=field(msg,"content");
                if(c.responses && type=="reasoning") continue;
                bool isAssistant=role=="assistant" || (c.responses && type=="function_call");
                bool isResult=role=="tool" || (c.responses && type=="function_call_output");
                if(!isResult && (!isAssistant || results)) {
                    if(!flushTurn()) return false;
                    results=false;
                }
                if(role=="system" || role=="developer") {
                    if(!c.push(17) || !addContent(c,content) || !c.push(18)) return false;
                } else if(role=="user") {
                    if(previousUser) {
                        c.ids.pop_back(); // the previous [/INST]
                        if(!tok.encode("\n\n",c.ids) || !addContent(c,content) || !c.push(4)) return false;
                    } else if(!user(content)) return false;
                } else if(isAssistant) {
                    assistant=true;
                    if(!content.IsNull() && !(content.IsString() && str(content).empty())) {
                        if(hasText && !tok.encode("\n\n",c.ids)) return false;
                        if(!addContent(c,content)) return false;
                        hasText=true;
                    }
                    if(type=="function_call" && !addCall(msg,get(msg,"call_id"))) return false;
                    auto &cs=field(msg,"tool_calls");
                    if(!cs.IsNull() && !cs.IsArray()) return false;
                    if(cs.IsArray()) for(auto &v:cs.GetArray())
                        if(!addCall(field(v,"function"),get(v,"id"))) return false;
                } else if(isResult) {
                    View id=get(msg,role=="tool"?"tool_call_id":"call_id");
                    int i=begin;
                    while(i<used && history[i].id!=id) ++i;
                    if(i==used || history[i].result) return false;
                    auto &value=role=="tool"?content:field(msg,"output");
                    if(value.IsNull()) return false;
                    history[i].result=&value;
                    results=true;
                } else return false;
                previousUser=role=="user";
            }
            if((assistant && !results) || !flushTurn()) return false;
        } else return false;
        if(first) return false;
        if(required) {
            if(!c.push(9)) return false;
            c.mode=Mode::Name;
            if(c.numAllowed==1) {
                c.calls.add(c.allowed[0]);c.argsStart=c.calls.n;c.mode=Mode::Args;
                if(!tok.encode(c.allowed[0],c.ids) || !c.push(32)) return false;
            }
        }
        int room=opt.config.maxTokens-int(c.ids.size())+1;
        c.limit=integer(j,c.responses?"max_output_tokens":"max_tokens",
                          integer(j,"max_completion_tokens",std::min(room,opt.limit)));
        return c.limit>0 && c.limit<=room && c.calls.ok;
    }
    void disconnect(Client &c) {
        if(c.tracked) {meter.fail();c.tracked=false;}
        if(c.phase==Phase::Generate || c.phase==Phase::Prefill) release(model,c.lane);
        if(c.fd>=0) ::close(c.fd);
        c.fd=-1;c.phase=Phase::Idle;
    }
    void flush(Client &c) {
        auto &b=c.output;
        if(!b.ok) return disconnect(c);
        while(c.sent<b.n) {
            auto n=send(c.fd,b.data()+c.sent,b.n-c.sent,MSG_NOSIGNAL);
            if(n<=0) {
                if(errno==EINTR) continue;
                if(errno==EAGAIN || errno==EWOULDBLOCK) return;
                return disconnect(c);
            }
            c.sent+=n;
            c.stamp=Clock::now();
        }
        b.clear();c.sent=0;
        if(c.phase==Phase::Write) disconnect(c);
    }
    bool tool(Client &c) {
        if(c.mode!=Mode::Args || c.count>=32 || (!c.parallel && c.count)) return false;
        auto name=c.calls.view().substr(c.nameStart,c.argsStart-c.nameStart);
        if(std::find(c.allowed,c.allowed+c.numAllowed,name)==c.allowed+c.numAllowed) return false;
        auto args=c.calls.view().substr(c.argsStart);
        escaped.clear();escaped.add(args);
        if(!escaped.ok) return false;
        Arena mem{scratch.get(),0,8*MiB};
        Doc doc(&mem,1024,&mem);
        if(!parse(doc,escaped.data(),escaped.n) || !doc.IsObject()) return false;
        c.completed[c.count]={name,args};
        c.delta(opt.name,{}, {},c.count++);
        c.mode=Mode::Content;
        return true;
    }
    bool text(Client &c,bool last) {
        bool thinking=c.mode==Mode::Think;
        auto &bytes=thinking?c.thought:c.content;
        auto &emitted=thinking?c.thinking:c.emitted;
        size_t end=bytes.n;
        bool stop=false;
        if(!thinking) for(int i=0;i<c.numStops;++i) {
            auto word=c.stop[i];
            auto p=bytes.view().find(word,emitted);
            if(p!=View::npos) {
                bytes.n=p;end=std::min(p,end);stop=true;
            } else if(!last) {
                for(size_t n=std::min(word.size()-1,bytes.n-emitted);n>0;--n)
                    if(bytes.view().ends_with(word.substr(0,n))) {end=std::min(end,bytes.n-n);break;}
            }
        }
        // Keep an incomplete UTF-8 suffix for the next byte-level token.
        if(end>emitted) {
            auto s=bytes.view();
            size_t pos=end-1;
            while(pos>emitted && (s[pos]&0xc0)==0x80) --pos;
            unsigned ch=(unsigned char)s[pos];
            size_t need=ch>=0xf0?4:ch>=0xe0?3:ch>=0xc0?2:1;
            if(end-pos<need) end=pos;
            if(end>emitted) c.delta(opt.name,thinking?"reasoning_content":"content",s.substr(emitted,end-emitted));
            emitted=end;
        }
        if(last || stop) bytes.n=emitted;
        return stop;
    }
    void acceptToken(Client &c,int token) {
        c.timing.token();
        ++c.generated;
        bool stop=token==2, error=false;
        if(stop) {
            if(c.mode==Mode::Args || c.mode==Mode::Name) error=!tool(c);
        } else if(token==9 && c.tools && c.mode!=Mode::Think) {
            if(c.mode==Mode::Args || c.mode==Mode::Name) error=!tool(c);
            else text(c,true);
            c.mode=Mode::Name;c.nameStart=c.calls.n;
        } else if(token==32 && c.mode==Mode::Name) {
            c.argsStart=c.calls.n;c.mode=Mode::Args;
        } else if((token==34 || token==35) && (c.mode==Mode::Content || c.mode==Mode::Think)) {
            text(c,true);c.mode=token==34?Mode::Think:Mode::Content;
        } else if(c.mode==Mode::Name || c.mode==Mode::Args) c.calls.add(tok.piece(token));
        else {
            auto &b=c.mode==Mode::Think?c.thought:c.content;
            b.add(tok.piece(token));stop=text(c,false);
        }
        if(!c.calls.ok || !c.content.ok || !c.thought.ok) error=true;
        if(error || stop || c.generated==c.limit) {
            if(c.mode==Mode::Content || c.mode==Mode::Think) text(c,true);
            release(model,c.lane);
            if(error) meter.fail();
            else meter.finish(c.ids.size(),c.reused,c.generated,c.timing.firstUs(),c.timing.decodeUs());
            c.tracked=false;
            if(error && !c.stream) c.bad();
            else {
                if(error) c.output.add("data: {\"error\":{\"message\":\"invalid tool or output limit\"}}\n\n");
                c.complete(opt.name,stop && !error?(c.count?"tool_calls":"stop"):"length");
            }
        }
    }
    void start(Client &c) {
        Arena mem{scratch.get(),0,8*MiB};
        Doc doc(&mem,1024,&mem);
        if(!parse(doc,c.input.data()+c.body,c.size) || !configure(c,doc)) return c.bad();
        if(!meter.begin(opt.config.batch)) {
            c.output.add("HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                         "Connection: close\r\n\r\n{\"error\":{\"message\":\"busy\"}}");
            c.phase=Phase::Write;return;
        }
        c.tracked=true;
        c.timing={};
        c.timing.start=Clock::now();
        // The vision tower reuses one device feature buffer. Consume it
        // before parsing another image, but collect text through this poll.
        if(!c.images) {c.phase=Phase::Ready;return;}
        Prompt p{c.ids.data(),int(c.ids.size()),c.sample,idleLane(model,nullptr,0)};
        if(p.lane<0) return c.bad();
        p.token=step(model,p.lane,p.ids,p.count,true,c.sample.temperature?&c.sample:nullptr,
                     features(vision),c.images);
        p.reused=stats(model).reused;
        started(c,p);
    }
    void started(Client &c,const Prompt &p) {
        c.lane=p.lane;
        c.reused=p.reused;
        if(c.stream) {c.beginStream();c.delta(opt.name,"role","assistant");}
        owner[c.lane]=&c;
        c.phase=Phase::Generate;
        acceptToken(c,p.token);
        if(c.output.n) flush(c);
    }
    void advancePrefill(Client &c) {
        Prompt p{c.ids.data(),int(c.ids.size()),c.sample,c.phase==Phase::Prefill?c.lane:-1};
        if(prefillSlice(model,p)) started(c,p);
        else {
            c.lane=p.lane;
            c.phase=Phase::Prefill;
        }
    }
    void startReady() {
        // Only Decode may borrow the workspace while a prompt is suspended.
        // Defer image encoding too, as the vision tower has one feature buffer.
        for(auto &c:clients) if(c.phase==Phase::Prefill) return advancePrefill(c);
        for(auto &c:clients) if(c.phase==Phase::Received) start(c);
        bool busy=false;
        Client *oldest=nullptr;
        for(auto &c:clients) {
            busy|=c.phase==Phase::Generate && !c.output.n;
            if(c.phase==Phase::Ready && (!oldest || c.serial<oldest->serial)) oldest=&c;
        }
        if(!oldest) return;
        if(busy || (opt.config.batch==1 && oldest->stream)) return advancePrefill(*oldest);
        Client *pending[4];
        Prompt prompts[4];
        int n=0;
        auto submit=[&] {
            for(int i=0;i<n;) {
                int count=prefill(model,prompts+i,n-i);
                for(int j=0;j<count;++j,++i) started(*pending[i],prompts[i]);
            }
            n=0;
        };
        for(auto &c:clients) if(c.phase==Phase::Ready) {
            pending[n]=&c;
            prompts[n++]={c.ids.data(),int(c.ids.size()),c.sample};
            if(n==4) submit();
        }
        if(n) submit();
    }
    void readClient(Client &c) {
        auto &buf=c.input;
        auto n=recv(c.fd,buf.data()+buf.n,buf.cap-buf.n,0);
        if(n<=0) {
            if(n<0 && (errno==EAGAIN || errno==EINTR || errno==EWOULDBLOCK)) return;
            return disconnect(c);
        }
        buf.n+=n;buf.data()[buf.n]=0;
        c.stamp=Clock::now();
        if(!c.body) {
            View s=buf.view();
            size_t at=s.find("\r\n\r\n");
            if(at==View::npos) {if(s.size()>16384) c.bad();return;}
            c.body=at+4;
            if(s.starts_with("GET /v1/models ")) {
                c.output.add(http);c.output.add("{\"object\":\"list\",\"data\":[{\"object\":\"model\",\"id\":");
                c.output.quoted(opt.name);c.output.add(",\"owned_by\":\"fastnano\"}]}");
                c.phase=Phase::Write;return;
            }
            if(s.starts_with("GET /health ")) {
                c.output.add(http);c.output.add("{\"status\":\"ok\"}");c.phase=Phase::Write;return;
            }
            bool caps=s.starts_with("GET /v1/capabilities ");
            if(caps || s.starts_with("GET /metrics ")) {
                const auto &cfg=opt.config;
                fhv1::Profile profile{"fastnano",opt.name,cfg.maxTokens,cfg.batch,cfg.prefix,
                                      false,true,false,cfg.mtp?"mtp":"none",vision != nullptr};
                fhv1::Sample sample;
                if(!caps) {
                    auto lanes=laneStats(model);
                    auto draft=draftStats(model);
                    sample.capacity=int64_t(cfg.batch)*cfg.maxTokens;
                    sample.active=lanes.active;
                    sample.retained=lanes.retained;
                    sample.proposed=draft.drafted-baseline.drafted;
                    sample.accepted=draft.accepted-baseline.accepted;
                    sample.lastBatch=lastBatch;
                }
                fhv1::Json out;
                auto body=out.render(profile,meter,caps,sample);
                if(body.empty()) c.output.add("HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\n\r\n{}");
                else {c.output.add(http);c.output.add(body);}
                c.phase=Phase::Write;return;
            }
            c.responses=s.starts_with("POST /v1/responses ");
            if(!c.responses && !s.starts_with("POST /v1/chat/completions ")) return c.bad();
            auto line=s.find("\r\n")+2;
            while(line<at) {
                size_t end=s.find("\r\n",line);
                if(end==View::npos) return c.bad();
                View h=s.substr(line,end-line);
                if(h.size()>=15 && strncasecmp(h.data(),"content-length:",15)==0) {
                    h.remove_prefix(15);
                    while(!h.empty() && (h.front()==' ' || h.front()=='\t')) h.remove_prefix(1);
                    if(c.size) return c.bad();
                    auto [p,ec]=std::from_chars(h.data(),h.data()+h.size(),c.size);
                    if(ec!=std::errc{} || p!=h.data()+h.size()) return c.bad();
                } else if(h.size()>=18 && !strncasecmp(h.data(),"transfer-encoding:",18)) return c.bad();
                line=end+2;
            }
            if(!c.size || c.size>buf.cap-c.body) return c.bad();
        }
        if(buf.n>c.body+c.size) return c.bad();
        if(buf.n==c.body+c.size) c.phase=Phase::Received;
    }
    void loop() {
        while(!ending) {
            bool hungry=false,idle=false;
            for(auto &c:clients) {
                idle|=c.phase==Phase::Idle;
                hungry|=c.phase==Phase::Received || c.phase==Phase::Ready || c.phase==Phase::Prefill ||
                        (c.phase==Phase::Generate && c.output.n==0);
                short events=POLLRDHUP | (c.phase==Phase::Read?POLLIN:0);
                if(c.output.n>c.sent) events|=POLLOUT;
                fds[c.slot+1]={c.fd,events,0};
            }
            fds[0]={idle?listener:-1,POLLIN,0};
            int n=poll(fds.data(),fds.size(),hungry?0:250);
            if(n<0 && errno!=EINTR) break;
            for(auto &c:clients) if(c.fd>=0) {
                auto ev=fds[c.slot+1].revents;
                if((ev&(POLLERR|POLLHUP|POLLRDHUP|POLLNVAL)) ||
                   ((c.phase==Phase::Read || c.output.n) && Clock::now()-c.stamp>std::chrono::seconds(30)))
                    disconnect(c);
                else {
                    if(ev&POLLIN) readClient(c);
                    if(c.fd>=0 && c.output.n) flush(c);
                }
            }
            if(fds[0].revents&POLLIN) {
                for(auto &c:clients) if(c.fd<0) {
                    int fd=accept4(listener,nullptr,nullptr,SOCK_NONBLOCK|SOCK_CLOEXEC);
                    if(fd<0) break;
                    int yes=1;
                    setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&yes,sizeof(yes));
                    c.begin(fd,++next);
                    readClient(c);
                    if(c.fd>=0 && c.output.n) flush(c);
                }
            }
            startReady();
            // Keep idle SSE connections alive during long prompts and buffered
            // tool arguments. Comments do not count as model events or tokens.
            for(auto &c:clients) {
                if(!c.stream || c.output.n || (c.phase!=Phase::Prefill && c.phase!=Phase::Generate)) continue;
                if(Clock::now()-c.stamp<std::chrono::seconds(10)) continue;
                c.beginStream();
                c.output.add(": keepalive\n\n");
                flush(c);
            }
            Batch b;
            int used=0;
            const int uniform=std::min(width,MaxUniformDraftBatch);
            int limit=opt.config.mtp && opt.draft>=0 ? uniform : width;
            for(int i=0;i<int(clients.size()) && b.count<limit;++i) {
                auto &c=clients[(round+i)%clients.size()];
                if(c.phase!=Phase::Generate || c.output.n) continue;
                // Sampled MTP keeps its uniform four-lane verification path.
                if(opt.config.mtp && c.sample.temperature>0) {
                    if(b.count>=uniform) break;
                    limit=uniform;
                }
                b.push(c.lane,c.limit-c.generated,c.sample);used=i+1;
            }
            if(!b.count) continue;
            round=(round+used)%clients.size();
            for(int i=1;i<b.count;++i) for(int j=i;j && b.lanes[j]<b.lanes[j-1];--j) {
                std::swap(b.lanes[j],b.lanes[j-1]);std::swap(b.params[j],b.params[j-1]);
            }
            lastBatch=b.count;
            b.run(model,opt);
            for(int j=0;j<b.count;++j) {
                auto &c=*owner[b.lanes[j]];
                for(int i=0;i<b.sizes[j] && c.phase==Phase::Generate;++i) acceptToken(c,b.tokens[j*b.stride+i]);
                if(c.output.n) flush(c);
            }
        }
        for(auto &c:clients) if(c.fd>=0) disconnect(c);
    }
};

Service *prepareServer(const Options &o,Engine *m,Tekken &t,Vision *v) {
    auto s=std::make_unique<Service>(o,m,t,v);
    s->listenOn();
    return s.release();
}
int serve(Service *s) {s->loop();return 0;}
void destroyServer(Service *s) {delete s;}
} // namespace fastnano
