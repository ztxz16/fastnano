#pragma once
#define FASTLLM_HUB_RAPIDJSON
#include <fastllm_runtime/hub/launch_v1.h>
#undef FASTLLM_HUB_RAPIDJSON
#include "shape.h"
namespace fhlaunch {
struct Nano : LaunchDefaults {
    static constexpr const char *name="fastnano", *method="mtp", *port="--port";
    static constexpr bool modelId=true;
    static constexpr int sm=architecture(FH_SM);
    static constexpr int depth=3;
    static constexpr const char *description=R"({"schema":1,"engine":"fastnano","family":"nemo_nano","sm":)" FH_SM R"(,"kv":[],"memory":["strict"],"speculative":["mtp"],"precision":[],"parallel":["tp","pp"],"protocols":["chat/completions","responses"]})";
    static Weights inspect(const Path &dir) {
        auto config=metadata(dir/"params.json");
        require(number(get(config,"dim"))==fastnano::Hidden && number(get(config,"n_layers"))==72,"expected Nano 95B");
        Weights w;
        w.maxContext=integer(config,"max_position_embeddings",2048,1048576,8192);
        w.draftLimit=3;
        w.scan(dir,"consolidated.safetensors.index.json");
        return w;
    }
    static void check(const Request &r,const Weights &) {
        require(r.spec!="dspark" && r.spec!="dflash2" && r.memory!="pooled" && r.precision=="auto" &&
                r.kv=="auto" && r.engram=="auto","unsupported Nano option");
        require(r.parallel!="pp" || (r.spec!="mtp" && !r.width),"pipeline cannot use MTP");
        require(r.chunk<=fastnano::MaxPrefill && r.chunk%fastnano::ProjectionRows==0,"expected chunk multiple of 64 up to 4096");
    }
    static void fit(Plan &p,const Request &r,const Weights &w) {
        p.dtype="native";
        p.resident=r.resident;
        Size resident=r.resident?r.resident:p.context;
        Size cold=mib(Size(p.context-resident)*fastnano::KvRowBytes*p.batch);
        p.kv=mib(resident*fastnano::KvRowBytes*p.batch)+mib(Size(p.context)*p.batch*fastnano::Index*fastnano::SparseLayers*2);
        p.fixed=w.fixed;
        p.workspace=1536+mib(Size(p.chunk)*256*1024)+p.batch*(p.prefix?320:160);
        p.graphs=256+((1<<std::min(p.batch,4))-1)*(p.width+1)*16;
        p.draft=p.width?w.draft+128*p.batch:0;
        p.extra=1024;
        Size full=(w.experts+r.cards-1)/r.cards;
        Size room=std::max<Size>(1024,r.budget-p.peak());
        p.experts=r.offload=="deny"?full:std::min(full,room);
        p.hybrid=p.experts<full;
        p.host=2048+cold+(p.prefix?512:0)+(p.hybrid?w.experts:0);
        if(r.cards==2) p.arg(p.parallel=="pp"?"--pipeline":"--tp",1);
        p.arg("--prefill",p.chunk);
        if(r.threads) p.arg("--readers",r.threads);
        if (p.hybrid || r.cards>1 || r.budgetLocked) p.arg("--budget-mib",r.budget);
        if(r.resident)p.arg("--resident",r.resident);
        p.args.push_back(p.prefix?"--prefix":"--no-prefix");
        if(p.width) {p.arg("--mtp",p.width);p.arg("--draft-min-p",r.threshold);}
    }
};
}
