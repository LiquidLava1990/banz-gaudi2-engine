// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz_dsv41_dspine2_mme_lower.hpp"
#include "banz_dsv41_dspine2_backend.hpp"
#include <banz/hw_direct_scal.hpp>
#include <banz/native_mme_desc.hpp>
#include <banz/tpc_elf.hpp>
#include <banz/core/exchange_host_sum.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace banz::dsv41::session { struct Rank; }
namespace banz::dsv41::dspine2 {
// Physical steps of the lowering: which image runs each phase, on which tensors, and the descriptors to launch them.
namespace w44 {
using VA = std::uint64_t;
enum Type { bf, word, fp };
struct Tensor {
    VA va;
    unsigned w, h;
    Type type;
    constexpr VA bytes() const { return VA(w)*h*(type==bf?2:4); }
};
inline constexpr std::array names{
    "banz_dsv41_dspine2_b8_p0", "banz_dsv41_dspine2_b8_p1",
    "banz_dsv41_dspine2_b8_p2", "banz_dsv41_dspine2_b8_p3",
    "banz_dsv41_dspine2_b8_unpack", "banz_dsv41_dspine2_b8_finish"};
inline constexpr VA weight_bytes=2ull*5120*4608;
constexpr inline VA workspace(unsigned rows,unsigned vocab) {
    return weight_bytes+VA(rows)*std::max<VA>(65536,VA(vocab/4)*4)+4096;
}
constexpr inline void demand(bool test,const char* msg) {
    if(!test) throw std::invalid_argument(msg);
}
// The b8 wire carries three (global id, FP32 gain) pairs per row.
// Count distinct rows, matching phase 36's last-match rule and signed zeros.
struct LocalRoutes {
    std::array<unsigned,32> rows{};
    std::uint32_t mask=0;
    unsigned rank;
    constexpr LocalRoutes(std::span<const std::uint32_t> wire,unsigned count,unsigned r):rank(r) {
        demand(r<4 && count && count<=128 && wire.size()==6*count,"route geometry");
        for(unsigned y=0;y<count;++y){
            std::uint32_t live=0;
            for(unsigned j=6*y;j<6*y+6;j+=2){
                const auto id=wire[j], gain=wire[j+1]&0x7fffffffu;
                if(id==0xffffffffu) continue;
                demand(id<128 && gain<0x7f800000u,"invalid expert or gain");
                if((id&3)!=rank) continue;
                const auto bit=1u<<(id>>2);
                live=gain ? live|bit : live&~bit;
            }
            mask|=live;
            for(;live;live&=live-1) ++rows[std::countr_zero(live)];
        }
    }
    template<class Fn> constexpr void dispatch(Fn issue) const {
        for(auto bits=mask;bits;bits&=bits-1){
            const unsigned local=std::countr_zero(bits);
            issue(4*local+rank);
        }
    }
};
// Only a range reserved for this serialized chain by the card owner is safe.
// The physical SRAM aperture can also contain live SCAL allocations.
struct Slab {
    VA base=0, bytes=0;
    constexpr void validate() const {
        demand((!base && !bytes) || (base && !(base%256) && bytes>=weight_bytes &&
               bytes<=48ull*1024*1024 && base<=UINT64_MAX-bytes),"invalid reserved SRAM slab");
    }
    constexpr bool clear(VA va,VA size) const {
        return !base || (va<base ? size<=base-va : va-base>=bytes);
    }
};
inline constexpr unsigned kv_pitch=960;
// Words a row of the head scan leaves for the pick: marks of 16 ids each, stored 1024 ids at a time, then the cut and
// the ties still allowed at it.
constexpr inline unsigned mark_words(unsigned span) { return (span+1023)/1024*64+64; }
// The matrix engine head serves whole vectors of ids, and at least as many as the shortlist takes.
constexpr inline bool head_fits(unsigned vocab) { return vocab%256==0 && vocab/4>=1024; }
struct Step {
    unsigned image,phase,boxes,extra;
    std::vector<Tensor> args;
    unsigned m=0,k=0,n=0,lda=0,ldc=0;
    int expert=-1;
};
struct Schedule {
    VA end,mark;
    unsigned vocab;
    Slab slab;
    std::vector<Step> steps;
    constexpr Schedule(VA first,VA limit,unsigned v,Slab reserved={}):end(limit),mark(first),vocab(v),slab(reserved) {
        demand(first && !(first%256) && first<limit && v && !(v%4),"workspace or vocab");
        slab.validate();
        demand(slab.clear(first,limit-first),"SRAM overlaps workspace");
    }
    constexpr Tensor weights(unsigned k,unsigned n) {
        if(!slab.base) return alloc(k,n);
        Tensor b{slab.base,k,n,bf};
        demand(b.bytes()<=slab.bytes,"SRAM weight capacity");
        return b;
    }
    constexpr Tensor alloc(unsigned w,unsigned h,Type t=bf){
        Tensor x{mark,w,h,t};
        const VA bytes=(x.bytes()+255)&~VA(255);
        demand(w && h && bytes<=end-mark,"phase workspace exhausted");
        mark+=bytes;
        return x;
    }
    using Args=std::initializer_list<Tensor>;
    constexpr void launch(unsigned im,unsigned p,unsigned boxes,Args args,unsigned extra=0){
        demand(boxes && args.size()<=16 && im<names.size(),"TPC launch");
        steps.push_back({im,p,boxes,extra,args});
    }
    constexpr void project(Tensor a,Tensor w,Tensor s,Tensor c,unsigned k,unsigned n,bool mx=false,
                 unsigned lda=0,unsigned ldc=0,Tensor routes={},unsigned expert=0) {
        demand(a.type==bf && a.w==k && a.h==c.h && c.w==n && c.type!=word &&
               w.type==word && s.type==word && w.w==k/(mx?8:4) && w.h==n &&
               s.w==(k==576?9:k/128) &&
               s.bytes()==VA(k/32)*(mx?n:n/32),"packed projection shape");
        demand(k%64==0 && n%32==0 && (!mx || k%128==0) &&
               (!lda || lda>=k) && (!ldc || ldc>=n),"projection alignment");
        const VA saved=mark;
        Tensor b=weights(k,n);
        if(mx){
            demand(routes.type==word && routes.w==6 && routes.h==a.h && expert<128,"expert routes");
            launch(4,28,24,{w,s,b,routes},k | (n<<16));
            steps.back().expert=int(expert);
        }else launch(4,27,24,{w,s,b},k | (n<<16));
        steps.push_back({0,0,0,0,{a,b,c},a.h,k,n,lda,ldc});
        mark=saved; // wait-all on the consuming MME precedes the next overwrite
    }
    // Two projections sharing A can concatenate B rows before a single MME.
    // The caller retains the joined row pitch until both slices are consumed.
    constexpr Tensor joined(Tensor a,Tensor w,Tensor s,Tensor w2,Tensor s2,
                            unsigned rows,unsigned left,unsigned right){
        demand(a.type==bf && a.w==5120 && a.h==rows,"joined input");
        auto check=[](Tensor packed,Tensor scale,unsigned n){
            demand(packed.type==word && packed.w==1280 && packed.h==n &&
                   scale.type==word && scale.w==40 && scale.h==n/32,"joined weight");
        };
        check(w,s,left);check(w2,s2,right);
        auto c=alloc(left+right,rows);
        VA saved=mark;
        auto b=weights(5120,left+right);
        launch(4,42,24,{w,s,b,w2,s2},5120|((left+right)<<16));
        steps.push_back({0,0,0,0,{a,b,c},rows,5120,left+right});
        mark=saved;
        return c;
    }
    // The `want` best of this rank's ids for each output row, from one GEMM over its whole part of the head. With `keep`
    // only the listed ids count, and the output rows are the first seven slots of each chat instead of all eight.
    constexpr void best_ids(Tensor x,Tensor head,Tensor out,unsigned want,const Tensor* keep=nullptr) {
        const unsigned span=vocab/4;
        demand(head_fits(vocab) && want && want<=1024 && x.type==bf && x.w==5120 && x.h && x.h%8==0 &&
               head.type==bf && head.w==5120 && head.h==span && !(head.va%256) &&
               out.type==word && out.w==2*want && out.h==(keep?x.h/8*7:x.h),"vocabulary head shape");
        demand(!keep || (keep->type==word && keep->w==span && keep->h==1 && !(keep->va%256)),"prefix list shape");
        auto logits=alloc(span,x.h,fp),marks=alloc(mark_words(span),out.h,word);
        steps.push_back({0,0,0,0,{x,head,logits},x.h,5120,span});
        if(keep) launch(3,45,out.h,{logits,marks,*keep},want|(1u<<16));
        else launch(3,45,out.h,{logits,marks},want);
        launch(3,46,out.h,{logits,marks,out},want|(keep?1u<<16:0u));
    }
    // The FP32 scores of all of this rank's ids for the one row a chat that a rescore reads.
    constexpr Tensor all_scores(Tensor x,Tensor head) {
        const unsigned span=vocab/4;
        demand(head_fits(vocab) && x.type==bf && x.w==5120 && x.h && x.h<=16 && !(x.va%256) &&
               head.type==bf && head.w==5120 && head.h==span && !(head.va%256),"rescore head shape");
        const auto scores=alloc(span,x.h,fp);
        steps.push_back({0,0,0,0,{x,head,scores},x.h,5120,span});
        return scores;
    }
    constexpr void build(unsigned p,unsigned rows,const std::vector<Tensor>& t,unsigned extra){
        auto at=[&](unsigned j){return t.at(j);};
        for(auto x:t) demand(slab.clear(x.va,x.bytes()),"SRAM overlaps phase input");
        switch(p){
        case 6: case 17: {
            const bool route=p==17;
            const unsigned base=route?3:1, im=route?2:1;
            Tensor dots=alloc(25,rows,fp), norm=at(base+4), hc=at(base+5);
            launch(im,29,rows*25,{at(0),at(base+2),dots});
            const unsigned banks=base+(route?7:6);
            launch(im,30,rows,{at(0),at(base+1),dots,at(base+3),norm,hc,at(banks),at(banks+1)});
            launch(im,41,rows*3,{norm,at(base),dots});
            if(route){
                Tensor logits=alloc(128,rows,fp);
                demand(norm.type==bf && norm.w==5120 && norm.h==rows &&
                       at(2).type==bf && at(2).w==5120 && at(2).h==128,"router shape");
                steps.push_back({0,0,0,0,{norm,at(2),logits},rows,5120,128});
                launch(2,40,rows*2,{logits});
                launch(2,17,rows,{logits,at(1),at(9)});
            }
            break;
        }
        case 7: {
            auto qkv=joined(at(0),at(6),at(7),at(4),at(5),rows,1280,512);
            demand(at(11).type==bf && at(11).w==512 && at(11).h==rows,"KV output");
            launch(5,32,rows,{qkv,at(3),at(11)});
            Tensor qa{qkv.va,1280,rows,bf};
            project(qa,at(8),at(9),at(10),1280,8192,false,1792);
            launch(1,44,rows*17,{at(10),at(11),at(1),at(2)});
            break;
        }
        case 8: {
            demand(rows && rows<=128 && !(rows%8) && at(1).type==bf &&
                   at(1).w==8192 && at(1).h==rows,"attention rows");
            unsigned chats=rows/8;
            auto num=alloc(8192,rows,fp);
            auto keys=alloc(512,kv_pitch*chats);
            auto counts=alloc(24,chats,word);
            auto logits=alloc(kv_pitch,rows*16,fp);
            launch(1,38,32*chats,{at(0),at(4),keys,at(3),at(5),at(2),counts},kv_pitch);
            for(unsigned chat=0;chat<chats;++chat){
                Tensor q{at(1).va+chat*128ull*512*2,512,128,bf};
                Tensor k{keys.va+chat*kv_pitch*1024ull,512,kv_pitch,bf};
                Tensor l{logits.va+chat*kv_pitch*128ull*4,kv_pitch,128,fp};
                steps.push_back({0,0,0,0,{q,k,l},128,512,kv_pitch});
            }
            launch(1,8,rows*16,{logits,keys,counts,at(3),at(6),num},kv_pitch);
            launch(5,34,rows*16,{num,at(3),at(7)});
            break;
        }
        case 9: {
            auto mid=alloc(2048,rows);
            demand(at(0).w==8192 && at(0).h==rows && at(0).type==bf &&
                   at(1).type==word && at(1).w==1024 && at(1).h==2048 &&
                   at(2).type==word && at(2).w==32 && at(2).h==64,"grouped WO-A shape");
            VA saved=mark;
            auto both=weights(4096,2048);
            launch(4,27,24,{at(1),at(2),both},4096|(2048<<16));
            for(unsigned g=0;g<2;++g){
                Tensor a{at(0).va+g*8192,4096,rows,bf};
                Tensor b{both.va+g*4096ull*1024*2,4096,1024,bf};
                Tensor dst{mid.va+g*2048,1024,rows,bf};
                steps.push_back({0,0,0,0,{a,b,dst},rows,4096,1024,8192,2048});
            }
            mark=saved;
            project(mid,at(3),at(4),at(5),2048,5120);
            break;
        }
        case 10: case 20:
            steps.push_back({p==10?1u:2u,p,rows*40,0,t});
            break;
        case 18: {
            auto pair=joined(at(0),at(1),at(2),at(5),at(6),rows,576,576);
            launch(5,35,rows*9,{pair,pair},576);
            Tensor gate{pair.va,576,rows,bf};
            project(gate,at(3),at(4),at(7),576,5120,false,1152);
            break;
        }
        case 19: {
            // Place the two unpacked N slabs next to each other. Both use
            // identical A and K. One MME produces [gate | up] for each row.
            constexpr unsigned k=5120, n=2304;
            demand(at(0).w==k && at(0).h==rows && at(0).type==bf &&
                   at(1).type==word && at(1).w==6 && at(1).h==rows && extra<128,
                   "expert inputs");
            auto pair=alloc(2*n,rows);
            const VA saved=mark;
            auto pair_w=weights(k,2*n);
            for(unsigned slab=0;slab<2;++slab){
                auto w=at(2+4*slab),s=at(3+4*slab);
                demand(w.type==word && w.w==k/8 && w.h==n &&
                       s.type==word && s.w==k/128 && s.h==n,"expert gate/up shape");
            }
            launch(4,28,24,{at(2),at(3),pair_w,at(1),at(6),at(7)},k|((2*n)<<16));
            steps.back().expert=int(extra);
            steps.push_back({0,0,0,0,{at(0),pair_w,pair},rows,k,2*n});
            mark=saved;
            launch(5,35,rows*(n/64),{pair,pair,at(1)},n);
            steps.back().expert=int(extra);
            auto dst=alloc(k,rows,fp);
            Tensor gate{pair.va,n,rows,bf};
            project(gate,at(4),at(5),dst,n,k,true,2*n,0,at(1),extra);
            launch(5,36,rows*40,{dst,at(1),at(8)},extra);
            break;
        }
        case 13: case 22: case 26: {
            unsigned count=p==13?24*342:p==22?vocab/4:1024;
            auto buf=alloc(count,rows,fp);
            Tensor ids=at(2);
            if(p==13){
                ids=alloc(343,24,word);
                launch(3,39,24,{at(2),ids});
            }
            launch(3,p,24,{at(0),at(1),ids,buf},rows);
            launch(3,37,rows,{buf,ids,at(p==22?2:3)},p);
            break;
        }
        default: steps.push_back({p==14?3u:0u,p,rows,extra,t});
        }
    }
};
// A route-dependent chain lives only through the synchronous completion.
// Empty ranks leave the shared accumulator untouched and submit nothing.
template<class Device, class Ops>
void launch_active(Device& dev,Ops& ops) {
    if(ops.empty()) return;
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset=true;
    struct Owned {
        Device& dev;
        ge::PreparedChain chain{};
        ~Owned(){ if(!dev.poisoned()) dev.free_prepared_chain(chain); }
    } prepared{dev};
    std::string why;
    if(!dev.prepare_chain(ops,prepared.chain,opts,&why))
        throw std::runtime_error("expert prepare "+why);
    if(!dev.launch_chain_sync(prepared.chain,nullptr,&why))
        throw std::runtime_error("expert launch "+why);
}
// The owning binding (or the one-card test) must outlive every chain. The rank threads build their chains at the same
// time, so the cache is locked. A map never moves its nodes, so a pointer once handed out stays good.
struct Matrices {
    std::mutex lock;
    std::map<std::array<unsigned,6>,ge::MmeDescriptorTemplate> cache;
    const ge::MmeDescriptorTemplate* get(unsigned m,unsigned k,unsigned n,
                                         unsigned lda,unsigned ldc,bool fpout=false) {
        const std::array id{m,k,n,lda,ldc,unsigned(fpout)};
        const std::lock_guard hold(lock);
        if(auto it=cache.find(id);it!=cache.end()) return &it->second;
        ge::MmeShapeKey key{};
        key.m=m; key.k=k; key.n=n; key.trans_b=1;
        key.a_row_stride=lda; key.c_row_stride=ldc;
        key.dtype=ge::MmeDType::BF16;
        key.out_dtype=fpout?ge::MmeDType::FP32:ge::MmeDType::BF16;
        auto res=ge::compile_gaudi2_mme_descriptor(key,ge::NativeMmeOptions{});
        if(!res.ok || res.tmpl.descs.empty()) throw std::runtime_error("MME compile "+res.error);
        std::string why;
        if(!ge::validate_gaudi2_mme_desc(res.tmpl,&why,false))
            throw std::runtime_error("MME validation "+why);
        return &cache.emplace(id,std::move(res.tmpl)).first->second;
    }
};
template<class Ops>
void emit(const Schedule& plan,Ops& ops,Matrices& matrices,VA code,std::vector<uint32_t> srf) {
    demand(srf.size()==9,"SRF count");
    for(const auto& step:plan.steps) {
        auto& op=ops.emplace_back();
        if(step.k) {
            op.engine_group=ge::kScalGroupMme;
            op.mme_tmpl=matrices.get(step.m,step.k,step.n,step.lda,step.ldc,step.args[2].type==fp);
            op.mme_addr_a=step.args[0].va;
            op.mme_addr_b=step.args[1].va;
            op.mme_addr_c=step.args[2].va;
            continue;
        }
        op.engine_group=ge::kScalGroupTpc;
        auto& p=op.tpc;
        p.kernel_text_hbm_va=code+65536*step.image;
        p.grid_size[0]=step.boxes;
        p.box_size[0]=1;
        srf[1]=step.phase; srf[7]=step.extra;
        p.srfs=srf;
        if(step.expert>=0) p.srfs[6]=unsigned(step.expert);
        for(auto x:step.args){
            auto type=x.type==word?ge::kTpcDtInt32:x.type==fp?ge::kTpcDtFp32:ge::kTpcDtBf16;
            p.tensors.push_back(ge::make_tpc_tensor_2d(x.va,type,x.w,x.h));
        }
    }
}
} // namespace w44

namespace lower {
using Backend = Dsv41DSpine2Backend;
using Plan = Backend::Program<ge::PreparedChain, ge::ChainOpSpec, ge::ChainBuildOptions>;
using View = sp::View;
using Call = sp::Call;
using Name = sp::Name;
using Lanes = std::array<Backend::Lane<session::Rank>, 4>;
constexpr const sp::Kernel& graph_kernel(Op op) {
    for (const auto& k : sp::kernels) if (k.op == op) return k;
    throw std::invalid_argument("not a graph kernel");
}
// The lowering's own objects, then the two graph kernels WindowResidual launches.
inline constexpr std::array<Name, w44::names.size() + 2> images = [] {
    std::array<Name, w44::names.size() + 2> all{};
    std::copy(w44::names.begin(), w44::names.end(), all.begin());
    all[w44::names.size()] = graph_kernel(Op::aux).symbol;
    all[w44::names.size() + 1] = graph_kernel(Op::swa).symbol;
    return all;
}();
inline constexpr unsigned magic = 0x44534231;
enum class Phase : unsigned {
    gather = 1, concat, expand, decode_window, ring_update,
    attention_pre, query_kv, sparse_attention, attention_out, attention_post,
    gated_read, read_residual, prefix_top16, expectation, message_bf16, lift,
    route, shared, expert, ffn_post, collapse, head_top1024, first,
    hidden_half, predecessor, rescore, context_silu = 43
};
enum class Exchange { sum, join, top, winner };
inline void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
inline std::string label(const Call& c) {
    static constexpr Name names[]{"aux", "sparse_union", "swa", "bridge", "tail",
        "gather", "aux_mme", "aux_reduce", "context", "fusion", "expand", "decode_window",
        "swa_mme_gather", "ring_update", "mla", "translate", "prefix_top16", "expectation",
        "qkv", "write_reduce", "lift", "moe", "collapse", "head_top1024", "first",
        "tail_hidden", "predecessor", "tail_reduce", "rescore"};
    static_assert(std::size(names) == unsigned(Op::rescore) + 1);
    const unsigned id = unsigned(c.op);
    auto name = id < std::size(names) ? std::string(names[id]) : "unknown op " + std::to_string(id);
    return name + " stage " + std::to_string(c.stage)
         + " hop " + std::to_string(c.hop) + " slot " + std::to_string(c.slot);
}
inline Bytes size_of(const View& v) {
    return Bytes(v.shape.width) * v.shape.height * v.shape.element_bytes;
}

// Derive the wire order from Core itself, including the bank swap after a hop
// and the six column-major lists of local experts. This owns metadata only.
struct Schema {
    std::vector<sp::Quad> calls;
    void load(const std::array<State, 4>& states, const std::array<Allocation, 4>& alloc, unsigned capacity) {
        auto layout = sp::Scratch::plan(capacity);
        calls.clear();
        for (unsigned r = 0; r != 4; ++r) {
            const auto& a = alloc[r];
            require(a.payload && a.arena && !(a.payload % 256) && !(a.arena % 256) &&
                    a.arena_bytes == layout.bytes && a.memory.pack >= states[r].header.data_bytes &&
                    a.payload <= UINT64_MAX - a.memory.pack && a.arena <= UINT64_MAX - a.arena_bytes &&
                    (a.payload + a.memory.pack <= a.arena || a.arena + a.arena_bytes <= a.payload),
                    "invalid payload or arena on rank " + std::to_string(r));
            auto rank = sp::Rank::loaded(states[r], a.payload, a.arena, a.arena_bytes, a.memory);
            sp::detail::Graph graph(calls, rank, r, layout, 1);
        }
    }
    const sp::Quad& lookup(const Call& c) const {
        for (auto& q : calls) {
            auto& a = q[0];
            if (!a.kernel() && a.op == c.op && a.stage == c.stage &&
                a.hop == c.hop && a.slot == c.slot) return q;
        }
        throw std::runtime_error("unknown Core specialization");
    }
    View weight(unsigned rank, const std::string& name) const {
        for (auto& q : calls)
            for (auto& v : q[rank].inputs)
                if (v.weight && v.name == name) return v;
        throw std::runtime_error("missing weight " + name);
    }
};

// What turns the taps of a row into the residual of its three window keys, on one rank.
struct ResidualWeights {
    struct Stage { View norm, project, kv_norm, gate; };
    std::array<View, 4> taps;
    View final, down, gate, bias, up;
    std::array<Stage, 3> stages;

    static ResidualWeights of(const Schema& schema, unsigned rank) {
        const auto get = [&](const std::string& name) { return schema.weight(rank, name); };
        const std::string a = "aux_hidden_fusion.";
        ResidualWeights w{};
        for (unsigned i = 0; i < w.taps.size(); ++i) w.taps[i] = get(a + "aux_norms." + std::to_string(i) + ".weight");
        w.final = get(a + "l40_norm.weight");
        w.down = get(a + "down.weight");
        w.gate = get(a + "gate.weight");
        w.bias = get(a + "gate.bias");
        w.up = get(a + "up.weight");
        for (unsigned i = 0; i < w.stages.size(); ++i) {
            const std::string s = "mtp." + std::to_string(i) + ".attn.swa_";
            w.stages[i] = {get(s + "in_norm.weight"), get(s + "wkv.weight"), get(s + "kv_norm.weight"), get(s + "gate")};
        }
        return w;
    }
};
// The mix a sublayer hands to the next one: attention writes one bank, the experts the other, so no launch
// overwrites what a later row of it still reads.
enum class MixBank : unsigned { attention, experts };

inline void validate(const Call& c, const Call& expected, unsigned chats) {
    require(c.rank == expected.rank && c.chats == chats && c.op == expected.op &&
            c.stage == expected.stage && c.hop == expected.hop && c.slot == expected.slot,
            "TP4 dispatch mismatch");
    Bytes payload = 0;
    std::map<Bytes, Bytes> ranges;
    auto check = [&](const auto& actual, const auto& want, std::string side) {
        require(actual.size() == want.size(), side + " count " + std::to_string(actual.size()) +
                ", expected " + std::to_string(want.size()));
        for (size_t i = 0; i < want.size(); ++i) {
            const auto& a = actual[i];
            const auto& w = want[i];
            auto where = side + " " + std::to_string(i) + " " + std::string(w.name);
            require(a.name == w.name, where + " got " + std::string(a.name));
            require(a.address != 0, where + " missing VA");
            require(!(a.address % 256), where + " misaligned VA (256 bytes required)");
            require(a.shape.width == w.shape.width && a.shape.element_bytes == w.shape.element_bytes &&
                    a.shape.height == w.shape.height * (w.weight ? 1 : chats), where + " invalid shape");
            require(a.address <= UINT64_MAX - size_of(a), where + " VA overflow");
            require(a.address == w.address, where + " inconsistent borrowed VA");
            require(a.weight == w.weight, where + " wrong weight ownership");
            if (const auto* t = a.weight) {
                require(t->name == w.name && t->nbytes == w.weight->nbytes &&
                        (t->dtype == w.weight->dtype || (w.weight->dtype == "I8" && t->dtype == "U8")),
                        where + " invalid TOC entry");
                require(!(t->offset % 256) && t->offset < a.address, where + " invalid payload offset");
                if (!payload) payload = a.address - t->offset;
                require(payload == a.address - t->offset, where + " inconsistent borrowed VA");
            }
            auto next = ranges.lower_bound(a.address);
            require((next == ranges.end() || next->first >= a.address + size_of(a)) &&
                    (next == ranges.begin() || std::prev(next)->second <= a.address),
                    where + " overlapping VA range");
            ranges.emplace(a.address, a.address + size_of(a));
        }
    };
    check(c.inputs, expected.inputs, "input");
    check(c.outputs, expected.outputs, "output");
}

template<class Dev>
void transfer(Dev& d, Bytes va, void* data, Bytes n, bool upload) {
    auto* bytes = static_cast<unsigned char*>(data);
    const auto host = d.scratch_dev_va();
    require(va && n && va <= UINT64_MAX - n && host && d.scratch_host_ptr() && d.scratch_bytes(),
            "invalid PDMA buffer");
    while (n) {
        std::string why;
        const auto part = std::min<Bytes>(n, d.scratch_bytes());
        if (upload) std::memcpy(d.scratch_host_ptr(), bytes, part);
        bool ok = upload ? d.memcpy_h2d(va, host, part, nullptr, &why)
                         : d.memcpy_d2h(host, va, part, nullptr, &why);
        require(ok, std::string(upload ? "H2D failed " : "D2H failed ") + why);
        if (!upload) std::memcpy(bytes, d.scratch_host_ptr(), part);
        va += part;
        bytes += part;
        n -= part;
    }
}

// One binding per serialized crew on its owning thread. Compiled chains borrow
// code, workspace and templates. The binding must outlive the backend.
template<class Crew>
class Binding {
    using Device = std::remove_reference_t<decltype(std::declval<Crew&>().ranks()[0]->card.dev())>;
    struct Storage {
        Device* dev{};
        ge::HbmAlloc mem{};
        w44::Slab slab{};
        ~Storage() {
            if (mem.valid() && dev->is_open() && !dev->poisoned()) dev->free_hbm(mem);
        }
    };
    inline static thread_local std::map<Crew*, Binding*> live;
    std::array<Storage, 4> storage{};

    Crew* owner{};
    Schema schema;
    std::array<ResidualWeights, 4> residual;
    std::array<bool, 4> listed{};  // the rank's prefix list is on its card
public:
    w44::Matrices matrices;
    // Both vocabulary scans and the rescore on the matrix engine: only with BANZ_CORE_DSPINE2_MME=1, read once at install.
    bool matrix_head = false;
    // Whether the matrix engine computes the dots of this call with the target's head. A batch it refuses, for the reason
    // left in `why`, is rescored by the scalar kernel.
    bool scans_head(const Call& c, std::string* why = nullptr) {
        if (!matrix_head) return false;
        if (c.op != Op::rescore) return c.op == Op::head_top1024 || c.op == Op::prefix_top16;
        try {
            return matrices.get(c.chats, 5120, vocab / 4, 0, 0, true) != nullptr;
        } catch (const std::exception& e) {
            if (why) *why = e.what();
            return false;
        }
    }
    static constexpr Bytes image_bytes = 65536, code_bytes = images.size() * image_bytes, table_bytes = 1024;
    static constexpr Bytes row_bytes = 65536;
    static constexpr Bytes mix_bytes = 16 * 8 * 4 * sizeof(float);  // one bank at the most chats
    unsigned capacity{}, vocab{};
    Binding() = default;
    Binding(const Binding&) = delete;
    Binding& operator=(const Binding&) = delete;
    ~Binding() { if (owner) live.erase(owner); }
    // One word an id of this rank: 0 for a listed prefix id, all ones for the others.
    static constexpr Bytes keep_bytes(unsigned vocab_size) { return (Bytes(vocab_size / 4) * 4 + 255) & ~Bytes(255); }
    static Bytes bytes(unsigned capacity,unsigned vocab_size=0) {
        return code_bytes + table_bytes + 2 * mix_bytes + keep_bytes(vocab_size) + row_bytes * 8 * capacity +
               w44::workspace(8*capacity,vocab_size);
    }
    Bytes transient(unsigned i) const { return work(i)+row_bytes*8*capacity; }
    static Binding& get(Crew& crew) {
        auto it = live.find(&crew);
        require(it != live.end(), "missing owner-thread binding for DSpine2 b8");
        return *it->second;
    }
    w44::Slab slab(unsigned i) const { return storage[i].slab; }
    Bytes code(unsigned i) const { return storage[i].mem.dev_va; }
    Bytes table(unsigned i) const { return code(i) + code_bytes; }
    Bytes keep(unsigned i) const { return table(i) + table_bytes + 2 * mix_bytes; }
    Bytes work(unsigned i) const { return keep(i) + keep_bytes(vocab); }
    Bytes end(unsigned i) const { return code(i) + bytes(capacity, vocab); }
    View mix(unsigned i, MixBank bank, unsigned rows) const {
        return {"mix", table(i) + table_bytes + unsigned(bank) * mix_bytes, {4, rows, 4}};
    }
    Bytes graph_code(unsigned i, Op op) const {
        const auto at = std::find(images.begin(), images.end(), graph_kernel(op).symbol);
        require(at != images.end(), "graph kernel not loaded by the lowering");
        return code(i) + Bytes(at - images.begin()) * image_bytes;
    }
    const ResidualWeights& residual_weights(unsigned i) const { return residual[i]; }
    bool matches(unsigned i, Device& d) const { return storage[i].dev == &d; }

    const sp::Quad& lookup(const Call& c) const { return schema.lookup(c); }
    // The prefix list as the scan reads it, made from the pack's ids at the first use. Called on the rank's own thread.
    w44::Tensor prefix_list(unsigned i, const View& ids) {
        if (!listed[i]) {
            const unsigned span = vocab / 4, first = i * span;
            std::vector<std::uint64_t> wire(size_of(ids) / sizeof(std::uint64_t));
            require(wire.size() == sp::Geometry::core_k, "prefix list size");
            transfer(*storage[i].dev, ids.address, wire.data(), size_of(ids), false);
            std::vector<std::uint32_t> words(span, 0xffffffffu);
            for (const auto id : wire)
                if (id >= first && id < Bytes(first) + span) words[id - first] = 0;
            transfer(*storage[i].dev, keep(i), words.data(), words.size() * sizeof(words[0]), true);
            listed[i] = true;
        }
        return {keep(i), vocab / 4, 1, w44::word};
    }
    Bytes resident(unsigned i) const { return storage.at(i).mem.bytes; }
    bool install(Crew& crew, const Path& dir, const std::array<State, 4>& states,
                 const std::array<Allocation, 4>& alloc, sp::Settings cfg, std::string& err,
                 const std::array<w44::Slab,4>& reserved = {}) {
        err.clear();
        unsigned r = 0;
        try {
            require(!owner && !live.contains(&crew) && !storage[0].dev, "binding already used");
            require(crew.ranks().size() == 4 && cfg.capacity && cfg.capacity <= 16 &&
                    cfg.vocab > 0 && cfg.vocab % 4 == 0, "invalid TP4 settings");
            std::array<std::vector<uint8_t>, images.size()> code_images;
            for (unsigned part = 0; part < images.size(); ++part) {
                const std::string symbol(images[part]);
                auto path = dir / (symbol + ".o");
                auto image = ge::load_tpc_elf_text(path.string(), symbol, true);
                require(image && image->has_metadata && image->raw_size && image->raw_size < image_bytes &&
                        !image->rodata_size && !image->special_function_used && !image->small_vlm &&
                        image->text_bytes.size() == ((image->raw_size + 255u) & ~255u),
                        "missing or incompatible ELF " + path.string());
                code_images[part] = std::move(image->text_bytes);
            }
            capacity = cfg.capacity;
            vocab = unsigned(cfg.vocab);
            matrix_head = mme_lower::enabled() && w44::head_fits(vocab);
            schema.load(states, alloc, capacity);
            for (unsigned i = 0; i < 4; ++i) residual[i] = ResidualWeights::of(schema, i);
            for (; r < 4; ++r) {
                auto& rank = crew.ranks()[r];
                require(rank && rank->rank == r, "missing TP4 member");
                auto& d = rank->card.dev();
                require(d.is_open() && !d.poisoned(), "unavailable card");
                for (unsigned j = 0; j < r; ++j)
                    require(storage[j].dev->module_id() != d.module_id(), "duplicate TP4 card");
                auto& s = storage[r];
                s.dev = &d;
                std::string why;
                s.mem = d.alloc_hbm(bytes(capacity,vocab), &why);
                require(s.mem.valid() && s.mem.bytes >= bytes(capacity,vocab) && !(code(r) % 256) &&
                        code(r) <= UINT64_MAX - s.mem.bytes, "invalid code/work allocation " + why);
                const auto& a = alloc[r];
                // Borrow only a region reserved for the lifetime of this binding.
                s.slab=reserved[r];
                s.slab.validate();
                require(s.slab.clear(code(r),s.mem.bytes) && s.slab.clear(a.payload,a.memory.pack) &&
                        s.slab.clear(a.arena,a.arena_bytes),"reserved SRAM aliases rank memory");
                auto clear = [&](Bytes va, Bytes n) {
                    return va + n <= code(r) || code(r) + s.mem.bytes <= va;
                };
                require(clear(a.payload, a.memory.pack) && clear(a.arena, a.arena_bytes),
                        "code/work allocation overlaps rank data");
                for (unsigned part = 0; part < images.size(); ++part) {
                    auto& text = code_images[part];
                    transfer(d, code(r) + part * image_bytes, text.data(), text.size(), true);
                }
            }
            live.emplace(&crew, this);
            owner = &crew;
            return true;
        } catch (const std::exception& e) {
            return detail::fail(err, "binding rank " + std::to_string(r) + " " + e.what());
        }
    }

};

// The launch table is overwritten at the gather fence on every pin.
// All fields are 64-bit words, in the order below, followed by chat tuples.
template<class Crew>
void bind_batch(Crew& crew, const sp::BatchViews& views, Backend::Chats chats, Token mask) {
    auto& binding = Binding<Crew>::get(crew);
    require(mask >= 0 && unsigned(mask) < binding.vocab, "invalid mask token");
    for (auto& x : chats)
        require(x.position >= 0 && x.position <= INT32_MAX - 8 && x.anchor >= 0 &&
                unsigned(x.anchor) < binding.vocab, "invalid anchor or position");
    for (unsigned r = 0; r < 4; ++r) {
        auto& v = views[r];
        std::array<Bytes, Binding<Crew>::table_bytes / 8> words{
            v.embed, v.head, v.global, v.pages, v.final_hidden,
            v.taps[0], v.taps[1], v.taps[2], v.taps[3],
            v.windows[0], v.windows[1], v.windows[2], v.indices[0], v.indices[1],
            v.limits, v.phase, v.history, unsigned(mask), binding.vocab, chats.size()
        };
        for (unsigned i = 0; i < 17; ++i)
            require(words[i] && !(words[i] % (i == 3 ? 8 : (i >= 12 ? 4 : 2))),
                    "rank " + std::to_string(r) + " invalid frozen VA " + std::to_string(i));
        size_t j = 20;
        for (auto& x : chats) {
            words[j++] = x.slot;
            words[j++] = unsigned(x.position);
            words[j++] = unsigned(x.anchor);
            words[j++] = x.generation;
        }
        transfer(crew.ranks()[r]->card.dev(), binding.table(r), words.data(), sizeof(words), true);
    }
}

struct Candidate { int32_t id; float score; };
static_assert(sizeof(Candidate) == 8);

template<class T, class Crew>
std::vector<T> read(Crew& crew, unsigned r, Bytes va, size_t n) {
    std::vector<T> data(n);
    try {
        transfer(crew.ranks()[r]->card.dev(), va, data.data(), n * sizeof(T), false);
    } catch (const std::exception& e) {
        throw std::runtime_error("rank " + std::to_string(r) + " " + e.what());
    }
    return data;
}

template<class Crew>
void write(Crew& crew, unsigned r, Bytes va, void* data, Bytes n) {
    try {
        transfer(crew.ranks()[r]->card.dev(), va, data, n, true);
    } catch (const std::exception& e) {
        throw std::runtime_error("rank " + std::to_string(r) + " " + e.what());
    }
}

// Runs `job` for each rank on that rank's own thread, or in rank order in a build without them.
template<class Crew, class Job>
void each_card(Crew& crew, const std::string& what, const Job& job) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    std::string why;
    const bool ok = crew.dspine2_cards([&](unsigned i, std::string& err) {
        try {
            job(i);
            return true;
        } catch (const std::exception& e) {
            return detail::fail(err, "rank " + std::to_string(i) + " " + e.what());
        }
    }, why);
    require(ok, what + ": " + why);
#else
    (void)crew;
    (void)what;
    for (unsigned i = 0; i < 4; ++i) job(i);
#endif
}

// A TP collective over BF16 rows, staged on the host: every rank gets the sum of the four parts, or their columns side
// by side in rank order. `width` is the width of the result.
template<class Crew>
void combine(Crew& crew, Exchange kind, const std::array<Bytes, 4>& src, const std::array<Bytes, 4>& dst,
             unsigned width, unsigned rows) {
    require(kind == Exchange::sum || kind == Exchange::join, "not a BF16 collective");
    const size_t count = size_t(rows) * width;
    std::array<std::vector<uint16_t>, 4> data;
    std::array<const uint16_t*, 4> parts{};
    std::vector<uint16_t> out(count);
    for (unsigned r = 0; r < 4; ++r) {
        data[r] = read<uint16_t>(crew, r, src[r], kind == Exchange::join ? count / 4 : count);
        parts[r] = data[r].data();
    }
    if (kind == Exchange::sum) {
#if defined(__MINGW64__) && !defined(__OPTIMIZE__)
        // The unoptimized Win64 vector helper faults even on a standalone
        // 16-element sum. Keep the same staged scalar arithmetic here.
        banz::core::host_sum_detail::sum_bf16_scalar(parts.data(), 4, 0, count, out.data());
#else
        require(banz::core::host_sum_bf16(parts.data(), 4, count, out.data()), "TP4 BF16 sum failed");
#endif
    } else {
        for (unsigned j = 0; j < rows; ++j)
            for (unsigned r = 0; r < 4; ++r)
                std::copy_n(parts[r] + j * (width / 4), width / 4, out.data() + j * width + r * (width / 4));
    }
    for (unsigned r = 0; r < 4; ++r) write(crew, r, dst[r], out.data(), count * sizeof(uint16_t));
}

// Best score first, and the smaller id first in an exact tie.
inline bool better(const Candidate& a, const Candidate& b) {
    return a.score != b.score ? a.score > b.score : a.id < b.id;
}
inline constexpr Candidate no_candidate{-1, -std::numeric_limits<float>::infinity()};
// The best id of a shortlist among those of one rank, whose scores start at id `first`: what the scalar kernels (phases 26
// and 37) pick. Ids of other ranks, padding and scores that are not finite do not count.
inline Candidate best_listed(std::span<const Candidate> list, std::span<const float> scores, unsigned first) {
    Candidate best = no_candidate;
    for (const auto& item : list) {
        const auto at = std::int64_t(item.id) - std::int64_t(first);
        if (at < 0 || at >= std::ssize(scores)) continue;
        const Candidate next{item.id, scores[size_t(at)]};
        if (std::isfinite(next.score) && better(next, best)) best = next;
    }
    return best;
}

using Shards = std::array<std::vector<Candidate>, 4>;
// Rows first .. last - 1 of `result`: the best `width` candidates of the four shards, best score first, and the smaller id
// first in an exact tie. A shard lists its candidates in any order, padded with id -1.
inline void merge_candidates(const Shards& shards, unsigned first, unsigned last, unsigned width, unsigned vocab,
                             std::vector<Candidate>& result) {
    std::vector<Candidate> pool;
    pool.reserve(4 * size_t(width));
    std::vector<unsigned> seen(vocab);  // the last row, counted from one, that listed an id
    for (unsigned row = first; row < last; ++row) {
        pool.clear();
        for (const auto& shard : shards) {
            for (unsigned j = 0; j < width; ++j) {
                const auto item = shard[size_t(row) * width + j];
                if (item.id == -1 && item.score == -std::numeric_limits<float>::infinity()) continue;
                require(item.id >= 0 && unsigned(item.id) < vocab && std::isfinite(item.score) && seen[item.id] != row + 1,
                        "invalid or duplicate TP4 candidate row " + std::to_string(row));
                seen[item.id] = row + 1;
                pool.push_back(item);
            }
        }
        require(pool.size() >= width, "short TP4 candidate row " + std::to_string(row));
        std::nth_element(pool.begin(), pool.begin() + (width - 1), pool.end(), better);
        std::sort(pool.begin(), pool.begin() + width, better);
        std::copy_n(pool.begin(), width, result.begin() + size_t(row) * width);
    }
}

// Merges the candidates of the four cards and writes the result to each of them: all of it, or the winning ids alone.
template<class Crew>
void publish(Crew& crew, const sp::Quad& q, Exchange kind, const Shards& shards, unsigned width, unsigned rows) {
    const unsigned vocab = Binding<Crew>::get(crew).vocab;
    std::vector<Candidate> result(size_t(rows) * width);
    each_card(crew, "TP4 candidate merge", [&](unsigned r) {
        merge_candidates(shards, r * rows / 4, (r + 1) * rows / 4, width, vocab, result);
    });
    each_card(crew, "TP4 candidate write", [&](unsigned r) {
        const Bytes out = q[r].outputs[0].address;
        if (kind == Exchange::top) return write(crew, r, out, result.data(), result.size() * sizeof(Candidate));
        for (unsigned j = 0; j < rows; ++j)
            write(crew, r, out + (j * 8 + unsigned(q[0].slot)) * sizeof(int32_t), &result[j].id, sizeof(int32_t));
    });
}

template<class Crew>
void exchange(Crew& crew, const sp::Quad& q, Exchange kind, const std::array<Bytes, 4>& src,
              unsigned width, unsigned rows) {
    if (kind == Exchange::sum || kind == Exchange::join) {
        // Attention and experts sum a part of the layer in place, the other ops their output.
        const bool in_place = q[0].op == Op::mla || q[0].op == Op::moe;
        std::array<Bytes, 4> dst = src;
        for (unsigned r = 0; r < 4 && !in_place; ++r) dst[r] = q[r].outputs[0].address;
        combine(crew, kind, src, dst, width, rows);
        return;
    }
    Shards shards;
    each_card(crew, "TP4 candidate read", [&](unsigned r) {
        shards[r] = read<Candidate>(crew, r, src[r], size_t(rows) * width);
    });
    publish(crew, q, kind, shards, width, rows);
}

// out = a * b, with the weight rows of `b` as the columns of the result.
template<class Ops>
void multiply(Ops& ops, w44::Matrices& matrices, const View& a, const View& b, const View& out,
              unsigned stride_a = 0, unsigned stride_c = 0) {
    require(a.shape.element_bytes == 2 && b.shape.element_bytes == 2 && out.shape.element_bytes == 2 &&
            a.shape.width == b.shape.width && b.shape.height == out.shape.width &&
            a.shape.height == out.shape.height, "invalid BF16 MME dimensions for " + std::string(b.name));
    auto& op = ops.emplace_back();
    op.engine_group = ge::kScalGroupMme;
    op.mme_tmpl = matrices.get(a.shape.height, a.shape.width, b.shape.height, stride_a, stride_c);
    op.mme_addr_a = a.address;
    op.mme_addr_b = b.address;
    op.mme_addr_c = out.address;
}

// Each scratch slice is packed by row. Space is reused between Core calls
// with a separate transient region for expanded weights and intermediates.
template<class Crew>
class Builder {
    Binding<Crew>& binding;
    const Call& c;
    const std::vector<View>& x;
    const std::vector<View>& y;
    unsigned r, batch, rows;
    Bytes cursor;
    Plan::Recipe* recipe;
    Plan::Recipe& post;
    View tmp(unsigned w, unsigned h, unsigned e = 2) {
        View v{"workspace", cursor, {w, h, e}};
        cursor += (size_of(v) + 255) & ~Bytes(255);
        require(cursor <= binding.transient(r), "workspace exhausted");
        return v;
    }
    View table() const { return {"batch", binding.table(r), {256, 1, 4}}; }
    View mix(MixBank bank) const { return binding.mix(r, bank, rows); }
    void tpc(Phase phase, unsigned grid, std::initializer_list<View> args, unsigned extra = 0) {
        require(grid && args.size() <= 16, "invalid TPC launch");
        std::vector<w44::Tensor> inputs;
        for (auto& v : args) {
            auto s = v.shape;
            const bool raw = s.element_bytes != 2 && (!v.weight || v.weight->dtype != "F32")
                          && v.name != "mix" && v.name != "msg0" && v.name != "msg1";
            auto type = raw ? w44::word : s.element_bytes == 2 ? w44::bf : w44::fp;
            // The shared W2 scale has 18 bytes per row. Preserve its dense
            // stride by describing two consecutive rows as nine raw words.
            unsigned pitch = s.width * s.element_bytes;
            unsigned group = !raw || pitch % 4 == 0 ? 1 : pitch % 2 == 0 ? 2 : 4;
            require(s.height % group == 0, "incomplete packed word for " + std::string(v.name));
            unsigned width = raw ? pitch * group / 4 : s.width;
            inputs.push_back({v.address, width, unsigned(s.height / group), type});
        }
        w44::Schedule plan(binding.transient(r),
                           binding.end(r), binding.vocab, binding.slab(r));
        plan.build(unsigned(phase),grid,inputs,extra);
        add(plan);
    }
    // Each step brings its own phase and extra word. w44::Matrices compiles and validates each native descriptor once
    // per binding.
    void add(const w44::Schedule& plan) {
        w44::emit(plan,recipe->ops,binding.matrices,binding.code(r),
                  {magic,0,r,batch,unsigned(c.stage),unsigned(c.hop),unsigned(c.slot),0,binding.vocab});
    }
    // The slow kernels. Returns what they write: the best ids, or this rank's best candidate a chat for a rescore.
    View scalar_head() {
        if (c.op == Op::rescore) {
            const View best = tmp(2, batch, 4);
            tpc(Phase::rescore, batch, {table(), x[0], x[1], best});
            return best;
        }
        if (c.op == Op::head_top1024) tpc(Phase::head_top1024, rows, {table(), x[0], y[0]});
        else tpc(Phase::prefix_top16, 7 * batch, {table(), x[0], x[1], y[0]});
        return y[0];
    }
    // Compiled here so that a shape the matrix engine refuses stops the bind, not a draft.
    void top_ids() {
        if (binding.matrix_head) binding.matrices.get(rows, 5120, binding.vocab / 4, 0, 0, true);
        else scalar_head();
        partial = y[0];
        kind = Exchange::top;
    }
    void gemm(View a, View b, View out, unsigned stride_a = 0, unsigned stride_c = 0) {
        multiply(recipe->ops, binding.matrices, a, b, out, stride_a, stride_c);
    }
    void reduce(View v) {
        partial = v;
        kind = Exchange::sum;
        recipe = &post;
    }
    void attention() {
        auto norm = tmp(5120, rows), hc = tmp(24, rows, 4);
        auto query = tmp(8192, rows), kv = tmp(512, rows), heads = tmp(8192, rows);
        auto part = tmp(5120, rows);
        // x[4..20] is the schema's MLA group in pack-independent order.
        tpc(Phase::attention_pre, rows, {x[0], x[17], x[18], x[19], x[20], norm, hc,
                                        mix(MixBank::experts), mix(MixBank::attention)});
        tpc(Phase::query_kv, rows, {norm, x[1], x[5], x[6], x[7], x[8],
                                   x[13], x[14], x[15], x[16], query, kv});
        tpc(Phase::sparse_attention, rows, {table(), query, kv, x[1], x[2], x[3], x[4], heads});
        tpc(Phase::attention_out, rows, {heads, x[9], x[10], x[11], x[12], part});
        reduce(part);
        tpc(Phase::attention_post, rows, {x[0], hc, part, y[0], y[1], y[2]});
    }
    struct MoeViews { View norm, hc, routes, part; };
    MoeViews moe_views() {
        return {tmp(5120, rows), tmp(24, rows, 4), tmp(6, rows, 4), tmp(5120, rows)};
    }
    void experts() {
        auto [norm, hc, routes, part] = moe_views();
        tpc(Phase::route, rows, {x[0], x[193], x[194], x[201], x[202], x[203], x[204], norm, hc, routes,
                                mix(MixBank::attention), mix(MixBank::experts)});
        tpc(Phase::shared, rows, {norm, x[195], x[196], x[197], x[198], x[199], x[200], part});
        // The boundary runs after these two producers, before the TP sum.
        reduce(part);
        tpc(Phase::ffn_post, rows, {x[0], hc, part, y[0]});
    }
public:
    // The steps that read the target's head, once its address is known. Returns what they write: the output of a vocabulary
    // scan, and for a rescore the scores of all of this rank's ids or, from the slow kernel, its best candidate a chat.
    View vocabulary(Bytes head) {
        if (head % 256) {  // the matrix engine reads whole vectors only
            std::fprintf(stderr, "[WARN] [DSPINE2] rank %u head weight is not 256 B aligned, the slow kernel runs %s\n", r,
                         label(c).c_str());
            return scalar_head();
        }
        const auto tensor = [](const View& v, w44::Type type) {
            return w44::Tensor{v.address, unsigned(size_of(v) / v.shape.height / (type == w44::bf ? 2 : 4)), v.shape.height, type};
        };
        const w44::Tensor weight{head, 5120, binding.vocab / 4, w44::bf};
        w44::Schedule plan(binding.transient(r), binding.end(r), binding.vocab);
        if (c.op == Op::rescore) {
            const auto scores = plan.all_scores(tensor(x[0], w44::bf), weight);
            add(plan);
            return {"scores", scores.va, {scores.w, scores.h, 4}};
        }
        const w44::Tensor out = tensor(y[0], w44::word);
        if (c.op == Op::prefix_top16) {
            const auto keep = binding.prefix_list(r, x[1]);
            plan.best_ids(tensor(x[0], w44::bf), weight, out, sp::Geometry::top_m, &keep);
        } else {
            plan.best_ids(tensor(x[0], w44::bf), weight, out, sp::Geometry::candidates);
        }
        add(plan);
        return y[0];
    }
    // A fresh builder reconstructs exactly the same workspace views on replay.
    void routed(Crew& crew) {
        const auto v = moe_views();
        const auto wire = read<uint32_t>(crew, r, v.routes.address, 6 * rows);
        w44::LocalRoutes(wire, rows, r).dispatch([&](unsigned id) {
            const unsigned j = 1 + id / 4;
            tpc(Phase::expert, rows, {v.norm, v.routes, x[j], x[j+32], x[j+64],
                                      x[j+96], x[j+128], x[j+160], v.part}, id);
        });
        w44::launch_active(crew.ranks()[r]->card.dev(), recipe->ops);
    }
    std::optional<Exchange> kind;
    View partial{};
    Builder(Binding<Crew>& b, const Call& call, Plan::Recipe& before, Plan::Recipe& after)
        : binding(b), c(call), x(c.inputs), y(c.outputs), r(c.rank), batch(c.chats),
          rows(8 * batch), cursor(b.work(r)), recipe(&before), post(after) {
        before.options.in_chain_sob_reset = after.options.in_chain_sob_reset = true;
    }
    void build() {
        switch (c.op) {
        case Op::gather:
            tpc(Phase::gather, batch, {table(), y[0], y[1], y[2], y[3], y[4], y[5], y[6],
                y[7], y[8], y[9], y[10], y[11], y[12], y[13], y[14]});
            break;
        case Op::aux_mme: {
            auto cat = tmp(20480, batch);
            tpc(Phase::concat, batch, {x[0], x[1], x[2], x[3], cat}, 4);
            gemm(cat, x[5], y[0]);
            gemm(x[4], x[6], y[1]);
            break;
        }
        case Op::aux_reduce:
        case Op::tail_reduce:
            gemm(x[0], x[1], y[0]);
            reduce(y[0]);
            break;
        case Op::context: {
            auto cat = tmp(10240, batch), down = tmp(896, batch);
            tpc(Phase::concat, batch, {x[0], x[1], cat}, 2);
            gemm(cat, x[2], down);
            tpc(Phase::context_silu, batch, {down});
            for (unsigned j = 0; j < 7; ++j) {
                View a{"stripe", down.address + j * 256, {128, batch, 2}};
                View dst{"slot", y[0].address + j * 10240, {5120, batch, 2}};
                gemm(a, x[3+j], dst, 896, 7 * 5120);
            }
            reduce(y[0]);
            break;
        }
        case Op::fusion:
        case Op::swa_mme_gather: {
            auto a = x[0];
            if (c.op == Op::fusion) {
                a = tmp(10240, batch);
                tpc(Phase::concat, batch, {x[0], x[1], a}, 2);
            }
            partial = tmp(y[0].shape.width / 4, batch);
            gemm(a, x.back(), partial);
            kind = Exchange::join;
            break;
        }
        case Op::expand: tpc(Phase::expand, rows, {x[0], x[1], y[0], mix(MixBank::experts)}); break;
        case Op::decode_window: tpc(Phase::decode_window, batch, {table(), x[0], y[0]}); break;
        case Op::ring_update: tpc(Phase::ring_update, batch, {x[0], x[1], y[0]}); break;
        case Op::mla: attention(); break;
        case Op::translate: {
            auto gate = tmp(128, rows), down = tmp(128, rows);
            gemm(x[1], x[2], gate);
            gemm(x[1], x[3], down);
            tpc(Phase::gated_read, rows, {gate, down});
            gemm(down, x[4], y[0]);
            reduce(y[0]);
            // The read adds to the normalized state it was made from, not to the raw state x[0].
            tpc(Phase::read_residual, rows, {x[1], x[5], y[0]});
            break;
        }
        case Op::prefix_top16:
            top_ids();
            break;
        case Op::expectation:
            tpc(Phase::expectation, rows, {table(), x[0], x[1], x[2], y[0]});
            reduce(y[0]);
            break;
        case Op::qkv:
            gemm(x[0], x[2], y[0]);
            gemm(x[1], x[3], y[1]);
            gemm(x[1], x[4], y[2]);
            break;
        case Op::write_reduce: {
            auto message = tmp(128, rows);
            tpc(Phase::message_bf16, rows, {x[0], message});
            gemm(message, x[1], y[0]);
            reduce(y[0]);
            break;
        }
        case Op::lift: tpc(Phase::lift, rows, {x[0], x[1], x[2], x[3], y[0]}); break;
        case Op::moe: experts(); break;
        case Op::collapse: tpc(Phase::collapse, rows, {x[0], y[0], mix(MixBank::experts)}); break;
        case Op::head_top1024:
            top_ids();
            break;
        case Op::first: tpc(Phase::first, batch, {x[0], y[0]}); break;
        case Op::tail_hidden: {
            auto cat = tmp(10240, rows);
            tpc(Phase::hidden_half, rows, {x[0], cat});
            gemm(cat, x[1], y[0]);
            gemm(cat, x[2], y[1]);
            break;
        }
        case Op::predecessor: {
            auto cat = tmp(10240, batch);
            tpc(Phase::predecessor, batch, {table(), x[0], x[1], x[2], x[3], x[4], y[0], y[1], y[2], cat});
            gemm(cat, x[5], y[3]);
            gemm(cat, x[6], y[4]);
            break;
        }
        case Op::rescore:
            if (binding.scans_head(c)) break;  // HeadScan launches it and publishes the winners
            partial = scalar_head();
            kind = Exchange::winner;
            break;
        default: throw std::runtime_error("unsupported Core op");
        }
    }
};

// A vocabulary scan or a rescore on the matrix engine. It reads the target's own head weight, whose address only comes with
// the pinned batch, so each card builds the chain at its first launch and keeps it for as long as the address stays.
template<class Crew>
class HeadScan {
    using Device = std::remove_reference_t<decltype(std::declval<Crew&>().ranks()[0]->card.dev())>;
    struct Card {
        Device* dev{};
        Bytes head{};
        View out{};  // what the chain writes
        ge::PreparedChain chain{};
        void release() noexcept {
            if (dev && dev->is_open() && !dev->poisoned()) dev->free_prepared_chain(chain);
            dev = nullptr;
            head = 0;
        }
        ~Card() { release(); }
    };
    std::array<Card, 4> cards;

    static void prepare(Card& card, Binding<Crew>& binding, Device& dev, const Call& call, Bytes head) {
        card.release();
        Plan::Recipe recipe{}, unused{};
        card.out = Builder<Crew>(binding, call, recipe, unused).vocabulary(head);
        std::string why;
        card.dev = &dev;
        require(dev.prepare_chain(recipe.ops, card.chain, recipe.options, &why) && card.chain.valid(), "prepare " + why);
        card.head = head;
    }
    // This rank's best shortlisted id a chat. The matrix engine scores all of its ids, the host looks the listed ones up.
    // Runs on the card's own thread, which has no binding, so the number of ids a rank holds is handed in.
    static std::vector<Candidate> winners(Crew& crew, unsigned r, const Call& call, const View& out, unsigned span) {
        constexpr size_t width = sp::Geometry::candidates;
        if (out.shape.width == 2) return read<Candidate>(crew, r, out.address, call.chats);  // picked by the slow kernel
        const auto& listed = call.inputs.at(1);
        require(listed.shape.width == 2 * width && listed.shape.height == 8 * call.chats && listed.shape.element_bytes == 4 &&
                call.slot > 0 && call.slot < 8 && out.shape.width == span && out.shape.height == call.chats,
                "rescore shapes");
        const auto scores = read<float>(crew, r, out.address, size_t(call.chats) * span);
        // From the slot's row of the first chat to that of the last one.
        const auto lists = read<Candidate>(crew, r, listed.address + Bytes(call.slot) * width * sizeof(Candidate),
                                           (size_t(8) * (call.chats - 1) + 1) * width);
        std::vector<Candidate> best(call.chats);
        for (size_t chat = 0; chat < best.size(); ++chat)
            best[chat] = best_listed(std::span(lists).subspan(8 * chat * width, width),
                                     std::span(scores).subspan(chat * span, span), r * span);
        return best;
    }

public:
    void launch(Crew& crew, const sp::Quad& q, const sp::BatchViews& views) {
        const bool rescore = q[0].op == Op::rescore;
        Shards shards;
        auto& binding = Binding<Crew>::get(crew);
        each_card(crew, rescore ? "rescore" : "vocabulary scan", [&](unsigned i) {
            auto& dev = crew.ranks()[i]->card.dev();
            auto& card = cards[i];
            const Bytes head = views[i].head;
            require(head != 0, "no head weight");
            std::string why;
            require(dev.wait_chain(&why), why);  // before the staging buffer and the kept chain are touched
            if (card.head != head || card.dev != &dev) prepare(card, binding, dev, q[i], head);
            require(dev.launch_chain_sync(card.chain, nullptr, &why), why);
            if (rescore) shards[i] = winners(crew, i, q[i], card.out, binding.vocab / 4);
        });
        if (rescore) publish(crew, q, Exchange::winner, shards, 1, q[0].chats);
    }
};

// The drafter attends to 128 committed rows a chat, and each of them must carry the drafter's own residual on top of the
// target's window key. The graph adjusts the newest row. This adjusts the rows committed before it, each one once, from
// its own taps and position. The committed store keeps the result, so a round only pays for the rows the last one added.
template<class Crew>
class WindowResidual {
    using Rank = std::remove_reference_t<decltype(*std::declval<Crew&>().ranks()[0])>;
    using Store = std::remove_reference_t<decltype(*std::declval<Rank&>().committed)>;
    using Ops = decltype(Plan::Recipe::ops);
    static constexpr unsigned most_rows = 128, stages = 3;
    static constexpr Bytes key_bytes = 512 * sizeof(uint16_t), window_bytes = 128 * key_bytes;

    struct Row {
        unsigned chat;
        typename Store::Owed owed;
    };
    using Rows = std::vector<Row>;
    // The buffers of one pass on one rank. taps .. raw is one upload, adjusted one read back.
    struct Buffers {
        std::array<View, 4> taps;
        View final, phase;
        std::array<View, stages> raw, adjusted;
        std::array<View, 4> normed;
        View normed_final, joined, down, gate, act, up, fused;
        std::array<View, stages> entry, part, keys;
    };

    Crew& crew;
    Binding<Crew>& binding;
    const sp::BatchViews& views;
    Backend::Chats chats;
    std::array<Rows, 4> pending;
    std::array<Buffers, 4> at;
    size_t first{};
    unsigned count{}, height{};  // rows of this pass, and rounded up so few matrix shapes are compiled

    Buffers place(unsigned r) const {
        Bytes cursor = binding.work(r);
        const auto field = [&](unsigned width, unsigned element = 2) {
            const View v{"residual", cursor, {width, height, element}};
            cursor += size_of(v);
            require(cursor <= binding.end(r), "window residual workspace exhausted");
            return v;
        };
        // Widths are multiples of 128 bytes and heights of 8 rows, so every buffer starts on a vector.
        Buffers b{};
        for (auto& v : b.taps) v = field(5120);
        b.final = field(5120);
        b.phase = field(64, 4);
        for (auto& v : b.raw) v = field(512);
        for (auto& v : b.adjusted) v = field(512);
        for (auto& v : b.normed) v = field(5120);
        b.normed_final = field(5120);
        b.joined = field(4 * 5120);
        for (auto* v : {&b.down, &b.gate, &b.act}) *v = field(256);
        for (auto* v : {&b.up, &b.fused}) *v = field(5120);
        for (auto& v : b.entry) v = field(5120);
        for (auto& v : b.part) v = field(128);
        for (auto& v : b.keys) v = field(512);
        return b;
    }
    void kernel(Ops& ops, unsigned r, Op op, int mode, int arg, std::initializer_list<View> args) const {
        auto& step = ops.emplace_back();
        step.engine_group = ge::kScalGroupTpc;
        step.tpc.kernel_text_hbm_va = binding.graph_code(r, op);
        step.tpc.grid_size[0] = 24;
        step.tpc.box_size[0] = 1;
        step.tpc.srfs = {unsigned(graph_kernel(op).tag), unsigned(mode), height, unsigned(arg)};
        for (const auto& v : args)
            step.tpc.tensors.push_back(ge::make_tpc_tensor_2d(
                v.address, v.shape.element_bytes == 4 ? ge::kTpcDtFp32 : ge::kTpcDtBf16, v.shape.width, v.shape.height));
    }
    void join_taps(Ops& ops, unsigned r) const {
        const auto& b = at[r];
        w44::Schedule plan(b.joined.address + size_of(b.joined), binding.end(r), binding.vocab);
        std::vector<w44::Tensor> args;
        for (const auto* v : {&b.normed[0], &b.normed[1], &b.normed[2], &b.normed[3], &b.joined})
            args.push_back({v->address, v->shape.width, v->shape.height, w44::bf});
        plan.build(unsigned(Phase::concat), height, args, 4);
        w44::emit(plan, ops, binding.matrices, binding.code(r),
                  {magic, unsigned(Phase::concat), r, 1, 0, 0, 0, 4, binding.vocab});
    }
    // Taps and final state to this rank's part of the fused state's update.
    Ops fuse(unsigned r) const {
        const auto& b = at[r];
        const auto& w = binding.residual_weights(r);
        const View none = w.bias;  // operands the mode does not read
        Ops ops;
        for (unsigned i = 0; i < 4; ++i) kernel(ops, r, Op::aux, 4, 0, {b.taps[i], w.taps[i], none, none, none, b.normed[i]});
        kernel(ops, r, Op::aux, 4, 0, {b.final, w.final, none, none, none, b.normed_final});
        join_taps(ops, r);
        multiply(ops, binding.matrices, b.joined, w.down, b.down);
        multiply(ops, binding.matrices, b.normed_final, w.gate, b.gate);
        kernel(ops, r, Op::aux, 0, 256, {b.down, b.gate, w.bias, none, none, b.act});
        multiply(ops, binding.matrices, b.act, w.up, b.up);
        return ops;
    }
    // The fused state to this rank's columns of each stage's window key.
    Ops project(unsigned r) const {
        const auto& b = at[r];
        const auto& w = binding.residual_weights(r);
        const View none = w.bias;
        Ops ops;
        kernel(ops, r, Op::aux, 1, 0, {b.final, b.up, none, none, none, b.fused});
        for (unsigned s = 0; s < stages; ++s) {
            kernel(ops, r, Op::swa, 0, int(s), {b.fused, w.stages[s].norm, none, none, none, b.entry[s]});
            multiply(ops, binding.matrices, b.entry[s], w.stages[s].project, b.part[s]);
        }
        return ops;
    }
    // Norm, gate and the row's own rotation, on top of the target's key.
    Ops add(unsigned r) const {
        const auto& b = at[r];
        const auto& w = binding.residual_weights(r);
        Ops ops;
        for (unsigned s = 0; s < stages; ++s)
            kernel(ops, r, Op::swa, 1, int(s),
                   {b.keys[s], w.stages[s].kv_norm, w.stages[s].gate, b.raw[s], b.phase, b.adjusted[s]});
        return ops;
    }
    std::span<const Row> rows(unsigned r) const { return std::span<const Row>(pending[r]).subspan(first, count); }
    void upload(unsigned r) const {
        const auto& b = at[r];
        const Bytes base = b.taps[0].address;
        std::vector<unsigned char> image(b.adjusted[0].address - base);  // rows past `count` stay zero
        const auto put = [&](const View& v, size_t row, const void* data) {
            const Bytes n = Bytes(v.shape.width) * v.shape.element_bytes;
            std::memcpy(image.data() + (v.address - base) + row * n, data, n);
        };
        size_t i = 0;
        for (const auto& [chat, row] : rows(r)) {
            for (unsigned t = 0; t < 4; ++t) put(b.taps[t], i, row.capture->taps.data() + t * size_t(5120));
            put(b.final, i, row.capture->final_hidden.data());
            put(b.phase, i, row.capture->phase.data());
            for (unsigned s = 0; s < stages; ++s) put(b.raw[s], i, row.raw->data() + s * size_t(512));
            ++i;
        }
        write(crew, r, base, image.data(), image.size());
    }
    // The adjusted keys go to the store, and into the gather this round reads.
    void publish(unsigned r) const {
        std::vector<uint16_t> keys = read<uint16_t>(crew, r, at[r].adjusted[0].address, size_t(stages) * height * 512);
        size_t i = 0;
        for (const auto& [chat, row] : rows(r)) {
            std::array<uint16_t, stages * 512> all;
            for (unsigned s = 0; s < stages; ++s) {
                uint16_t* key = keys.data() + (size_t(s) * height + i) * 512;
                std::copy_n(key, 512, all.data() + s * size_t(512));
                write(crew, r, views[r].windows[s] + chat * window_bytes + Bytes(row.position % 128) * key_bytes,
                      key, key_bytes);
            }
            std::string why;
            require(crew.ranks()[r]->committed->settle(chats[chat], row.position, all, why), why);
            ++i;
        }
    }
    void launch(const char* what, Ops (WindowResidual::*chain)(unsigned) const) {
        each_card(crew, what, [&](unsigned r) {
            Ops ops = (this->*chain)(r);
            w44::launch_active(crew.ranks()[r]->card.dev(), ops);
        });
    }
    std::array<Bytes, 4> address(View Buffers::*field) const {
        return {(at[0].*field).address, (at[1].*field).address, (at[2].*field).address, (at[3].*field).address};
    }
    std::array<Bytes, 4> address(std::array<View, stages> Buffers::*field, unsigned s) const {
        return {(at[0].*field)[s].address, (at[1].*field)[s].address, (at[2].*field)[s].address, (at[3].*field)[s].address};
    }
    void pass() {
        height = (count + 7) & ~7u;
        for (unsigned r = 0; r < 4; ++r) at[r] = place(r);
        each_card(crew, "window residual upload", [&](unsigned r) { upload(r); });
        launch("window residual fusion", &WindowResidual::fuse);
        combine(crew, Exchange::sum, address(&Buffers::up), address(&Buffers::up), 5120, height);
        launch("window residual projection", &WindowResidual::project);
        for (unsigned s = 0; s < stages; ++s)
            combine(crew, Exchange::join, address(&Buffers::part, s), address(&Buffers::keys, s), 512, height);
        launch("window residual rotation", &WindowResidual::add);
        each_card(crew, "window residual result", [&](unsigned r) { publish(r); });
    }

public:
    WindowResidual(Crew& c, const sp::BatchViews& v, Backend::Chats x)
        : crew(c), binding(Binding<Crew>::get(c)), views(v), chats(x) {
        for (unsigned r = 0; r < 4; ++r)
            for (unsigned chat = 0; chat < chats.size(); ++chat)
                for (const auto& owed : crew.ranks()[r]->committed->owed(chats[chat])) pending[r].push_back({chat, owed});
        const auto same = [](const Row& a, const Row& b) { return a.chat == b.chat && a.owed.position == b.owed.position; };
        for (const auto& rank : pending)
            require(std::equal(rank.begin(), rank.end(), pending[0].begin(), pending[0].end(), same),
                    "ranks owe different window rows");
    }
    void run() {
        for (first = 0; first < pending[0].size(); first += count) {
            count = unsigned(std::min<size_t>(most_rows, pending[0].size() - first));
            pass();
        }
    }
};

// Crews without a committed store (host fixtures of single ops) have no rows to adjust.
template<class Crew>
void adjust_windows(Crew& crew, const sp::BatchViews& views, Backend::Chats chats) {
    using Rank = std::remove_reference_t<decltype(*crew.ranks()[0])>;
    if constexpr (requires(Rank& r) { r.committed->owed(chats[0]); }) {
        for (const auto& rank : crew.ranks()) require(rank->committed != nullptr, "missing committed store");
        WindowResidual<Crew>(crew, views, chats).run();
    }
}

template<class Crew>
void check_crew(Crew& crew, Binding<Crew>& binding) {
    auto&& ranks = crew.ranks();
    require(ranks.size() == 4, "expected four TP ranks");
    for (unsigned i = 0; i < 4; ++i) {
        auto& rank = ranks[i];
        auto where = "rank " + std::to_string(i);
        require(rank && rank->rank == i && rank->reduce && rank->reduce == ranks[0]->reduce,
                where + " missing member or mismatched TP4 reducer");
        auto& d = rank->card.dev();
        require(binding.matches(i, d) && d.is_open() && !d.poisoned(), where + " unavailable card");
        require(d.scratch_host_ptr() && d.scratch_dev_va() && d.scratch_bytes(), where + " missing PDMA scratch");
    }
}

template<class Crew, class Action>
Backend::Boundary boundary(Crew& crew, const sp::Quad& q, Action action) {
    return [&crew, dispatch = &q, action](const sp::Quad& live, const sp::BatchViews& views,
                                       Backend::Chats chats, Token mask, std::string& err) {
        try {
            err.clear();
            require(&live == dispatch && chats.size() == live[0].chats, "stale dispatch or wrong batch");
            check_crew(crew, Binding<Crew>::get(crew));
            action(crew, live, views, chats, mask);
            return true;
        } catch (const std::exception& e) {
            return detail::fail(err, label(live[0]) + " boundary " + e.what());
        }
    };
}
} // namespace lower

// Found by ADL through Backend::Lane, including for the anonymous runner CrewModel.
template<class Crew>
inline lower::Plan dspine2_compile(Crew& crew, const lower::Lanes& lanes,
                                   const sp::Quad& q, std::string& err) {
    using namespace lower;
    err.clear();
    std::string where;
    try {
        auto& binding = Binding<Crew>::get(crew);
        check_crew(crew, binding);
        const auto& expected = binding.lookup(q[0]);
        require(q[0].chats && q[0].chats <= binding.capacity, "invalid chat count");
        Plan result;
        Plan::Local before{}, after{};
        std::array<Bytes, 4> src{};
        std::optional<Exchange> kind;
        unsigned width = 0, rows = 0;
        std::string refused;
        const bool scan = binding.scans_head(q[0], &refused);
        if (!refused.empty())
            std::fprintf(stderr, "[WARN] [DSPINE2] the slow kernel runs %s for %u chats: %s\n", label(q[0]).c_str(), q[0].chats,
                         refused.c_str());
        for (unsigned i = 0; i < 4; ++i) {
            where = " rank " + std::to_string(i);
            auto& rank = *crew.ranks()[i];
            auto& lane = lanes[i];
            require(&lane.rank == &rank && &lane.device == &rank.card.dev() &&
                    &lane.driver == &rank.driver && &lane.experts == &rank.mtp_compact_moe &&
                    &lane.reduce == rank.reduce, "lane does not belong to crew");
            validate(q[i], expected[i], q[0].chats);
            Builder<Crew> b(binding, q[i], before[i], after[i]);
            b.build();
            require(before[i].ops.empty() == scan && (!i || (b.kind == kind &&
                    before[i].ops.size() == before[0].ops.size() && after[i].ops.size() == after[0].ops.size())),
                    "inconsistent TP4 phases");
            kind = b.kind;
            if (kind) {
                src[i] = b.partial.address;
                auto s = b.partial.shape;
                unsigned w = s.width;
                if (*kind == Exchange::join) w *= 4;
                if (*kind == Exchange::top || *kind == Exchange::winner) w /= 2;
                require(src[i] && w && s.height && (!i || (width == w && rows == s.height)),
                        "invalid collective geometry");
                width = w;
                rows = s.height;
            }
        }
        if (q[0].op == Op::gather)
            result.steps.emplace_back(boundary(crew, q, [](auto& group, const auto&, const auto& views,
                                                            auto chats, auto mask) {
                bind_batch(group, views, chats, mask);
                adjust_windows(group, views, chats);
            }));
        if (scan) {
            auto kept = std::make_shared<HeadScan<Crew>>();
            result.steps.emplace_back(boundary(crew, q, [kept](auto& group, const auto& call, const auto& views, auto, auto) {
                kept->launch(group, call, views);
            }));
        } else {
            result.steps.emplace_back(std::move(before));
        }
        if (q[0].op == Op::moe)
            result.steps.emplace_back(boundary(crew, q, [](auto& group, const auto& call,
                                                           const auto&, auto, auto) {
                auto& owner = Binding<Crew>::get(group);
                each_card(group, "DSpine2 expert launch", [&](unsigned i) {
                    Plan::Recipe active{}, unused{};
                    Builder<Crew> stage(owner, call[i], active, unused);
                    stage.routed(group);
                });
            }));
        if (kind) {
            result.steps.emplace_back(boundary(crew, q, [src, width, rows, k = *kind](
                    auto& group, const auto& call, const auto&, auto, auto) {
                if (!(mme_lower::enabled() && k == Exchange::sum &&
                      mme_lower::ring_sum(group, call, src, Bytes(width) * rows)))
                    exchange(group, call, k, src, width, rows);
            }));
        }
        if (!after[0].ops.empty()) result.steps.emplace_back(std::move(after));
        return result;
    } catch (const std::exception& e) {
        detail::fail(err, label(q[0]) + where + " " + e.what());
        return {};
    }
}

// The objects the runner looks for in --tpc-dir before it binds, next to the graph's own kernels.
inline constexpr auto& kLoweringElfs = w44::names;

// Loads the code and workspace of all four ranks. The owner must outlive the backend. Null with `err` on any failure.
template<class Crew>
[[nodiscard]] Lowering dspine2_bind_lowering(Crew& crew, const Path& dir, const std::array<State, 4>& states,
                                             const std::array<Allocation, 4>& alloc, sp::Settings settings,
                                             std::string& err) {
    auto binding = std::make_shared<lower::Binding<Crew>>();
    if (!binding->install(crew, dir, states, alloc, settings, err)) return {};
    Lowering out;
    for (unsigned i = 0; i < 4; ++i) out.resident[i] = binding->resident(i);
    out.owner = std::move(binding);
    return out;
}
} // namespace banz::dsv41::dspine2
