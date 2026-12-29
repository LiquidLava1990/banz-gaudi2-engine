// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dspine2_verify_adapter.hpp"
#include "../../../../../kernels/tpc/core_dspine2_abi.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>

namespace banz::core::drafts::spine {
namespace sc = sidecar;
namespace sv = spine_verify;
using Token = sv::Token;
using Bytes = std::uint64_t;
using Name = std::string_view;
using Tokens = std::array<Token, 8>;
using Logits = std::vector<std::vector<float>>;

struct Geometry {
    static constexpr unsigned stages = 3, block = 8, gamma = 8, verify = 9, tp = 4;
    static constexpr unsigned hidden = 5120, global_kv = 20, window = 128, topk = 768;
    static constexpr unsigned spine_dim = 512, heads = 8, core_k = 8192, top_m = 16;
    static constexpr unsigned candidates = 1024, tail_width = 5120, head_width = 512;
    static constexpr unsigned local_heads = 16, experts = 128, routes = 3, streams = 4;
    static constexpr unsigned aux_rank = 1024, ctx_rank = 512, translator_rank = 512, quant_group = 32;
    static constexpr float beta_min = .5f, beta_range = 11.5f, tail_floor = 1.e-8f;
    static constexpr float route_scale = 1.5f, swiglu_limit = 10.f;
    static constexpr unsigned sinkhorn_iters = 20, rope_width = 64, compressed_theta = 160000;
    static constexpr std::array<int, 4> taps{21,37,38,39};
    static constexpr std::array<int, 3> windows{37,38,39};
    static constexpr std::array<int, 2> indices{36,32}, hop_stages{1,2};
    static constexpr std::array<float, 8> slopes{0,0,.25f,.5f,1,1.5f,2.5f,4};
    static constexpr float rms_eps = 1.e-20f, bridge_eps = 1.e-6f, hc_eps = 1.e-6f;
    static constexpr bool causal = true, zero_draft_kv = true, protect_slot0 = true;
};
static_assert(DS_B == 8 && DS_H == 5120 && DS_AUX == 1024 && DS_CTX == 512 &&
              DS_KV == 512 && DS_INDEX == 512 && DS_TOP == 768 && DS_HEADS == 8 &&
              DS_D == 64 && DS_EPS == Geometry::rms_eps);

enum class Cut { rep, out, in, slots, ep };
enum class Group { extra, mla, moe, exit_norm };
struct Spec {
    Name pattern, dtype;
    unsigned rows, cols;
    Cut cut;
    unsigned stages; // bit mask of occurrences, bit 0 also covers unnumbered keys
    Group group;
    constexpr unsigned width() const { return cols ? cols / (cut == Cut::in ? 4 : 1) : height_raw(); }
    constexpr unsigned height_raw() const { return rows / (cut == Cut::out || cut == Cut::slots ? 4 : 1); }
    constexpr unsigned height() const { return cols ? height_raw() : 1; }
    constexpr unsigned element() const { return dtype=="BF16" ? 2 : dtype=="F32" ? 4 : dtype=="I64" ? 8 : 1; }
    constexpr Bytes size() const { return Bytes(width()) * height() * element(); }
};

// Logical checkpoint schema. A striped slot cut has seven groups of 128 rows.
// Expert IDs are global, even though a rank holds only every fourth expert.
inline constexpr Spec schema[] = {
    {"aux_hidden_fusion.aux_norms.0.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"aux_hidden_fusion.aux_norms.1.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"aux_hidden_fusion.aux_norms.2.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"aux_hidden_fusion.aux_norms.3.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"aux_hidden_fusion.down.weight", "BF16", 1024, 20480, Cut::out, 1, Group::extra},
    {"aux_hidden_fusion.gate.bias", "BF16", 1024, 0, Cut::out, 1, Group::extra},
    {"aux_hidden_fusion.gate.weight", "BF16", 1024, 5120, Cut::out, 1, Group::extra},
    {"aux_hidden_fusion.l40_norm.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"aux_hidden_fusion.up.weight", "BF16", 5120, 1024, Cut::in, 1, Group::extra},
    {"mtp.{s}.attn.attn_sink", "F32", 64, 0, Cut::out, 7, Group::mla},
    {"mtp.{s}.attn.kv_norm.weight", "BF16", 512, 0, Cut::rep, 7, Group::mla},
    {"mtp.{s}.attn.q_norm.weight", "BF16", 1280, 0, Cut::rep, 7, Group::mla},
    {"mtp.{s}.attn.swa_gate", "BF16", 512, 0, Cut::rep, 7, Group::extra},
    {"mtp.{s}.attn.swa_in_norm.weight", "BF16", 5120, 0, Cut::rep, 7, Group::extra},
    {"mtp.{s}.attn.swa_kv_norm.weight", "BF16", 512, 0, Cut::rep, 7, Group::extra},
    {"mtp.{s}.attn.swa_wkv.weight", "BF16", 512, 5120, Cut::out, 7, Group::extra},
    {"mtp.{s}.attn.wkv.weight", "F8_E4M3", 512, 5120, Cut::rep, 7, Group::mla},
    {"mtp.{s}.attn.wkv.scale", "F8_E8M0", 16, 160, Cut::rep, 7, Group::mla},
    {"mtp.{s}.attn.wo_a.weight", "F8_E4M3", 8192, 4096, Cut::out, 7, Group::mla},
    {"mtp.{s}.attn.wo_a.scale", "F8_E8M0", 256, 128, Cut::out, 7, Group::mla},
    {"mtp.{s}.attn.wo_b.weight", "F8_E4M3", 5120, 8192, Cut::in, 7, Group::mla},
    {"mtp.{s}.attn.wo_b.scale", "F8_E8M0", 160, 256, Cut::in, 7, Group::mla},
    {"mtp.{s}.attn.wq_a.weight", "F8_E4M3", 1280, 5120, Cut::rep, 7, Group::mla},
    {"mtp.{s}.attn.wq_a.scale", "F8_E8M0", 40, 160, Cut::rep, 7, Group::mla},
    {"mtp.{s}.attn.wq_b.weight", "F8_E4M3", 32768, 1280, Cut::out, 7, Group::mla},
    {"mtp.{s}.attn.wq_b.scale", "F8_E8M0", 1024, 40, Cut::out, 7, Group::mla},
    {"mtp.{s}.attn_norm.weight", "BF16", 5120, 0, Cut::rep, 7, Group::mla},
    {"mtp.{s}.ctx_slot_init.down.weight", "BF16", 3584, 10240, Cut::slots, 1, Group::extra},
    {"mtp.{s}.ctx_slot_init.enorm.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"mtp.{s}.ctx_slot_init.hnorm.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"mtp.{s}.ctx_slot_init.up.0.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"mtp.{s}.ctx_slot_init.up.1.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"mtp.{s}.ctx_slot_init.up.2.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"mtp.{s}.ctx_slot_init.up.3.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"mtp.{s}.ctx_slot_init.up.4.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"mtp.{s}.ctx_slot_init.up.5.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"mtp.{s}.ctx_slot_init.up.6.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"mtp.{s}.ffn.experts.{e}.w1.weight", "I8", 2304, 2560, Cut::ep, 7, Group::moe},
    {"mtp.{s}.ffn.experts.{e}.w1.scale", "F8_E8M0", 2304, 160, Cut::ep, 7, Group::moe},
    {"mtp.{s}.ffn.experts.{e}.w2.weight", "I8", 5120, 1152, Cut::ep, 7, Group::moe},
    {"mtp.{s}.ffn.experts.{e}.w2.scale", "F8_E8M0", 5120, 72, Cut::ep, 7, Group::moe},
    {"mtp.{s}.ffn.experts.{e}.w3.weight", "I8", 2304, 2560, Cut::ep, 7, Group::moe},
    {"mtp.{s}.ffn.experts.{e}.w3.scale", "F8_E8M0", 2304, 160, Cut::ep, 7, Group::moe},
    {"mtp.{s}.ffn.gate.bias", "F32", 128, 0, Cut::rep, 7, Group::moe},
    {"mtp.{s}.ffn.gate.weight", "BF16", 128, 5120, Cut::rep, 7, Group::moe},
    {"mtp.{s}.ffn.shared_experts.w1.weight", "F8_E4M3", 2304, 5120, Cut::out, 7, Group::moe},
    {"mtp.{s}.ffn.shared_experts.w1.scale", "F8_E8M0", 72, 160, Cut::out, 7, Group::moe},
    {"mtp.{s}.ffn.shared_experts.w2.weight", "F8_E4M3", 5120, 2304, Cut::in, 7, Group::moe},
    {"mtp.{s}.ffn.shared_experts.w2.scale", "F8_E8M0", 160, 72, Cut::in, 7, Group::moe},
    {"mtp.{s}.ffn.shared_experts.w3.weight", "F8_E4M3", 2304, 5120, Cut::out, 7, Group::moe},
    {"mtp.{s}.ffn.shared_experts.w3.scale", "F8_E8M0", 72, 160, Cut::out, 7, Group::moe},
    {"mtp.{s}.ffn_norm.weight", "BF16", 5120, 0, Cut::rep, 7, Group::moe},
    {"mtp.{s}.hc_attn_base", "F32", 24, 0, Cut::rep, 7, Group::mla},
    {"mtp.{s}.hc_attn_fn", "F32", 24, 20480, Cut::rep, 7, Group::mla},
    {"mtp.{s}.hc_attn_scale", "F32", 3, 0, Cut::rep, 7, Group::mla},
    {"mtp.{s}.hc_ffn_base", "F32", 24, 0, Cut::rep, 7, Group::moe},
    {"mtp.{s}.hc_ffn_fn", "F32", 24, 20480, Cut::rep, 7, Group::moe},
    {"mtp.{s}.hc_ffn_scale", "F32", 3, 0, Cut::rep, 7, Group::moe},
    {"mtp.{s}.mtp_fusion.eh_proj.weight", "BF16", 5120, 10240, Cut::out, 1, Group::extra},
    {"mtp.{s}.mtp_fusion.enorm.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"mtp.{s}.mtp_fusion.gate", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"mtp.{s}.mtp_fusion.hnorm.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"mtp.{s}.slot_conv.slot_embed", "BF16", 5120, 7, Cut::rep, 1, Group::extra},
    {"mtp.{s}.norm.weight", "BF16", 5120, 0, Cut::rep, 4, Group::exit_norm},
    {"selected_prefix_bridge.core_ids", "I64", 8192, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.emb_norms.0.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.emb_norms.1.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.fp32_controls.raw_inv_temp", "F32", 2, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.fp32_controls.read_res_scales", "F32", 2, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.fp32_controls.rec_gate_biases", "F32", 1, 512, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.fp32_controls.tail_scales", "F32", 3, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.fp32_controls.write_scales", "F32", 2, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.read_down.0.weight", "BF16", 512, 5120, Cut::out, 1, Group::extra},
    {"selected_prefix_bridge.read_down.1.weight", "BF16", 512, 5120, Cut::out, 1, Group::extra},
    {"selected_prefix_bridge.read_gate.0.weight", "BF16", 512, 5120, Cut::out, 1, Group::extra},
    {"selected_prefix_bridge.read_gate.1.weight", "BF16", 512, 5120, Cut::out, 1, Group::extra},
    {"selected_prefix_bridge.read_norms.0.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.read_norms.1.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.read_up.0.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"selected_prefix_bridge.read_up.1.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"selected_prefix_bridge.spine_pfx_k.weight", "BF16", 512, 5120, Cut::out, 1, Group::extra},
    {"selected_prefix_bridge.spine_pfx_q.weight", "BF16", 512, 5120, Cut::out, 1, Group::extra},
    {"selected_prefix_bridge.spine_pfx_v.weight", "BF16", 512, 5120, Cut::out, 1, Group::extra},
    {"selected_prefix_bridge.state_norms.0.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.state_norms.1.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.tail_down_proj.weight", "BF16", 5120, 5120, Cut::in, 1, Group::extra},
    {"selected_prefix_bridge.tail_embed_norm.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.tail_gate_proj.weight", "BF16", 5120, 10240, Cut::out, 1, Group::extra},
    {"selected_prefix_bridge.tail_h_norm.weight", "BF16", 5120, 0, Cut::rep, 1, Group::extra},
    {"selected_prefix_bridge.tail_up_proj.weight", "BF16", 5120, 10240, Cut::out, 1, Group::extra},
    {"selected_prefix_bridge.write_projs.0.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
    {"selected_prefix_bridge.write_projs.1.weight", "BF16", 5120, 512, Cut::in, 1, Group::extra},
};

template<class F> void for_each_weight(unsigned rank, F visit) {
    for (const Spec& s : schema) {
        for (unsigned st=0; st<3; ++st) {
            if (!(s.stages & (1u<<st))) continue;
            std::string key(s.pattern);
            if (auto p=key.find("{s}"); p!=key.npos) key.replace(p,3,std::to_string(st));
            if (s.cut != Cut::ep) visit(key, s, st);
            else for (unsigned e=rank; e<128; e+=4) {
                auto expert=key;
                expert.replace(expert.find("{e}"),3,std::to_string(e));
                visit(expert, s, st);
            }
        }
    }
}

struct Buffer {
    Name name;
    Bytes offset;
    DsShape shape;
    Bytes bytes() const { return Bytes(shape.width)*shape.height*shape.element_bytes; }
};
struct Scratch {
    unsigned capacity{};
    Bytes bytes{};
    std::vector<Buffer> buffers;
    static Scratch plan(unsigned c) {
        if (!c || c>16) throw std::invalid_argument("expected 1..16 chats");
        Scratch p{c,0,{}};
        auto add=[&](Name name, unsigned width, unsigned per_chat=1, unsigned element=2) {
            Buffer b{name,p.bytes,{width,per_chat*c,element}};
            p.buffers.push_back(b);
            p.bytes=(p.bytes+b.bytes()+255)&~Bytes(255);
        };
        // Ring storage is a private working set. Load settled rows on each pin.
        add("ring",512,3*128);
        add("fused",5120);
        for (Name n: {"tap0","tap1","tap2","tap3","final","n0","n1","n2","n3","nf",
                      "aux_up","anchor","mask","eh","slot0","swa_in","base","down","corrected"})
            add(n,5120);
        for (Name n: {"aux_down","aux_gate","aux_act"}) add(n,256);
        add("ctx",5120,7);
        add("ids",8,1,4);
        add("pos",8,1,4);
        add("l36",512,1,4);
        add("l32",512,1,4);
        add("limit",1,1,4);
        add("union",768,1,4);
        for (Name n: {"swa_proj","decoded","residual"}) add(n,512);
        add("phase",64,1,4);
        for (Name n: {"slots","state","read_norm","translated","expected","state_norm","emb_norm",
                      "write","updated","collapsed","exit","tail_norm"}) add(n,5120,8);
        for (Name n: {"streams0","streams1"}) add(n,4*5120,8);
        for (Name n: {"q","k","v"}) add(n,128,8);
        for (Name n: {"msg0","msg1"}) add(n,128,8,4);
        add("mix",4,8,4);
        add("prefix_top",16*2,7,4);
        add("shortlist",1024*2,8,4);
        for (Name n: {"hgate","hup"}) add(n,1280,8);
        for (Name n: {"sgate","sup","egate","eup","product"}) add(n,1280);
        add("tokens",8,1,4);
        add("dummy",1);
        return p;
    }
};

// free_before is sampled with the previous pack resident. other_peak includes
// execution workspaces outside this arena, private verify pages and graph pools.
struct Memory {
    Bytes free_before{}, reclaimed{}, pack{}, other_peak{}, reserve{};
    bool fits(Bytes scratch) const {
        if (free_before>UINT64_MAX-reclaimed) return false;
        Bytes free=free_before+reclaimed;
        for (auto n : {pack,other_peak,reserve,scratch}) {
            if (n>=free) return false;
            free-=n;
        }
        return true;
    }
};

struct Rank {
    const sc::DSpine2SidecarState* state{};
    std::span<const sc::TocTensor> tensors;
    Bytes payload{}, arena{}, arena_bytes{};
    Memory memory;
    // The loader patch retains only metadata. Payload points at data_offset
    // already uploaded by the rank loader, never at the BNZW header.
    template<class Loaded>
    static Rank loaded(const Loaded& s, Bytes payload, Bytes arena, Bytes size, Memory m) {
        return {&s,s.tensors,payload,arena,size,m};
    }
};

struct Chat {
    unsigned slot;
    int32_t position;
    Token anchor;
    uint64_t generation;
};
struct TargetViews {
    Bytes embed{}, head{}, global{}, pages{}, final_hidden{};
    std::array<Bytes,4> taps{};
    std::array<Bytes,3> windows{};
    std::array<Bytes,2> indices{};
    Bytes limits{}, phase{}, history{};
    bool complete() const {
        auto all=[](auto& v){ return std::all_of(v.begin(),v.end(),[](Bytes x){return x!=0;}); };
        return embed && head && global && pages && final_hidden && all(taps) && all(windows) &&
               all(indices) && limits && phase && history;
    }
};
struct View {
    Name name;
    Bytes address;
    DsShape shape;
    const sc::TocTensor* weight{}; // null for arena views
};

enum class Op {
    aux, sparse_union, swa, bridge, tail,
    gather, aux_mme, aux_reduce, context, fusion, expand, decode_window, swa_mme_gather,
    ring_update, mla, translate, prefix_top16, expectation, qkv, write_reduce, lift, moe,
    collapse, head_top1024, first, tail_hidden, predecessor, tail_reduce, rescore
};
struct Kernel { Op op; Name symbol; int tag; unsigned arity; };
inline constexpr Kernel kernels[] = {
    {Op::aux,"core_dspine2_aux_fuse_slot_bf16",DS_AUX_TAG,6},
    {Op::sparse_union,"core_dspine2_union_topk_i32",DS_UNION_TAG,4},
    {Op::swa,"core_dspine2_swa_residual_bf16",DS_SWA_TAG,6},
    {Op::bridge,"core_dspine2_spine_bridge_bf16",DS_SPINE_TAG,6},
    {Op::tail,"core_dspine2_tail_proj_bf16",DS_TAIL_TAG,5}
};

// Core ops are graph calls (possibly several physical kernels and collectives).
// TPC operands are in exact ABI order, output last, including unused tensors.
struct Call : Geometry {
    Op op;
    int stage=-1, hop=-1, slot=-1;
    unsigned rank{}, chats{};
    DsParams params{};
    unsigned grid{};
    std::vector<View> inputs, outputs;
    const Kernel* kernel() const {
        for (const auto& k:kernels) if (k.op==op) return &k;
        return nullptr;
    }
};
using Quad = std::array<Call,4>;
using BatchViews = std::array<TargetViews,4>;
struct LaunchPort {
    virtual ~LaunchPort() = default;
    virtual Bytes additional_bytes() const noexcept { return 0; }
    // Resolve every rank's ELF, Core subgraph, layout and stream before execution.
    virtual bool prepare(const Quad&, std::string& error) = 0;
    virtual bool pin(std::span<const Chat>, Token mask, BatchViews&, std::string&) = 0;
    virtual bool launch(const Quad&, const BatchViews&, std::string&) = 0;
    virtual bool collect(const std::array<View,4>& tokens, std::span<Tokens>, std::string&) = 0;
    virtual void release() noexcept = 0; // drain even a partially enqueued batch
};


namespace detail {
inline void require(bool ok, const std::string& why) {
    if (!ok) throw std::invalid_argument(why);
}
inline void validate(const Rank& r, unsigned rank, const Scratch& p, Bytes extra) {
    require(r.state && r.state->loaded, "sidecar not loaded");
    const auto& s=*r.state;
    const auto& c=s.config;
    require(c.enabled && sc::geometry_refusal(c).empty() && c.block_size==8 && c.gamma==8 &&
            c.hop_stages==std::array{false,true,true} && c.hidden==5120 && c.window==128 &&
            c.window_layers==3 && c.spine_dim==512 && c.sparse_topk==768 && c.pass1_topk==1024,
            "unsupported sidecar geometry");
    require(s.rank==rank && s.header.rank==rank && s.header.world==4 && s.manifest.world_size==4 &&
            s.header.count==728 && s.summary.tensors==728 && s.summary.card_bytes==2116676524 &&
            s.summary.aligned_bytes==2116682240 && s.hbm.builtin_skipped, "invalid native TP4 rank");
    require(r.memory.pack>=std::max(s.header.data_bytes,s.summary.aligned_bytes) &&
            extra<=UINT64_MAX-p.bytes && r.memory.fits(p.bytes+extra) && r.arena_bytes>=p.bytes, "insufficient per-rank HBM");
    require(r.payload && r.arena && !(r.payload%256) && !(r.arena%256) &&
            r.payload<=UINT64_MAX-r.memory.pack && r.arena<=UINT64_MAX-r.arena_bytes &&
            (r.payload+r.memory.pack<=r.arena || r.arena+r.arena_bytes<=r.payload),
            "invalid or overlapping rank allocations");
}

class Graph {
    std::unordered_map<Name,View> views;
    std::array<std::vector<View>,3> attention, experts;
    std::unordered_set<Name> used;
    std::vector<Quad>& program;
    unsigned rank, chats;
    size_t pc=0;
    int stage=-1, hop=-1, slot=-1;

    View get(Name name) {
        auto it=views.find(name);
        require(it!=views.end(),"missing operand "+std::string(name));
        if (it->second.weight) used.insert(it->first);
        return it->second;
    }
    Call& emit(Op op, std::initializer_list<Name> in, std::initializer_list<Name> out) {
        if (!rank) program.emplace_back();
        Call& call=program.at(pc++)[rank];
        call.op=op;
        call.rank=rank;
        call.chats=chats;
        call.stage=stage;
        call.hop=hop;
        call.slot=slot;
        for (auto n:in) call.inputs.push_back(get(n));
        for (auto n:out) call.outputs.push_back(get(n));
        return call;
    }
    void tpc(Op op, int mode, int arg, std::initializer_list<Name> in, Name out) {
        auto& call=emit(op,in,{out});
        const auto& k=*call.kernel();
        require(call.inputs.size()+1==k.arity,"wrong TPC arity");
        const int rows=int(call.outputs.front().shape.height);
        call.params={k.tag,mode,rows,arg};
        call.grid=unsigned(rows)*(op==Op::bridge && mode<2 ? 2u : 1u);
    }
    void norm(Name x,Name w,Name y) {
        tpc(Op::aux,4,0,{x,w,"dummy","dummy","dummy"},y);
    }
    void bridge_norm(Name x,Name w,Name y) {
        tpc(Op::bridge,3,hop,{x,w,"dummy","dummy","dummy"},y);
    }
    void group(Call& call, const std::vector<View>& weights) {
        for (const auto& w:weights) call.inputs.push_back(get(w.name));
    }

    void preamble() {
        emit(Op::gather,{},{"ids","pos","tap0","tap1","tap2","tap3","final","anchor","mask",
                           "l36","l32","limit","ring","phase","dummy"});
        const std::string a="aux_hidden_fusion.";
        for (int i=0;i<4;++i) {
            auto j=std::to_string(i);
            norm("tap"+j,a+"aux_norms."+j+".weight","n"+j);
        }
        norm("final",a+"l40_norm.weight","nf");
        emit(Op::aux_mme,{"n0","n1","n2","n3","nf",a+"down.weight",a+"gate.weight"},{"aux_down","aux_gate"});
        tpc(Op::aux,0,256,{"aux_down","aux_gate",a+"gate.bias","dummy","dummy"},"aux_act");
        emit(Op::aux_reduce,{"aux_act",a+"up.weight"},{"aux_up"});
        tpc(Op::aux,1,0,{"final","aux_up","dummy","dummy","dummy"},"fused");
        const std::string c="mtp.0.ctx_slot_init.", f="mtp.0.mtp_fusion.";
        norm("anchor",c+"enorm.weight","n0");
        norm("fused",c+"hnorm.weight","n1");
        auto& ctx=emit(Op::context,{"n0","n1",c+"down.weight"},{"ctx"});
        for (int i=0;i<7;++i) ctx.inputs.push_back(get(c+"up."+std::to_string(i)+".weight"));
        norm("anchor",f+"enorm.weight","n0");
        norm("fused",f+"hnorm.weight","n1");
        emit(Op::fusion,{"n0","n1",f+"eh_proj.weight"},{"eh"});
        tpc(Op::aux,2,0,{"anchor","eh",f+"gate","dummy","dummy"},"slot0");
        tpc(Op::aux,3,0,{"anchor","slot0","mtp.0.slot_conv.slot_embed","ctx","mask"},"slots");
        tpc(Op::sparse_union,0,0,{"l36","l32","limit"},"union");
        emit(Op::expand,{"slots","pos"},{"streams0"});
    }
    void bridge() {
        hop=stage-1;
        const std::string b="selected_prefix_bridge.", i="."+std::to_string(hop)+".weight";
        const auto controls=b+"fp32_controls.";
        bridge_norm("state",b+"read_norms"+i,"read_norm");
        emit(Op::translate,{"state","read_norm",b+"read_gate"+i,b+"read_down"+i,b+"read_up"+i,
                            controls+"read_res_scales"},{"translated"});
        emit(Op::prefix_top16,{"translated",b+"core_ids"},{"prefix_top"});
        emit(Op::expectation,{"prefix_top","anchor",controls+"raw_inv_temp"},{"expected"});
        bridge_norm("state",b+"state_norms"+i,"state_norm");
        bridge_norm("expected",b+"emb_norms"+i,"emb_norm");
        emit(Op::qkv,{"state_norm","emb_norm",b+"spine_pfx_q.weight",b+"spine_pfx_k.weight",
                      b+"spine_pfx_v.weight"},{"q","k","v"});
        // Two heads per rank. The first mode ignores the prior message.
        Name msg=hop ? "msg1":"msg0";
        tpc(Op::bridge,hop,int(rank),{"q","k","v",hop ? "msg0":"msg1",controls+"rec_gate_biases"},msg);
        emit(Op::write_reduce,{msg,b+"write_projs"+i},{"write"});
        tpc(Op::bridge,2,hop,{"state","write",controls+"write_scales","dummy","dummy"},"updated");
        emit(Op::lift,{"streams1","state","updated","mix"},{"streams0"});
        hop=-1;
    }
    void layer() {
        const auto a="mtp."+std::to_string(stage)+".attn.swa_";
        emit(Op::decode_window,{"pos"},{"decoded"});
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        tpc(Op::swa,0,stage,{"fused",a+"in_norm.weight","dummy","dummy","dummy"},"swa_in");
#else
        tpc(Op::swa,0,stage,{"final",a+"in_norm.weight","dummy","dummy","dummy"},"swa_in");
#endif
        emit(Op::swa_mme_gather,{"swa_in",a+"wkv.weight"},{"swa_proj"});
        tpc(Op::swa,1,stage,{"swa_proj",a+"kv_norm.weight",a+"gate","decoded","phase"},"residual");
        emit(Op::ring_update,{"residual","pos"},{"ring"});
        auto& attn=emit(Op::mla,{"streams0","pos","union","ring"},{"streams1","state","mix"});
        group(attn,attention[stage]);
        if (stage) bridge();
        auto& ff=emit(Op::moe,{stage ? "streams0":"streams1"},{stage ? "streams1":"streams0"});
        group(ff,experts[stage]);
        // Streams after a hop and MoE are in bank 1. Rename for the next layer.
        if (stage) std::swap(views.at("streams0"),views.at("streams1"));
    }
    void readout() {
        const std::string b="selected_prefix_bridge.tail_";
        emit(Op::collapse,{"streams0"},{"collapsed"});
        norm("collapsed","mtp.2.norm.weight","exit");
        emit(Op::head_top1024,{"exit"},{"shortlist"});
        slot=0;
        emit(Op::first,{"shortlist"},{"tokens"});
        slot=-1;
        tpc(Op::bridge,3,0,{"exit",b+"h_norm.weight","dummy","dummy","dummy"},"tail_norm");
        emit(Op::tail_hidden,{"tail_norm",b+"gate_proj.weight",b+"up_proj.weight"},{"hgate","hup"});
        for (slot=1;slot<8;++slot) {
            emit(Op::predecessor,{"tokens","exit","hgate","hup",b+"embed_norm.weight",
                                  b+"gate_proj.weight",b+"up_proj.weight"},{"base","sgate","sup","egate","eup"});
            tpc(Op::tail,0,1280,{"sgate","egate","sup","eup"},"product");
            emit(Op::tail_reduce,{"product",b+"down_proj.weight"},{"down"});
            tpc(Op::tail,2,slot,{"base","down","selected_prefix_bridge.fp32_controls.tail_scales","dummy"},"corrected");
            emit(Op::rescore,{"corrected","shortlist"},{"tokens"});
        }
    }
public:
    Graph(std::vector<Quad>& program_, const Rank& r, unsigned id, const Scratch& p, unsigned c)
        : program(program_),rank(id),chats(c) {
        for (auto b:p.buffers) {
            b.shape.height=b.shape.height/p.capacity*c;
            views.emplace(b.name,View{b.name,r.arena+b.offset,b.shape});
        }
        std::unordered_map<Name,const sc::TocTensor*> table;
        std::vector<const sc::TocTensor*> sorted;
        for (auto& t:r.tensors) {
            require(table.emplace(t.name,&t).second,"duplicate "+t.name);
            sorted.push_back(&t);
        }
        std::sort(sorted.begin(),sorted.end(),[](auto a,auto b){return a->offset<b->offset;});
        Bytes end=0;
        for (auto t:sorted) {
            require(t->offset>=end && !(t->offset%256) && t->offset<=r.state->header.data_bytes &&
                    t->nbytes<=r.state->header.data_bytes-t->offset,"bad offset for "+t->name);
            end=t->offset+t->nbytes;
        }
        for_each_weight(id,[&](const std::string& key,const Spec& s,unsigned st) {
            auto it=table.find(key);
            require(it!=table.end(),"missing "+key);
            auto& t=*it->second;
            require((t.dtype==s.dtype || (s.dtype=="I8" && t.dtype=="U8")) && t.nbytes==s.size(),
                    "wrong dtype or length for "+key);
            View v{t.name,r.payload+t.offset,{s.width(),s.height(),s.element()},&t};
            views.emplace(t.name,v);
            if (s.group==Group::mla) attention[st].push_back(v);
            if (s.group==Group::moe) experts[st].push_back(v);
        });
        preamble();
        for (stage=0;stage<3;++stage) layer();
        stage=2;
        readout();
        require(pc==program.size() && used.size()==728 && used.size()==table.size(),"unused rank tensor or mismatched graph");
    }
};
} // namespace detail


// An owning private handle must include compressor, KV, history, taps and ring.
// The caller holds all slot locks through publish. No rejected state escapes.
struct Snapshot { virtual ~Snapshot() = default; };
using Handle = std::unique_ptr<Snapshot>;
struct TargetPort {
    virtual ~TargetPort() = default;
    virtual Handle snapshot(const Chat&, std::string&) = 0;
    virtual Handle fork(const Snapshot&, std::string&) = 0;
    virtual bool append_direct(Snapshot&, direct_chain::Row, Token& next,
                               std::vector<float>* logits, std::string&) = 0;
    virtual bool ready(const Snapshot&, const direct_chain::Result&, std::string&) = 0;
    virtual void publish(std::span<const Chat>, std::span<Handle>) noexcept = 0;
};
struct Result {
    Tokens drafts{};
    sv::Outcome outcome{};
    Logits logits;
};
struct Settings {
    Token vocab, mask, eos;
    unsigned block_rows, compression, capacity;
};
class DSpine2StageRunner {
    struct Verify {
        TargetPort& target;
        std::string& error;
        Token vocab;
        Logits* logits;
        std::optional<Handle> fork(const Handle& parent) {
            auto child=target.fork(*parent,error);
            if (!child) return std::nullopt;
            return std::optional<Handle>(std::move(child));
        }
        bool append_direct(Handle& view, direct_chain::Row row, Token& next) {
            auto* out=logits ? &(*logits)[row.node] : nullptr;
            if (!target.append_direct(*view,row,next,out,error)) return false;
            if (!row.terminal && (next<0 || next>=vocab || (out && out->size()!=size_t(vocab)))) {
                error="invalid direct target prediction or logits";
                return false;
            }
            return true;
        }
        bool ready(const Handle& view, const direct_chain::Result& path) {
            return target.ready(*view,path,error);
        }
    };
    Settings settings{};
    std::array<Rank,4> ranks{};
    Scratch arena;
    LaunchPort* backend{};
    std::array<std::vector<Quad>,17> graphs;
    bool compile(unsigned c, std::string& err) {
        if (!graphs[c].empty()) return true;
        std::vector<Quad> graph;
        try {
            for (unsigned i=0;i<4;++i) {
                detail::Graph build(graph,ranks[i],i,arena,c);
            }
        } catch (const std::exception& e) {
            err=e.what();
            return false;
        }
        for (const auto& quad:graph) {
            if (!backend->prepare(quad,err)) {
                if (auto k=quad[0].kernel()) err=std::string(k->symbol)+": "+err;
                else if (err.empty()) err="required Core graph unavailable";
                return false;
            }
        }
        graphs[c]=std::move(graph);
        return true;
    }
public:
    DSpine2StageRunner()=default;
    DSpine2StageRunner(const DSpine2StageRunner&)=delete;
    DSpine2StageRunner& operator=(const DSpine2StageRunner&)=delete;
    bool bound() const noexcept { return backend!=nullptr; }
    const Scratch& scratch() const noexcept { return arena; }

    // One runner per serialized TP group. The loader and port outlive the runner.
    [[nodiscard]] bool bind(const std::array<Rank,4>& loaded, Settings cfg, LaunchPort& port, std::string& err) {
        backend=nullptr;
        for (auto& graph:graphs) graph.clear();
        err.clear();
        try {
            detail::require(loaded[0].state && loaded[0].state->config.enabled,"sidecar disabled");
            detail::require(cfg.vocab>0 && cfg.vocab%4==0 && cfg.mask>=0 && cfg.mask<cfg.vocab &&
                            cfg.eos>=-1 && cfg.eos<cfg.vocab && cfg.block_rows && cfg.compression,
                            "invalid target settings");
            arena=Scratch::plan(cfg.capacity);
            for (unsigned i=0;i<4;++i) detail::validate(loaded[i],i,arena,port.additional_bytes());
        } catch (const std::exception& e) {
            err=e.what();
            return false;
        }
        ranks=loaded;
        settings=cfg;
        backend=&port;
        if (!compile(cfg.capacity,err)) {
            backend=nullptr;
            return false;
        }
        return true;
    }

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#include "dspine2_propose.inc"
    [[nodiscard]] bool step(std::span<const Chat> chats, TargetPort& target, std::vector<Result>& results,
                            std::string& err, bool want_logits=false) {
        results.clear();
        std::vector<Tokens> proposals;
        if (!propose(chats,proposals,err)) return false;
        const unsigned c=unsigned(chats.size());
#else
    [[nodiscard]] bool step(std::span<const Chat> chats, TargetPort& target, std::vector<Result>& results,
                            std::string& err, bool want_logits=false) {
        results.clear();
        err.clear();
        if (!backend) return (err="sidecar not bound",false);
        if (chats.empty() || chats.size()>settings.capacity) return (err="invalid batch size",false);
        const unsigned c=unsigned(chats.size());
        for (unsigned i=0;i<c;++i) {
            const auto& x=chats[i];
            if (x.position<0 || x.position>INT32_MAX-8 || x.anchor<0 || x.anchor>=settings.vocab ||
                x.anchor==settings.eos) return (err="invalid anchor or position",false);
            for (unsigned j=0;j<i;++j)
                if (chats[j].slot==x.slot) return (err="duplicate live slot",false);
        }
        if (!compile(c,err)) return false;
        std::vector<Tokens> proposals(c);
        for (auto& y:proposals) y.fill(-1);
        {
            BatchViews frozen{};
            struct Lease {
                LaunchPort& port;
                ~Lease() { port.release(); }
            } lease{*backend};
            if (!backend->pin(chats,settings.mask,frozen,err)) return false;
            for (const auto& f:frozen)
                if (!f.complete()) return (err="missing frozen target views",false);
            for (const auto& q:graphs[c])
                if (!backend->launch(q,frozen,err)) {
                    if (err.empty()) err="sidecar dispatch failed";
                    return false;
                }
            std::array<View,4> outputs;
            for (unsigned i=0;i<4;++i) outputs[i]=graphs[c].back()[i].outputs.at(0);
            if (!backend->collect(outputs,proposals,err)) return false;
        }
        for (const auto& y:proposals)
            for (auto id:y) if (id<0 || id>=settings.vocab) return (err="invalid draft token",false);
#endif
        std::vector<Handle> winners(c);
        std::vector<Result> pending(c);
        for (unsigned i=0;i<c;++i) {
            const Chat& x=chats[i];
            auto& r=pending[i];
            r.drafts=proposals[i];
            winners[i]=target.snapshot(x,err);
            if (!winners[i]) return (err=err.empty() ? "snapshot failed" : err,false);
            if (want_logits) r.logits.resize(9);
            Verify port{target,err,settings.vocab,want_logits ? &r.logits : nullptr};
            auto options=sv::chain_options(x.position,settings.block_rows,settings.compression,settings.eos);
            r.outcome=sv::verify_sidecar_chain(ranks[0].state->config,{x.anchor,r.drafts,settings.vocab},
                                               options,winners[i],port);
            if (r.outcome.status!=direct_chain::Status::committed) {
                if (err.empty()) err="sidecar verification aborted at slot "+std::to_string(x.slot);
                return false;
            }
        }
        target.publish(chats,winners);
        results.swap(pending);
        return true;
    }
};
struct Session {
    DSpine2StageRunner& runner;
    TargetPort& target;
};
} // namespace banz::core::drafts::spine


// Optional direct transport. Use the group's already-open devices and streams.
// The Core port implements the existing graph calls and the pin/collect fences.
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1 && \
    __has_include(<banz/hw_direct_scal.hpp>) && __has_include(<banz/tpc_elf.hpp>)
#include <banz/hw_direct_scal.hpp>
#include <banz/tpc_elf.hpp>

namespace banz::core::drafts::spine {
enum class TpcGrid { logical, vector24 };
class DirectLaunchPort final : public LaunchPort {
    static constexpr size_t stride=65536;
    LaunchPort& core;
    std::array<ge::DirectScalCard*,4> cards;
    std::filesystem::path directory;
    TpcGrid grid;
    std::array<ge::HbmAlloc,4> code{};
    std::array<bool,std::size(kernels)> installed{};
    bool install(const Kernel& kernel, std::string& err) {
        size_t id=size_t(&kernel-kernels);
        if (installed[id]) return true;
        const std::string name(kernel.symbol);
        auto image=ge::load_tpc_elf_text((directory/(name+".o")).string(),name,true);
        if (!image || !image->raw_size || image->raw_size>=stride || !image->has_metadata ||
            image->text_bytes.size()!=((image->raw_size+255u)&~size_t(255)) ||
            image->special_function_used || image->rodata_size || image->small_vlm)
            return (err="missing or unsupported ELF "+name,false);
        for (size_t i=0;i<4;++i) {
            if (!cards[i] || !cards[i]->is_open()) return (err="rank device unavailable",false);
            auto& dev=*cards[i];
            for (size_t j=0;j<i;++j)
                if (cards[j]->module_id()==dev.module_id()) return (err="duplicate TP device",false);
            if (!dev.scratch_host_ptr() || !dev.scratch_dev_va() || !dev.scratch_bytes())
                return (err="rank DMA staging unavailable",false);
            if (!code[i].valid()) code[i]=dev.alloc_hbm(code_bytes,&err);
            if (!code[i].valid() || code[i].bytes<code_bytes) return (err="TPC code allocation failed",false);
            for (size_t off=0;off<image->text_bytes.size();) {
                auto n=std::min<size_t>(dev.scratch_bytes(),image->text_bytes.size()-off);
                std::memcpy(dev.scratch_host_ptr(),image->text_bytes.data()+off,n);
                if (!dev.memcpy_h2d(code[i].dev_va+id*stride+off,dev.scratch_dev_va(),n,nullptr,&err)) return false;
                off+=n;
            }
        }
        installed[id]=true;
        return true;
    }
public:
    static constexpr Bytes code_bytes=std::size(kernels)*stride;
    DirectLaunchPort(LaunchPort& graphs,std::array<ge::DirectScalCard*,4> ranks,std::filesystem::path objects,TpcGrid layout)
        : core(graphs),cards(ranks),directory(std::move(objects)),grid(layout) {}
    DirectLaunchPort(const DirectLaunchPort&)=delete;
    DirectLaunchPort& operator=(const DirectLaunchPort&)=delete;
    ~DirectLaunchPort() override {
        for (unsigned i=0;i<4;++i) if (code[i].valid()) cards[i]->free_hbm(code[i]);
    }
    Bytes additional_bytes() const noexcept override {
        const auto n=core.additional_bytes();
        return n>UINT64_MAX-code_bytes ? UINT64_MAX : n+code_bytes;
    }
    bool prepare(const Quad& q,std::string& err) override {
        if (auto* k=q.front().kernel()) return install(*k,err);
        return core.prepare(q,err);
    }
    bool pin(std::span<const Chat> c,Token m,BatchViews& v,std::string& e) override { return core.pin(c,m,v,e); }
    bool launch(const Quad& q,const BatchViews& frozen,std::string& err) override {
        auto* k=q.front().kernel();
        if (!k) return core.launch(q,frozen,err);
        const size_t id=size_t(k-kernels);
        if (!installed[id]) return (err="unprepared TPC image",false);
        for (const auto& a:q) {
            ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va=code[a.rank].dev_va+id*stride;
            p.grid_size[0]=grid==TpcGrid::vector24 ? 24u : a.grid;
            p.box_size[0]=1;
            p.srfs={unsigned(a.params.magic),unsigned(a.params.mode),unsigned(a.params.rows),unsigned(a.params.arg)};
            auto tensor=[&](const View& v) {
                auto type=a.op==Op::sparse_union ? ge::kTpcDtInt32 :
                          v.shape.element_bytes==4 ? ge::kTpcDtFp32 : ge::kTpcDtBf16;
                p.tensors.push_back(ge::make_tpc_tensor_2d(v.address,type,v.shape.width,v.shape.height));
            };
            for (const auto& v:a.inputs) tensor(v);
            tensor(a.outputs.front());
            if (!cards[a.rank]->launch_tpc_sync(p,nullptr,&err)) return false;
        }
        return true;
    }
    bool collect(const std::array<View,4>& v,std::span<Tokens> y,std::string& e) override {
        return core.collect(v,y,e);
    }
    void release() noexcept override { core.release(); }
};
} // namespace banz::core::drafts::spine
#endif

