// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/block_drafter_rank.hpp"

#include "banz/rope_table.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <utility>

namespace banz::core::decoder {
namespace {

using binders::tensor_1d;
using binders::tensor_2d;
using binders::tensor_2d_strided;
using binders::TensorTable;

constexpr uint32_t kHead = 128u, kShardMost = 65536u, kKeep = 16u;  // a head's values; the top 16 kernel's shard and list
constexpr uint32_t kIdPitch = 64u, kScorePitch = 128u;              // a shard's list in a 256 byte line of its own
constexpr uint32_t kSkipAnchor = 2u;                                // the walk's flag: rows start with the anchor's

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "block drafter: " + why;
    return false;
}

uint64_t lined(uint64_t bytes) noexcept { return (bytes + 255u) / 256u * 256u; }
uint32_t shards_of(uint32_t words) noexcept { return std::max(1u, (words + kShardMost - 1u) / kShardMost); }
uint32_t shard_words(uint32_t words) noexcept { return (words / 128u + shards_of(words) - 1u) / shards_of(words) * 128u; }

std::string layer_name(uint32_t layer) { return "layers." + std::to_string(layer) + "."; }

}  // namespace

bool LaunchList::run(ge::MmeDescriptorCache& mme, LaunchPort& port, std::string* err, const ReplaceLaunch& replace) const {
    for (const One& l : all) {
        std::string why;
        bool        done = false;
        if (!l.mme && replace && !replace(l.tpc, done, &why)) return fail(err, l.what + ": " + why);
        if (done) continue;
        if (l.mme) {
            const auto tmpl = mme.lookup_or_synthesize(l.shape, true);
            if (!tmpl.has_value()) return fail(err, l.what + ": no MME descriptor");
            if (!port.launch_mme_sync(*tmpl, l.a, l.b, l.c, nullptr, &why)) return fail(err, l.what + ": " + why);
        } else if (!port.launch_tpc_sync(l.tpc, nullptr, &why)) {
            return fail(err, l.what + ": " + why);
        }
    }
    return true;
}

// Writes the launches of one shape. The first that does not bind keeps its reason in `error` and ends the list.
class BlockLauncher {
public:
    explicit BlockLauncher(const BlockDrafterRank& r) : r_(r), d_(r.d_), h_(r.hidden_) {}

    std::string error;
    LaunchList  list;

    void tap(uint32_t place, uint64_t stream_va, uint32_t rows) {
        const uint32_t wide = h_ * static_cast<uint32_t>(d_.target_layer_ids.size());
        copy_rows("tap", tensor_2d(stream_va, ge::kTpcDtBf16, h_, rows), at("iota"),
                  tensor_2d_strided(at("tap") + uint64_t(place) * h_ * 2u, ge::kTpcDtBf16, h_, rows, wide), rows);
    }

    void follow(uint32_t rows) {
        const auto p = r_.places(rows, 0u);
        rows_        = rows;
        quant("tap", h_ * static_cast<uint32_t>(d_.target_layer_ids.size()));
        product("fc.weight", h_ * static_cast<uint32_t>(d_.target_layer_ids.size()), h_, "y");
        norm("hidden_norm.weight", "y", "h", h_, 1u);
        quant("h", h_);
        for (uint32_t l = 0u; l < d_.num_layers; ++l) keys(l, p);
    }

    void draft(uint32_t seats, uint32_t depth) {
        const auto p = r_.places(seats * d_.block_size, seats);
        rows_        = seats * d_.block_size;
        copy_rows("block", tensor_2d(r_.host_.embed_va, ge::kTpcDtBf16, h_, r_.host_.spec->vocab_size), p.tokens,
                  tensor_2d(at("x"), ge::kTpcDtBf16, h_, rows_), rows_);
        for (uint32_t l = 0u; l < d_.num_layers; ++l) {
            const std::string n = layer_name(l);
            l == 0u ? norm(n + "input_layernorm.weight", "x", "h", h_, 1u) : add_norm(n + "input_layernorm.weight");
            half(n + "attention_conv", [&] { attention(l, p); });
            add_norm(n + "post_attention_layernorm.weight");
            half(n + "mlp_conv", [&] { ffn(n + "mlp"); });
        }
        add_norm("norm.weight");
        pick(seats, depth, p);
    }

private:
    uint64_t at(const char* name) const { return r_.buffers_.at(name); }
    uint64_t weight(const std::string& key) const { return r_.weights_.vas.at(key); }

    binders::KernelImage image(const std::string& kernel) {
        const ge::TpcKernelSlot* slot = r_.host_.kernels->find(kernel);
        if (slot != nullptr && slot->loaded) return {slot->hbm_va, slot->code_hash, slot->image.small_vlm};
        if (error.empty()) error = "no built kernel " + kernel;
        return {};
    }
    void keep(const std::string& what, bool ok, ge::TpcLaunchParams&& p, const std::string& why) {
        if (!ok && error.empty()) error = what + ": " + why;
        LaunchList::One one;
        one.tpc  = std::move(p);
        one.what = what;
        list.all.push_back(std::move(one));
    }
    // A launch by the op rules the row decoder's own launches take.
    void op(const std::string& what, const char* kernel, ge::LayerOpPayload payload, uint32_t rows, const TensorTable& t) {
        ge::LayerOpNode node;
        node.name    = what;
        node.payload = std::move(payload);
        binders::OpBindInput in;
        in.node    = &node;
        in.kernel  = kernel;
        in.rows    = rows;
        in.hidden  = h_;
        in.tensors = &t;
        ge::TpcLaunchParams p{};
        std::string         why;
        const bool          ok = binders::bind_op(in, image(kernel), p, &why);
        keep(what, ok, std::move(p), why);
    }
    void named(const std::string& what, const char* kernel, const binders::ArgTable& args) {
        ge::TpcLaunchParams p{};
        std::string         why;
        const bool          ok = binders::bind_named(kernel, args, image(kernel), p, &why);
        keep(what, ok, std::move(p), why);
    }

    void copy_rows(const std::string& what, const binders::TensorArg& from, uint64_t ids, const binders::TensorArg& to, uint32_t rows) {
        ge::OpEmbedPayload e;
        e.vocab_size  = from.size[1];
        e.hidden_size = h_;
        TensorTable t;
        t.view("emb_table", from).va("token_ids", ids).view("out", to);
        op(what, "embedding_lookup_bf16", e, rows, t);
    }

    static ge::OpNormPayload norm_of(uint32_t width, uint32_t per_row, double eps) {
        ge::OpNormPayload n;
        n.hidden_size    = width;
        n.eps            = static_cast<float>(eps);
        n.rows_per_token = per_row;
        return n;
    }
    void norm(const std::string& gamma, const char* from, const char* to, uint32_t width, uint32_t per_row) {
        TensorTable t;
        t.va("x", at(from)).va("gamma", weight(gamma)).va("norm_out", at(to));
        op(gamma, "rms_norm_bf16", norm_of(width, per_row, d_.norm_eps), rows_, t);
    }
    // The block's rows plus the part "z", and their norm into "h".
    void add_norm(const std::string& gamma) {
        TensorTable t;
        t.va("x", at("z")).va("residual", at("x")).va("residual_out", at("x")).va("gamma", weight(gamma)).va("norm_out", at("h"));
        op(gamma, "residual_add_rms_norm_bf16", norm_of(h_, 1u, d_.norm_eps), rows_, t);
    }

    // The rows `from` (`width` values each; packed gate and up halves for SwiGLU) as FP8 rows, what product() reads.
    void quant(const char* from, uint32_t width, uint32_t mode = ge::kRowQuantPlain) {
        ge::OpActQuantPayload q;
        q.width = width;
        q.mode  = mode;
        TensorTable t;
        t.va("t_in", at(from)).va("t_weight", at(from)).va("t_out_f8", at("f8")).va("t_scales", at("sc"));
        op(std::string(from) + " to FP8", ge::kRowQuantKernel, q, rows_, t);
    }
    // to[rows, n] = FP8 rows x weight^T, both scales put back, BF16.
    void product(const std::string& name, uint32_t k, uint32_t n, const char* to) {
        product_at(name, weight(name), weight(name + "|scales"), k, n, to);
    }
    void product_at(const std::string& what, uint64_t values, uint64_t scales, uint32_t k, uint32_t n, const char* to) {
        LaunchList::One one;
        one.mme   = true;
        one.shape = {rows_, k, n, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::FP32};
        one.a     = at("f8");
        one.b     = values;
        one.c     = at("wide");
        one.what  = what;
        list.all.push_back(std::move(one));
        ge::OpActQuantPayload q;
        q.width = n;
        q.block = kKvBlockRows;
        TensorTable t;
        t.va("in", at("wide")).va("weight_scales", scales).va("row_scales", at("sc")).va("out", at(to));
        op(what + " scales", ge::kBlockScaleKernel, q, rows_, t);
    }

    void turn(const char* rows, uint32_t heads, uint64_t positions) {
        ge::OpRopePayload rp;
        rp.heads_local = heads;
        rp.head_dim = rp.rope_dim = kHead;
        const auto  view = binders::tensor_4d(at(rows), ge::kTpcDtBf16, kHead, heads, 1u, rows_);
        TensorTable t;
        t.view("input", view).view("output", view).va("positions", positions);
        t.view("table", tensor_2d(r_.rope_va_, ge::kTpcDtFp32, kHead, r_.kv_.full_rows));
        op(std::string(rows) + " rope", ge::kRopeTailKernel, rp, rows_, t);
    }
    binders::TensorArg pages(uint32_t layer, bool values) const {
        const KvLayer& l = r_.kv_.layers[layer];
        return page_view(r_.kv_, true, r_.kv_va_ + (values ? l.v_offset : l.k_offset));
    }
    void write(uint32_t layer, bool values, uint64_t where) {
        ge::OpKvWritePayload w;
        w.kernel_name = ge::kRingWriteKernel;
        w.width       = kHead;
        TensorTable t;
        t.va("src", at(values ? "v" : "k")).va("at", where).view("dst", pages(layer, values));
        op(values ? "write values" : "write keys", ge::kRingWriteKernel, w, rows_ * d_.num_key_value_heads, t);
    }
    // Keys and values of the FP8 rows into the layer's rings.
    void keys(uint32_t layer, const BlockDrafterRank::Places& p) {
        const std::string n = layer_name(layer) + "self_attn.";
        product(n + "k_proj.weight", h_, d_.num_key_value_heads * kHead, "k");
        product(n + "v_proj.weight", h_, d_.num_key_value_heads * kHead, "v");
        norm(n + "k_norm.weight", "k", "k", kHead, d_.num_key_value_heads);
        turn("k", d_.num_key_value_heads, p.positions);
        write(layer, false, p.pages);
        write(layer, true, p.pages);
    }

    void attention(uint32_t layer, const BlockDrafterRank::Places& p) {
        const std::string n = layer_name(layer) + "self_attn.";
        product(n + "q_proj.weight", h_, d_.num_attention_heads * kHead, "q");
        keys(layer, p);
        norm(n + "q_norm.weight", "q", "q", kHead, d_.num_attention_heads);
        turn("q", d_.num_attention_heads, p.positions);
        for (const bool merge : {false, true}) ring_pass(layer, p, merge);
        quant("o", d_.num_attention_heads * kHead);
        product(n + "o_proj.weight", d_.num_attention_heads * kHead, h_, "y");
    }
    void ring_pass(uint32_t layer, const BlockDrafterRank::Places& p, bool merge) {
        ge::OpAttentionPayload a;
        a.num_q_heads_local  = d_.num_attention_heads;
        a.num_kv_heads_local = d_.num_key_value_heads;
        a.head_dim           = kHead;
        a.sliding_window     = d_.sliding_window_size;
        a.merge              = merge;
        TensorTable t;
        t.va("q", at("q")).va("meta", p.meta).va("part", at("part")).va("stat", at("stat")).va("out", at("o"));
        t.view("k", pages(layer, false)).view("v", pages(layer, true));
        t.view("table", tensor_2d(p.tables, ge::kTpcDtInt32, r_.kv_.table_entries(), rows_));
        t.i32("ring", static_cast<int32_t>(r_.kv_.ring_rows(true) / kKvBlockRows));
        t.i32("splits", static_cast<int32_t>(ring_splits(r_.kv_, true, d_.num_attention_heads, rows_)));
        op(merge ? "attention, joined" : "attention", ge::kRingAttnKernel, a, rows_, t);
    }

    void ffn(const std::string& n) {
        product(n, h_, 2u * d_.dense_intermediate_size, "gu");
        quant("gu", d_.dense_intermediate_size, ge::kRowQuantSwiglu);
        product(n + ".down_proj.weight", d_.dense_intermediate_size, h_, "y");
    }
    // "h" through the convolution, `inner` (FP8 rows in, "y" out) and the convolution's other side into "z".
    template <typename Inner>
    void half(const std::string& conv, const Inner& inner) {
        quant("h", h_);
        product(conv + ".kernel_projection.weight", h_, h_ / 4u, "delta");
        convolve(conv, "h", 0, "z");
        quant("z", h_);
        inner();
        convolve(conv, "y", 1, "z");
    }
    void convolve(const std::string& conv, const char* from, int32_t side, const char* to) {
        binders::ArgTable a;
        a.tensor("t0", tensor_2d(at(from), ge::kTpcDtBf16, h_, rows_));
        a.tensor("t1", tensor_2d(at("delta"), ge::kTpcDtBf16, h_ / 4u, rows_));
        a.tensor("t2", tensor_2d(weight(conv + ".base_kernel"), ge::kTpcDtBf16, h_, 4u));
        a.tensor("t3", tensor_1d(at("iota"), ge::kTpcDtInt32, 1u));  // not read
        a.tensor("out", tensor_2d(at(to), ge::kTpcDtBf16, h_, rows_));
        a.i32("mode", 0).i32("param0", side).i32("param1", static_cast<int32_t>(d_.block_size));
        a.space(binders::space3({h_ / 128u, rows_, 1u}, {h_ / 128u, (rows_ + 23u) / 24u, 1u}));
        named(conv, "dflash2_conv_bf16", a);
    }

    // The normed rows of the anchor and the first `depth` drafts of each seat, their best tokens and the walk.
    void pick(uint32_t seats, uint32_t depth, const BlockDrafterRank::Places& p) {
        const uint32_t words = r_.host_.head_words, block = depth + 1u, shards = shards_of(words);
        const char*    rows  = "h";
        if (block < d_.block_size) {
            copy_rows("asked rows", tensor_2d(at("h"), ge::kTpcDtBf16, h_, rows_), p.anchors + lined(uint64_t(seats) * 4u),
                      tensor_2d(at("z"), ge::kTpcDtBf16, h_, seats * block), seats * block);
            rows = "z";
        }
        rows_ = seats * block;
        quant(rows, h_);
        product("candidate_selector.hidden_projection.weight", h_, d_.selector_rank, "pair");
        product_at("head", r_.host_.head_va, r_.host_.head_scales_va, h_, words, "logits");
        const auto ids    = tensor_2d_strided(at("ids"), ge::kTpcDtInt32, kKeep, rows_ * shards, kIdPitch);
        const auto scores = tensor_2d_strided(at("scores"), ge::kTpcDtBf16, kKeep, rows_ * shards, kScorePitch);
        binders::ArgTable a;
        a.tensor("logits", tensor_2d(at("logits"), ge::kTpcDtBf16, words, rows_)).tensor("out_ids", ids).tensor("out_scs", scores);
        a.i32("splits", int32_t(shards)).i32("chunk", int32_t(shard_words(words))).i32("vocab", int32_t(words));
        a.i32("k_out", int32_t(kKeep)).i32("rows", int32_t(rows_));
        a.space(binders::space3({shards, rows_, 1u}));
        named("best tokens", ge::kShardBestKernel, a);
        walk(seats, block, ids, scores, p);
    }
    void walk(uint32_t seats, uint32_t block, const binders::TensorArg& ids, const binders::TensorArg& scores,
              const BlockDrafterRank::Places& p) {
        const uint32_t vocab = r_.host_.spec->vocab_size, rank = d_.selector_rank, words = r_.host_.head_words;
        const auto     none  = tensor_1d(at("iota"), ge::kTpcDtInt32, 1u);  // not read
        const auto     table = [&](const char* name) {
            return tensor_2d(weight(std::string("candidate_selector.") + name), ge::kTpcDtBf16, rank, vocab);
        };
        binders::ArgTable a;
        a.tensor("split_ids", ids).tensor("split_scs", scores).tensor("x_scales", none).tensor("out_scs", none);
        a.tensor("opt_merged_ids", none).tensor("out_ids", tensor_2d(at("drafts"), ge::kTpcDtInt32, block, seats));
        a.tensor("bonus_ids", tensor_1d(p.anchors, ge::kTpcDtInt32, seats));
        a.tensor("hproj", tensor_2d(at("pair"), ge::kTpcDtBf16, rank, rows_));
        a.tensor("pred_emb", table("predecessor_codebook")).tensor("succ_emb", table("successor_codebook"));
        a.i32("mode", 1).i32("splits", int32_t(shards_of(words))).i32("shard_chunk_128", int32_t(shard_words(words)));
        a.i32("active_vocab", int32_t(vocab)).i32("k_per_shard", int32_t(kKeep)).i32("k_out", int32_t(kKeep));
        a.i32("m_or_blk", int32_t(block)).i32("flags", int32_t(kSkipAnchor)).f32("w_scale", 1.0f);
        a.space(binders::space3({seats, 1u, 1u}));
        named("walk", ge::kPairWalkKernel, a);
    }

    const BlockDrafterRank&     r_;
    const ge::BlockDrafterSpec& d_;
    uint32_t                    h_, rows_ = 0u;
};

// ------------------------------------------------------------------------------------------------ start

bool BlockDrafterRank::compile(const DrafterHost& host, std::string* err) {
    host_                 = host;
    d_                    = host.spec->decode_loop.speculation.block_drafter;
    hidden_               = host.spec->hidden_size;
    tree_card_            = spec_tree::spec_tree_oncard_from_env();
    const std::string why = ge::block_drafter_refusal(*host.spec);
    if (!d_.enabled()) return fail(err, "the spec has none");
    if (!why.empty()) return fail(err, why);
    // BANZ_CORE_DSPINE2=1 (dspine2_sidecar.hpp): the sidecar replaces the built-in drafter; two drafters never load together.
    if (drafts::sidecar::DSpine2Config::from_env().enabled) {
        return fail(err, std::string(drafts::sidecar::kSwitch) + "=1 loads a block draft sidecar; this drafter would load beside it");
    }
    const uint32_t rows = std::max(host.max_rows, host.slots * d_.block_size);
    kv_.head_dim        = kHead;
    kv_.heads           = d_.num_key_value_heads;
    kv_.slots           = host.slots;
    kv_.full_rows       = (host.context + d_.block_size + kKvBlockRows - 1u) / kKvBlockRows * kKvBlockRows;
    kv_.window_rows     = window_ring_rows(d_.sliding_window_size, rows, host.keep_rows, kv_.spare_rows);
    for (uint32_t l = 0u; l < d_.num_layers; ++l) {
        const uint64_t ring = kv_.pages(true) * kKvPageBytes;
        kv_.layers.push_back({l, true, kv_.bytes, kv_.bytes + ring});
        kv_.bytes += 2u * ring;
    }
    return true;
}

// Every stored tensor by its own name; an FP8 matrix's scales under "<name>|scales". Gate and up are one matrix. The
// drafter's rope turns the halves of a head: what makes queries and keys, their norms' weights too, is laid out in the
// pairs the rope kernel turns (decoder_weights.hpp).
bool BlockDrafterRank::weight_list(std::vector<BuiltWeight>& out) const {
    const uint32_t h = hidden_, q = d_.num_attention_heads * kHead, kv = d_.num_key_value_heads * kHead, f = d_.dense_intermediate_size;
    const uint32_t vocab = host_.spec->vocab_size;
    const auto     table = [&out](const std::string& n, uint64_t rows, uint64_t cols) {
        out.push_back({n, rows, cols, {{n, 0u, rows, 0u, cols}}, Stored::Bf16});
    };
    const auto matrix = [&out](const std::string& key, uint64_t rows, uint64_t cols, std::vector<WeightPart> parts) {
        if (parts.empty()) parts = {{key, 0u, rows, 0u, cols}};
        out.push_back({key, rows, cols, parts, Stored::Fp8});
        out.push_back({key + "|scales", rows / kKvBlockRows, 1u, parts, Stored::Fp32});
    };
    matrix("fc.weight", h, uint64_t(h) * d_.target_layer_ids.size(), {});
    matrix("candidate_selector.hidden_projection.weight", d_.selector_rank, h, {});
    for (const char* n : {"hidden_norm.weight", "norm.weight"}) table(n, 1u, h);
    for (const char* n : {"predecessor_codebook", "successor_codebook"}) table(std::string("candidate_selector.") + n, vocab, d_.selector_rank);
    for (uint32_t l = 0u; l < d_.num_layers; ++l) {
        const std::string n = layer_name(l), a = n + "self_attn.", m = n + "mlp";
        for (const char* w : {"input_layernorm.weight", "post_attention_layernorm.weight"}) table(n + w, 1u, h);
        for (const char* w : {"q_norm.weight", "k_norm.weight"}) out.push_back({a + w, 1u, kHead, {{a + w, 0u, 1u, 0u, kHead, false, true}}, Stored::Bf16});
        for (const char* c : {"attention_conv", "mlp_conv"}) {
            table(n + c + ".base_kernel", 4u, h);
            matrix(n + c + ".kernel_projection.weight", h / 4u, h, {});
        }
        matrix(a + "q_proj.weight", q, h, {{a + "q_proj.weight", 0u, q, 0u, h, true}});
        matrix(a + "k_proj.weight", kv, h, {{a + "k_proj.weight", 0u, kv, 0u, h, true}});
        matrix(a + "v_proj.weight", kv, h, {});
        matrix(a + "o_proj.weight", h, q, {});
        matrix(m, 2u * f, h, {{m + ".gate_proj.weight", 0u, f, 0u, h}, {m + ".up_proj.weight", 0u, f, 0u, h}});
        matrix(m + ".down_proj.weight", h, f, {});
    }
    return true;
}

// One set of buffers for every shape: a step and a draft never run at once.
bool BlockDrafterRank::place_buffers(std::string* err) {
    const uint64_t block = uint64_t(host_.slots) * d_.block_size, rows = std::max<uint64_t>(host_.max_rows, block);
    const uint64_t h = hidden_, q = d_.num_attention_heads * kHead, kv = d_.num_key_value_heads * kHead, f = d_.dense_intermediate_size;
    const uint64_t taps = h * d_.target_layer_ids.size(), words = host_.head_words, lists = block * shards_of(host_.head_words);
    uint64_t       parts = 0u;  // rows x splits of the largest attention
    for (uint32_t s = 1u; s <= host_.slots; ++s) {
        const uint32_t n = s * d_.block_size;
        parts            = std::max<uint64_t>(parts, uint64_t(n) * ring_splits(kv_, true, d_.num_attention_heads, n));
    }
    std::vector<std::pair<const char*, uint64_t>> sizes{
        {"iota", rows * 4u}, {"tap", host_.max_rows * taps * 2u}, {"x", rows * h * 2u}, {"h", rows * h * 2u}, {"y", rows * h * 2u},
        {"z", rows * h * 2u}, {"q", block * q * 2u}, {"k", rows * kv * 2u}, {"v", rows * kv * 2u}, {"o", block * q * 2u},
        {"part", parts * q * 4u}, {"stat", parts * q}, {"delta", block * h / 2u}, {"gu", block * f * 4u}, {"sc", rows * 4u},
        {"f8", std::max({rows * h, host_.max_rows * taps, block * q, block * f})},
        {"wide", 4u * std::max({rows * std::max(h, kv), block * std::max({q, 2u * f, words})})}, {"logits", block * words * 2u},
        {"pair", block * d_.selector_rank * 2u}, {"ids", lists * kIdPitch * 4u}, {"scores", lists * kScorePitch * 2u},
        {"drafts", block * 4u}};
    if (tree_card_) {  // a packet in and a result out a chat, for the on-card tree verify
        sizes.emplace_back("tree_packets", uint64_t(host_.slots) * sizeof(spec_tree::wire::Packet));
        sizes.emplace_back("tree_results", uint64_t(host_.slots) * sizeof(spec_tree::wire::Result));
    }
    for (const auto& s : sizes) buffer_bytes_ += lined(s.second);
    uint64_t va = 0u;
    if (!ops_.alloc(buffer_bytes_, va, err)) return false;
    for (const auto& [name, bytes] : sizes) buffers_[name] = std::exchange(va, va + lined(bytes));
    std::vector<int32_t> iota(rows);
    std::iota(iota.begin(), iota.end(), 0);
    std::vector<uint8_t> raw(rows * 4u);
    std::memcpy(raw.data(), iota.data(), raw.size());
    return put(buffers_["iota"], raw, err);
}

bool BlockDrafterRank::place_tables(std::string* err) {
    ge::RopeTableKey key;
    key.theta      = d_.rope_theta;
    key.rotary_dim = kHead;
    rope::Table table;
    if (!rope::build_table(key, kv_.full_rows, table, err)) return false;
    std::vector<uint8_t> raw(table.values.size() * sizeof(float));
    std::memcpy(raw.data(), table.values.data(), raw.size());
    const uint32_t rows = std::max(host_.max_rows, host_.slots * d_.block_size);
    return ops_.alloc(raw.size(), rope_va_, err) && put(rope_va_, raw, err) &&
           ops_.alloc(places(rows, host_.slots).end, inputs_va_, err) && ops_.alloc(kv_.bytes, kv_va_, err);
}

bool BlockDrafterRank::load(const TensorSource& source, weights::DmaOps ops, uint32_t threads, std::string* err) {
    if (!d_.enabled() || kv_va_ != 0u) return fail(err, "load runs once, after compile");
    ops_ = std::move(ops);
    std::vector<BuiltWeight> list;
    return weight_list(list) && upload_weights(list, source, ops_, threads, weights_, err) && place_buffers(err) && place_tables(err);
}

uint64_t BlockDrafterRank::buffer(const std::string& name) const {
    const auto it = buffers_.find(name);
    return it == buffers_.end() ? 0u : it->second;
}

// ------------------------------------------------------------------------------------------------ a step's rows

BlockDrafterRank::Places BlockDrafterRank::places(uint32_t rows, uint32_t seats) const noexcept {
    Places p;
    p.positions = inputs_va_;
    p.pages     = p.positions + lined(uint64_t(rows) * 4u);
    p.tables    = p.pages + lined(uint64_t(rows) * kv_.heads * 8u);
    p.meta      = p.tables + lined(uint64_t(rows) * kv_.table_entries() * 4u);
    p.tokens    = p.meta + lined(uint64_t(rows) * 16u);
    p.anchors   = p.tokens + lined(uint64_t(rows) * 4u);
    p.end       = p.anchors + lined(uint64_t(seats) * 4u) + lined(uint64_t(rows) * 4u);  // then the rows of the head
    return p;
}

bool BlockDrafterRank::put(uint64_t va, const std::vector<uint8_t>& bytes, std::string* err) {
    for (uint64_t off = 0u; off < bytes.size(); off += ops_.chunk_bytes) {
        const uint64_t n      = std::min<uint64_t>(ops_.chunk_bytes, bytes.size() - off);
        uint64_t       ticket = 0u;
        std::memcpy(ops_.staging(0u), bytes.data() + off, n);
        if (!ops_.submit_h2d(0u, va + off, n, ticket, err) || !ops_.wait(ticket, err)) return false;
    }
    return true;
}

namespace {
void lay(std::vector<uint8_t>& to, uint64_t offset, const std::vector<int32_t>& values) {
    to.resize(std::max<size_t>(to.size(), lined(offset + values.size() * 4u)));
    std::memcpy(to.data() + offset, values.data(), values.size() * 4u);
}
}  // namespace

bool BlockDrafterRank::reads(int32_t layer) const noexcept {
    const auto& at = d_.target_layer_ids;
    return layer >= 0 && std::find(at.begin(), at.end(), static_cast<uint32_t>(layer)) != at.end();
}

bool BlockDrafterRank::tap(int32_t layer, uint64_t stream_va, uint32_t rows, LaunchPort& port, std::string* err) {
    const auto&   at = d_.target_layer_ids;
    BlockLauncher l(*this);
    l.tap(static_cast<uint32_t>(std::find(at.begin(), at.end(), static_cast<uint32_t>(layer)) - at.begin()), stream_va, rows);
    return l.error.empty() ? l.list.run(*host_.mme, port, err) : fail(err, l.error);
}

bool BlockDrafterRank::follow_inputs(std::span<const StepRow> rows, std::string* err) {
    const Places         p = places(static_cast<uint32_t>(rows.size()), 0u);
    std::vector<int32_t> positions;
    std::vector<uint8_t> raw;
    for (const StepRow& r : rows) positions.push_back(r.position);
    lay(raw, 0u, positions);
    lay(raw, p.pages - inputs_va_, page_rows(kv_, true, rows));
    return put(inputs_va_, raw, err);
}

bool BlockDrafterRank::follow(uint32_t rows, LaunchPort& port, std::string* err) {
    LaunchList& list = follow_[rows];
    if (list.all.empty()) {
        BlockLauncher l(*this);
        l.follow(rows);
        if (!l.error.empty()) return fail(err, l.error);
        list = std::move(l.list);
    }
    return list.run(*host_.mme, port, err);
}

// ------------------------------------------------------------------------------------------------ a draft

bool BlockDrafterRank::put_seats(std::span<const DraftSeat> seats, uint32_t depth, std::string* err) {
    if (seats.empty() || seats.size() > host_.slots || depth == 0u || depth >= d_.block_size) {
        return fail(err, std::to_string(depth) + " drafts for " + std::to_string(seats.size()) + " chats; 1 to " +
                             std::to_string(d_.block_size - 1u) + " for up to " + std::to_string(host_.slots) + " are planned");
    }
    // Tree verify enforces kMaxSpecTreeBatchRows (144) in verify_draft_tree/pack_draft_tree_packet/spec_tree_refusal;
    // linear block drafts at CHATS=16 (depth=15 -> 256 rows) must not be aborted with HTTP 500.
    std::vector<StepRow> rows, last;  // `last` stands at the block's end: every row of a block sees the whole block
    std::vector<int32_t> tokens, positions, anchors, asked;
    const auto           block = static_cast<int32_t>(d_.block_size);
    for (size_t s = 0u; s < seats.size(); ++s) {
        const DraftSeat& c = seats[s];
        if (c.slot < 0 || c.slot >= int32_t(host_.slots) || c.position < 0 || c.position >= int32_t(host_.context) ||
            c.token < 0 || c.token >= int32_t(host_.spec->vocab_size)) {
            return fail(err, "a chat in slot " + std::to_string(c.slot) + " at position " + std::to_string(c.position) +
                                 " with token " + std::to_string(c.token) + " is outside the rings or the vocabulary");
        }
        for (int32_t b = 0; b < block; ++b) {
            tokens.push_back(b == 0 ? c.token : d_.mask_token_id);
            positions.push_back(c.position + b);
            rows.push_back({0, c.position + b, c.slot});
            last.push_back({0, c.position + block - 1, c.slot});
            if (b <= int32_t(depth)) asked.push_back(int32_t(s) * block + b);
        }
        anchors.push_back(c.token);
    }
    const Places         p = places(static_cast<uint32_t>(rows.size()), static_cast<uint32_t>(seats.size()));
    std::vector<uint8_t> raw;
    lay(raw, 0u, positions);
    lay(raw, p.pages - inputs_va_, page_rows(kv_, true, rows));
    lay(raw, p.tables - inputs_va_, block_tables(kv_, true, last));
    lay(raw, p.meta - inputs_va_, seq_meta(last));
    lay(raw, p.tokens - inputs_va_, tokens);
    lay(raw, p.anchors - inputs_va_, anchors);
    lay(raw, p.anchors - inputs_va_ + lined(anchors.size() * 4u), asked);
    return put(inputs_va_, raw, err);
}

bool BlockDrafterRank::launch(uint32_t seats, uint32_t depth, LaunchPort& port, std::string* err, const ReplaceLaunch& replace) {
    LaunchList& list = draft_[{seats, depth}];
    if (list.all.empty()) {
        BlockLauncher l(*this);
        l.draft(seats, depth);
        if (!l.error.empty()) return fail(err, l.error);
        list = std::move(l.list);
    }
    return list.run(*host_.mme, port, err, replace);
}

bool BlockDrafterRank::read_drafts(uint32_t seats, uint32_t depth, std::vector<std::vector<int32_t>>& out, std::string* err) {
    std::vector<int32_t> all(size_t(seats) * (depth + 1u));
    if (!ops_.read_back(buffer("drafts"), reinterpret_cast<uint8_t*>(all.data()), all.size() * 4u, err)) return false;
    out.clear();
    for (uint32_t s = 0u; s < seats; ++s) {
        const auto from = all.begin() + std::ptrdiff_t(s) * (depth + 1u) + 1;
        out.emplace_back(from, from + std::ptrdiff_t(depth));
    }
    return true;
}

spec_tree::TreeBudget BlockDrafterRank::plan_tree_budget(uint32_t active_chats, float accept_rate, bool switch_on,
                                                         const spec_tree::TreeBudgetConfig& cfg) const noexcept {
    if (!switch_on || active_chats == 0u) return spec_tree::TreeBudget{};
    spec_tree::TreeBudgetConfig capped = cfg;
    const uint32_t req_rows = cfg.max_batch_rows == 0u ? kMaxSpecTreeBatchRows : cfg.max_batch_rows;
    capped.max_batch_rows = std::min(req_rows, kMaxSpecTreeBatchRows);
    if (capped.profile == spec_tree::TreeProfile::UnconstrainedSpine || active_chats >= 16u) {
        if (capped.profile != spec_tree::TreeProfile::DenseTree) {
            capped.profile = spec_tree::TreeProfile::LinearSpine;
        }
    }
    if (d_.block_size > 1u) {
        capped.max_depth = std::min(capped.max_depth, d_.block_size - 1u);
    }
    spec_tree::TreeBudget out = spec_tree::select_tree_budget(active_chats, accept_rate, true, capped);
    const uint32_t safe_nodes = std::max(1u, kMaxSpecTreeBatchRows / active_chats);
    if (uint64_t(active_chats) * out.nodes > kMaxSpecTreeBatchRows) {
        out.nodes = std::min(out.nodes, safe_nodes);
        out.depth = std::min(out.depth, out.nodes > 0u ? out.nodes - 1u : 0u);
        out.width = out.nodes <= 1u ? 1u : std::min(out.width, out.nodes - out.depth);
        out.per_chat_cap = std::min(out.per_chat_cap, safe_nodes);
    }
    return out;
}

spec_tree::TreeBudget BlockDrafterRank::plan_tree_budget(uint32_t active_chats, float accept_rate,
                                                         const spec_tree::TreeBudgetConfig& cfg) const noexcept {
    return plan_tree_budget(active_chats, accept_rate, spec_tree::spec_tree_oncard_from_env(), cfg);
}

bool BlockDrafterRank::build_draft_tree(int32_t anchor_token, std::span<const int32_t> draft_tokens,
                                        uint32_t max_nodes, spec_tree::TreeLayout& out,
                                        std::string* err) const {
    const uint32_t cap = std::clamp(max_nodes == 0u ? kTreeNodes : max_nodes, 1u, kTreeNodes);
    std::vector<spec_tree::TreeSpecNode> nodes;
    nodes.reserve(cap);
    nodes.push_back({anchor_token, -1});
    for (uint32_t i = 0u; i < draft_tokens.size() && nodes.size() < cap; ++i) {
        nodes.push_back({draft_tokens[i], static_cast<int32_t>(i)});
    }
    const char* why = nullptr;
    if (!spec_tree::build_tree_layout(nodes, out, &why)) {
        return fail(err, why != nullptr ? why : "invalid draft tree layout");
    }
    if (!spec_tree::tree_masks_match_row_meta(out)) {
        return fail(err, "draft tree ancestor masks do not match row_meta encoding");
    }
    return true;
}

bool BlockDrafterRank::verify_draft_tree(bool switch_on, const spec_tree::TreeLayout& tree,
                                         std::span<const spec_tree::CandidateRow> target_rows,
                                         std::span<const spec_tree::ProbRow> draft_q_rows,
                                         const spec_tree::VerifyConfig& cfg, spec_tree::PathResult& out,
                                         uint32_t active_chats, std::string* err) const {
    const uint32_t chats = std::max(1u, active_chats);
    if (tree.valid() && uint64_t(chats) * uint64_t(tree.count) > kMaxSpecTreeBatchRows) {
        out = {};
        return fail(err, "spec tree verify exceeds 144-row planner cap (" +
                             std::to_string(uint64_t(chats) * uint64_t(tree.count)) + " rows)");
    }
    const char* why = nullptr;
    const bool ok = spec_tree::verify_tree_or_fallback(switch_on, tree, target_rows, draft_q_rows, cfg, out, &why);
    if (!ok && err != nullptr && why != nullptr) *err = std::string("block drafter: ") + why;
    return ok;
}

bool BlockDrafterRank::pack_draft_tree_packet(const spec_tree::TreeLayout& tree,
                                              std::span<const spec_tree::CandidateRow> target_rows,
                                              std::span<const spec_tree::ProbRow> draft_q_rows,
                                              const spec_tree::VerifyConfig& cfg, spec_tree::wire::Packet& pkt,
                                              uint32_t active_chats, std::string* err) const {
    const uint32_t chats = std::max(1u, active_chats);
    if (!tree.valid()) return fail(err, "invalid draft tree layout for packet");
    if (uint64_t(chats) * uint64_t(tree.count) > kMaxSpecTreeBatchRows) {
        pkt = {};
        return fail(err, "spec tree packet exceeds 144-row planner cap (" +
                             std::to_string(uint64_t(chats) * uint64_t(tree.count)) + " rows)");
    }
    if (!spec_tree::wire::pack(tree, target_rows, draft_q_rows, cfg, pkt)) {
        return fail(err, "failed to pack spec tree verify packet");
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ a tree verify on the card

namespace {
constexpr uint32_t kPacketWords   = std::tuple_size_v<spec_tree::wire::Packet>;
constexpr uint32_t kResultWords   = std::tuple_size_v<spec_tree::wire::Result>;
constexpr uint32_t kTreeChatsABox = 1u;  // card 4 gate 2: a box of one chat keeps 1 to 16 chats flat; all chats in one serialize

}  // namespace

ge::TpcLaunchParams BlockDrafterRank::spec_tree_launch(const ge::TpcKernelSlot& kernel, uint64_t packets,
                                                       uint64_t results, uint32_t chats) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel.hbm_va;
    p.code_hash          = kernel.code_hash;
    p.small_vlm          = kernel.image.small_vlm;
    p.tensors            = {ge::make_tpc_tensor_2d(packets, ge::kTpcDtInt32, kPacketWords, chats, false),
                            ge::make_tpc_tensor_2d(results, ge::kTpcDtInt32, kResultWords, chats, false)};
    for (unsigned i = 0u; i < 5u; ++i) {
        p.base_cord[i] = 0u;
        p.grid_size[i] = i == 0u ? chats : 1u;
        p.box_size[i]  = i == 0u ? kTreeChatsABox : 1u;
    }
    return p;
}

std::string BlockDrafterRank::spec_tree_refusal(std::span<const spec_tree::wire::Packet> packets, uint32_t slots) {
    if (packets.empty() || packets.size() > slots) {
        return "a tree verify for " + std::to_string(packets.size()) + " chats; 1 to " + std::to_string(slots) + " are placed";
    }
    uint64_t rows = 0u;
    for (const spec_tree::wire::Packet& p : packets) {
        if (p[0] < 1 || p[0] > static_cast<int32_t>(kTreeNodes)) return "a tree of " + std::to_string(p[0]) + " rows";
        rows += static_cast<uint64_t>(p[0]);
    }
    if (rows <= kMaxSpecTreeBatchRows) return "";
    return "spec tree verify exceeds 144-row planner cap (" + std::to_string(rows) + " rows)";
}

bool BlockDrafterRank::spec_tree_card() const {
    const ge::TpcKernelSlot* slot = tree_card_ && host_.kernels != nullptr ? host_.kernels->find(kSpecTreeVerifyKernel) : nullptr;
    return slot != nullptr && slot->loaded && slot->hbm_va != 0u && buffer("tree_packets") != 0u && buffer("tree_results") != 0u;
}

// Why `packets` cannot run on the card, else empty: 1 to `slots` chats, trees of 1 to kTreeNodes rows, 144 rows in all.
std::string BlockDrafterRank::tree_refusal(std::span<const spec_tree::wire::Packet> packets) const {
    return spec_tree_refusal(packets, host_.slots);
}

bool BlockDrafterRank::verify_trees_card(std::span<const spec_tree::wire::Packet> packets, LaunchPort& port,
                                         std::vector<spec_tree::wire::Result>& out, std::string* err) {
    out.clear();
    if (!spec_tree_card()) return fail(err, std::string("no placed ") + kSpecTreeVerifyKernel + ", or no room for its trees");
    if (const std::string why = tree_refusal(packets); !why.empty()) return fail(err, why);
    const uint64_t       in = buffer("tree_packets"), at = buffer("tree_results");
    const auto           chats = static_cast<uint32_t>(packets.size());
    std::vector<uint8_t> raw(packets.size_bytes());
    std::memcpy(raw.data(), packets.data(), raw.size());
    if (!put(in, raw, err)) return false;
    if (!port.launch_tpc_sync(spec_tree_launch(*host_.kernels->find(kSpecTreeVerifyKernel), in, at, chats), nullptr, err)) return false;
    std::vector<spec_tree::wire::Result> read(packets.size());
    if (!ops_.read_back(at, reinterpret_cast<uint8_t*>(read.data()), read.size() * sizeof(spec_tree::wire::Result), err)) return false;
    out = std::move(read);
    return true;
}

}  // namespace banz::core::decoder
