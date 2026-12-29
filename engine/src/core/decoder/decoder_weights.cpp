// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/decoder_weights.hpp"

#include "banz/core/dense_split.hpp"
#include "banz/runtime_patch.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>

#include <fcntl.h>
#include <unistd.h>

namespace banz::core::decoder {
namespace {

constexpr uint64_t    kFp8Block    = 128u;
constexpr uint64_t    kWeightAlign = 256u;
constexpr const char* kEmbedName   = "embed_tokens.weight";

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "decoder weights: " + why;
    return false;
}

}  // namespace

const char* stored_name(Stored s) noexcept { return s == Stored::Bf16 ? "BF16" : s == Stored::Fp8 ? "FP8" : "FP32"; }

// ---------------------------------------------------------------------------------------------------- the pack

PackSource::~PackSource() {
    if (fd_ >= 0) ::close(fd_);
}

bool PackSource::open(const std::string& rank_file, std::string* err) {
    std::string why;
    if (fd_ >= 0) return fail(err, "a pack is open already");
    if (!loader_.open(rank_file, false, &why)) return fail(err, rank_file + ": " + why);
    if (loader_.header().world_size != 1u) {
        return fail(err, rank_file + " is written for " + std::to_string(loader_.header().world_size) +
                             " cards; the decoder splits a pack of one card itself");
    }
    fd_ = ::open(rank_file.c_str(), O_RDONLY | O_CLOEXEC);
    return fd_ >= 0 || fail(err, rank_file + ": " + std::strerror(errno));
}

std::vector<std::string> PackSource::names() const {
    std::vector<std::string> out;
    for (const ge::BnzwTensorEntry& t : loader_.manifest().tensors) out.push_back(t.name);
    return out;
}

bool PackSource::shape(const std::string& name, uint64_t& rows, uint64_t& cols, Stored& as) const {
    const ge::BnzwTensorEntry* e = loader_.find_entry(name);
    if (e == nullptr || e->shape.empty()) return false;
    if (e->dtype != ge::BnzwDType::BF16 && e->dtype != ge::BnzwDType::F8_E4M3) return false;
    as   = e->dtype == ge::BnzwDType::BF16 ? Stored::Bf16 : Stored::Fp8;
    rows = 1u;  // of a tensor of more than two dimensions, its rows one after another
    for (size_t i = 0u; i + 1u < e->shape.size(); ++i) rows *= static_cast<uint64_t>(e->shape[i]);
    cols = static_cast<uint64_t>(e->shape.back());
    return true;
}

bool PackSource::pread_at(const ge::BnzwTensorEntry& e, uint64_t offset, void* dst, uint64_t bytes,
                          std::string* err) const {
    if (offset > e.nbytes || bytes > e.nbytes - offset) return fail(err, e.name + ": a read past its stored bytes");
    auto*    to = static_cast<uint8_t*>(dst);
    uint64_t at = loader_.header().data_offset + e.offset + offset;
    while (bytes > 0u) {
        const ssize_t n = ::pread(fd_, to, bytes, static_cast<off_t>(at));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return fail(err, e.name + ": " + (n == 0 ? "the file ends early" : std::strerror(errno)));
        to += n;
        at += static_cast<uint64_t>(n);
        bytes -= static_cast<uint64_t>(n);
    }
    return true;
}

bool PackSource::scales(const std::string& name, uint64_t block, uint64_t blocks, float* out, std::string* err) const {
    const ge::BnzwTensorEntry *e = loader_.find_entry(name), *s = loader_.find_entry(name + "_scale_inv");
    if (e == nullptr || e->shape.size() != 2u || s == nullptr || s->dtype != ge::BnzwDType::F32) {
        return fail(err, name + ": no FP32 scale table beside its FP8 values");
    }
    const uint64_t have = (static_cast<uint64_t>(e->shape[0]) + kFp8Block - 1u) / kFp8Block;
    if (s->shape.size() != 2u || static_cast<uint64_t>(s->shape[0]) != have || s->shape[1] != 1) {
        return fail(err, name + ": its scales are not one a 128 rows; pack it with --dense-fp8-scale per_nblk128");
    }
    if (block + blocks > have) return fail(err, name + ": scales past its rows");
    return pread_at(*s, block * sizeof(float), out, blocks * sizeof(float), err);
}

bool PackSource::read(const std::string& name, uint64_t row, uint64_t rows, uint64_t col, uint64_t cols, uint8_t* out,
                      std::string* err) const {
    const ge::BnzwTensorEntry* e = loader_.find_entry(name);
    uint64_t                   have_rows = 0u, have_cols = 0u;
    Stored                     as = Stored::Bf16;
    if (e == nullptr || !shape(name, have_rows, have_cols, as)) return fail(err, name + ": not in the pack as BF16 or FP8");
    if (row + rows > have_rows || col + cols > have_cols) return fail(err, name + ": a read outside its shape");
    const uint64_t size = stored_bytes(as);
    if (cols == have_cols) return pread_at(*e, row * have_cols * size, out, rows * cols * size, err);
    for (uint64_t r = 0u; r < rows; ++r) {
        if (!pread_at(*e, ((row + r) * have_cols + col) * size, out + r * cols * size, cols * size, err)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------- the list

bool find_prefix(const TensorSource& source, std::string& prefix, std::string* err) {
    const std::string tail  = kEmbedName;
    uint32_t          found = 0u;
    for (const std::string& n : source.names()) {
        const bool ends = n.size() >= tail.size() && n.compare(n.size() - tail.size(), tail.size(), tail) == 0;
        if (!ends || (n.size() > tail.size() && n[n.size() - tail.size() - 1u] != '.')) continue;
        prefix = n.substr(0u, n.size() - tail.size());
        ++found;
    }
    return found == 1u || fail(err, std::to_string(found) + " tensors end in " + tail + ", one decoder is needed");
}

namespace {

// Builds the list of one graph: a method a part, all of them on the graph's rank and shapes.
class Lister {
public:
    Lister(const ge::LayerGraph& graph, uint32_t rank, std::string prefix, std::vector<BuiltWeight>& out)
        : spec_(graph.spec()), graph_(graph), rank_(rank), prefix_(std::move(prefix)), out_(out) {}

    bool run(std::string* err) {
        if (!split_heads(err) || !pair_heads(err)) return false;
        const uint64_t h = spec_.hidden_size, v = spec_.vocab_size;
        add("embedding_lookup|emb_table", {whole(prefix_ + kEmbedName, v, h)});
        for (const ge::LayerOpNode& op : graph_.prologue_ops()) {
            const auto* np = std::get_if<ge::OpNormPayload>(&op.payload);
            if (np != nullptr && np->no_weight) ones(op.name, *np);
        }
        for (const ge::LayerPlan& lp : graph_.layers()) {
            for (const ge::LayerOpNode& op : lp.ops) {
                if (!layer_op(lp.logical_layer_id, op, err)) return false;
            }
        }
        for (const ge::LayerOpNode& op : graph_.epilogue_ops()) {
            if (!epilogue_op(op, err)) return false;
        }
        return true;
    }

private:
    bool split_heads(std::string* err) {
        const ge::AttentionSpec& a = spec_.attention;
        DenseSplitInput          in;
        DenseSplitPlan           plan;
        std::string              why;
        in.query_heads = a.num_attention_heads;
        in.kv_heads    = a.num_key_value_heads;
        in.head_dim    = a.head_dim;
        in.output_gate = a.attention_output_gate;
        in.vocab       = spec_.vocab_size;
        in.ffn         = {spec_.hidden_size, spec_.ffn.dense_intermediate_size, spec_.ffn.activation, graph_.world_size(),
                          static_cast<uint32_t>(kFp8Block)};
        if (!make_dense_split(in, plan, why)) return fail(err, why);
        if (rank_ >= plan.card.size()) return fail(err, "rank " + std::to_string(rank_) + " is outside the split");
        card_ = plan.card[rank_];
        return true;
    }

    // Whether the query and key rows are laid out in pairs for the rope kernel (core/attention/rope_order.hpp).
    bool pair_heads(std::string* err) {
        RopeOrderPlan plan;
        std::string   why;
        if (!ge::rope_order(spec_, plan, why)) return fail(err, why);
        paired_ = plan.pair_rows;
        return true;
    }

    static WeightPart whole(const std::string& name, uint64_t rows, uint64_t cols) { return {name, 0u, rows, 0u, cols}; }

    void add(const std::string& key, std::vector<WeightPart> parts) {
        BuiltWeight w;
        w.key  = key;
        w.cols = parts.front().cols;
        for (const WeightPart& p : parts) w.rows += p.rows;
        w.parts = std::move(parts);
        out_.push_back(std::move(w));
    }

    // The B matrix of a GEMM of dtype `dt`, and beside an FP8 one the scales its "_scale" pass reads.
    bool matrix(const std::string& id, std::vector<WeightPart> parts, ge::MmeDType dt, uint64_t rows, std::string* err) {
        add(id, std::move(parts));
        BuiltWeight& w = out_.back();
        const bool   padded = w.rows < rows && w.key == "lm_head";
        if (padded) w.rows = rows;  // rows past the vocabulary stay zero
        if (w.rows != rows) return fail(err, id + ": the split and the graph disagree on its rows");
        if (dt != ge::MmeDType::FP8_143) return true;
        w.as = Stored::Fp8;
        for (const WeightPart& p : w.parts) {
            if (p.rows == 0u) continue;  // a rank past the vocabulary's end
            if (p.row % kFp8Block == 0u && (p.rows % kFp8Block == 0u || &p == &w.parts.back())) continue;
            return fail(err, id + ": " + p.tensor + " is split inside a scale's 128 rows");
        }
        if (rows % kFp8Block != 0u) return fail(err, id + ": its rows are not whole scale blocks");
        BuiltWeight scales{id + "_scale|weight_scales", rows / kFp8Block, 1u, w.parts, Stored::Fp32};
        out_.push_back(std::move(scales));
        return true;
    }

    void ones(const std::string& id, const ge::OpNormPayload& np) {
        out_.push_back(BuiltWeight{id + "|gamma", 1u, np.hidden_size, {}, Stored::Bf16});
    }

    // Rows of whole heads of a stored projection.
    WeightPart heads(const std::string& name, const SplitSpan& s) const {
        const uint64_t hd = spec_.attention.head_dim;
        return {name, s.begin * hd, s.count * hd, 0u, spec_.hidden_size};
    }
    // Those of a projection the rope turns.
    WeightPart turned(const std::string& name, const SplitSpan& s) const {
        WeightPart p = heads(name, s);
        p.paired     = paired_;
        return p;
    }

    bool layer_op(uint32_t layer, const ge::LayerOpNode& op, std::string* err) {
        const std::string at = prefix_ + "layers." + std::to_string(layer) + ".";
        const std::string id = "L" + std::to_string(layer) + "." + op.name;
        if (const auto* np = std::get_if<ge::OpNormPayload>(&op.payload)) return norm(at, id, op.name, *np, err);
        const auto* mp = std::get_if<ge::OpMmeGemmPayload>(&op.payload);
        return mp == nullptr || gemm(at, id, op.name, mp->shape, err);
    }

    bool norm(const std::string& at, const std::string& id, const std::string& op, const ge::OpNormPayload& np,
              std::string* err) {
        if (np.no_weight) return ones(id, np), true;
        const bool        post = spec_.norm.placement == "pre_and_post";
        const std::string head = op == "attn_q_norm" ? "self_attn.q_norm" : op == "attn_k_norm" ? "self_attn.k_norm" : "";
        std::string       name = op == "pre_mixer_norm"   ? "input_layernorm"
                                 : op == "post_attn_norm" ? "post_attention_layernorm"
                                 : op == "pre_ffn_norm"   ? (post ? "pre_feedforward_layernorm" : "post_attention_layernorm")
                                 : op == "post_ffn_norm"  ? "post_feedforward_layernorm"
                                                          : head;
        if (name.empty()) return fail(err, id + ": no stored tensor is known for this norm");
        add(id + "|gamma", {whole(at + name + ".weight", 1u, np.hidden_size)});
        fused_post(id, op, np);
        return true;
    }

    // The weight of the post norm a fused launch runs first: the FFN's of the layer before, or this layer's mixer's.
    void fused_post(const std::string& id, const std::string& op, const ge::OpNormPayload& np) {
        if (np.post_norm_layer < 0) return;
        const std::string part = op == "pre_ffn_norm" ? "post_attention_layernorm" : "post_feedforward_layernorm";
        add(id + "|post_gamma", {whole(prefix_ + "layers." + std::to_string(np.post_norm_layer) + "." + part + ".weight", 1u,
                                       np.hidden_size)});
    }

    bool gemm(const std::string& at, const std::string& id, const std::string& op, const ge::MmeShapeKey& s,
              std::string* err) {
        const std::string       attn = at + "self_attn.", mlp = at + "mlp.";
        const uint64_t          hd = spec_.attention.head_dim, h = spec_.hidden_size;
        std::vector<WeightPart> parts;
        if (op == "attn_q_proj") parts = {turned(attn + "q_proj.weight", card_.query)};
        else if (op == "attn_k_proj") parts = {turned(attn + "k_proj.weight", card_.kv)};
        else if (op == "attn_v_proj") parts = {heads(attn + "v_proj.weight", card_.kv)};
        else if (op == "attn_gate_proj") parts = {heads(attn + "gate_proj.weight", card_.query)};
        else if (op == "attn_o_proj") {
            parts = {{attn + "o_proj.weight", 0u, h, card_.query.begin * hd, card_.query.count * hd}};
        } else if (op == "ffn_dense_gate_up") {
            const uint64_t n = s.n / 2u;
            parts = {{mlp + "gate_proj.weight", rank_ * n, n, 0u, h}, {mlp + "up_proj.weight", rank_ * n, n, 0u, h}};
        } else if (op == "ffn_dense_down") {
            parts = {{mlp + "down_proj.weight", 0u, h, uint64_t(rank_) * s.k, s.k}};
        } else {
            return fail(err, id + ": no stored tensor is known for this projection");
        }
        const bool wide = parts.front().cols == s.k;
        return wide ? matrix(id, std::move(parts), s.dtype, s.n, err)
                    : fail(err, id + ": the split and the graph disagree on its columns");
    }

    bool epilogue_op(const ge::LayerOpNode& op, std::string* err) {
        if (const auto* np = std::get_if<ge::OpNormPayload>(&op.payload)) {
            add(op.name + "|gamma", {whole(prefix_ + "norm.weight", 1u, spec_.hidden_size)});
            fused_post(op.name, op.name, *np);
        }
        const auto* mp = std::get_if<ge::OpMmeGemmPayload>(&op.payload);
        if (mp == nullptr) return true;
        const std::string name  = spec_.tie_word_embeddings ? prefix_ + kEmbedName : std::string("lm_head.weight");
        const uint64_t    begin = std::min<uint64_t>(uint64_t(rank_) * mp->shape.n, spec_.vocab_size);
        const uint64_t    words = std::min<uint64_t>(mp->shape.n, spec_.vocab_size - begin);
        return matrix(op.name, {{name, begin, words, 0u, spec_.hidden_size}}, mp->shape.dtype, mp->shape.n, err);
    }

    const ge::ModelGraphSpec& spec_;
    const ge::LayerGraph&     graph_;
    uint32_t                  rank_;
    std::string               prefix_;
    std::vector<BuiltWeight>& out_;
    DenseSplitCard            card_{};
    bool                      paired_ = false;
};

}  // namespace

bool decoder_weights(const ge::LayerGraph& graph, uint32_t rank, const std::string& prefix, std::vector<BuiltWeight>& out,
                     std::string* err) {
    out.clear();
    if (!graph.spec().row_decoder()) return fail(err, "the graph is not lowered as a row decoder");
    return Lister(graph, rank, prefix, out).run(err);
}

namespace {

// Puts the values of each row of `bytes` in the order of paired_row.
void pair_values(uint8_t* out, uint64_t rows, uint64_t bytes, uint64_t value_bytes) {
    std::vector<uint8_t> stored(bytes);
    for (uint64_t r = 0u; r < rows; ++r, out += bytes) {
        std::memcpy(stored.data(), out, bytes);
        for (uint64_t c = 0u; c * value_bytes < bytes; ++c) {
            std::memcpy(out + c * value_bytes, stored.data() + paired_row(c) * value_bytes, value_bytes);
        }
    }
}

// Rows [row, row + rows) of a part's values.
bool read_part(const WeightPart& p, const TensorSource& source, uint64_t row, uint64_t rows, uint64_t row_bytes, uint8_t* out,
               std::string* err) {
    if (!p.paired && !source.read(p.tensor, p.row + row, rows, p.col, p.cols, out, err)) return false;
    for (uint64_t r = 0u; p.paired && r < rows; ++r) {
        if (!source.read(p.tensor, p.row + paired_row(row + r), 1u, p.col, p.cols, out + r * row_bytes, err)) return false;
    }
    if (p.paired_values) pair_values(out, rows, row_bytes, row_bytes / p.cols);
    return true;
}

}  // namespace

// Rows of the values of `w`, or (Fp32) of its scales: a part then has a row a 128 of its rows.
bool build_rows(const BuiltWeight& w, const TensorSource& source, uint64_t row, uint64_t rows, uint8_t* out,
                std::string* err) {
    const uint64_t unit = w.as == Stored::Fp32 ? kFp8Block : 1u, bytes = w.row_bytes();
    std::memset(out, 0, rows * bytes);
    for (uint64_t i = 0u; w.parts.empty() && i < rows * w.cols; ++i) {
        const uint16_t one = patch::f32_to_bf16_rtne(1.0f);
        std::memcpy(out + i * sizeof(one), &one, sizeof(one));
    }
    uint64_t base = 0u;
    for (const WeightPart& p : w.parts) {
        const uint64_t have = (p.rows + unit - 1u) / unit;
        const uint64_t lo = std::max(row, base), hi = std::min(row + rows, base + have);
        uint8_t*       to = out + (lo - row) * bytes;
        if (lo < hi && !(w.as == Stored::Fp32
                             ? source.scales(p.tensor, p.row / unit + lo - base, hi - lo, reinterpret_cast<float*>(to), err)
                             : read_part(p, source, lo - base, hi - lo, bytes, to, err))) {
            return false;
        }
        base += have;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------- the upload

bool check_parts(const BuiltWeight& w, const TensorSource& source, std::string* err) {
    const Stored want = w.as == Stored::Fp32 ? Stored::Fp8 : w.as;
    for (const WeightPart& p : w.parts) {
        uint64_t rows = 0u, cols = 0u;
        Stored   as = Stored::Bf16;
        if (!source.shape(p.tensor, rows, cols, as)) return fail(err, w.key + ": " + p.tensor + " is not stored");
        if (as != want) {
            return fail(err, w.key + ": " + p.tensor + " is stored as " + stored_name(as) + ", the spec runs it as " +
                                 stored_name(want) + "; weights stay as they are stored");
        }
        const bool fits = w.as == Stored::Fp32 || p.cols == w.cols;
        if (fits && p.row + p.rows <= rows && p.col + p.cols <= cols) continue;
        return fail(err, w.key + ": " + p.tensor + " is [" + std::to_string(rows) + ", " + std::to_string(cols) +
                             "], rows " + std::to_string(p.row) + " + " + std::to_string(p.rows) + " and columns " +
                             std::to_string(p.col) + " + " + std::to_string(p.cols) + " are needed");
    }
    return true;
}

namespace {

// Rows [row, row + rows) of `w` into `out`, split over `threads` threads.
bool fill_chunk(const BuiltWeight& w, const TensorSource& source, uint64_t row, uint64_t rows, uint8_t* out,
                uint32_t threads, std::string* err) {
    const uint64_t           lanes = std::max<uint64_t>(1u, std::min<uint64_t>(threads, rows));
    std::atomic<bool>        ok{true};
    std::mutex               mu;
    std::vector<std::thread> pool;
    const auto               lane = [&](uint64_t i) {
        const uint64_t lo = rows * i / lanes, hi = rows * (i + 1u) / lanes;
        std::string    why;
        if (build_rows(w, source, row + lo, hi - lo, out + lo * w.row_bytes(), &why)) return;
        const std::lock_guard<std::mutex> lock(mu);
        if (ok.exchange(false) && err != nullptr) *err = why;
    };
    for (uint64_t i = 1u; i < lanes; ++i) pool.emplace_back(lane, i);
    lane(0u);
    for (std::thread& t : pool) t.join();
    return ok.load();
}

// Streams one weight to `va` through the staging slots; `chunk` counts chunks over all weights.
bool stream_weight(const BuiltWeight& w, const TensorSource& source, weights::DmaOps& ops, uint32_t threads, uint64_t va,
                   std::vector<uint64_t>& tickets, uint64_t& chunk, std::string* err) {
    const uint64_t row_bytes = w.row_bytes(), step = ops.chunk_bytes / row_bytes;
    if (step == 0u) return fail(err, w.key + ": one row is wider than a staging chunk");
    for (uint64_t row = 0u; row < w.rows; row += step, ++chunk) {
        const auto     slot = static_cast<uint32_t>(chunk % tickets.size());
        const uint64_t rows = std::min(step, w.rows - row);
        if (tickets[slot] != 0u && !ops.wait(tickets[slot], err)) return false;
        if (!fill_chunk(w, source, row, rows, ops.staging(slot), threads, err)) return false;
        if (!ops.submit_h2d(slot, va + row * row_bytes, rows * row_bytes, tickets[slot], err)) return false;
    }
    return true;
}

}  // namespace

bool upload_weights(const std::vector<BuiltWeight>& list, const TensorSource& source, weights::DmaOps& ops,
                    uint32_t threads, PlacedWeights& out, std::string* err) {
    out = PlacedWeights{};
    for (const BuiltWeight& w : list) {
        if (!check_parts(w, source, err)) return false;
        out.vas[w.key] = out.bytes;
        out.bytes += (w.bytes() + kWeightAlign - 1u) / kWeightAlign * kWeightAlign;
    }
    if (out.vas.size() != list.size()) return fail(err, "two weights share one key");
    if (!ops.alloc(out.bytes, out.region_va, err)) return false;
    std::vector<uint64_t> tickets(std::max(1u, ops.slots), 0u);
    uint64_t              chunk = 0u;
    for (const BuiltWeight& w : list) {
        uint64_t& va = out.vas[w.key];
        va += out.region_va;
        if (!stream_weight(w, source, ops, threads, va, tickets, chunk, err)) return false;
    }
    return ops.wait(*std::max_element(tickets.begin(), tickets.end()), err);
}

act::WeightVa weight_param_va(const PlacedWeights& placed) {
    return [vas = placed.vas](const OpDispatchRecord& rec, const std::string& param) -> uint64_t {
        const std::string op = rec.op_name.substr(0u, rec.op_name.find('/'));
        const std::string at = rec.layer_idx >= 0 ? "L" + std::to_string(rec.layer_idx) + "." + op : op;
        const auto        it = vas.find(at + "|" + param);
        return it == vas.end() ? 0u : it->second;
    };
}

}  // namespace banz::core::decoder
