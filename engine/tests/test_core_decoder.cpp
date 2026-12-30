// SPDX-License-Identifier: Apache-2.0
// CTest test_core_decoder: a made up dense decoder (window layers with rope, full layers without, norms after the mixer
// and the FFN, weightless head norms with a query scale, an output gate, normed embeddings, a logit multiplier) from
// its spec text to its logits. Every launch the executor sends is computed from its descriptors (functional_port.hpp)
// and compared, layer by layer, with a plain reference written from the formulas over the whole text. The reference takes
// every layer's input from the engine: keys and values round to 4 bits, and a value near the middle of two codes may fall
// either way, which a random model blows up from layer to layer until nothing can be told from a fault.
//
// test_core_decoder SPEC.json PACK_DIR TOKENS DUMP_DIR PROMPT_ROWS [LAYERS ROWS] runs a packed model (its first LAYERS
// layers and ROWS tokens: a real size model then fits the host) the same way and writes the
// dump tools/banz_decoder_compare.py holds against another reference (tools/test_banz_decoder_host.py).
#include "banz/core/decoder/card_room.hpp"
#include "banz/core/decoder/decoder_rank.hpp"
#include "banz/core/decoder/decoder_routes.hpp"
#include "banz/rank_reduce.hpp"
#include "functional_port.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <thread>
#include <utility>

namespace {

namespace dec = banz::core::decoder;
namespace at  = banz::core::attention;
using Matrix  = std::vector<std::vector<float>>;  // [rows][cols]
using banz::testing::Fp4Group;
using banz::testing::Fp8Row;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

struct Shape {
    uint32_t hidden = 256u, heads = 16u, kv_heads = 2u, hd = 128u, ffn = 512u, vocab = 520u, window = 16u;
    uint32_t cards = 1u;  // the parts a split product's input is cut into, a card a part
    double   eps = 1e-5, post_eps = 1e-8, query_scale = 3.87, multiplier = 0.5;
    std::vector<double> theta{500000.0, 500000.0, 500000.0, 0.0, 500000.0};
    bool     gate = true, post_norms = true;
    bool     pairs  = false;  // the rope turns value 2i with 2i + 1; else value i with i + 64
    uint32_t rotary = 128u;
    bool     head_weights = false;  // the head norms have a stored weight
    bool        fp8 = true;  // the matrices are stored, and run, in FP8; else in BF16
    std::string kv  = "fp4_e2m1_group32";
};

std::string spec_text(const Shape& m, const std::string& extra = "") {
    std::string theta, all, sliding;
    for (size_t l = 0u; l < m.theta.size(); ++l) {
        const std::string sep = l == 0u ? "" : ",";
        theta += sep + (m.theta[l] > 0.0 ? "500000.0" : "0.0");
        all += sep + std::to_string(l);
        if (m.theta[l] > 0.0) sliding += (sliding.empty() ? "" : ",") + std::to_string(l);
    }
    const auto n = [](auto v) { return std::to_string(v); };
    return std::string("{\"schema_version\":1,\"model_id\":\"made_up\",\"family\":\"gqa_dense\",") + extra +
           "\"architecture\":{\"hidden_size\":" + n(m.hidden) + ",\"num_hidden_layers\":" + n(m.theta.size()) +
           ",\"vocab_size\":" + n(m.vocab) + ",\"max_position_embeddings\":4096,\"tie_word_embeddings\":false," +
           "\"step_lowering\":\"row_decoder\",\"final_logit_multiplier\":" + n(m.multiplier) + "}," +
           "\"dimensions\":{\"norm\":{\"type\":\"RMSNorm\",\"eps\":1e-05,\"placement\":\"" +
           (m.post_norms ? "pre_and_post\",\"post_eps\":1e-08," : "pre\",") + "\"weight_offset\":1.0,\"final_weight_offset\":0.0,\"embedding_norm\":{\"kind\":" +
           "\"rms_no_weight\",\"eps\":1e-05},\"qk_norm\":true,\"qk_norm_eps\":1e-05," +
           "\"qk_norm_type\":\"" + (m.head_weights ? "per_head" : "per_head_no_weight") + "\"},\"attention\":{\"kind\":\"Causal\",\"num_attention_heads\":" + n(m.heads) +
           ",\"num_key_value_heads\":" + n(m.kv_heads) + ",\"head_dim\":128,\"attention_output_gate\":" +
           (m.gate ? "true" : "false") + ",\"query_scale\":" + n(m.query_scale) + ",\"sliding_window_size\":" +
           n(m.window) + ",\"rope\":{\"enabled\":true,\"theta\":500000.0,\"rotary_dim\":" + n(m.rotary) +
           ",\"interleaved\":" + (m.pairs ? "true" : "false") + "},\"layer_rope_theta\":[" +
           theta + "]},\"ffn\":{\"dense_intermediate_size\":" + n(m.ffn) + ",\"activation\":\"silu\"}}," +
           "\"layer_schedule\":{\"attention_layers\":[" + all + "],\"sliding_attention_layers\":[" + sliding +
           "],\"ffn_dense_layers\":[" + all + "]},\"sharding\":{\"supported_tp\":[1,2,4,8],\"default_tp\":1}," +
           "\"kv_cache\":{\"dtype\":\"" + m.kv + "\",\"block_tokens\":128,\"tp8_lane_or_ownership\":true}," +
           "\"hf_reference\":{\"quantization\":\"" + (m.fp8 ? "fp8_dense_per_nblk128" : "bf16") + "\"}}";
}

// ---------------------------------------------------------------------------------------- weights in host memory

class MemorySource final : public dec::TensorSource {
public:
    explicit MemorySource(const Shape& m) {
        const uint32_t q = m.heads * m.hd, kv = m.kv_heads * m.hd, h = m.hidden;
        fp8_ = false;
        add("model.text.embed_tokens.weight", m.vocab, h, 1.0f);
        add("model.text.norm.weight", 1u, h, 0.1f, 1.0f);
        fp8_ = m.fp8;
        add("lm_head.weight", m.vocab, h, 0.06f);
        for (size_t l = 0u; l < m.theta.size(); ++l) {
            const std::string p = "model.text.layers." + std::to_string(l) + ".", a = p + "self_attn.", f = p + "mlp.";
            fp8_ = false;
            for (const char* n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                                  "post_feedforward_layernorm"}) {
                add(p + n + ".weight", 1u, h, 0.1f);
            }
            fp8_ = m.fp8;
            for (const auto& [n, rows] : {std::pair{"q", q}, {"k", kv}, {"v", kv}, {"gate", q}}) {
                add(a + n + "_proj.weight", rows, h, 0.06f);
            }
            add(a + "o_proj.weight", h, q, 0.06f);
            add(f + "gate_proj.weight", m.ffn, h, 0.06f);
            add(f + "up_proj.weight", m.ffn, h, 0.06f);
            add(f + "down_proj.weight", h, m.ffn, 0.06f);
        }
    }
    const Matrix& at(const std::string& name) const { return t_.at(name); }
    void          drop(const std::string& name) { t_.erase(name); }

    std::vector<std::string> names() const override {
        std::vector<std::string> out;
        for (const auto& [n, v] : t_) out.push_back(n);
        return out;
    }
    bool shape(const std::string& name, uint64_t& rows, uint64_t& cols, dec::Stored& as) const override {
        const auto it = t_.find(name);
        if (it == t_.end()) return false;
        rows = it->second.size();
        cols = it->second.front().size();
        as   = scale_.count(name) != 0u ? dec::Stored::Fp8 : dec::Stored::Bf16;
        return true;
    }
    bool read(const std::string& name, uint64_t row, uint64_t rows, uint64_t col, uint64_t cols, uint8_t* out,
              std::string*) const override {
        const Matrix& m     = t_.at(name);
        const auto    scale = scale_.find(name);
        for (uint64_t i = 0u; i < rows * cols; ++i) {
            const uint64_t r = row + i / cols;
            const float    v = m[r][col + i % cols];
            if (scale != scale_.end()) {
                out[i] = Fp8Row::nearest(v / scale->second[r / 128u]);
            } else {
                const uint16_t b = banz::patch::f32_to_bf16_rtne(v);
                std::memcpy(out + 2u * i, &b, 2u);
            }
        }
        return true;
    }
    bool scales(const std::string& name, uint64_t block, uint64_t blocks, float* out, std::string*) const override {
        const auto& s = scale_.at(name);
        std::copy_n(s.begin() + static_cast<std::ptrdiff_t>(block), blocks, out);
        return true;
    }

private:
    void add(const std::string& name, uint32_t rows, uint32_t cols, float spread, float mean = 0.0f) {
        std::normal_distribution<float> d(mean, spread);
        Matrix                          m(rows, std::vector<float>(cols));
        for (auto& r : m) for (float& v : r) v = banz::patch::bf16_to_f32(banz::patch::f32_to_bf16_rtne(d(rng_)));
        for (uint32_t b = 0u; b < rows && fp8_; b += 128u) round_block(m, b, scale_[name]);
        t_[name] = std::move(m);
    }
    // 128 rows as the pack keeps them: FP8 codes under one scale.
    static void round_block(Matrix& m, uint32_t begin, std::vector<float>& scales) {
        std::vector<float> all;
        for (size_t r = begin; r < std::min<size_t>(begin + 128u, m.size()); ++r) all.insert(all.end(), m[r].begin(), m[r].end());
        const Fp8Row packed(all);
        for (size_t i = 0u; i < all.size(); ++i) m[begin + i / m[0].size()][i % m[0].size()] = packed.at(i);
        scales.push_back(packed.scale);
    }
    bool                                      fp8_ = false;
    std::map<std::string, std::vector<float>> scale_;  // of the FP8 tensors, one a 128 rows
    std::mt19937                  rng_{1225u};
    std::map<std::string, Matrix> t_;
};

// ---------------------------------------------------------------------------------------- the reference

// The reference stores every stage as the engine does, in BF16, or in FP32 to show what that rounding costs.
bool g_bf16 = true;
// And reads activations in FP8 and keeps keys and values in 4 bits, as the engine does.
bool g_forms = true;

std::vector<float> stored(std::vector<float> x) {
    for (float& v : x) v = g_bf16 ? banz::patch::bf16_to_f32(banz::patch::f32_to_bf16_rtne(v)) : v;
    return x;
}

std::vector<float> product(const Matrix& w, const std::vector<float>& x) {
    std::vector<float> y(w.size(), 0.0f);
    for (size_t n = 0u; n < w.size(); ++n) for (size_t k = 0u; k < x.size(); ++k) y[n] += w[n][k] * x[k];
    return y;
}

// What a product reads: with FP8 matrices the row is rounded to FP8 under a scale of its own.
std::vector<float> read_by(const Shape& m, std::vector<float> x) {
    if (!m.fp8 || !g_forms) return x;
    const Fp8Row row(x);
    for (size_t i = 0u; i < x.size(); ++i) x[i] = row.at(i);
    return x;
}
// A row of keys or values as the pages keep it.
std::vector<float> kept(std::vector<float> x) {
    for (size_t g = 0u; g_forms && g < x.size(); g += Fp4Group::kValues) {
        const Fp4Group packed(x.data() + g);
        for (size_t i = 0u; i < Fp4Group::kValues; ++i) x[g + i] = packed.at(i);
    }
    return x;
}
// Keys lie in their pages with the two values the rope turns side by side: that order says which 32 share a scale.
std::vector<float> kept_keys(const Shape& m, const std::vector<float>& x) {
    const auto at = [&](size_t i) { return m.pairs ? i : i / 128u * 128u + i % 128u / 2u + i % 2u * 64u; };
    std::vector<float> page(x.size()), out(x.size());
    for (size_t i = 0u; i < x.size(); ++i) page[i] = x[at(i)];
    page = kept(std::move(page));
    for (size_t i = 0u; i < x.size(); ++i) out[at(i)] = page[i];
    return out;
}
std::vector<float> mul(const Matrix& w, const std::vector<float>& x) { return stored(product(w, x)); }

// A product whose input lies split over the cards: each rounds and multiplies its part, the BF16 results are added.
std::vector<float> split_mul(const Shape& m, const Matrix& w, const std::vector<float>& x) {
    const size_t       part = x.size() / m.cards;
    std::vector<float> y(w.size(), 0.0f);
    for (size_t at = 0u; at < x.size(); at += part) {
        std::vector<float> own(x.size(), 0.0f);
        const auto         in = read_by(m, {x.begin() + std::ptrdiff_t(at), x.begin() + std::ptrdiff_t(at + part)});
        std::copy(in.begin(), in.end(), own.begin() + std::ptrdiff_t(at));
        const auto sum = mul(w, own);
        for (size_t n = 0u; n < y.size(); ++n) y[n] += sum[n];
        y = stored(std::move(y));
    }
    return y;
}

std::vector<float> rms(std::vector<float> x, double eps, const std::vector<float>* w = nullptr, float offset = 0.0f) {
    double s = 0.0;
    for (const float v : x) s += double(v) * v;
    const double inv = 1.0 / std::sqrt(s / static_cast<double>(x.size()) + eps);
    for (size_t i = 0u; i < x.size(); ++i) x[i] = static_cast<float>(x[i] * inv * (w ? (*w)[i] + offset : 1.0f));
    return stored(std::move(x));
}

void rotate(std::vector<float>& x, size_t at, uint32_t pos, double theta, bool pairs) {
    for (uint32_t i = 0u; i < 64u; ++i) {
        const double a = pos / std::pow(theta, i / 64.0), c = std::cos(a), s = std::sin(a);
        const size_t one = at + (pairs ? 2u * i : i), two = at + (pairs ? 2u * i + 1u : i + 64u);
        const double u = x[one], v = x[two];
        x[one] = static_cast<float>(u * c - v * s);
        x[two] = static_cast<float>(v * c + u * s);
    }
}

// A text with the streams after the embedding and every layer, and the logits, a row a position.
struct Chat {
    std::vector<int32_t> text;
    std::vector<Matrix>  stream;
    Matrix               logits;

    Chat(const Shape& m, std::vector<int32_t> t)
        : text(std::move(t)), stream(m.theta.size() + 1u, Matrix(text.size())), logits(text.size()) {}
};

Matrix attend(const Shape& m, const Matrix& q, const Matrix& k, const Matrix& v, bool window) {
    Matrix         out(q.size(), std::vector<float>(size_t(m.heads) * m.hd, 0.0f));
    const uint32_t group = m.heads / m.kv_heads;
    for (size_t r = 0u; r < q.size(); ++r) {
        const size_t begin = window && r + 1u > m.window ? r + 1u - m.window : 0u;
        for (uint32_t h = 0u; h < m.heads; ++h) {
            const size_t        kh = size_t(h / group) * m.hd, qh = size_t(h) * m.hd;
            std::vector<double> s;
            double              top = -1e300, sum = 0.0;
            for (size_t p = begin; p <= r; ++p) {
                double d = 0.0;
                for (uint32_t c = 0u; c < m.hd; ++c) d += double(q[r][qh + c]) * k[p][kh + c];
                s.push_back(d * m.query_scale / std::sqrt(double(m.hd)));
                top = std::max(top, s.back());
            }
            for (double& e : s) sum += e = std::exp(e - top);
            for (size_t p = begin; p <= r; ++p) {
                for (uint32_t c = 0u; c < m.hd; ++c) out[r][qh + c] += static_cast<float>(s[p - begin] / sum * v[p][kh + c]);
            }
        }
    }
    return out;
}

Matrix mixer(const Shape& m, const MemorySource& w, const std::string& p, double theta, const Matrix& x) {
    Matrix q, k, v, in;
    for (size_t r = 0u; r < x.size(); ++r) {
        in.push_back(read_by(m, x[r]));
        q.push_back(mul(w.at(p + "q_proj.weight"), in[r]));
        k.push_back(mul(w.at(p + "k_proj.weight"), in[r]));
        v.push_back(kept(mul(w.at(p + "v_proj.weight"), in[r])));
        for (Matrix* t : {&q, &k}) {
            for (size_t h = 0u; h < t->back().size(); h += m.hd) {
                const auto from = t->back().begin() + static_cast<std::ptrdiff_t>(h);
                const auto n    = rms({from, from + m.hd}, m.eps);
                std::copy(n.begin(), n.end(), from);
                if (theta > 0.0) rotate(t->back(), h, static_cast<uint32_t>(r), theta, m.pairs);
            }
            t->back() = stored(std::move(t->back()));
        }
        k.back() = kept_keys(m, k.back());
    }
    Matrix o = attend(m, q, k, v, theta > 0.0);
    for (size_t r = 0u; r < x.size(); ++r) {
        const auto g = mul(w.at(p + "gate_proj.weight"), in[r]);
        o[r]         = stored(std::move(o[r]));
        for (size_t c = 0u; c < g.size() && m.gate; ++c) o[r][c] /= 1.0f + std::exp(-g[c]);
        o[r] = split_mul(m, w.at(p + "o_proj.weight"), stored(std::move(o[r])));
    }
    return o;
}

std::vector<float> feed(const Shape& m, const MemorySource& w, const std::string& p, std::vector<float> x) {
    x          = read_by(m, std::move(x));
    auto       g = mul(w.at(p + "gate_proj.weight"), x);
    const auto u = mul(w.at(p + "up_proj.weight"), x);
    for (size_t i = 0u; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
    return split_mul(m, w.at(p + "down_proj.weight"), m.fp8 ? std::move(g) : stored(std::move(g)));
}

Matrix embedded(const Shape& m, const MemorySource& w, const std::vector<int32_t>& tokens) {
    Matrix h;
    for (const int32_t id : tokens) h.push_back(rms(w.at("model.text.embed_tokens.weight")[size_t(id)], m.eps));
    return h;
}

// Layer l over the streams `h` of a whole text.
Matrix layer(const Shape& m, const MemorySource& w, size_t l, Matrix h) {
    const std::string p     = "model.text.layers." + std::to_string(l) + ".";
    const auto        gamma = [&](const char* n) { return &w.at(p + n + ".weight").front(); };
    const auto        add   = [&](std::vector<float>& to, const std::vector<float>& y, const char* post) {
        const auto n = m.post_norms ? rms(y, m.post_eps, gamma(post), 1.0f) : y;
        for (size_t c = 0u; c < to.size(); ++c) to[c] += n[c];
        to = stored(std::move(to));
    };
    Matrix x;
    for (const auto& r : h) x.push_back(rms(r, m.eps, gamma("input_layernorm"), 1.0f));
    const Matrix a   = mixer(m, w, p + "self_attn.", m.theta[l], x);
    const char*  pre = m.post_norms ? "pre_feedforward_layernorm" : "post_attention_layernorm";
    for (size_t r = 0u; r < h.size(); ++r) {
        add(h[r], a[r], "post_attention_layernorm");
        add(h[r], feed(m, w, p + "mlp.", rms(h[r], m.eps, gamma(pre), 1.0f)), "post_feedforward_layernorm");
    }
    return h;
}

Matrix head(const Shape& m, const MemorySource& w, const Matrix& h) {
    Matrix out;
    for (const auto& r : h) {
        out.emplace_back();
        if (r.empty()) continue;
        out.back() = product(w.at("lm_head.weight"), read_by(m, rms(r, m.eps, &w.at("model.text.norm.weight").front())));
        for (float& v : out.back()) v *= static_cast<float>(m.multiplier);
    }
    return out;
}

Chat reference(const Shape& m, const MemorySource& w, const std::vector<int32_t>& tokens) {
    Chat c(m, tokens);
    c.stream[0] = embedded(m, w, tokens);
    for (size_t l = 0u; l < m.theta.size(); ++l) c.stream[l + 1u] = layer(m, w, l, c.stream[l]);
    c.logits = head(m, w, c.stream.back());
    return c;
}

// |got - want| / |want| of one row.
double off(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return 1e9;
    double d = 0.0, n = 0.0;
    for (size_t i = 0u; i < want.size(); ++i) {
        d += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        n += double(want[i]) * want[i];
    }
    return std::sqrt(d / n);
}

// ---------------------------------------------------------------------------------------- one rank over host memory

// Above one layer's rounding, below its faults: BF16 alone moves layer 0 by 0.09 (rounding() below, no fault), the
// engine's own order of the same roundings by up to 0.032; the smallest planted fault shows 0.19.
constexpr double kNear = 0.06;

struct Rig {
    explicit Rig(uint64_t capacity = 1ull << 30u) : hbm(0x0000001000000000ull, capacity, 4ull << 20u, 2u) {}

    banz::weights::SimulatedHbm  hbm;
    std::vector<uint8_t>         sram;  // the scratch, there once the matrix attention reaches for it
    banz::testing::FunctionalPort port{[this](uint64_t va, uint64_t n) {
        const uint64_t at = va - ge::kSyntheticCpuSramBaseAddr;
        if (va < ge::kSyntheticCpuSramBaseAddr || at + n > ge::kSramTotalBytes) return const_cast<uint8_t*>(hbm.at(va, n));
        if (sram.empty()) sram.assign(ge::kSramTotalBytes, 0xFFu);
        return sram.data() + at;
    }};
    dec::DecoderRank             rank;
    dec::CardRoom                room;

    // `watch` may put itself between the rank and the memory.
    bool start(const std::string& text, const dec::TensorSource& w, dec::RankOptions o, std::string& err,
               const std::function<void(banz::weights::DmaOps&)>& watch = {}) {
        ge::ModelGraphSpec spec;
        o.sram_base  = ge::kSyntheticCpuSramBaseAddr;
        o.sram_bytes = ge::kSramTotalBytes;
        if (!ge::ModelGraphSpec::parse_json(text, spec, &err) || !rank.compile(spec, o, &err)) return false;
        uint64_t va = 0x0000001800000000ull;
        if (!dec::placeholder_kernels(rank.kernels(), va, &err)) return false;
        for (const std::string& k : dec::decoder_kernel_names()) port.name_kernel(std::exchange(va, va + 512u), k);
        banz::weights::DmaOps ops = room.counted(hbm.ops());
        if (watch) watch(ops);
        return rank.load(w, std::move(ops), 4u, &err);
    }
    std::vector<float> values(uint64_t va, size_t n) const {
        std::vector<float> v(n);
        const uint8_t*     p = hbm.at(va, n * 2u);
        for (size_t i = 0u; p != nullptr && i < n; ++i) {
            uint16_t b = 0u;
            std::memcpy(&b, p + 2u * i, 2u);
            v[i] = banz::patch::bf16_to_f32(b);
        }
        return v;
    }
};

std::vector<int32_t> text_of(uint32_t n, uint32_t seed, uint32_t vocab) {
    std::mt19937         rng(seed);
    std::vector<int32_t> t(n);
    for (int32_t& v : t) v = static_cast<int32_t>(rng() % vocab);
    return t;
}

std::vector<dec::StepRow> rows_of(const std::vector<int32_t>& text, uint32_t begin, uint32_t end, int32_t slot) {
    std::vector<dec::StepRow> r;
    for (uint32_t p = begin; p < end; ++p) r.push_back({text[p], static_cast<int32_t>(p), slot});
    return r;
}

// Runs `rows`, slot by slot into `chats`: every layer's stream of each row, and the logits of the first `logit_rows`.
bool run_step(Rig& rig, const std::vector<dec::StepRow>& rows, uint32_t logit_rows, const std::map<int32_t, Chat*>& chats,
              const dec::SumOverRanks& sum, std::string& err) {
    dec::StepWatch watch;
    watch.stream = [&](int32_t layer, uint64_t va, uint64_t bytes, std::string*) {
        const auto   got   = rig.values(va, bytes / 2u);
        const size_t width = got.size() / rows.size();
        const bool   last  = size_t(layer + 2) == chats.begin()->second->stream.size();  // only rows with logits
        for (size_t r = 0u; r < (last ? logit_rows : rows.size()); ++r) {
            const auto at = got.begin() + static_cast<std::ptrdiff_t>(r * width);
            chats.at(rows[r].slot)->stream[size_t(layer + 1)][size_t(rows[r].position)].assign(at, at + static_cast<std::ptrdiff_t>(width));
        }
        return true;
    };
    if (!rig.rank.step(rows, logit_rows, rig.port, sum, watch, &err)) return false;
    for (uint32_t r = 0u; r < logit_rows; ++r) {
        if (!rig.rank.logits(r, chats.at(rows[r].slot)->logits[size_t(rows[r].position)], &err)) return false;
    }
    return true;
}

// The worst row of any layer, each computed from the engine's own stream before it; -1 in `at` is the embedding, one past
// the last layer the logits.
struct Verdict { double worst = 0.0; int at = -1; };

Verdict judge(const Shape& m, const MemorySource& w, const Chat& c, size_t rows) {
    Verdict    v;
    const auto hold = [&](const Matrix& want, const Matrix& got, int at) {
        for (size_t r = 0u; r < rows; ++r) {
            const double d = got[r].empty() ? 0.0 : off(got[r], want[r]);
            if (d > v.worst) v = {d, at};
        }
    };
    const auto first = [&](const Matrix& x) { return Matrix(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(rows)); };
    hold(embedded(m, w, {c.text.begin(), c.text.begin() + static_cast<std::ptrdiff_t>(rows)}), c.stream[0], -1);
    for (size_t l = 0u; l < m.theta.size(); ++l) hold(layer(m, w, l, first(c.stream[l])), c.stream[l + 1u], int(l));
    hold(head(m, w, first(c.stream.back())), c.logits, int(m.theta.size()));
    return v;
}

double check_chat(const Shape& m, const MemorySource& w, const Chat& c, size_t rows, const std::string& tag, double bar = kNear) {
    size_t seen = 0u, silent = 0u;  // rows without logits have no stream after the last layer
    for (size_t r = 0u; r < rows; ++r) {
        for (const Matrix& s : c.stream) seen += s[r].size() == m.hidden ? 1u : 0u;
        silent += c.logits[r].empty() ? 1u : 0u;
    }
    const bool whole = seen + silent == rows * c.stream.size() && silent < rows;
    check(whole, tag + ": a stream a layer, the embedding and a row");
    const Verdict v = whole ? judge(m, w, c, rows) : Verdict{1e9, -1};
    check(v.worst < bar, tag + ": off by " + std::to_string(v.worst) + " at layer " + std::to_string(v.at));
    std::printf("[INFO] %s: worst row %.5f off, at layer %d\n", tag.c_str(), v.worst, v.at);
    return v.worst;
}

// What the card holds: the matrices as they are stored (FP8: a byte a value and 4 a 128 rows), 4.25 bits a key or value.
void memory_forms(const Shape& m, const dec::DecoderRank& rank, const std::string& tag) {
    const uint64_t h = m.hidden, n = m.theta.size(), size = m.fp8 ? 1u : 2u, head = (m.vocab + 127u) / 128u * 128u;
    const uint64_t rows   = head + n * (m.heads * m.hd * (m.gate ? 3u : 2u) + 2u * m.kv_heads * m.hd + 3u * m.ffn);
    const uint64_t stored = rows * h * size, bf16 = m.vocab * h * 2u + (n * 4u + 1u) * h * 2u;
    const uint64_t slack  = rank.weights().bytes - std::min(rank.weights().bytes, stored);
    check(rank.weights().bytes >= stored && slack <= bf16 + (n * 12u + 4u) * 4096u,
          tag + ": weights take " + std::to_string(rank.weights().bytes) + " bytes, stored are " + std::to_string(stored));
    uint64_t values = 0u;
    for (const double t : m.theta) values += (t > 0.0 ? 128u : 256u) * uint64_t(m.kv_heads) * m.hd * 2u;
    check(rank.kv().bytes * 8u == values * 17u / 4u, tag + ": keys and values are not 4.25 bits each");
}

// A prompt in one piece with every layer's stream held against the reference, a second piece past the window, then
// decode steps over the wrap of the 128 row rings.
void one_chat(const Shape& m, const std::string& tag) {
    const MemorySource w(m);
    const auto         text = text_of(150u, 7u, m.vocab);
    Rig                rig;
    std::string        err;
    dec::RankOptions   o;
    o.context = 256u;
    o.max_rows = 88u;
    if (!rig.start(spec_text(m), w, o, err)) return check(false, tag + " start: " + err);
    check(rig.rank.kv().window_rows == 128u && rig.rank.kv().full_rows == 256u, tag + " ring rows");
    memory_forms(m, rig.rank, tag);
    Chat                       c(m, text);
    std::map<int32_t, Chat*>   chats{{0, &c}};
    bool                       ok = run_step(rig, rows_of(text, 0u, 40u, 0), 40u, chats, {}, err);
    // The rows with logits come first: the newest position leads its piece.
    auto piece = rows_of(text, 40u, 128u, 0);
    std::rotate(piece.begin(), piece.end() - 1, piece.end());
    ok = ok && run_step(rig, piece, 1u, chats, {}, err);
    for (uint32_t p = 128u; ok && p < 150u; ++p) ok = run_step(rig, rows_of(text, p, p + 1u, 0), 1u, chats, {}, err);
    check(ok, tag + ": " + err);
    if (ok) check_chat(m, w, c, text.size(), tag);
}

// A post norm, the add and the next norm as one launch (BANZ_CORE_FUSE_LAUNCHES=norms): every stream and logit bit for
// bit the plain step's, with two vector launches a layer less, the last layer one.
void fused_norms(const Shape& m) {
    const MemorySource w(m);
    const auto         text = text_of(44u, 7u, m.vocab);
    std::vector<Chat>  chat(2u, Chat(m, text));
    int                launches[2] = {}, fused[2] = {};
    for (const int on : {0, 1}) {
        Rig              rig;
        std::string      err;
        dec::RankOptions o;
        o.context  = 256u;
        o.max_rows = 40u;
        if (on == 1) setenv("BANZ_CORE_FUSE_LAUNCHES", "norms", 1);
        bool ok = rig.start(spec_text(m), w, o, err);
        unsetenv("BANZ_CORE_FUSE_LAUNCHES");
        const std::map<int32_t, Chat*> chats{{0, &chat[size_t(on)]}};
        ok = ok && run_step(rig, rows_of(text, 0u, 40u, 0), 40u, chats, {}, err);
        rig.port.launches.clear();
        for (uint32_t p = 40u; ok && p < 44u; ++p) ok = run_step(rig, rows_of(text, p, p + 1u, 0), 1u, chats, {}, err);
        if (!ok) return check(false, std::string("fused norms ") + (on == 1 ? "on: " : "off: ") + err);
        for (const auto& [kernel, n] : rig.port.launches) launches[on] += n;
        fused[on] = rig.port.launches[ge::kNormAddNormKernel];
    }
    // Four steps, two a layer; the last FFN's stays: the final norm runs over the rows with logits only.
    const int pairs = 4 * (2 * int(m.theta.size()) - 1);
    check(chat[0].stream == chat[1].stream && chat[0].logits == chat[1].logits, "fused norms change a value");
    check(fused[0] == 0 && fused[1] == pairs, "fused norm launches: " + std::to_string(fused[1]));
    check(launches[0] - launches[1] == pairs, "launches saved: " + std::to_string(launches[0] - launches[1]));
}

// SwiGLU and its FP8 codes cut over the cores (BANZ_CORE_FUSE_LAUNCHES=quant): two launches in place of one, every
// stream and logit bit for bit the plain step's.
void cut_quants(const Shape& m) {
    const MemorySource w(m);
    const auto         text = text_of(44u, 7u, m.vocab);
    std::vector<Chat>  chat(2u, Chat(m, text));
    int                cut[2] = {}, whole[2] = {};
    for (const int on : {0, 1}) {
        Rig              rig;
        std::string      err;
        dec::RankOptions o;
        o.context  = 256u;
        o.max_rows = 40u;
        if (on == 1) setenv("BANZ_CORE_FUSE_LAUNCHES", "quant", 1);
        bool ok = rig.start(spec_text(m), w, o, err);
        unsetenv("BANZ_CORE_FUSE_LAUNCHES");
        const std::map<int32_t, Chat*> chats{{0, &chat[size_t(on)]}};
        ok = ok && run_step(rig, rows_of(text, 0u, 40u, 0), 40u, chats, {}, err);
        for (uint32_t p = 40u; ok && p < 44u; ++p) ok = run_step(rig, rows_of(text, p, p + 1u, 0), 1u, chats, {}, err);
        if (!ok) return check(false, std::string("cut quants ") + (on == 1 ? "on: " : "off: ") + err);
        cut[on]   = rig.port.launches[ge::kRowQuantCutKernel];
        whole[on] = rig.port.launches[ge::kRowQuantKernel];
    }
    const int ffns = 5 * int(m.theta.size());  // five steps
    check(chat[0].stream == chat[1].stream && chat[0].logits == chat[1].logits, "cut quants change a value");
    check(cut[0] == 0 && cut[1] == 2 * ffns, "cut quant launches: " + std::to_string(cut[1]));
    check(whole[0] - whole[1] == ffns, "whole row quants saved: " + std::to_string(whole[0] - whole[1]));
}

// The scales, SwiGLU and FP8 codes behind a gate and up matrix as one launch (BANZ_CORE_FUSE_LAUNCHES=act) at a step of 40
// rows, not at one row: a launch in place of three there, every stream and logit bit for bit the cut form's.
void joined_quants(const Shape& m) {
    const MemorySource w(m);
    const auto         text = text_of(44u, 7u, m.vocab);
    std::vector<Chat>  chat(2u, Chat(m, text));
    int                joined[2] = {}, cut[2] = {}, scales[2] = {};
    for (const int on : {0, 1}) {
        Rig              rig;
        std::string      err;
        dec::RankOptions o;
        o.context  = 256u;
        o.max_rows = 40u;
        setenv("BANZ_CORE_FUSE_LAUNCHES", on == 1 ? "act,plain" : "quant", 1);
        bool ok = rig.start(spec_text(m), w, o, err);
        unsetenv("BANZ_CORE_FUSE_LAUNCHES");
        const std::map<int32_t, Chat*> chats{{0, &chat[size_t(on)]}};
        ok = ok && run_step(rig, rows_of(text, 0u, 40u, 0), 40u, chats, {}, err);
        for (uint32_t p = 40u; ok && p < 44u; ++p) ok = run_step(rig, rows_of(text, p, p + 1u, 0), 1u, chats, {}, err);
        if (!ok) return check(false, std::string("joined quants ") + (on == 1 ? "on: " : "off: ") + err);
        joined[on] = rig.port.launches[ge::kScaledRowQuantKernel];
        cut[on]    = rig.port.launches[ge::kRowQuantCutKernel];
        scales[on] = rig.port.launches[ge::kBlockScaleKernel];
        const int plain = rig.port.launches[ge::kRowQuantPlainKernel], old = rig.port.launches[ge::kRowQuantKernel];
        check(on == 1 ? plain > 0 && old == 0 : plain == 0 && old > 0, "plain quants: " + std::to_string(plain) + " new, " + std::to_string(old) + " old");
    }
    const int layers = int(m.theta.size());
    check(chat[0].stream == chat[1].stream && chat[0].logits == chat[1].logits, "joined quants change a value");
    check(joined[0] == 0 && joined[1] == layers, "joined quant launches: " + std::to_string(joined[1]));
    check(cut[0] - cut[1] == 2 * layers && scales[0] - scales[1] == layers, "a joined launch stands for three");
}

// A gate or a norm and the row quant behind it as one launch (BANZ_CORE_FUSED_ROW_QUANT_F8), alone and beside other
// fusions: how many fuse at a step of 40 rows and at one row, and the stream after each layer where a watcher reads it. With the
// rows between the two rounded to BF16 (FunctionalPort::round_between) every stream and logit is the plain step's bit for
// bit, so buffers, order and hooks are right; as the kernels are, without that rounding, each layer stays near the
// reference. `lost`: a kernel that is not loaded; its pairs stay two launches.
constexpr double kNearFused = 0.15;  // that rounding alone moves a layer by up to 0.103; the smallest planted fault shows 0.19
void fused_row_quants(const Shape& m, const char* fusions, bool rounded, std::vector<const char*> lost = {}) {
    const char *const  gate = banz::binders::kFusedSigmoidMulRowQuantKernel, *const norm = banz::binders::kFusedScaleNormRowQuantKernel;
    const MemorySource w(m);
    const auto         text = text_of(44u, 7u, m.vocab);
    std::vector<Chat>  chat(2u, Chat(m, text));
    std::map<std::string, int> n[2];
    const std::string  tag = std::string("fused row quants beside '") + fusions + "', " + std::to_string(lost.size()) + " kernels missing" + (rounded ? ", rounded between" : "");
    for (const int on : {0, 1}) {
        Rig              rig;
        std::string      err;
        dec::RankOptions o;
        o.context  = 256u;
        o.max_rows = 40u;
        rig.port.round_between = rounded;
        setenv("BANZ_CORE_FUSE_LAUNCHES", fusions, 1);
        if (on == 1) setenv("BANZ_CORE_FUSED_ROW_QUANT_F8", "1", 1);
        bool ok = rig.start(spec_text(m), w, o, err);
        for (const char* k : lost) const_cast<ge::TpcKernelSlot*>(rig.rank.kernels().find(k))->loaded = false;
        const std::map<int32_t, Chat*> chats{{0, &chat[size_t(on)]}};
        ok = ok && run_step(rig, rows_of(text, 0u, 40u, 0), 40u, chats, {}, err);
        for (uint32_t p = 40u; ok && p < 44u; ++p) ok = run_step(rig, rows_of(text, p, p + 1u, 0), 1u, chats, {}, err);
        unsetenv("BANZ_CORE_FUSE_LAUNCHES"), unsetenv("BANZ_CORE_FUSED_ROW_QUANT_F8");
        if (!ok) return check(false, tag + (on == 1 ? ", on: " : ", off: ") + err);
        n[on] = rig.port.launches;
    }
    const auto is_lost = [&](const char* k) { return std::find(lost.begin(), lost.end(), k) != lost.end(); };
    const auto quants  = [](std::map<std::string, int>& l) { return l[ge::kRowQuantKernel] + l[ge::kRowQuantPlainKernel]; };
    // Five steps. A layer's gate; the norms before the mixer (not of the first layer, which adds nothing) and before the FFN, and
    // the final one. With "norms" only the final one is left.
    const bool joined = std::string(fusions).find("norms") != std::string::npos;
    const int  layers = int(m.theta.size()), gates = is_lost(gate) ? 0 : 5 * layers, norms = is_lost(norm) ? 0 : 5 * (joined ? 1 : 2 * layers);
    check(n[0][gate] == 0 && n[0][norm] == 0, tag + ": none with the switch off");
    check(n[1][gate] == gates && n[1][norm] == norms, tag + ": " + std::to_string(n[1][gate]) + " gates and " + std::to_string(n[1][norm]) + " norms, not " + std::to_string(gates) + " and " + std::to_string(norms));
    const int post = n[1][ge::kFusedPostNormQuantKernel];
    const int expected_post = (joined && !is_lost(ge::kFusedPostNormQuantKernel)) ? n[0][ge::kNormAddNormKernel] : 0;
    check(n[0][ge::kFusedPostNormQuantKernel] == 0 && (post == expected_post || (!is_lost(norm) && post == 5 * (2 * layers - 1))),
          tag + ": post norms fused");
    check(n[0]["sigmoid_mul_bf16"] - n[1]["sigmoid_mul_bf16"] == gates && n[0]["residual_add_rms_norm_bf16"] - n[1]["residual_add_rms_norm_bf16"] == norms &&
              n[0][ge::kNormAddNormKernel] - n[1][ge::kNormAddNormKernel] == post &&
              quants(n[0]) - quants(n[1]) == gates + norms + post, tag + ": each stands for two launches");
    check(n[0][ge::kScaledRowQuantKernel] == n[1][ge::kScaledRowQuantKernel], tag + ": the other fusions stay");
    if (rounded || gates + norms == 0) check(chat[0].stream == chat[1].stream && chat[0].logits == chat[1].logits, tag + ": a value changes");
    check_chat(m, w, chat[1], text.size(), tag, kNearFused);
}

void fused_row_quant_forms() {
    const char *const gate = banz::binders::kFusedSigmoidMulRowQuantKernel, *const norm = banz::binders::kFusedScaleNormRowQuantKernel;
    Shape             m;
    m.theta = {500000.0, 0.0, 500000.0};
    for (const char* fusions : {"0", "act,plain", "norms,act,plain"}) for (const bool rounded : {true, false}) fused_row_quants(m, fusions, rounded);
    for (const auto& lost : {std::vector<const char*>{norm}, {gate}, {gate, norm}}) fused_row_quants(m, "norms,act,plain", false, lost);
    fused_row_quants(m, "0", false, {gate, norm});
}

// Attention on the matrix engine (BANZ_CORE_DECODER_MATRIX_ATTN) against the plain reference: a prompt in groups of 16
// rows, a second chat beside decode rows, decode rows over a wrapped ring; no vector attention launch is left.
// `form` pick: the same with the measured prices, which keep the matrix form over 4 bit pages.
struct Form {
    bool lines = false, pieces = false;  // merges by lines; prompt rows as whole pieces
};
void matrix_attention(const Shape& m, const std::string& tag, const char* form, Form with = {}) {
    const MemorySource w(m);
    const auto         a = text_of(200u, 7u, m.vocab), b = text_of(200u, 8u, m.vocab);
    Chat               one(m, a), two(m, b);
    const std::map<int32_t, Chat*> chats{{0, &one}, {1, &two}};
    Rig              rig;
    std::string      err;
    dec::RankOptions o;
    o.context = 256u, o.slots = 2u, o.max_rows = 145u;
    setenv("BANZ_CORE_DECODER_MATRIX_ATTN", form, 1);
    setenv("BANZ_CORE_DECODER_MERGE_LINES", with.lines ? "1" : "0", 1);
    setenv("BANZ_CORE_DECODER_PIECE_ATTN", with.pieces ? "1" : "0", 1);
    bool ok = rig.start(spec_text(m), w, o, err);
    unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
    unsetenv("BANZ_CORE_DECODER_MERGE_LINES");
    unsetenv("BANZ_CORE_DECODER_PIECE_ATTN");
    ok = ok && run_step(rig, rows_of(a, 0u, 145u, 0), 1u, chats, {}, err);  // the first row alone, nine groups
    std::vector<dec::StepRow> mixed = rows_of(a, 145u, 146u, 0);
    for (const dec::StepRow& r : rows_of(b, 0u, 64u, 1)) mixed.push_back(r);
    ok = ok && run_step(rig, mixed, 1u, chats, {}, err);
    std::vector<dec::StepRow> uneven = rows_of(a, 146u, 147u, 0);  // no whole group: every row reads alone
    for (const dec::StepRow& r : rows_of(b, 64u, 74u, 1)) uneven.push_back(r);
    ok = ok && run_step(rig, uneven, 1u, chats, {}, err);
    for (uint32_t i = 0u; ok && i < 3u; ++i) {
        std::vector<dec::StepRow> both = rows_of(a, 147u + i, 148u + i, 0);
        both.push_back(rows_of(b, 74u + i, 75u + i, 1).front());
        ok = run_step(rig, both, 2u, chats, {}, err);
    }
    check(ok, tag + ": " + err);
    if (!ok) return;
    check(rig.port.launches[ge::kRingAttnKernel] == 0 && rig.port.launches[dec::kMatrixSoftmaxKernel] > 0, tag + ": runs on the matrix engine");
    check((rig.port.launches[dec::kMatrixTileKernel] == 0) == with.lines && (rig.port.launches["merge by lines"] > 0) == with.lines, tag + ": the merge");
    check((rig.port.launches[ge::kPieceAttnKernel] > 0) == with.pieces && (rig.port.launches[ge::kPiecePairsKernel] > 0) == with.pieces, tag + ": whole pieces");
    check_chat(m, w, one, 150u, tag + ", chat 0");
    check_chat(m, w, two, 77u, tag + ", chat 1");
}

// A chat that writes beside a prompt past the next bucket of keys: its rows read their own bucket, the piece all of the prompt's.
// The prompt's worst row of so many may lie past kNear in any form: `bar`. Gives how far it is off the exact layers.
double writes_beside_a_deep_piece(bool pieces, double bar) {
    Shape m;
    m.theta = {500000.0, 0.0};
    m.window = 100u;
    const MemorySource w(m);
    const auto         a = text_of(1200u, 7u, m.vocab), b = text_of(80u, 8u, m.vocab);
    Chat               deep(m, a), writer(m, b);
    const std::map<int32_t, Chat*> chats{{0, &deep}, {1, &writer}};
    Rig              rig;
    std::string      err;
    dec::RankOptions o;
    o.context = 2048u, o.slots = 2u, o.max_rows = 145u;
    for (const char* name : {"BANZ_CORE_DECODER_MATRIX_ATTN", "BANZ_CORE_DECODER_MERGE_LINES", "BANZ_CORE_DECODER_PIECE_ATTN"}) setenv(name, pieces ? "1" : "0", 1);
    bool ok = rig.start(spec_text(m), w, o, err);
    for (const char* name : {"BANZ_CORE_DECODER_MATRIX_ATTN", "BANZ_CORE_DECODER_MERGE_LINES", "BANZ_CORE_DECODER_PIECE_ATTN"}) unsetenv(name);
    ok = ok && run_step(rig, rows_of(b, 0u, 65u, 1), 1u, chats, {}, err);
    for (uint32_t at = 0u; ok && at < 1015u; at += 145u) ok = run_step(rig, rows_of(a, at, at + 145u, 0), 1u, chats, {}, err);
    for (uint32_t i = 0u; ok && i < 2u; ++i) {
        std::vector<dec::StepRow> rows = rows_of(b, 65u + i, 66u + i, 1);
        for (const dec::StepRow& r : rows_of(a, 1015u + 64u * i, 1079u + 64u * i, 0)) rows.push_back(r);
        ok = run_step(rig, rows, 1u, chats, {}, err);
    }
    const std::string form = pieces ? ", whole pieces" : ", the vector form";
    check(ok, "a writer beside a deep prompt" + form + ": " + err);
    if (!ok) return 1e9;
    check((rig.port.launches[ge::kPieceAttnKernel] > 0) == pieces, "a writer beside a deep prompt" + form + ": the form");
    check_chat(m, w, writer, 67u, "a writer beside a deep prompt" + form);
    return check_chat(m, w, deep, 1143u, "a deep prompt" + form, bar);
}

// A chat that checks 16 rows beside a deep prompt's piece: its rows read one copy of their own bucket of keys, the piece its own.
void checks_beside_a_deep_piece() {
    Shape m;
    m.theta = {500000.0, 0.0};
    m.window = 100u;
    const MemorySource w(m);
    const auto         a = text_of(1200u, 7u, m.vocab), b = text_of(120u, 8u, m.vocab);
    Chat               deep(m, a), writer(m, b);
    const std::map<int32_t, Chat*> chats{{0, &deep}, {1, &writer}};
    Rig              rig;
    std::string      err;
    dec::RankOptions o;
    o.context = 2048u, o.slots = 2u, o.max_rows = 145u, o.row_buckets = true;
    const char* const names[] = {"BANZ_CORE_DECODER_MERGE_LINES", "BANZ_CORE_DECODER_PIECE_ATTN", "BANZ_CORE_DECODER_SHARED_CHECKS"};
    for (const char* name : names) setenv(name, "1", 1);
    setenv("BANZ_CORE_DECODER_MATRIX_ATTN", "pick", 1);
    bool ok = rig.start(spec_text(m), w, o, err);
    for (const char* name : names) unsetenv(name);
    unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
    const auto lead = [](const std::vector<int32_t>& t, uint32_t from, uint32_t to, int32_t slot) {  // the row that is read first
        auto rows = rows_of(t, to - 1u, to, slot);
        for (const dec::StepRow& r : rows_of(t, from, to - 1u, slot)) rows.push_back(r);
        return rows;
    };
    ok = ok && run_step(rig, lead(b, 0u, 65u, 1), 1u, chats, {}, err);
    for (uint32_t at = 0u; ok && at < 1032u; at += 129u) ok = run_step(rig, lead(a, at, at + 129u, 0), 1u, chats, {}, err);
    const auto alone = rig.port.launches[dec::kMatrixSoftmaxKernel];
    for (uint32_t i = 0u; ok && i < 2u; ++i) {
        std::vector<dec::StepRow> rows = rows_of(b, 65u + 16u * i, 81u + 16u * i, 1);
        for (const dec::StepRow& r : rows_of(a, 1032u + 64u * i, 1096u + 64u * i, 0)) rows.push_back(r);
        ok = run_step(rig, rows, 16u, chats, {}, err);
    }
    check(ok, "checks beside a deep prompt: " + err);
    if (!ok) return;
    const auto waves = rig.port.launches[dec::kMatrixSoftmaxKernel] - alone;
    check(size_t(waves) == 2u * m.theta.size(), "sixteen checked rows are one wave a layer: " + std::to_string(waves) + " in two steps");
    check_chat(m, w, writer, 97u, "checks beside a deep prompt");
    check_chat(m, w, deep, 1160u, "a deep prompt beside checks", 0.15);
}

// The rows of a prompt step as whole pieces: each chat's run in powers of two, the largest first.
void rows_as_pieces() {
    std::vector<dec::StepRow> rows{{1, 900, 0}};
    for (int32_t i = 0; i < 272; ++i) rows.push_back({1, 600 + i, 0});
    for (int32_t i = 0; i < 48; ++i) rows.push_back({1, i, 1});
    check(dec::piece_rows(rows, 1u) == std::vector<uint32_t>{256u, 16u, 32u, 16u}, "a step's pieces");
    check(dec::piece_rows(std::span(rows).first(1u), 1u).empty(), "no pieces without prompt rows");
}

// Beside a deep prompt the rows that write are laid out for their own chats' keys, the prompt's piece for all of its own.
void writers_beside_a_prompt() {
    std::vector<dec::StepRow> rows{{1, 90, 2}, {1, 700, 3}};
    for (int32_t i = 0; i < 64; ++i) rows.push_back({1, 5000 + i, 0});
    dec::AttentionRows reads = dec::attention_rows(rows, 2u, 65536u, true);
    dec::cut_pieces(rows, 65536u, true, reads);
    check(reads.keys == 5120u && reads.single_keys == 1024u && reads.pieces == std::vector<uint32_t>{64u}, "writers keep their own bucket of keys");
    rows[1] = {1, 5064, 0};  // the prompt's own last row among them
    reads   = dec::attention_rows(rows, 2u, 65536u, true);
    dec::cut_pieces(rows, 65536u, true, reads);
    check(reads.keys == 5120u && reads.single_keys == 0u, "a deep single row needs the step's bucket");

    ge::TpcLaunchParams keys;
    keys.srfs       = {std::bit_cast<uint32_t>(0.088f), 0u, 0u, 0u, 2u, 3u};
    keys.tensors    = std::vector<ge::BlockTpcTensor>(10u);
    keys.tensors[0] = banz_mme_attn::make_tpc_4d(1ull << 40u, ge::kTpcDtBf16, 128u, 32u, 66u, 1u);
    for (const size_t t : {1u, 3u}) keys.tensors[t] = banz_mme_attn::make_tpc_4d(2ull << 40u, ge::kTpcDtUint8, 256u, 34u, 1u, 1024u);
    keys.tensors[5] = banz_mme_attn::make_tpc_4d(3ull << 40u, ge::kTpcDtInt32, 512u, 66u, 1u, 1u);
    dec::MatrixAttention::Card card;
    card.sram_bytes = 40u << 20u;
    card.upload = [](const std::vector<int32_t>&, uint64_t& va, std::string*) { return va = 4ull << 40u, true; };
    dec::MatrixAttention form({2u, 65536u, dec::kSharedRows, {64u}, 1024u}, std::move(card));
    dec::LaunchGroups    out;
    std::string          err;
    check(form.launches(keys, out, &err), "writers beside a prompt: " + err);
    const std::string said = form.shape();
    check(said.find("2 rows (1 a reader) over 1024 keys") != std::string::npos && said.find("a piece of 64 rows over 65536 keys") != std::string::npos,
          "the plan of writers beside a prompt: " + said);
}

// BANZ_CORE_DECODER_WHOLE_STEPS: a step of prompt rows that nobody wants an answer from is whole pieces, its first row too, and
// what is missing to a power of two are copies of the last row: one piece, not one for each half that is left.
void prompt_steps_alone() {
    const auto run = [](int32_t from, int32_t rows, int32_t slot) {
        std::vector<dec::StepRow> r;
        for (int32_t p = from; p < from + rows; ++p) r.push_back({1, p, slot});
        return r;
    };
    std::vector<dec::StepRow> body = run(5000, 256, 0), last = run(5256, 173, 0), beside = run(5000, 64, 0);
    last.insert(last.begin(), {1, 5429, 0});    // the row that is read leads
    beside.insert(beside.begin(), {1, 90, 1});  // a chat that writes
    check(dec::leads_piece(body, 1u) && !dec::leads_piece(last, 1u) && !dec::leads_piece(beside, 1u) && !dec::leads_piece(body, 2u) &&
              !dec::leads_piece(std::span(body).first(1u), 1u), "the first row of a piece, not one that is read");

    const auto reads_of = [](std::span<const dec::StepRow> rows, uint32_t alone) {
        dec::AttentionRows a = dec::attention_rows(rows, alone, 65536u, true);
        if (a.singles < rows.size()) dec::cut_pieces(rows, 65536u, true, a);
        return a;
    };
    dec::AttentionRows reads = reads_of(body, 0u);
    check(reads.singles == 0u && reads.keys == 6144u && reads.single_keys == 0u && reads.pieces == std::vector<uint32_t>{256u}, "a full step is one piece");
    const auto some = dec::grouped_rows(std::span(body).first(40u), 0u, 0u, 257u, true);
    check(some.size() == 64u && some[39].position == 5039 && some[40].position == 5039 && some[63].position == 5039, "copies of the last row");
    const auto halves = dec::grouped_rows(last, 1u, 1u, 257u), whole = dec::grouped_rows(last, 1u, 1u, 257u, true);
    reads = reads_of(whole, 1u);
    check(halves.size() == 257u && reads_of(halves, 1u).pieces.size() > 3u, "today a last step falls in halves");
    check(whole.size() == 257u && reads.singles == 1u && reads.pieces == std::vector<uint32_t>{256u}, "a last step is one piece behind its row");
    check(dec::grouped_rows(body, 0u, 0u, 257u).empty() && dec::grouped_rows(run(0, 257, 0), 0u, 0u, 257u, true).empty(), "nothing past the room");
}

// The whole model through such steps, against the exact layers: no launch of the form of single rows while nobody is read.
void whole_steps(const Shape& m, const std::string& tag) {
    const MemorySource w(m);
    const auto         a = text_of(300u, 7u, m.vocab);
    Chat               one(m, a);
    const std::map<int32_t, Chat*> chats{{0, &one}};
    Rig              rig;
    std::string      err;
    dec::RankOptions o;
    o.context = 384u, o.max_rows = 129u, o.row_buckets = true;
    const char* const names[] = {"BANZ_CORE_DECODER_MATRIX_ATTN", "BANZ_CORE_DECODER_MERGE_LINES", "BANZ_CORE_DECODER_PIECE_ATTN", "BANZ_CORE_DECODER_WHOLE_STEPS"};
    for (const char* name : names) setenv(name, "1", 1);
    bool ok = rig.start(spec_text(m), w, o, err);
    for (const char* name : names) unsetenv(name);
    ok = ok && run_step(rig, rows_of(a, 0u, 128u, 0), 1u, chats, {}, err) && run_step(rig, rows_of(a, 128u, 256u, 0), 1u, chats, {}, err);
    check(ok && rig.port.launches[ge::kPieceAttnKernel] > 0 && rig.port.launches[dec::kMatrixSoftmaxKernel] == 0, tag + ": no row reads alone: " + err);
    ok = ok && run_step(rig, rows_of(a, 256u, 257u, 0), 1u, chats, {}, err);
    check(ok && rig.port.launches[dec::kMatrixSoftmaxKernel] > 0, tag + ": then the row that is read: " + err);
    if (ok) check_chat(m, w, one, 257u, tag);
}

// Which launches run in place of a bound vector launch: its own where the prices favour the vector form, else the matrix
// form's; rows behind the single ones always take the matrix form, and without the pick nothing keeps the vector form.
void picked_launches() {
    ge::TpcLaunchParams keys;
    keys.srfs    = {std::bit_cast<uint32_t>(0.088f), 0u, 0u, 0u, 2u, 3u};
    keys.tensors = std::vector<ge::BlockTpcTensor>(10u);
    const auto launches = [&](bool pick, double box_ns, uint32_t rows, uint32_t singles) {
        keys.tensors[0] = banz_mme_attn::make_tpc_4d(1ull << 40u, ge::kTpcDtBf16, 128u, 32u, rows, 1u);
        for (const size_t t : {1u, 3u}) keys.tensors[t] = banz_mme_attn::make_tpc_4d(2ull << 40u, ge::kTpcDtUint8, 256u, 34u, 1u, 512u);
        keys.tensors[5] = banz_mme_attn::make_tpc_4d(3ull << 40u, ge::kTpcDtInt32, 32u, rows, 1u, 1u);
        dec::MatrixAttention::Card card;
        card.sram_bytes = 40u << 20u;
        card.pick       = pick;
        card.rates      = at::kGroupedRatesPages;
        card.rates.vector_ns_box = box_ns;
        card.upload = [](const std::vector<int32_t>&, uint64_t& va, std::string*) { return va = 4ull << 40u, true; };
        dec::MatrixAttention form({singles, 2048u}, std::move(card));
        dec::LaunchGroups    first, second;
        std::string          err;
        auto                 merge = keys;
        merge.srfs[1]              = 1u;
        const bool ok = form.launches(keys, first, &err) && form.launches(merge, second, &err);
        check(ok, "picked launches: " + err);
        const auto count = [](const dec::LaunchGroups& g) { size_t n = 0u; for (const auto& x : g) n += x.size(); return n; };
        return std::pair<size_t, size_t>{count(first), count(second)};
    };
    using Counts = std::pair<size_t, size_t>;
    check(launches(true, 0.0, 1u, 1u) == Counts{1u, 1u}, "a cheap vector form keeps its two launches");
    check(launches(true, 40000.0, 1u, 1u) == Counts{6u, 0u}, "one wave of the matrix form over 4 bit pages");
    check(launches(true, 0.0, 17u, 1u).first > 6u, "groups of rows run on the matrix engine");
    check(launches(false, 0.0, 1u, 1u) == Counts{6u, 0u}, "without the pick the matrix form always runs");
}

// Nine chats on two key heads: the pick runs twelve rows, two full waves of a window each, not the bucket of sixteen.
void wave_rows(const Shape& m) {
    for (const bool pick : {false, true}) {
        const MemorySource w(m);
        const auto         a = text_of(9u, 7u, m.vocab);
        Rig                rig;
        std::string        err;
        dec::RankOptions   o;
        o.context = 256u, o.slots = 9u, o.max_rows = 32u, o.row_buckets = true;
        setenv("BANZ_CORE_DECODER_MATRIX_ATTN", pick ? "pick" : "1", 1);
        bool ok = rig.start(spec_text(m), w, o, err);
        unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
        std::vector<dec::StepRow> rows;
        for (int32_t s = 0; s < 9; ++s) rows.push_back({a[size_t(s)], 0, s});
        ok = ok && rig.rank.step(rows, 9u, rig.port, {}, {}, &err);
        check(ok, "nine chats: " + err);
        std::vector<float> out;
        std::string        none;
        check(ok && rig.rank.logits(11u, out, &none) && rig.rank.logits(12u, out, &none) != pick, pick ? "nine chats: twelve rows" : "nine chats: sixteen rows");
    }
}

// The rows a serving rank feeds: copies fill groups, chats apart, nothing past the room.
void grouped_steps() {
    std::vector<dec::StepRow> rows;
    for (const int32_t s : {0, 1, 2}) rows.push_back({5, 40 + s, s});  // three with logits
    for (int32_t p = 0; p < 20; ++p) rows.push_back({p, p, 3});
    for (int32_t p = 7; p < 12; ++p) rows.push_back({p, p, 4});
    const auto g = dec::grouped_rows(rows, 3u, 4u, 200u);
    const auto l = dec::attention_rows(g, 4u, 4096u);
    check(g.size() == 4u + 4u * 16u && l.singles == 4u && l.keys == 512u, "three groups filled up to four behind four rows");
    check(g[3].slot == 2 && g[4u + 19u].position == 19 && g[4u + 31u].position == 19 && g[4u + 32u].slot == 4, "copies of a run's last row");
    check(dec::grouped_rows(rows, 3u, 4u, 60u).size() == 4u + 48u, "three groups when four do not fit");
    check(dec::grouped_rows(rows, 3u, 4u, 40u).empty(), "none when three do not fit");
    check(dec::attention_rows(rows, 3u, 4096u).singles == rows.size(), "rows that fill no groups read alone");
    std::vector<dec::StepRow> far{{1, 1023, 0}, {1, 1024, 1}};
    check(dec::attention_rows(far, 2u, 1536u).keys == 1536u && dec::attention_rows({far.data(), 1u}, 1u, 4096u).keys == 1024u, "the bucket of keys");
    // Quarters: the smallest of 5, 6, 7, 8 eighths of the power of two that holds the keys, and the old buckets to 4,096.
    for (uint32_t keys = 1u; keys <= 200001u; keys += keys < 9000u ? 1u : 97u) {
        const uint32_t whole = dec::key_bucket(int32_t(keys) - 1, 1u << 20u), fine = dec::key_bucket(int32_t(keys) - 1, 1u << 20u, true);
        const bool right = whole <= 4096u ? fine == whole : fine >= keys && fine - keys < whole / 8u && fine % 1024u == 0u && fine <= whole;
        if (!right || whole != std::max(512u, std::bit_ceil(keys))) return check(false, "the bucket of " + std::to_string(keys) + " keys");
    }
    const std::vector<dec::StepRow> deep{{1, 4096, 0}};
    check(dec::attention_rows(deep, 1u, 65536u).keys == 8192u && dec::attention_rows(deep, 1u, 65536u, true).keys == 5120u &&
              dec::attention_rows(deep, 1u, 4608u, true).keys == 4608u, "quarters of a bucket, inside the context");
}

// A watched step hands out its launches, each with its own time when asked for.
void timed_launches(const Shape& m) {
    for (const bool timed : {false, true}) {
        Rig              rig;
        std::string      err;
        dec::RankOptions o;
        size_t           ops = 0u, with_time = 0u;
        dec::StepWatch   watch;
        o.context       = 256u;
        o.max_rows      = 8u;
        o.time_launches = timed;
        watch.trace     = [&](const banz::StepExecTrace& done) {
            ops = done.ops.size();
            for (const auto& op : done.ops) with_time += op.elapsed_us > 0.0 ? 1u : 0u;
        };
        const bool ok = rig.start(spec_text(m), MemorySource(m), o, err) &&
                        rig.rank.step(rows_of(text_of(8u, 3u, m.vocab), 0u, 8u, 0), 1u, rig.port, {}, watch, &err);
        check(ok && ops > 0u && with_time == (timed ? ops : 0u),
              std::to_string(with_time) + " of " + std::to_string(ops) + " launches have a time: " + err);
    }
}

// Mixed step with row_buckets + matrix attention shifts prompt rows in `laid_rows` and fires layer -1 before layer 0's norm.
void watched_stream_rows_laid_out(const Shape& m) {
    const MemorySource w(m);
    const auto         t0 = text_of(16u, 31u, m.vocab);
    const auto         t1 = text_of(16u, 32u, m.vocab);
    const auto         t2 = text_of(16u, 33u, m.vocab);
    const auto         tp = text_of(16u, 34u, m.vocab);
    std::vector<dec::StepRow> mixed;
    mixed.push_back({t0[0], 0, 0});
    mixed.push_back({t1[0], 0, 1});
    mixed.push_back({t2[0], 0, 2});
    for (uint32_t i = 0u; i < 8u; ++i) mixed.push_back({tp[i], static_cast<int32_t>(i), 3});

    auto run_once = [&](bool overwrite_slot3, std::vector<dec::StepRow>& got_laid, std::vector<float>& got_l0, bool& saw_emb) {
        Rig              rig;
        std::string      err;
        dec::RankOptions o;
        o.context     = 256u;
        o.slots       = 4u;
        o.max_rows    = 32u;
        o.row_buckets = true;
        setenv("BANZ_CORE_DECODER_MATRIX_ATTN", "1", 1);
        const bool started = rig.start(spec_text(m), w, o, err);
        unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
        if (!started) {
            check(false, "watched_stream_rows_laid_out start: " + err);
            return false;
        }
        dec::StepWatch watch;
        watch.stream_rows = [&](int32_t layer, uint64_t va, uint64_t bytes, std::span<const dec::StepRow> laid, std::string* e) {
            if (layer == -1) {
                saw_emb = true;
                got_laid.assign(laid.begin(), laid.end());
                if (overwrite_slot3) {
                    const size_t row_elems = m.hidden;
                    const size_t row_bytes = row_elems * 2u;
                    if (bytes < laid.size() * row_bytes) {
                        if (e) *e = "stream smaller than laid_rows";
                        return false;
                    }
                    uint8_t* dst = const_cast<uint8_t*>(rig.hbm.at(va, bytes));
                    std::vector<uint16_t> patch(row_elems, banz::patch::f32_to_bf16_rtne(2.5f));
                    for (size_t i = 0u; i < laid.size(); ++i) {
                        if (laid[i].slot == 3) std::memcpy(dst + i * row_bytes, patch.data(), row_bytes);
                    }
                }
            } else if (layer == 0) {
                got_l0 = rig.values(va, bytes / 2u);
            }
            return true;
        };
        const bool ok = rig.rank.step(mixed, 3u, rig.port, {}, watch, &err);
        if (!ok) check(false, "watched_stream_rows_laid_out step: " + err);
        return ok;
    };

    std::vector<dec::StepRow> laid_base, laid_mod;
    std::vector<float>        l0_base, l0_mod;
    bool                      emb_base = false, emb_mod = false;
    if (!run_once(false, laid_base, l0_base, emb_base)) return;
    if (!run_once(true, laid_mod, l0_mod, emb_mod)) return;

    check(emb_base && emb_mod, "stream_rows fired layer -1 before layer 0");
    check(laid_base.size() > mixed.size(), "grouped_rows padded mixed step: " + std::to_string(laid_base.size()) + " > " + std::to_string(mixed.size()));
    check(laid_base.size() > 3u && laid_base[3].slot != 3, "slot 3 shifted past row 3 in laid_rows");
    check(l0_base.size() == l0_mod.size() && !l0_base.empty(), "layer 0 stream sizes match");
    size_t slot3_changed = 0u, slot012_changed = 0u;
    const size_t width = m.hidden;
    for (size_t i = 0u; i < laid_base.size(); ++i) {
        double d = 0.0;
        for (size_t j = 0u; j < width; ++j) {
            d += std::abs(double(l0_mod[i * width + j]) - double(l0_base[i * width + j]));
        }
        if (laid_base[i].slot == 3 && d > 1.0) ++slot3_changed;
        if (laid_base[i].slot >= 0 && laid_base[i].slot < 3 && d > 1e-5) ++slot012_changed;
    }
    check(slot3_changed == static_cast<size_t>(std::count_if(laid_base.begin(), laid_base.end(), [](const dec::StepRow& r) { return r.slot == 3; })),
          "every slot 3 row changed at layer 0: " + std::to_string(slot3_changed));
    check(slot012_changed == 0u, "slots 0..2 untouched by slot 3 splice: " + std::to_string(slot012_changed));
}

// Two chats: one decodes while the other's prompt runs in the same step, slots swapped against the order of arrival.
void two_chats(const Shape& m) {
    const MemorySource w(m);
    const auto         a = text_of(60u, 11u, m.vocab), b = text_of(50u, 12u, m.vocab);
    Rig                rig;
    std::string        err;
    dec::RankOptions   o;
    o.context  = 256u;
    o.slots    = 2u;
    o.max_rows = 64u;
    if (!rig.start(spec_text(m), w, o, err)) return check(false, "two chats start: " + err);
    Chat                     ca(m, a), cb(m, b);
    std::map<int32_t, Chat*> chats{{1, &ca}, {0, &cb}};
    auto                     mixed = rows_of(a, 50u, 51u, 1);
    for (const auto& r : rows_of(b, 0u, 30u, 0)) mixed.push_back(r);
    bool ok = run_step(rig, rows_of(a, 0u, 50u, 1), 1u, chats, {}, err) && run_step(rig, mixed, 1u, chats, {}, err) &&
              run_step(rig, rows_of(b, 30u, 31u, 0), 1u, chats, {}, err);
    for (uint32_t s = 0u; ok && s < 4u; ++s) {
        auto both = rows_of(a, 51u + s, 52u + s, 1);
        both.push_back(rows_of(b, 31u + s, 32u + s, 0).front());
        ok = run_step(rig, both, 2u, chats, {}, err);
    }
    check(ok, "two chats: " + err);
    if (!ok) return;
    check_chat(m, w, ca, 55u, "chat a, decoding beside b's prompt");
    check_chat(m, w, cb, 35u, "chat b");
}

// Four ranks from the one card tensors, the sums over the ranks as the collective.
void four_cards(const Shape& m) {
    const MemorySource                w(m);
    const auto                        text = text_of(41u, 21u, m.vocab);
    banz::RankOrderReduce             reduce(4u);
    std::vector<Chat>                 part(4u, Chat(m, text));
    std::vector<std::string>          errs(4u);
    std::vector<std::thread>          ranks;
    const auto body = [&](uint32_t r) {
        Rig              rig;
        dec::RankOptions o;
        o.world    = 4u;
        o.rank     = r;
        o.context  = 256u;
        o.max_rows = 40u;
        const dec::SumOverRanks sum = [&](uint64_t va, uint64_t values, std::string* e) {
            return reduce.all_reduce(r, const_cast<uint8_t*>(rig.hbm.at(va, values * 2u)), values * 2u,
                                     banz::ReduceDtype::Bf16, e);
        };
        const std::map<int32_t, Chat*> chats{{0, &part[r]}};
        const bool ok = rig.start(spec_text(m), w, o, errs[r]) &&
                        run_step(rig, rows_of(text, 0u, 40u, 0), 1u, chats, sum, errs[r]) &&
                        run_step(rig, rows_of(text, 40u, 41u, 0), 1u, chats, sum, errs[r]);
        if (!ok) reduce.abort();
    };
    for (uint32_t r = 0u; r < 4u; ++r) ranks.emplace_back(body, r);
    for (auto& t : ranks) t.join();
    bool ok = true;
    for (uint32_t r = 0u; r < 4u; ++r) {
        check(errs[r].empty(), "rank " + std::to_string(r) + ": " + errs[r]);
        ok = ok && errs[r].empty() && part[r].stream == part[0].stream;
        for (size_t p = 0u; r > 0u && p < text.size(); ++p) {
            part[0].logits[p].insert(part[0].logits[p].end(), part[r].logits[p].begin(), part[r].logits[p].end());
        }
    }
    check(ok, "every rank holds the same streams");
    Shape split = m;
    split.cards = 4u;
    if (ok) check_chat(split, w, part[0], text.size(), "four cards");
}

// What BF16 storage, and what FP8 activations with 4 bit keys and values, move in the logits of this made up model.
void rounding(const Shape& m) {
    const MemorySource w(m);
    const auto         text = text_of(40u, 7u, m.vocab);
    const Chat         bf   = reference(m, w, text);
    g_bf16                  = false;
    const Chat exact        = reference(m, w, text);
    g_forms                 = false;
    const Chat plain        = reference(m, w, text);
    g_bf16 = g_forms        = true;
    std::printf("[INFO] FP8 activations and 4 bit keys and values against neither: logits %.4f\n",
                off(exact.logits[39], plain.logits[39]));
    std::printf("[INFO] BF16 against FP32 reference: embedding %.4f", off(bf.stream[0][39], exact.stream[0][39]));
    for (size_t l = 1u; l < bf.stream.size(); ++l) std::printf(", L%zu %.4f", l - 1u, off(bf.stream[l][39], exact.stream[l][39]));
    std::printf(", logits %.4f\n", off(bf.logits[39], exact.logits[39]));
}

// The check itself: a text run with one trait changed is far off somewhere.
void planted_faults(const Shape& m) {
    const MemorySource w(m);
    const auto         text = text_of(40u, 7u, m.vocab);
    const auto         far  = [&](const char* what, auto change) {
        Shape other = m;
        change(other);
        const Verdict v = judge(m, w, reference(other, w, text), text.size());
        check(v.worst > 2.0 * kNear, std::string("a wrong ") + what + " shows only " + std::to_string(v.worst));
        std::printf("[INFO] planted, a wrong %s: %.4f at layer %d\n", what, v.worst, v.at);
    };
    far("window", [](Shape& s) { s.window = 17u; });
    far("rope on the full layer", [](Shape& s) { s.theta[3] = 500000.0; s.window = 40u; });
    far("query scale", [](Shape& s) { s.query_scale = 1.0; });
    far("rope pairing", [](Shape& s) { s.pairs = true; });
    far("gate", [](Shape& s) { s.gate = false; });
    far("FP8 rounding", [](Shape& s) { s.fp8 = false; });
    far("norms after", [](Shape& s) { s.post_norms = false; });
}

void refusals(const Shape& m) {
    std::string      err;
    dec::RankOptions o;
    o.context  = 256u;
    o.max_rows = 8u;
    MemorySource w(m);
    {
        Rig rig;
        if (!rig.start(spec_text(m), w, o, err)) return check(false, "refusals start: " + err);
        check(!rig.rank.step(rows_of(text_of(9u, 1u, m.vocab), 0u, 9u, 0), 1u, rig.port, {}, {}, &err), "9 rows of 8");
        const std::vector<dec::StepRow> bad_slot{{1, 0, 1}}, twice{{1, 0, 0}, {2, 0, 0}}, far_out{{1, 256, 0}};
        check(!rig.rank.step(bad_slot, 1u, rig.port, {}, {}, &err), "a slot outside");
        check(!rig.rank.step(twice, 1u, rig.port, {}, {}, &err), "a position twice");
        check(!rig.rank.step(far_out, 1u, rig.port, {}, {}, &err), "a position outside");
    }
    w.drop("model.text.layers.2.self_attn.gate_proj.weight");
    Rig rig;
    err.clear();
    const bool started = rig.start(spec_text(m), w, o, err);
    check(!started && err.find("layers.2.self_attn.gate_proj") != std::string::npos,
          "a missing tensor is named: " + err);
    Rig unread;
    err.clear();
    check(!unread.start(spec_text(m, "\"no_such_key\":1,"), MemorySource(m), o, err), "an unread spec key is refused");
    Shape part  = m;
    part.rotary = 64u;
    Rig half;
    err.clear();
    check(!half.start(spec_text(part), MemorySource(part), o, err) && err.find("rope") != std::string::npos,
          "halves that turn in a part of a head are refused: " + err);
    Shape weighted        = m;
    weighted.head_weights = true;
    Rig heads;
    err.clear();
    check(!heads.start(spec_text(weighted), MemorySource(weighted), o, err) && err.find("in pairs") != std::string::npos,
          "a weight of the head norms under a rope over halves is refused: " + err);
}

// The 4 bit KV policy is on, and there is no other form: a spec with one, or with matrices stored in another type than
// it runs, is refused.
void native_only(const Shape& m) {
    std::string               err;
    dec::RankOptions          o;
    banz::act::ActivationPlan plan;
    o.max_rows   = 8u;
    o.sram_base  = ge::kSyntheticCpuSramBaseAddr;
    o.sram_bytes = ge::kSramTotalBytes;
    const auto planned = [&](const Shape& shape) {
        ge::ModelGraphSpec spec;
        dec::DecoderRank   rank;
        err.clear();
        return ge::ModelGraphSpec::parse_json(spec_text(shape), spec, &err) && rank.compile(spec, o, &err) &&
               dec::placeholder_kernels(rank.kernels(), 0x1000ull, &err) && rank.plan_only(8u, 1u, plan, &err);
    };
    check(planned(m), "4 bit rings under the 4 bit KV policy: " + err);
    for (const char* dtype : {"bf16", "fp8_e4m3", "int4_symmetric_group32"}) {
        Shape other = m;
        other.kv    = dtype;
        check(!planned(other) && err.find(dtype) != std::string::npos, std::string("a KV dtype of ") + dtype + ": " + err);
    }
    for (const bool fp8 : {true, false}) {
        Shape stored = m, run = m;
        stored.fp8 = fp8;
        run.fp8    = !fp8;
        Rig rig;
        o.context = 256u;
        err.clear();
        check(!rig.start(spec_text(run), MemorySource(stored), o, err) && err.find("stay as they are stored") != std::string::npos,
              "matrices stored in another type: " + err);
    }
}

std::string file_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

// A text through a packed model: `prompt` rows as one piece, then a row a step, every row with logits.
int dump_model(const std::string& spec, const std::string& pack, const std::string& tokens, const std::string& out,
               uint32_t prompt, uint32_t layers, uint32_t limit) {
    Rig                  rig(layers == 0u ? 1ull << 30u : 14ull << 30u);
    dec::PackSource      source;
    dec::RankOptions     o;
    std::string          err;
    const std::string    raw = file_text(tokens);
    std::vector<int32_t> text(raw.size() / 4u);
    std::memcpy(text.data(), raw.data(), text.size() * 4u);
    if (limit != 0u) text.resize(std::min<size_t>(text.size(), limit));
    for (uint32_t l = 0u; l < layers; ++l) o.layers.push_back(l);
    o.context  = 256u;
    o.max_rows = prompt;
    const auto write = [&](const std::string& name, const void* data, size_t bytes) {
        std::ofstream f(out + "/" + name, std::ios::binary | std::ios::app);
        return bool(f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes)));
    };
    dec::StepWatch watch;
    watch.stream = [&](int32_t layer, uint64_t va, uint64_t bytes, std::string*) {
        return write("stream." + std::to_string(layer + 1) + ".bf16", rig.hbm.at(va, bytes), bytes);
    };
    bool ok = source.open(pack + "/rank0.bnzw", &err) && rig.start(file_text(spec), source, o, err);
    for (uint32_t at = 0u; ok && at < text.size();) {
        const uint32_t n = at == 0u ? prompt : 1u;
        ok               = rig.rank.step(rows_of(text, at, at + n, 0), n, rig.port, {}, watch, &err);
        for (uint32_t r = 0u; ok && r < n; ++r) {
            std::vector<float> l;
            ok = rig.rank.logits(r, l, &err) && write("logits.0.f32", l.data(), l.size() * 4u);
        }
        at += n;
    }
    std::printf("%s dump of %zu tokens %s\n", ok ? "PASS" : "FAIL", text.size(), err.c_str());
    return ok ? 0 : 1;
}

// The part of its own `steps`: prompt steps that nobody reads (BANZ_CORE_DECODER_WHOLE_STEPS).
void prompt_steps() {
    prompt_steps_alone();
    whole_steps(Shape{}, "whole prompt steps");
    Shape far;
    far.window = 100u;
    far.theta  = {500000.0, 0.0};
    whole_steps(far, "whole prompt steps, a window of 100");
    Shape sixteen;
    sixteen.heads = 32u;
    whole_steps(sixteen, "whole prompt steps, 16 heads a key head");
}

int finish() {
    std::printf("%s test_core_decoder: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const auto number = [&](int i) { return argc > i ? static_cast<uint32_t>(std::stoul(argv[i])) : 0u; };
    if (argc >= 6) return dump_model(argv[1], argv[2], argv[3], argv[4], number(5), number(6), number(7));
    if (argc == 2 && std::string(argv[1]) == "steps") return prompt_steps(), finish();
    if (argc == 2 && std::string(argv[1]) == "fused") return fused_row_quant_forms(), finish();
    if (argc == 2 && std::string(argv[1]) == "beside") return checks_beside_a_deep_piece(), finish();
    const Shape full;
    native_only(full);
    one_chat(full, "one chat");
    Shape plain;
    plain.post_norms = false;
    plain.gate       = false;
    one_chat(plain, "without gate and norms after");
    Shape wide;
    wide.fp8 = false;
    one_chat(wide, "matrices stored in BF16");
    Shape pairs;
    pairs.pairs = true;
    one_chat(pairs, "rope in neighbouring pairs");
    fused_norms(full);
    cut_quants(full);
    joined_quants(full);
    Shape wide_ffn;
    wide_ffn.ffn   = 2432u;  // three chunks, the last a half turn
    wide_ffn.theta = {500000.0};
    cut_quants(wide_ffn);
    joined_quants(wide_ffn);
    grouped_steps();
    picked_launches();
    rows_as_pieces();
    writers_beside_a_prompt();
    writes_beside_a_deep_piece(true, 1.1 * writes_beside_a_deep_piece(false, 0.1));  // no worse than the old form
    wave_rows(full);
    for (const char* form : {"1", "pick"}) {
        matrix_attention(full, std::string("matrix attention ") + form, form);
    Shape far;
    far.window = 100u;
    far.theta  = {500000.0, 0.0};
        matrix_attention(far, std::string("matrix attention, a window of 100, ") + form, form);
        matrix_attention(full, std::string("whole pieces ") + form, form, {.pieces = true});
        matrix_attention(far, std::string("whole pieces, a window of 100, ") + form, form, {.pieces = true});
    }
    Shape sixteen = full;  // query heads a key head: a line of the merge
    sixteen.heads = 32u;
    matrix_attention(sixteen, "matrix attention, merges by lines", "pick", {.lines = true});
    sixteen.window = 100u;
    matrix_attention(sixteen, "matrix attention, merges by lines, a window of 100", "pick", {.lines = true});
    matrix_attention(sixteen, "whole pieces beside merges by lines, a window of 100", "pick", {.lines = true, .pieces = true});
    sixteen.window = full.window;
    matrix_attention(sixteen, "whole pieces beside merges by lines", "pick", {.lines = true, .pieces = true});
    timed_launches(full);
    watched_stream_rows_laid_out(full);
    two_chats(full);
    four_cards(full);
    rounding(full);
    planted_faults(full);
    refusals(full);
    return finish();
}
