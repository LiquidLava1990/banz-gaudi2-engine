// SPDX-License-Identifier: Apache-2.0
#pragma once

// A made up drafter that fills a block of tokens (ge::BlockDrafterSpec): its shape, its weights in host memory and a plain
// reference of its block, written from the formulas in tools/banz_ref_block_drafter.py. As in test_core_decoder.cpp,
// which a test takes in whole before this file, the reference rounds where the engine stores: BF16 between two launches,
// FP8 rows into a product, 4 bit keys and values.

namespace banz::testing {

struct DrafterShape {
    uint32_t layers = 2u, heads = 8u, kv_heads = 2u, hd = 128u, ffn = 512u, window = 40u, block = 8u, rank = 128u;
    int32_t  mask = 3;
    double   eps = 1e-5, theta = 500000.0;
    bool     pairs = false;  // the rope turns value 2i with 2i + 1; else value i with i + 64
    std::vector<uint32_t> taps{0u, 2u};
};

// Rows of 512 values: a convolution's corrections, a quarter of them, are then whole blocks of 128.
inline Shape drafted_target() {
    Shape m;
    m.hidden = 512u;
    m.theta  = {500000.0, 0.0, 500000.0, 500000.0};
    return m;
}

inline std::string with_drafter(std::string spec, const DrafterShape& d) {
    const auto  n = [](auto v) { return std::to_string(v); };
    std::string taps;
    for (const uint32_t t : d.taps) taps += (taps.empty() ? "" : ",") + n(t);
    spec.pop_back();
    return spec + ",\"decode_loop\":{\"kind\":\"Speculative\",\"speculation\":{\"block_drafter\":{\"num_layers\":" + n(d.layers) +
           ",\"num_attention_heads\":" + n(d.heads) + ",\"num_key_value_heads\":" + n(d.kv_heads) + ",\"head_dim\":128," +
           "\"dense_intermediate_size\":" + n(d.ffn) + ",\"norm_eps\":1e-05,\"rope_theta\":500000.0,\"sliding_window_size\":" +
           n(d.window) + ",\"block_size\":" + n(d.block) + ",\"mask_token_id\":" + n(d.mask) + ",\"target_layer_ids\":[" + taps +
           "],\"conv_taps\":2,\"conv_group\":16,\"selector_rank\":" + n(d.rank) + ",\"selector_top_k\":16}}}}";
}

class DrafterSource final : public dec::TensorSource {
public:
    DrafterSource(const DrafterShape& d, uint32_t hidden, uint32_t vocab) {
        const uint32_t h = hidden, q = d.heads * d.hd, kv = d.kv_heads * d.hd;
        add("fc.weight", h, h * uint32_t(d.taps.size()), 0.05f, 0.0f, true);
        add("hidden_norm.weight", 1u, h, 0.1f, 1.0f, false);
        add("norm.weight", 1u, h, 0.1f, 1.0f, false);
        add("candidate_selector.hidden_projection.weight", d.rank, h, 0.05f, 0.0f, true);
        add("candidate_selector.predecessor_codebook", vocab, d.rank, 0.3f, 0.0f, false);
        add("candidate_selector.successor_codebook", vocab, d.rank, 0.3f, 0.0f, false);
        for (uint32_t l = 0u; l < d.layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.", f = p + "mlp.";
            for (const char* n : {"input_layernorm", "post_attention_layernorm"}) add(p + n + ".weight", 1u, h, 0.1f, 1.0f, false);
            for (const char* n : {"q_norm", "k_norm"}) add(a + n + ".weight", 1u, d.hd, 0.1f, 1.0f, false);
            for (const char* n : {"attention_conv", "mlp_conv"}) {
                add(p + n + ".base_kernel", 4u, h, 0.2f, 0.4f, false);
                add(p + n + ".kernel_projection.weight", h / 4u, h, 0.01f, 0.0f, true);
            }
            add(a + "q_proj.weight", q, h, 0.05f, 0.0f, true);
            add(a + "k_proj.weight", kv, h, 0.05f, 0.0f, true);
            add(a + "v_proj.weight", kv, h, 0.05f, 0.0f, true);
            add(a + "o_proj.weight", h, q, 0.05f, 0.0f, true);
            add(f + "gate_proj.weight", d.ffn, h, 0.05f, 0.0f, true);
            add(f + "up_proj.weight", d.ffn, h, 0.05f, 0.0f, true);
            add(f + "down_proj.weight", h, d.ffn, 0.05f, 0.0f, true);
        }
    }
    const Matrix& at(const std::string& name) const { return t_.at(name); }

    std::vector<std::string> names() const override {
        std::vector<std::string> out;
        for (const auto& [n, v] : t_) out.push_back(n);
        return out;
    }
    bool shape(const std::string& name, uint64_t& rows, uint64_t& cols, dec::Stored& as) const override {
        const auto it = t_.find(name);
        if (it == t_.end()) return false;
        rows = it->second.size(), cols = it->second[0].size();
        as = scale_.count(name) != 0u ? dec::Stored::Fp8 : dec::Stored::Bf16;
        return true;
    }
    bool read(const std::string& name, uint64_t row, uint64_t rows, uint64_t col, uint64_t cols, uint8_t* out,
              std::string*) const override {
        const Matrix& m  = t_.at(name);
        const auto    sc = scale_.find(name);
        for (uint64_t i = 0u; i < rows * cols; ++i) {
            const uint64_t r = row + i / cols;
            const float    v = m[r][col + i % cols];
            if (sc != scale_.end()) out[i] = Fp8Row::nearest(v / sc->second[r / 128u]);
            const uint16_t b = patch::f32_to_bf16_rtne(v);
            if (sc == scale_.end()) std::memcpy(out + 2u * i, &b, 2u);
        }
        return true;
    }
    bool scales(const std::string& name, uint64_t block, uint64_t blocks, float* out, std::string*) const override {
        std::copy_n(scale_.at(name).begin() + std::ptrdiff_t(block), blocks, out);
        return true;
    }

private:
    void add(const std::string& name, uint32_t rows, uint32_t cols, float spread, float mean, bool fp8) {
        std::normal_distribution<float> g(mean, spread);
        Matrix                          m(rows, std::vector<float>(cols));
        for (auto& r : m) for (float& v : r) v = patch::bf16_to_f32(patch::f32_to_bf16_rtne(g(rng_)));
        for (uint32_t b = 0u; fp8 && b < rows; b += 128u) {
            std::vector<float> flat;
            for (uint32_t r = b; r < std::min(b + 128u, rows); ++r) flat.insert(flat.end(), m[r].begin(), m[r].end());
            const Fp8Row packed(flat);
            for (size_t i = 0u; i < flat.size(); ++i) m[b + i / cols][i % cols] = packed.at(i);
            scale_[name].push_back(packed.scale);
        }
        t_[name] = std::move(m);
    }
    std::mt19937                              rng_{77u};
    std::map<std::string, Matrix>             t_;
    std::map<std::string, std::vector<float>> scale_;
};

class BlockReference {
public:
    BlockReference(const DrafterShape& d, const DrafterSource& w, const Matrix& embed, const Matrix& head)
        : d_(d), w_(&w), embed_(&embed), head_(&head), k_(d.layers), v_(d.layers) {}

    Matrix stream;  // the block's rows after the last layer of the last draft

    // The target's rows after the read layers, joined, of the token at `pos`; what stood there and after is gone.
    void feed(size_t pos, const std::vector<float>& joined) {
        const auto c = rms(times("fc.weight", joined), d_.eps, vec("hidden_norm.weight"));
        for (uint32_t l = 0u; l < d_.layers; ++l) {
            k_[l].resize(pos), v_[l].resize(pos);
            keys(l, c, pos, k_[l], v_[l]);
        }
    }

    std::vector<int32_t> draft(int32_t anchor, size_t pos, uint32_t depth) {
        Matrix x;
        for (uint32_t b = 0u; b < d_.block; ++b) x.push_back((*embed_)[size_t(b == 0u ? anchor : d_.mask)]);
        for (uint32_t l = 0u; l < d_.layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            half(x, p + "input_layernorm.weight", p + "attention_conv", [&](const Matrix& y) { return attention(l, y, pos); });
            half(x, p + "post_attention_layernorm.weight", p + "mlp_conv", [&](const Matrix& y) { return ffn(p + "mlp.", y); });
        }
        stream = x;
        return walk(x, anchor, depth);
    }
    // The drafts from a block's rows after the last layer.
    std::vector<int32_t> walk(const Matrix& x, int32_t anchor, uint32_t depth) const {
        std::vector<int32_t> out;
        for (uint32_t b = 1u; b <= depth; ++b) out.push_back(pick(rms(x[b], d_.eps, vec("norm.weight")), b == 1u ? anchor : out.back()));
        return out;
    }

private:
    const std::vector<float>* vec(const std::string& n) const { return &w_->at(n).front(); }
    std::vector<float>        times(const std::string& n, const std::vector<float>& x) const {
        return mul(w_->at(n), read_by(Shape{}, x));
    }

    // Heads of `x` normed, turned by their position and stored; then kept in 4 bits when `keep`.
    std::vector<float> heads(std::vector<float> x, const std::string& norm, size_t pos, bool keep) const {
        for (size_t h = 0u; h < x.size(); h += d_.hd) {
            const auto n = rms({x.begin() + std::ptrdiff_t(h), x.begin() + std::ptrdiff_t(h + d_.hd)}, d_.eps, vec(norm));
            std::copy(n.begin(), n.end(), x.begin() + std::ptrdiff_t(h));
            rotate(x, h, uint32_t(pos), d_.theta, d_.pairs);
        }
        x = stored(std::move(x));
        Shape order;
        order.pairs = d_.pairs;
        return keep ? kept_keys(order, x) : x;
    }
    void keys(uint32_t l, const std::vector<float>& x, size_t pos, Matrix& k, Matrix& v) const {
        const std::string p = "layers." + std::to_string(l) + ".self_attn.";
        k.push_back(heads(times(p + "k_proj.weight", x), p + "k_norm.weight", pos, true));
        v.push_back(kept(times(p + "v_proj.weight", x)));
    }

    Matrix attention(uint32_t l, const Matrix& x, size_t pos) const {
        const std::string p = "layers." + std::to_string(l) + ".self_attn.";
        Matrix            k(k_[l].begin(), k_[l].begin() + std::ptrdiff_t(pos)), v(v_[l].begin(), v_[l].begin() + std::ptrdiff_t(pos)), out;
        for (size_t b = 0u; b < x.size(); ++b) keys(l, x[b], pos + b, k, v);
        const size_t begin = k.size() > d_.window ? k.size() - d_.window : 0u;
        for (size_t b = 0u; b < x.size(); ++b) {
            const auto q = heads(times(p + "q_proj.weight", x[b]), p + "q_norm.weight", pos + b, false);
            out.push_back(times(p + "o_proj.weight", stored(sees(q, k, v, begin))));
        }
        return out;
    }
    std::vector<float> sees(const std::vector<float>& q, const Matrix& k, const Matrix& v, size_t begin) const {
        std::vector<float> o(q.size(), 0.0f);
        for (size_t h = 0u; h < d_.heads; ++h) {
            const size_t        kh = h / (d_.heads / d_.kv_heads) * d_.hd, qh = h * d_.hd;
            std::vector<double> s;
            for (size_t p = begin; p < k.size(); ++p) {
                double dot = 0.0;
                for (size_t c = 0u; c < d_.hd; ++c) dot += double(q[qh + c]) * k[p][kh + c];
                s.push_back(dot / std::sqrt(double(d_.hd)));
            }
            const double top = *std::max_element(s.begin(), s.end());
            double       sum = 0.0;
            for (double& e : s) sum += e = std::exp(e - top);
            for (size_t i = 0u; i < s.size(); ++i) {
                for (size_t c = 0u; c < d_.hd; ++c) o[qh + c] += float(s[i] / sum * v[begin + i][kh + c]);
            }
        }
        return o;
    }
    Matrix ffn(const std::string& p, const Matrix& x) const {
        Matrix out;
        for (const auto& r : x) {
            auto       g = times(p + "gate_proj.weight", r);
            const auto u = times(p + "up_proj.weight", r);
            for (size_t i = 0u; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
            out.push_back(times(p + "down_proj.weight", g));
        }
        return out;
    }

    // out[b] = sum over t = 0, 1 of (base[side, t] + correction[b, side, t, c / 16]) * in[b - t].
    Matrix conv(const Matrix& x, const std::string& name, const Matrix& delta, size_t side) const {
        const Matrix& base   = w_->at(name + ".base_kernel");
        const size_t  groups = x[0].size() / 16u;
        Matrix        out    = x;
        for (size_t b = 0u; b < x.size(); ++b) {
            for (size_t c = 0u; c < x[b].size(); ++c) {
                const auto kernel = [&](size_t t) { return base[2u * side + t][c] + delta[b][(2u * side + t) * groups + c / 16u]; };
                out[b][c] = kernel(0u) * x[b][c] + (b > 0u ? kernel(1u) * x[b - 1u][c] : 0.0f);
            }
            out[b] = stored(std::move(out[b]));
        }
        return out;
    }
    template <typename Inner>
    void half(Matrix& x, const std::string& norm, const std::string& name, const Inner& inner) const {
        Matrix h, delta;
        for (const auto& r : x) h.push_back(rms(r, d_.eps, vec(norm)));
        for (const auto& r : h) delta.push_back(times(name + ".kernel_projection.weight", r));
        const Matrix y = conv(inner(conv(h, name, delta, 0u)), name, delta, 1u);
        for (size_t b = 0u; b < x.size(); ++b) {
            for (size_t c = 0u; c < x[b].size(); ++c) x[b][c] += y[b][c];
            x[b] = stored(std::move(x[b]));
        }
    }

    int32_t pick(const std::vector<float>& h, int32_t before) const {
        const auto                           logits = mul(*head_, read_by(Shape{}, h));
        const auto                           link   = times("candidate_selector.hidden_projection.weight", h);
        const auto&                          pre    = w_->at("candidate_selector.predecessor_codebook")[size_t(before)];
        const Matrix&                        post   = w_->at("candidate_selector.successor_codebook");
        std::vector<std::pair<float, int32_t>> best;
        for (size_t i = 0u; i < logits.size(); ++i) best.emplace_back(-logits[i], int32_t(i));
        std::sort(best.begin(), best.end());
        int32_t chosen = -1;
        float   top    = 0.0f;
        for (size_t c = 0u; c < 16u; ++c) {
            float score = -best[c].first;
            for (size_t r = 0u; r < link.size(); ++r) score += pre[r] * link[r] * post[size_t(best[c].second)][r];
            if (chosen < 0 || score > top) chosen = best[c].second, top = score;
        }
        return chosen;
    }

    DrafterShape         d_;
    const DrafterSource* w_;
    const Matrix*        embed_;
    const Matrix*        head_;
    std::vector<Matrix>  k_, v_;  // [layer][position]
};

}  // namespace banz::testing
