// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz_mg_vision.hpp"
#include <cstdlib>
#include <functional>
#include <optional>
#if __has_include("banz/mme_cache.hpp")
#include "banz/mme_cache.hpp"
#endif

namespace banz::mg_vision {

inline bool card_enabled(const char* vision = std::getenv("BANZ_CORE_MG_VISION"),
                         const char* card = std::getenv("BANZ_CORE_MG_VISION_CARD")) noexcept {
    auto one = [](const char* s) { return s && s[0] == '1' && s[1] == '\0'; };
    return one(vision) && one(card);
}

// Synchronous calls on the rank owner. Unsupported means no command was
// submitted. A launch failure must never be retried as a smaller GEMM.
enum class MmeResult { done, unsupported, failed };
struct Gemm {
    uint32_t m, k, n;
    uint64_t a, b, c; // row-major BF16 [M,K], BF16 [N,K], FP32 [M,N]
    static constexpr unsigned trans_a = 0, trans_b = 1;
};

template<class Allocation>
struct CardOps {
    using Alloc = Allocation; // ge::HbmAlloc on card, with dev_va and bytes
    std::function<bool(uint64_t, Alloc&, std::string&)> alloc;
    std::function<void(Alloc&)> release; // nonthrowing
    std::function<bool(uint64_t, const void*, uint64_t, std::string&)> put;
    std::function<bool(uint64_t, void*, uint64_t, std::string&)> get;
    std::function<MmeResult(const Gemm&, std::string&)> mme_gemm;
};

// Bind the checkout's exact_mme_template lookup and synchronous LaunchPort
// submission. Copy a descriptor only on the first use of a distinct shape.
// lookup(key) returns optional<ge::MmeDescriptorTemplate> or a nullable pointer.
template<class Key, class DType, class Descriptor, class Lookup, class Launch>
auto cached_mme_gemm(Lookup exact_mme_template, Launch launch) {
    return [lookup = std::move(exact_mme_template), launch = std::move(launch),
            cache = std::map<Key, std::optional<Descriptor>>{}]
           (const Gemm& g, std::string& err) mutable {
        const Key key{g.m, g.k, g.n, DType::BF16, g.trans_a, g.trans_b, DType::FP32, 1u};
        auto it = cache.find(key);
        if (it == cache.end()) {
            auto t = lookup(key);
            it = cache.emplace(key, t ? std::optional<Descriptor>(*t) : std::nullopt).first;
        }
        if (!it->second) return MmeResult::unsupported;
        return launch(*it->second, g.a, g.b, g.c, err) ? MmeResult::done : MmeResult::failed;
    };
}

#if __has_include("banz/mme_cache.hpp")
template<class Lookup, class Launch>
auto exact_mme_gemm(Lookup lookup, Launch launch) {
    return cached_mme_gemm<ge::MmeShapeKey, ge::MmeDType, ge::MmeDescriptorTemplate>(
        std::move(lookup), std::move(launch));
}
#endif

namespace detail {
inline constexpr uint32_t tile_rows = 256, row_quantum = 64;

struct CardLayout {
    uint64_t a, c, bytes;
    template<class L>
    explicit CardLayout(const L& layout) {
        uint64_t k = 0, n = 0;
        for (const auto& [name,t] : layout.tensors) {
            if (!name.ends_with(".w") || name == "pos.w" || t.cols == 1) continue;
            k = std::max(k, uint64_t(t.cols));
            n = std::max(n, uint64_t(t.rows));
        }
        auto align = [](uint64_t v) { return (v+255u) & ~uint64_t(255); };
        a = align(layout.size);
        c = align(a + tile_rows*k*sizeof(uint16_t));
        bytes = align(c + tile_rows*n*sizeof(float));
    }
};

// Owned by the encoder, destroyed before the checked mapping and before Dev.
template<class Dev, class L>
class CardLinear {
    using Weights = tower::detail::Weights<L>;
    Dev& dev_;
    CardLayout layout_;
    typename Dev::Alloc arena_{};
    mutable std::vector<uint16_t> packed_;

    static void check(bool ok, const std::string& err, const char* op) {
        if (!ok) throw std::runtime_error(std::string(op) + ": " + err);
    }
public:
    CardLinear(const Weights& weights, Dev& dev) : dev_(dev), layout_(weights.layout()) {
        std::string err;
        check(dev_.alloc(layout_.bytes, arena_, err), err, "vision HBM allocation");
        try {
            if (arena_.bytes < layout_.bytes || arena_.dev_va % 256 ||
                arena_.dev_va > UINT64_MAX-layout_.bytes)
                throw std::runtime_error("invalid vision HBM arena");
            const auto data = weights.bytes();
            // Keep every transfer within the decoder's staging pool.
            constexpr size_t chunk = 64u << 20;
            for (size_t at = 0; at < data.size(); at += chunk)
                check(dev_.put(arena_.dev_va+at, data.data()+at, std::min(chunk, data.size()-at), err),
                      err, "vision weight upload");
        } catch (...) {
            dev_.release(arena_);
            throw;
        }
    }
    CardLinear(const CardLinear&) = delete;
    CardLinear& operator=(const CardLinear&) = delete;
    ~CardLinear() { dev_.release(arena_); }

    tower::Floats operator()(const Weights& weights, std::span<const float> x,
                             const std::string& key, bool bias) const {
        const auto& w = weights.layout().tensors.at(key+".w");
        const auto b = bias ? weights.get(key+".b") : tower::detail::Weight{};
        const uint32_t k = w.cols, n = w.rows;
        tower::detail::require(!x.empty() && x.size()%k == 0, "vision linear input width");
        const size_t rows = x.size()/k;
        tower::Floats out(rows*n);
        const uint64_t base = arena_.dev_va;
        std::string err;
        // Prefer the smallest available shape covering the tail. If none
        // covers it, use the largest available tile and continue.
        unsigned missing = 0;
        for (size_t first = 0; first < rows;) {
            uint32_t m = 0;
            for (uint32_t candidate = row_quantum; candidate <= tile_rows; candidate *= 2) {
                if (missing & candidate) continue;
                m = candidate;
                if (m >= rows-first) break;
            }
            if (!m) throw std::runtime_error(key+" unsupported MME tiles for K="+std::to_string(k)+
                                            " N="+std::to_string(n));
            const uint32_t count = uint32_t(std::min<size_t>(m, rows-first));
            const Gemm g{m, k, n, base+layout_.a, base+w.offset, base+layout_.c};
            const size_t used = size_t(count)*k;
            packed_.resize(size_t(m)*k);
            tower::detail::for_rows<true>(int(used), [&](int i) {
                packed_[i] = tower::to_bf16(x[first*k+i]);
            });
            std::fill(packed_.begin()+used, packed_.end(), uint16_t{0});
            check(dev_.put(g.a, packed_.data(), packed_.size()*2, err), err, "vision input DMA");
            const auto status = dev_.mme_gemm(g, err);
            if (status == MmeResult::unsupported) {
                missing |= m;
                continue;
            }
            if (status != MmeResult::done)
                throw std::runtime_error(key+" MME "+std::to_string(m)+"x"+std::to_string(k)+"x"+
                    std::to_string(n)+" failed: "+err);
            float* dst = out.data()+first*n;
            check(dev_.get(g.c, dst, size_t(count)*n*sizeof(float), err), err, "vision result DMA");
            if (bias) tower::detail::for_rows<true>(count, [&](int row) {
                for (uint32_t j = 0; j < n; ++j) dst[size_t(row)*n+j] += b[j];
            });
            first += count;
        }
        return out;
    }
};
} // namespace detail

// One instance per rank-0 owner, serialized with decoder work. Dev outlives it.
template<class Dev, class L = tower::ModelLayout>
class MgVisionCard {
    using Encoder = tower::detail::Encoder<L, detail::CardLinear<Dev,L>>;
    BasicVisionTower<Encoder> tower_;
public:
    bool init(const std::string& dir, Dev& dev, std::string* err) {
        if (tower_.config().lm_dim) return fail(err, "vision card already initialized");
        return tower_.init_with(dir, err, dev);
    }
    auto config() const { return tower_.config(); }
    bool encode_stage_file(const std::string& path, OverrideRows* rows, std::vector<int8_t>* types,
                           std::string* err) {
        if (!rows || !types) return fail(err, "missing vision output");
        OverrideRows result;
        std::vector<int8_t> tags;
        try {
            if (!tower_.encode_stage_file(path, &result, &tags, err)) return false;
        } catch (const std::exception& ex) { return fail(err, ex.what()); }
        *rows = std::move(result);
        *types = std::move(tags);
        return true;
    }
};
} // namespace banz::mg_vision
