// What today's Qwen4 TP1 loader puts on the card, worked out on the host from a pack file: a port of the data movement of
// tools/banz_qwen4_runner.cpp load_weights_transposed (the line numbers below are that file at base 48be509), written
// with the runner's own constants and loops and none of the planner's code. The planner's image is proven equal to it.
//
// Pre-shifted N-fastest packs with pre-packed c2 scales (the live qwen4_tp1_g2fp8_nfast_c2) take the 0-transpose,
// 0-halving branch; the oracle refuses any other pack.
#pragma once

#include "banz/bnzw_loader.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace oracle {

constexpr uint32_t kNumLayers = 40, kNumExperts = 256, kHidden = 2048, kMoeInter = 512, kMoeGateUp = 1024;
constexpr uint32_t kHidden4 = 8192, kHcLowRank = 256; // runner: kHidden4, kHcLowRank (hyper-connection mixers)

struct Block {
    std::string arena;
    uint64_t    offset = 0u;
    uint64_t    bytes  = 0u;
    uint32_t    crc    = 0u;
};

struct Sizes {
    uint64_t dense = 0u, prep = 0u, experts = 0u, c2 = 0u, up_t = 0u, down_s2 = 0u, hc_fp8 = 0u, head_fp8 = 0u;
};

inline uint64_t align_up(uint64_t v, uint64_t a = 256u) { return (v + a - 1u) & ~(a - 1u); }

inline uint32_t crc(const uint8_t* p, uint64_t n) { return ge::bnzw_crc32_update(0u, p, static_cast<size_t>(n)); }

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct Pack {
    ge::BnzwLoader loader;
    const uint8_t* payload = nullptr;
    const uint8_t* base    = nullptr;
    size_t         size    = 0u;

    ~Pack() {
        if (base != nullptr) ::munmap(const_cast<uint8_t*>(base), size);
    }
    bool open(const std::string& path, std::string* err) {
        if (!loader.open(path, true, err)) return false;
        const int fd = ::open(path.c_str(), O_RDONLY);
        struct stat st {};
        if (fd < 0 || ::fstat(fd, &st) != 0) return false;
        size = static_cast<size_t>(st.st_size);
        void* m = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        base    = static_cast<const uint8_t*>(m);
        payload = base + loader.header().data_offset;
        return true;
    }
};

// Phase A (runner 14815 to 14887): every tensor that is not an MTP, routed expert or dense FP8 scale tensor, in TOC order,
// each at the next 256 B boundary; the arena is rounded to 4096.
inline void dense_blocks(const Pack& pk, std::vector<Block>& out, Sizes& sz) {
    uint64_t doff = 0u;
    for (const auto& e : pk.loader.manifest().tensors) {
        const bool mtp   = e.name.size() >= 4u && e.name.compare(0, 4, "mtp.") == 0;
        const bool exp   = e.name.find(".mlp.experts.") != std::string::npos;
        const bool scale = e.name.size() > 16u && e.name.compare(e.name.size() - 16u, 16u, ".dense_fp8_scale") == 0;
        if (mtp || exp || scale) continue;
        const uint64_t rel = align_up(doff, 256u);
        out.push_back({"own", rel, e.nbytes, crc(pk.payload + e.offset, e.nbytes)});
        doff = rel + e.nbytes;
    }
    sz.dense = align_up(doff, 4096u);
}

// Prep table (runner 14949 to 15094): conv taps to channel-fastest tap order, 32 value vectors to F32, then the rope table.
inline bool prep_blocks(const Pack& pk, uint64_t rope_positions, std::vector<Block>& out, Sizes& sz, std::string* err) {
    uint64_t poff = 0u;
    const auto push_conv = [&](const std::string& name) {
        const auto* e = pk.loader.find_entry(name);
        if (e == nullptr || e->nbytes != 8192u * 4u * 2u) return false;
        const auto*           raw = reinterpret_cast<const uint16_t*>(pk.payload + e->offset);
        std::vector<uint16_t> dst(8192u * 4u);
        if (e->shape.size() == 2u && e->shape[0] == 4 && e->shape[1] == 8192) {
            std::memcpy(dst.data(), raw, 8192u * 4u * 2u);
        } else {
            for (uint32_t ch = 0; ch < 8192u; ++ch) {
                for (uint32_t tap = 0; tap < 4u; ++tap) dst[tap * 8192u + ch] = raw[ch * 4u + tap];
            }
        }
        out.push_back({"prep", poff, 65536u, crc(reinterpret_cast<const uint8_t*>(dst.data()), 65536u)});
        poff += align_up(8192ull * 4ull * 2ull);
        return true;
    };
    const auto push_f32 = [&](const std::string& name) {
        const auto* e = pk.loader.find_entry(name);
        if (e == nullptr) return false;
        std::vector<float> dst(32u);
        if (e->nbytes == 32u * 4u && e->dtype == ge::BnzwDType::F32) {
            std::memcpy(dst.data(), pk.payload + e->offset, 32u * 4u);
        } else if (e->nbytes == 32u * 2u) {
            const auto* raw = reinterpret_cast<const uint16_t*>(pk.payload + e->offset);
            for (uint32_t i = 0; i < 32u; ++i) dst[i] = bf16_to_f32(raw[i]);
        } else {
            return false;
        }
        out.push_back({"prep", poff, 128u, crc(reinterpret_cast<const uint8_t*>(dst.data()), 128u)});
        poff += 256u;
        return true;
    };
    bool ok = push_conv("model.language_model.layers.1.ple.conv1d.weight");
    for (uint32_t l = 0; l < kNumLayers && ok; ++l) {
        if ((l % 4u) == 3u) continue; // qsa layer (runner is_qsa_layer)
        const std::string gp = "model.language_model.layers." + std::to_string(l) + ".linear_attn.";
        ok = push_conv(gp + "conv1d.weight") && push_f32(gp + "A_log") && push_f32(gp + "dt_bias");
    }
    if (!ok) return (*err = "oracle: a prep tensor is missing or misshapen", false);
    sz.prep = align_up(31ull * 65536ull + 60ull * 256ull + rope_positions * 128ull * 4ull, 4096u);
    return true;
}

// One layer of the expert arena (runner 15103 to 15330, nfast branch, no swizzle, pre-packed c2): the gate and up rows
// side by side per expert, the down matrix as stored, the scales regrouped, the c2 scales copied.
inline bool expert_layer(const Pack& pk, uint32_t l, std::vector<Block>& arena, std::vector<Block>& c2, std::string* err) {
    constexpr uint64_t kGuExp = uint64_t(kMoeGateUp) * kHidden, kDnExp = uint64_t(kHidden) * kMoeInter;
    constexpr uint64_t kGuW = kNumExperts * kGuExp, kGuS = kNumExperts * 8ull * 16ull * 4ull, kDnW = kNumExperts * kDnExp,
                       kDnS = kNumExperts * 16ull * 4ull * 4ull, kStride = kGuW + kGuS + kDnW + kDnS;
    const uint64_t     lb = uint64_t(l) * kStride;
    const std::string  mp = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
    std::vector<uint8_t> gu(kGuExp);
    for (uint32_t e = 0; e < kNumExperts; ++e) {
        const std::string ep = mp + std::to_string(e) + ".";
        const auto* dw = pk.loader.find_entry(ep + "down_proj.weight");
        const auto* ds = pk.loader.find_entry(ep + "down_proj.weight_scale_inv");
        const auto* gw = pk.loader.find_entry(ep + "gate_proj.weight");
        const auto* gs = pk.loader.find_entry(ep + "gate_proj.weight_scale_inv");
        const auto* uw = pk.loader.find_entry(ep + "up_proj.weight");
        const auto* us = pk.loader.find_entry(ep + "up_proj.weight_scale_inv");
        if (!dw || !ds || !gw || !gs || !uw || !us) return (*err = "oracle: missing expert " + ep, false);
        for (uint32_t k = 0; k < kHidden; ++k) {
            std::memcpy(gu.data() + uint64_t(k) * kMoeGateUp, pk.payload + gw->offset + uint64_t(k) * kMoeInter, kMoeInter);
            std::memcpy(gu.data() + uint64_t(k) * kMoeGateUp + kMoeInter, pk.payload + uw->offset + uint64_t(k) * kMoeInter, kMoeInter);
        }
        arena.push_back({"experts", lb + uint64_t(e) * kGuExp, kGuExp, crc(gu.data(), kGuExp)});
        arena.push_back({"experts", lb + kGuW + kGuS + uint64_t(e) * kDnExp, kDnExp, crc(pk.payload + dw->offset, kDnExp)});
        float dgu[128];
        const auto* g = reinterpret_cast<const float*>(pk.payload + gs->offset);
        const auto* u = reinterpret_cast<const float*>(pk.payload + us->offset);
        for (uint32_t kb = 0; kb < 16u; ++kb) {
            std::memcpy(dgu + kb * 8u, g + kb * 4u, 16u);
            std::memcpy(dgu + kb * 8u + 4u, u + kb * 4u, 16u);
        }
        arena.push_back({"experts", lb + kGuW + uint64_t(e) * 512u, 512u, crc(reinterpret_cast<const uint8_t*>(dgu), 512u)});
        arena.push_back({"experts", lb + kGuW + kGuS + kDnW + uint64_t(e) * 256u, 256u, crc(pk.payload + ds->offset, 256u)});
    }
    const uint64_t gu_c2 = align_up(uint64_t(kMoeGateUp / 128u) * kNumExperts * 4ull), dn_c2 = align_up(uint64_t(kHidden / 128u) * kNumExperts * 4ull);
    const auto*    cg = pk.loader.find_entry("model.language_model.layers." + std::to_string(l) + ".mlp.experts.c2_gate_up_scale");
    const auto*    cd = pk.loader.find_entry("model.language_model.layers." + std::to_string(l) + ".mlp.experts.c2_down_scale");
    if (!cg || !cd || cg->nbytes != gu_c2 || cd->nbytes != dn_c2) return (*err = "oracle: the c2 scales of a layer are missing", false);
    c2.push_back({"expert_scales_c2", uint64_t(l) * (gu_c2 + dn_c2), gu_c2, crc(pk.payload + cg->offset, gu_c2)});
    c2.push_back({"expert_scales_c2", uint64_t(l) * (gu_c2 + dn_c2) + gu_c2, dn_c2, crc(pk.payload + cd->offset, dn_c2)});
    return true;
}

// Runner 15559 to 15650: the transposed up mixers and the K-split down mixers of the 81 hyper-connections.
inline bool mixer_blocks(const Pack& pk, bool split, std::vector<Block>& out, std::string* err) {
    std::vector<std::string> names;
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
        names.push_back(lp + (split ? "attn_hyper_connection.input_mix_weight_down.weight" : "attn_hyper_connection.input_mix_weight_up.weight"));
        names.push_back(lp + (split ? "mlp_hyper_connection.input_mix_weight_down.weight" : "mlp_hyper_connection.input_mix_weight_up.weight"));
    }
    names.push_back(std::string("model.language_model.hyper_connection_mixer.") + (split ? "input_mix_weight_down.weight" : "input_mix_weight_up.weight"));
    constexpr uint64_t kBytes = uint64_t(kHidden4) * kHcLowRank * 2ull;
    std::vector<uint16_t> dst(kBytes / 2u);
    for (uint32_t i = 0; i < names.size(); ++i) {
        const auto* e = pk.loader.find_entry(names[i]);
        if (e == nullptr || e->nbytes != kBytes) return (*err = "oracle: mixer tensor " + names[i] + " is missing", false);
        const auto* src = reinterpret_cast<const uint16_t*>(pk.payload + e->offset);
        if (!split) {
            for (uint32_t r0 = 0; r0 < kHidden4; r0 += 32u) {
                for (uint32_t c0 = 0; c0 < kHcLowRank; c0 += 32u) {
                    for (uint32_t r = 0; r < 32u; ++r) {
                        for (uint32_t c = 0; c < 32u; ++c) dst[uint64_t(c0 + c) * kHidden4 + (r0 + r)] = src[uint64_t(r0 + r) * kHcLowRank + c0 + c];
                    }
                }
            }
        } else {
            constexpr uint32_t kHalfK = kHidden4 / 2u;
            for (uint32_t s = 0; s < 2u; ++s) {
                for (uint32_t r = 0; r < kHcLowRank; ++r) {
                    std::memcpy(dst.data() + (uint64_t(s) * kHcLowRank + r) * kHalfK, src + uint64_t(r) * kHidden4 + uint64_t(s) * kHalfK, uint64_t(kHalfK) * 2ull);
                }
            }
        }
        out.push_back({split ? "pair_down_split" : "pair_up_t", uint64_t(i) * kBytes, kBytes, crc(reinterpret_cast<const uint8_t*>(dst.data()), kBytes)});
    }
    return true;
}

inline void fixed_sizes(Sizes& sz) {
    constexpr uint64_t kGuW = kNumExperts * uint64_t(kMoeGateUp) * kHidden, kDnW = kNumExperts * uint64_t(kHidden) * kMoeInter;
    sz.experts = align_up(kNumLayers * (kGuW + kNumExperts * 8ull * 16ull * 4ull + kDnW + kNumExperts * 16ull * 4ull * 4ull), 4096u);
    sz.c2      = kNumLayers * (align_up(uint64_t(kMoeGateUp / 128u) * kNumExperts * 4ull) + align_up(uint64_t(kHidden / 128u) * kNumExperts * 4ull));
    sz.up_t    = sz.down_s2 = 81ull * kHidden4 * kHcLowRank * 2ull;
    const uint64_t per = align_up(uint64_t(kHcLowRank) * kHidden4 * 2ull + align_up(uint64_t(kHcLowRank / 128u) * 4ull, 256u) + align_up(uint64_t(kHidden4 / 128u) * 4ull, 256u));
    sz.hc_fp8   = align_up(81ull * per, 4096u);
    sz.head_fp8 = align_up(248320ull * kHidden, 4096u);
}

// Every expert layer on a pool of threads; blocks come back in layer order.
inline bool all_expert_layers(const Pack& pk, uint32_t threads, std::vector<Block>& arena, std::vector<Block>& c2, std::string* err) {
    std::vector<std::vector<Block>> a(kNumLayers), c(kNumLayers);
    std::vector<std::string>        errs(kNumLayers);
    std::atomic<uint32_t>           next{0u};
    std::atomic<bool>               ok{true};
    const auto work = [&]() {
        for (uint32_t l = next.fetch_add(1u); l < kNumLayers && ok.load(); l = next.fetch_add(1u)) {
            if (!expert_layer(pk, l, a[l], c[l], &errs[l])) ok.store(false);
        }
    };
    std::vector<std::thread> pool;
    for (uint32_t t = 1; t < std::max(1u, threads); ++t) pool.emplace_back(work);
    work();
    for (std::thread& th : pool) th.join();
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        if (!errs[l].empty()) return (*err = errs[l], false);
        arena.insert(arena.end(), a[l].begin(), a[l].end());
        c2.insert(c2.end(), c[l].begin(), c[l].end());
    }
    return true;
}

inline bool build(const std::string& rank_file, uint64_t rope_positions, uint32_t threads, std::vector<Block>& out, Sizes& sz, std::string* err) {
    Pack pk;
    if (!pk.open(rank_file, err)) return false;
    const auto* g0 = pk.loader.find_entry("model.language_model.layers.0.mlp.experts.0.gate_proj.weight");
    if (g0 == nullptr || g0->shape.size() != 2u || g0->shape[0] != int64_t(kHidden)) return (*err = "oracle: the pack is not N-fastest", false);
    dense_blocks(pk, out, sz);
    if (!prep_blocks(pk, rope_positions, out, sz, err)) return false;
    std::vector<Block> arena, c2;
    if (!all_expert_layers(pk, threads, arena, c2, err)) return false;
    out.insert(out.end(), arena.begin(), arena.end());
    out.insert(out.end(), c2.begin(), c2.end());
    if (!mixer_blocks(pk, false, out, err) || !mixer_blocks(pk, true, out, err)) return false;
    fixed_sizes(sz);
    return true;
}

} // namespace oracle
