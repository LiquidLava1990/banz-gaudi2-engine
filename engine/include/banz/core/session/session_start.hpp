// SPDX-License-Identifier: Apache-2.0
#pragma once
// The start of a rank, any model: its switches that hold a count, the dense matrices expanded or in FP8, the routed experts
// a drafter or a copy list adds, the crew's FP32 sums over the cards' own links, and the lines that say what lies where.
// `R` is the caller's rank by its field names; every env name and op name is the caller's. Header only.
#include "banz/activation_plan.hpp"
#include "banz/core/experts/guest_records.hpp"
#include "banz/core/experts/holder_copies.hpp"
#include "banz/core/experts/holder_route.hpp"
#include "banz/core/session/card_start.hpp"
#include "banz/core/session/rank_sums.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace banz::core::session {

// A switch that holds a count of bytes: `unset` when it is empty or no whole number.
inline size_t switch_bytes(const char* name, size_t unset) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return unset;
    char*                    end = nullptr;
    const unsigned long long n   = std::strtoull(v, &end, 10);
    return (end != v && *end == '\0') ? static_cast<size_t>(n) : unset;
}

// The same of a count from 1: 0 is `unset` too.
inline uint32_t switch_rows(const char* name, uint32_t unset) noexcept {
    const size_t n = switch_bytes(name, unset);
    return n >= 1u ? static_cast<uint32_t>(n) : unset;
}

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The dense matrices `wanted` takes, expanded once into whole BF16 weights with the plan's own kernel: a step then neither
// expands nor splits them. `name` says who asked.
template <class R, class Sources, class Wanted>
bool expand_dense(R& r, const char* kernel, const Sources& sources, const Wanted& wanted, const char* name, std::string& err) {
    const auto  t0   = std::chrono::steady_clock::now();
    const auto* slot = r.driver.registry().find(kernel);
    if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ull) {
        return (err = std::string(name) + ": missing kernel " + kernel, false);
    }
    PassCount n;
    if (!expand_matrices(r, *slot, sources, wanted, name, n, err)) return false;
    std::printf("[INFO] rank %u pre-expanded %zu dense FP8 GEMMs (%zu pieces) to BF16 HBM (%.2f GiB, %.1f ms)\n", r.rank,
                n.matrices, n.launches, static_cast<double>(n.bytes) / double(1ull << 30u), ms_since(t0));
    return true;
}

// The dense matrices in FP8 with their scratch, the plan reading the FP8 weights.
template <class R>
bool start_dense_fp8(R& r, uint32_t scratch_rows, std::string& err) {
    if (!r.dense_fp8.init(r.card.dev(), r.driver, r.addrs, r.cfg->elfs, r.rank, &err)) return false;
    if (!r.dense_fp8.ensure_scratch(r.card.dev(), std::max(r.max_bucket, scratch_rows), 0u, &err)) return false;
    for (const auto& [k, e] : r.dense_fp8.entries) r.addrs.op_weight_vas[k] = e.weight_f8_va;
    return true;
}

// Every routed expert matrix on the card that `seen` does not hold yet (a drafter's experts, the second copies), swizzled
// in place: the w1 and w3 pieces are `inter` x `hidden`, w2 the other way round, two values a byte.
template <class R, class Kernel>
bool swizzle_other_experts(R& r, const Kernel& kern, std::unordered_set<uint64_t>& seen, const char* name, PassCount& n,
                           size_t& pieces, std::string& err) {
    const auto&    spec   = r.driver.graph().spec();
    const uint32_t hidden = spec.hidden_size;
    const uint32_t inter  = spec.ffn.moe.moe_intermediate_size > 0u ? spec.ffn.moe.moe_intermediate_size : hidden;
    for (const auto& [piece, va] : r.addrs.sources) {
        if (piece.find(".ffn.experts.") == std::string::npos) continue;
        const std::string_view p(piece);
        const bool             down = p.ends_with(".w2.weight");
        if (!down && !p.ends_with(".w1.weight") && !p.ends_with(".w3.weight")) continue;
        if (!seen.insert(va).second) continue;
        if (!swizzle_piece(r.card.dev(), kern, va, (down ? inter : hidden) / 2u, down ? hidden : inter, n, err)) {
            return (err = std::string(name) + " swizzle MTP " + piece + ": " + err, false);
        }
        ++pieces;
    }
    return true;
}

// The hidden rows a drafter reads, pinned in the one row plan: the buffers and their arena bytes.
template <class R>
void say_tap(const R& r, const char* drafter) {
    std::string names;
    uint64_t    bytes = 0u;
    for (const std::string& n : r.driver.tap_buffers()) {
        const act::PlannedBuffer* b = r.driver.activation_plan().find(n);
        names += (names.empty() ? "" : " ") + n;
        bytes += b == nullptr ? 0u : b->bytes;
    }
    std::printf("[INFO] rank %u %s hidden tap pinned: %s (%llu B a launch row)\n", r.rank, drafter, names.c_str(),
                static_cast<unsigned long long>(bytes / std::max(1u, r.driver.rows())));
}

// ---- Second copies of the main expert set (banz/core/experts/holder_route.hpp) ----

// A copy list for another model, layer or card count, a digest that differs or a bad line stops the start with the reason;
// unset it does nothing, on 1 card it says so. The dry start runs the same check a rank without a card.
template <class D>
bool check_holder_list(const D& driver, uint32_t rank, std::string& err) {
    if (!experts::holder_switch_set()) return true;
    const experts::EplbGeometry g     = experts::EplbGeometry::from_driver(driver);
    experts::HolderState        state = experts::HolderState::kOff;
    std::string                 why;
    (void)experts::shared_holder_table(g.num_layers, g.num_experts, g.world, state, why);
    if (state == experts::HolderState::kRefused || state == experts::HolderState::kOtherSet) {  // the main set: never just off
        return (err = "rank " + std::to_string(rank) + ": " + why, false);
    }
    if (rank == 0u && !why.empty()) std::fprintf(stderr, "[INFO] core holder: %s\n", why.c_str());
    return true;
}

// Where the stored pieces of the expert `prefix` ("layers.3.ffn.experts.7.") lie on the card, 0 for one that does not.
template <class Sources>
experts::ExpertRecordVas expert_pieces(const Sources& sources, const std::string& prefix) {
    const auto va = [&](const char* part) {
        const auto it = sources.find(prefix + part);
        return it == sources.end() ? uint64_t{0u} : it->second;
    };
    return {va("w1.weight"), va("w1.scale"), va("w3.weight"), va("w3.scale"), va("w2.weight"), va("w2.scale")};
}

// The copies' stored pieces as weight slots: those of the layer's first own expert (`own`, expert e is card e % world's),
// under the copy's number.
template <class Rooms, class Slot, class IsStored>
void add_copy_slots(const Rooms& rooms, uint32_t rank, const std::vector<Slot>& own, const IsStored& stored, std::vector<Slot>& out) {
    for (const auto& room : rooms) {
        const std::string first = room.prefix + std::to_string(rank) + ".";
        for (const Slot& s : own) {
            if (!stored(s) || s.tensor.rfind(first, 0u) != 0u) continue;
            for (const uint32_t g : room.guests) {
                out.push_back(s);
                out.back().tensor = room.prefix + std::to_string(g) + "." + s.tensor.substr(first.size());
                out.back().key    = out.back().tensor;
            }
        }
    }
}

// ---- FP32 sums over the cards' own links ----

// What the caller's switches say of them.
struct WireSums {
    const char* env;              // the switch that asked
    const char* tag;              // the model's short name in log lines
    uint32_t    world   = 4u;     // the cards the sum kernel adds
    bool        chain   = false;  // sums in the chain exchange too (banz/core/exchange_ksob.hpp)
    bool        tx_sync = false, async = false;
    size_t      chain_min = 0u;   // the chain exchange's least bytes
};

// This rank's sums in the chain exchange; a card that cannot keeps the host rung ones.
template <class R>
void open_chain_sums(R& r, const WireSums& s) {
    std::string err;
    if (r.roce_ksob.init(r.card.dev(), *r.roce, r.cfg->elfs, r.rank, r.cfg->world, &err)) {
        if (r.rank != 0u) return;
        std::fprintf(stderr,
                     "[INFO] %s roce_ksob: enabled in-chain HW kSob RoCEv2 AllReduce "
                     "(tx_sync=%d async=%d tx_stage=%d rs_ag_cache=%d bf16_wire=%d small_ring128=%d min_bytes=%zu no_host_wait_max_bytes=%zu)\n",
                     s.tag, s.tx_sync ? 1 : 0, s.async ? 1 : 0, r.roce_ksob.tx_stage_enabled() ? 1 : 0,
                     r.roce_ksob.rs_ag_dst_cache_enabled() ? 1 : 0, r.roce_ksob.bf16_wire_ready() ? 1 : 0,
                     r.roce_ksob.small_ring128_active() ? 1 : 0, s.chain_min, r.roce_ksob.no_host_wait_max_bytes());
    } else if (r.rank == 0u) {
        std::fprintf(stderr, "[WARN] %s roce_ksob: init failed (%s); falling back to host-doorbell Direct-RoCE\n", s.tag, err.c_str());
    }
}

// The shared collective and this rank's FP32 sum kernel, r.roce set only when every rank has both. Every rank calls it
// once, its setup ok or not, so no peer waits out the timeout. A failure leaves r.roce nullptr with a [WARN]: FP32 sums
// then fail closed, never run on the host by surprise.
template <class R>
void open_wire_sums(R& r, bool setup_ok, const WireSums& s) {
    if (r.cfg == nullptr || r.rank >= std::max(1u, r.cfg->world)) return;
    r.roce_mesh          = card_mesh_of(r.cfg, r.cfg->world);
    CardMesh&   m        = *r.roce_mesh;
    const bool  ready    = setup_ok && r.cfg->world == s.world && r.card.dev().is_open();
    const bool  opened   = mesh_arrive(m, r.rank, &r.card.dev(), ready, s.chain);
    std::string why;
    const bool  hooked   = opened && m.coll != nullptr &&
                        init_roce_fp32_hook(r.roce_fp32, r.card.dev(), r.cfg->elfs, *m.coll, r.rank, why);
    if (!hooked && !why.empty()) why = "rank " + std::to_string(r.rank) + " FP32 kernel: " + why;
    if (!mesh_vote(m, r.rank, hooked, why)) {
        r.roce_fp32.reset();
        std::fprintf(stderr, "[WARN] rank %u %s=1 but Direct-RoCE is off (%s): FP32 collectives fail "
                             "closed; unset it for the host rank order reduce\n", r.rank, s.env, why.c_str());
        return;
    }
    r.roce = m.coll.get();
    std::printf("[INFO] rank %u FP32%s collectives on Direct-RoCE (%u links a peer, rank order sum on the card)\n", r.rank,
                m.coll->has_deterministic_reduce_hook() ? "+BF16" : "", m.coll->active_links_per_peer());
    if (s.chain) open_chain_sums(r, s);
}

}  // namespace banz::core::session
