// SPDX-License-Identifier: Apache-2.0
// Qwen4's TP cluster on the core serve loop, the runner's only loop: the cluster's card calls (a prompt piece, a write
// batch, a write row with its logits, a seat's reset), its drafters, its prefix checkpoints and the start of the loop,
// over any cluster with Qwen4TpCluster's names (tools/test_qwen4_tp_core_card.cpp runs them on a recording cluster).
// The core plans, admits, accepts and ends the chats; every call here runs on all ranks with rank 0's answer.
// Drafts without BANZ_CORE_DRAFT_ROWS (TpDrafter): a lone greedy chat on seat 0. DFlash2 checks blocks of 8, the ring
// read inside the check with the early tap overlap; prompt lookup is the core's suffix index; native MTP proposes up to
// its depth. With BANZ_CORE_DRAFT_ROWS the core's block per chat count, DFlash2 only.
#pragma once

#include "banz/core/scalar.hpp"
#include "banz_qwen4_core_serve.hpp"
#include "banz_qwen4_tp_core_drafts.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace banz_qwen4_core_serve {

template <class Cluster>
using TpRankOf = std::remove_cvref_t<decltype(*std::declval<Cluster&>().ranks[0])>;

inline std::vector<float> floats_of(const std::vector<uint16_t>& row) {
    std::vector<float> out(row.size());
    std::transform(row.begin(), row.end(), out.begin(), [](uint16_t v) { return banz::core::scalar::bf16_to_f32(v); });
    return out;
}

// A prompt piece of one seat (forward_prefill): the greedy next token on the last piece, or its row for a chat that
// draws on the host; it captures the drafter's taps when the drafts card asks (TpDraftCard::taps).
template <class Cluster>
bool tp_read(Cluster& cluster, bool taps, uint32_t seat, uint32_t pos, std::span<const int32_t> toks, bool last,
             int32_t& next, std::vector<float>* logits) {
    const std::vector<int32_t> chunk(toks.begin(), toks.end());
    std::vector<uint16_t>      full;
    const bool                 want = last && logits != nullptr;
    int32_t                    tok  = -1;
    const bool ok = cluster.run_all([&](TpRankOf<Cluster>& rk) {
        int32_t loc             = -1;
        rk.capture_prefill_taps = taps;
        const bool pok = rk.forward_prefill(chunk, loc, (want && rk.geom.rank == 0u) ? &full : nullptr, nullptr, want,
                                            last, seat, pos);
        rk.capture_prefill_taps = false;
        if (pok && rk.geom.rank == 0u && last) tok = loc;
        return pok;
    });
    next = tok;
    if (ok && want) *logits = floats_of(full);
    return ok;
}

// One write row for each of several seats (forward_decode_batch).
template <class Cluster>
bool tp_write(Cluster& cluster, std::span<const int32_t> toks, std::span<const uint32_t> pos,
              std::span<const uint32_t> seats, std::vector<int32_t>& next) {
    const uint32_t b = uint32_t(toks.size());
    next.assign(b, -1);
    return cluster.run_all([&](TpRankOf<Cluster>& rk) {
        std::vector<int32_t> loc(b, -1);
        if (!rk.forward_decode_batch(toks.data(), b, loc.data(), false, pos.data(), seats.data())) return false;
        if (rk.geom.rank == 0u) next = std::move(loc);
        return true;
    });
}

// One write row with its raw row and the row's scale: the core draw applies the scale in FP32, one rounding.
template <class Cluster>
bool tp_write_row(Cluster& cluster, size_t vocab, int32_t tok, uint32_t pos, uint32_t seat, std::vector<float>& logits,
                  float& scale) {
    std::vector<uint16_t>  own(vocab);
    std::vector<uint16_t>& row = cluster.tp_size > 1u ? cluster.comm.shared_oracle_logits : own;
    row.resize(vocab);
    const bool ok = cluster.run_all([&](TpRankOf<Cluster>& rk) {
        int32_t loc = -1;
        float   rsc = 1.0f;
        if (!rk.forward_decode_batch(&tok, 1u, &loc, true, &pos, &seat)) return false;
        if (!rk.gather_row0_logits_to_rank0(own, rsc, false)) return false;
        if (rk.geom.rank == 0u) scale = rsc;
        return true;
    });
    if (ok) logits = floats_of(row);
    return ok;
}

// What a refused step says: the call, its rows and seats, and each rank's own reason.
template <class Cluster>
std::string tp_refusal(const Cluster& cluster, const char* call, std::span<const uint32_t> seats) {
    std::string s = std::string(call) + " failed at " + std::to_string(seats.size()) + " rows, seats";
    for (const uint32_t seat : seats) s += " " + std::to_string(seat);
    bool said = false;
    for (const auto& rk : cluster.ranks) {
        if (rk->step_why.empty()) continue;
        s += (said ? "; rank " : ": rank ") + std::to_string(rk->geom.rank) + ": " + rk->step_why;
        said = true;
    }
    return said ? s : s + ": no rank gave a reason";
}

template <class Cluster>
cs::PieceCardOps tp_card_ops(Cluster& cluster, size_t vocab, const TpDraftCard* drafts) {
    cs::PieceCardOps ops;
    ops.read = [&cluster, drafts](uint32_t seat, uint32_t pos, std::span<const int32_t> toks, bool last, int32_t& next,
                                  std::vector<float>* logits, std::string& err) {
        const bool taps = drafts != nullptr && drafts->taps();
        return tp_read(cluster, taps, seat, pos, toks, last, next, logits) || (err = tp_refusal(cluster, "forward_prefill piece", {&seat, 1u}), false);
    };
    ops.write = [&cluster](std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
                           std::vector<int32_t>& next, std::string& err) {
        return tp_write(cluster, toks, pos, seats, next) || (err = tp_refusal(cluster, "forward_decode_batch", seats), false);
    };
    ops.write_logits = [&cluster, vocab](int32_t tok, uint32_t pos, uint32_t seat, std::vector<float>& logits,
                                         float& scale, std::string& err) {
        return tp_write_row(cluster, vocab, tok, pos, seat, logits, scale) ||
               (err = tp_refusal(cluster, "forward_decode_batch with logits", {&seat, 1u}), false);
    };
    // A new chat on the seat: its recurrent state, PLE context, MTP keys and indexer pool start fresh.
    ops.reset = [&cluster](uint32_t seat, std::string& err) {
        return cluster.run_all([seat](TpRankOf<Cluster>& rk) { return rk.reset_single_slot(seat, false); }) ||
               (err = "reset_single_slot failed", false);
    };
    ops.max_read_rows = std::min(cluster.ranks[0]->max_m, q3::kQwen4MaxPrefillChunk);
    return ops;
}

// The cluster's check and settle on every rank, for every drafter; `taps`: the check captures them for the ring.
template <class Cluster>
TpCalls tp_check_calls(Cluster& cluster, bool taps, std::function<bool(uint32_t rows)> reads_ring) {
    TpCalls c;
    c.verify = [&cluster, taps, reads_ring](std::span<const int32_t> t, std::span<const uint32_t> p, uint32_t rows,
                                            std::vector<int32_t>& next) {
        const uint32_t B     = uint32_t(p.size());
        const bool     early = reads_ring && reads_ring(rows);
        next.assign(t.size(), -1);
        return cluster.run_all([&](TpRankOf<Cluster>& rk) {
            std::vector<int32_t> loc(t.size(), -1);
            if (!rk.forward_verify_block(t.data(), B, p.data(), loc.data(), taps, early, rows)) return false;
            if (rk.geom.rank == 0u) next = std::move(loc);
            return true;
        });
    };
    c.commit = [&cluster](std::span<const uint32_t> p, std::span<const uint32_t> k, std::span<const int32_t> t,
                          uint32_t rows) {
        return cluster.run_all([&](TpRankOf<Cluster>& rk) {
            std::vector<uint32_t> sp(p.begin(), p.end());
            const bool ok  = rk.commit_verify_rollback(uint32_t(sp.size()), sp.data(), k.data(), t.data(), rows);
            rk.cur_seq_pos = sp[0];
            return ok;
        });
    };
    c.reads_ring = std::move(reads_ring);
    c.seats      = cluster.ranks[0]->max_spec_batch;
    c.block      = TpRankOf<Cluster>::kDf2BlockSize;
    c.max_rows   = cluster.ranks[0]->max_m;
    return c;
}

// DFlash2: the block and the ring's reads. `early`: a whole block's check reads its rows into the ring itself.
template <class Cluster>
TpCalls tp_df2_calls(Cluster& cluster, bool early) {
    std::function<bool(uint32_t)> reads_ring;
    if (early) reads_ring = [](uint32_t rows) { return rows == TpRankOf<Cluster>::kDf2BlockSize; };
    TpCalls c = tp_check_calls(cluster, true, std::move(reads_ring));
    c.draft   = [&cluster](std::span<const int32_t> a, std::span<const int32_t> p, std::vector<int32_t>& blk) {
        const uint32_t B = uint32_t(a.size());
        blk.assign(size_t(B) * TpRankOf<Cluster>::kDf2BlockSize, 0);
        return cluster.run_all([&](TpRankOf<Cluster>& rk) {
            std::vector<int32_t> loc(blk.size(), 0);
            if (!rk.df2_draft_block(B, a.data(), p.data(), loc.data(), false)) return false;
            if (rk.geom.rank == 0u) blk = std::move(loc);
            return true;
        });
    };
    c.ingest = [&cluster](std::span<const int32_t> p, std::span<const int32_t> q, bool one) {
        return cluster.run_all([&](TpRankOf<Cluster>& rk) {
            return rk.df2_ingest_ctx(uint32_t(p.size()), p.data(), one ? nullptr : q.data(), one);
        });
    };
    c.max_pos = std::min(cluster.ranks[0]->max_seq, cluster.ranks[0]->df2_max_pos);
    return c;
}

// Native MTP: up to `depth` drafts after the anchor, fewer when its confidence gate stops.
template <class Cluster>
bool tp_mtp_propose(Cluster& cluster, int32_t anchor, uint32_t pos, uint32_t depth, std::vector<int32_t>& drafts) {
    return cluster.run_all([&](TpRankOf<Cluster>& rk) {
        q3::RaggedVerifyBatch rag{};
        std::vector<int32_t>  ids;
        uint32_t              stride = 1u;
        if (!rk.native_mtp_propose(1u, &anchor, &pos, depth, rk.levers.mtp_conf_threshold, rag, ids, stride)) return false;
        if (rk.geom.rank != 0u || rag.seq_len[0] < 2u) return true;
        drafts.assign(ids.begin() + 1, ids.begin() + std::ptrdiff_t(std::min(depth + 1u, rag.seq_len[0])));
        return true;
    });
}

// The start's drafter: the lever's mode when every rank has what it needs.
enum class TpDrafter : uint8_t { kNone, kDf2, kLookup, kMtp };

template <class Cluster>
TpDrafter tp_drafter(Cluster& cluster) {
    const auto&       r0   = *cluster.ranks[0];
    const std::string mode = r0.levers.effective_drafter_mode();
    if (r0.max_spec_batch < 1u || r0.max_m < TpRankOf<Cluster>::kDf2BlockSize) return TpDrafter::kNone;
    if (mode == "dflash2") {
        bool ready = true;
        for (uint32_t r = 0u; r < cluster.tp_size; ++r) ready = ready && cluster.ranks[r]->df2_ready;
        return ready ? TpDrafter::kDf2 : TpDrafter::kNone;
    }
    if (mode == "prompt_lookup") return TpDrafter::kLookup;
    if (mode != "mtp" || !r0.has_mtp_weights) return TpDrafter::kNone;
    return cluster.run_all([](TpRankOf<Cluster>& rk) { return rk.load_native_mtp(); }) ? TpDrafter::kMtp : TpDrafter::kNone;
}

// The calls of a lone greedy chat on seat 0, the rule without BANZ_CORE_DRAFT_ROWS.
template <class Cluster>
TpCalls tp_lone_calls(Cluster& cluster, TpDrafter drafter) {
    const bool df2 = drafter == TpDrafter::kDf2;
    TpCalls    c   = df2 ? tp_df2_calls(cluster, cluster.ranks[0]->levers.dflash2_early_tap_overlap)
                         : tp_check_calls(cluster, false, {});
    c.seats = 1u;
    c.lone  = true;
    c.rings = df2;
    if (drafter == TpDrafter::kMtp) {
        c.propose = [&cluster](int32_t a, uint32_t p, uint32_t depth, std::vector<int32_t>& d) {
            return tp_mtp_propose(cluster, a, p, depth, d);
        };
    }
    return c;
}

// The rule the core plans the depths by: `rows` the core's block per chat count, else a lone chat's block.
template <class Cluster>
Df2Rule tp_rule(const Cluster& cluster, TpDrafter drafter, std::optional<cs::draft_rows::Table> rows) {
    const auto& r0 = *cluster.ranks[0];
    Df2Rule     rule{};
    rule.max_kv        = UINT32_MAX;  // no long rule on this card
    rule.max_positions = drafter == TpDrafter::kDf2 ? std::min(r0.max_seq, r0.df2_max_pos) : r0.max_seq;
    rule.sampled       = false;  // greedy rows only: a chat that draws on the host writes plain
    rule.max_batch     = rows ? r0.max_spec_batch : 1u;
    rule.batch_rows    = 1u;
    rule.suffix        = drafter == TpDrafter::kLookup;
    if (drafter == TpDrafter::kMtp) {
        rule.lone_rows = 1u + std::clamp(r0.levers.mtp_draft_k, q3::kQwen4MtpMinK, q3::kQwen4MtpMaxK);
    }
    rule.by_count = std::move(rows);
    return rule;
}

// The cluster's prefix checkpoints (seat 0's state, one set a rank) as the core's prefix store. A prefix is restored
// only when every rank holds the same one, with the drafter's ring for a chat that drafts; a chat that ends its prompt
// on seat 0 is saved under one id on every rank. Off (prefix_prefill_skip): it only names the seats.
template <class Cluster>
class TpStore {
public:
    TpStore(Cluster& cluster, TpDraftCard* drafts, uint32_t max_positions)
        : c_(cluster), drafts_(drafts), max_positions_(max_positions), on_(cluster.ranks[0]->levers.prefix_prefill_skip) {}

    cs::PrefixStoreOps ops() {
        cs::PrefixStoreOps o;
        o.seat = [this](const cs::Request& r, std::span<const int32_t>, std::span<const uint8_t> open) { return seat(r, open); };
        o.restore = [this](uint32_t s, const cs::Request& r, std::span<const int32_t> ids, uint32_t limit) {
            return on_ && s == 0u ? restore(r, {ids.begin(), ids.end()}, limit) : 0u;
        };
        o.save = [this](uint32_t s, const cs::Request&, std::span<const int32_t> ids, uint32_t n, cs::PrefixSaved& out) {
            return on_ && s == 0u && n == ids.size() && save({ids.begin(), ids.end()}, out);
        };
        o.evict = [this](uint64_t id) {
            size_t n = 0u;
            for (uint32_t r = 0u; r < c_.tp_size; ++r) {
                const size_t gone = c_.ranks[r]->prefix_cache.evict_by_id(std::to_string(id));
                if (r == 0u) n = gone;
            }
            return n;
        };
        return o;
    }

private:
    // The seat the chat asks for when it is open, else the lowest open one: the drafts and the checkpoints are seat 0's.
    int32_t seat(const cs::Request& r, std::span<const uint8_t> open) {
        const bool   asked = r.slot_affinity >= 0 && size_t(r.slot_affinity) < open.size() && open[size_t(r.slot_affinity)] != 0u;
        const size_t s     = asked ? size_t(r.slot_affinity)
                                   : size_t(std::find_if(open.begin(), open.end(), [](uint8_t o) { return o != 0u; }) - open.begin());
        if (s >= open.size()) return -1;
        ring_ = drafts_ != nullptr && drafts_->rings() && !facts().draws_on_host(r) && r.max_tokens > 1u &&
                r.prompt_ids.size() + drafts_->block() <= max_positions_;
        if (drafts_ != nullptr) drafts_->seat_chat(uint32_t(s), ring_);
        return int32_t(s);
    }
    uint32_t restore(const cs::Request& r, const std::vector<int32_t>& ids, uint32_t limit) {
        const std::string hint = r.has_checkpoint_id ? std::to_string(r.checkpoint_id) : std::string{};
        const uint32_t    n    = c_.ranks[0]->probe_prefix_checkpoint_len(ids, ring_, hint);
        if (n == 0u || n > limit) return 0u;
        for (uint32_t k = 1u; k < c_.tp_size; ++k) {
            if (c_.ranks[k]->probe_prefix_checkpoint_len(ids, ring_, hint) != n) return 0u;
        }
        if (!c_.run_all([&](TpRankOf<Cluster>& rk) { return rk.restore_prefix_checkpoint_exact(ids, n, ring_, hint); })) {
            return 0u;
        }
        for (uint32_t k = 0u; k < c_.tp_size; ++k) {
            (void)c_.ranks[k]->reset_mtp_slot_kv(0u);
            c_.ranks[k]->idx_arena.invalidate_slot(0u);
        }
        if (drafts_ != nullptr) drafts_->restored(0u, n);
        return n;
    }
    bool save(const std::vector<int32_t>& ids, cs::PrefixSaved& out) {
        const uint64_t id = c_.ranks[0]->prefix_cache.alloc_checkpoint_id(0ULL);
        if (id == 0ULL) return false;
        const bool            ring = drafts_ != nullptr && drafts_->ring_at(0u, uint32_t(ids.size()));
        std::vector<uint64_t> bytes(c_.tp_size, 0u);
        std::vector<uint8_t>  spec(c_.tp_size, 0u);
        const bool ok = c_.run_all([&](TpRankOf<Cluster>& rk) {
            bool with_drafts = false;
            if (!rk.save_prefix_checkpoint(ids, ring, std::to_string(id), &bytes[rk.geom.rank], &with_drafts, false)) return false;
            spec[rk.geom.rank] = with_drafts ? 1u : 0u;
            return true;
        });
        if (!ok) return false;
        out.checkpoint_id = id;
        for (const uint64_t b : bytes) out.bytes += b;
        out.spec_compatible = std::find(spec.begin(), spec.end(), uint8_t(0u)) == spec.end();
        return true;
    }

    Cluster&     c_;
    TpDraftCard* drafts_;
    uint32_t     max_positions_;
    bool         on_;
    bool         ring_ = false;  // the chat being admitted drafts from the ring
};

// Once the last chat left: the experts' templates and all but four step plans go, so the shared pool never overflows.
template <class Cluster>
void tp_trim(Cluster& cluster) {
    if (cluster.any_rank_poisoned()) return;
    for (uint32_t r = 0u; r < cluster.tp_size; ++r) {
        auto& rk = *cluster.ranks[r];
        rk.moe_mme_ctx.clear_ecb_cache();
        while (rk.step_plans.size() > 4u && rk.evict_oldest_step_plan()) {}
    }
}

template <class Cluster>
uint64_t tp_free_hbm(Cluster& cluster) {
    uint64_t least = cluster.ranks[0]->estimate_free_hbm_bytes();
    for (uint32_t r = 1u; r < cluster.tp_size; ++r) least = std::min(least, cluster.ranks[r]->estimate_free_hbm_bytes());
    return least;
}

// The rows of a prompt piece: the lever, else the measured size of the split and the prompt's length.
template <class Cluster>
uint32_t tp_piece_rows(const Cluster& cluster, size_t prompt_tokens) {
    const auto&    r0   = *cluster.ranks[0];
    const uint32_t rows = r0.levers.prefill_chunk > 0u
                              ? r0.levers.prefill_chunk
                              : q3::choose_default_qwen4_prefill_chunk(cluster.tp_size, prompt_tokens, r0.max_m);
    return std::max(1u, std::min({rows, r0.max_m, q3::kQwen4MaxPrefillChunk}));
}

// The core loop on the cluster until stdin closes; the ready frame was sent. A misspelt BANZ_CORE_DRAFT_ROWS refuses
// the start.
template <class Cluster>
int serve_tp(Cluster& cluster, q3::StdioJsonlChannel& ch, uint32_t cap_slots, size_t vocab, LoopExtras extras) {
    std::string derr;
    auto        rows = cs::draft_rows::from_env(derr);
    if (!derr.empty()) return (std::fprintf(stderr, "[CORE_SERVE_LOOP] refused: %s\n", derr.c_str()), 2);
    const TpDrafter kind = tp_drafter(cluster);
    if (rows && kind != TpDrafter::kDf2) {
        std::fprintf(stderr, "[DRAFT_ROWS] off: the drafter is not ready on every rank\n");
        rows.reset();
    }
    std::optional<TpDraftCard> card;
    if (kind != TpDrafter::kNone) {
        TpCalls calls = rows ? tp_df2_calls(cluster, false) : tp_lone_calls(cluster, kind);
        if (rows) calls.keep_rings_at = keep_rings_by(*rows);
        card.emplace(std::move(calls));
    }
    TpDraftCard* const drafts = card ? &*card : nullptr;
    const Df2Rule      rule   = tp_rule(cluster, kind, std::move(rows));
    cs::PieceCardOps   ops    = tp_card_ops(cluster, vocab, drafts);
    if (card) card->add_to(ops);
    TpStore<Cluster> store(cluster, drafts, rule.max_positions);
    CardStepper      stepper(std::move(ops), cap_slots, [&cluster] { return tp_free_hbm(cluster); },
                             [&cluster] { return !cluster.any_rank_poisoned(); });
    stepper.set_prefix_store(store.ops());
    stepper.set_all_free([&cluster] { tp_trim(cluster); });
    extras.levers        = [&cluster] { return cluster.ranks[0]->levers.to_json(); };
    extras.refuse_levers = true;
    extras.piece_rows    = [&cluster](size_t prompt) { return tp_piece_rows(cluster, prompt); };
    // A step's prompt rows: one piece, beside writers too.
    auto cfg = sched_config(cap_slots, cluster.ranks[0]->max_seq, tp_piece_rows(cluster, 0u));
    cfg.solo_prefill_budget = cfg.concurrent_prefill_budget = cfg.max_slot_prefill_chunk;
    if (!card) return run(stepper, ch, cfg, vocab, nullptr, extras);
    Df2Drafts drafter(card->df2_ops(), rule);
    std::fprintf(stderr, "%s[TP_DRAFTS] on: drafter seats %u, block %u, check rows up to %u\n",
                 rule.by_count ? (cs::draft_rows::start_line(*rule.by_count) + "\n").c_str() : "",
                 rule.by_count ? cluster.ranks[0]->max_spec_batch : 1u, df2_top_rows(rule), cluster.ranks[0]->max_m);
    const int rc = run(stepper, ch, cfg, vocab, &drafter, extras);
    std::fprintf(stderr, "[TP_DRAFTS] rings lost %llu, writer pieces %llu\n", (unsigned long long)card->lost(),
                 (unsigned long long)card->pieces());
    return rc;
}

}  // namespace banz_qwen4_core_serve
