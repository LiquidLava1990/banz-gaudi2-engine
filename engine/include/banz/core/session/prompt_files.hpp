// SPDX-License-Identifier: Apache-2.0
#pragma once
// What a prompt left on every rank, written to files (core/prompt_dump.hpp says when and where): each layer's window
// rows, compressed rows and index keys, the last row's answer and the drafter's input rows, so two ways of reading one
// prompt compare on the host. Debug only. No model: `R` is the caller's rank, its block size in R::kChat, its
// drafter's ring in R::kDraft.
#include "banz/core/prompt_dump.hpp"
#include "banz/core/session/block_draft.hpp"
#include "banz/core/session/chat_places.hpp"
#include "banz/core/session/launch_rows.hpp"
#include "banz/core/session/tap_stage.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

// One launch row of a step a drafter reads the tap of: its launch row, chat slot and position.
struct TapRow {
    uint32_t row      = 0u;
    uint32_t slot     = 0u;
    int32_t  position = 0;
};

// Every layer's rows in card memory, slot 0's tables.
template <class R>
inline std::vector<LayerKvTarget> layer_kv_targets(const R& r, uint32_t num_layers) {
    std::vector<LayerKvTarget> targets(num_layers);
    for (size_t i = 0u; i < r.views.kv.size(); ++i) {
        const auto& kv = r.views.kv[i];
        if (kv.layer < 0 || static_cast<uint32_t>(kv.layer) >= num_layers) continue;
        LayerKvTarget& t = targets[static_cast<size_t>(kv.layer)];
        t.layer              = kv.layer;
        t.kv_source          = kv.kv_source;
        t.kv_row             = kv.kv_row;
        t.window             = kv.window;
        t.ring               = kv.ring;
        t.ratio              = kv.ratio;
        t.read_ratio         = kv.read_ratio;
        t.pool_rows_per_slot = r.pool.rows;
        t.max_slots          = slots_of(r);
        t.kv_block_tokens    = R::kChat.block;
        t.pool_va            = kv.pool_va;
        t.cache_va           = kv.cache_va;
        if (i < r.pool.write.size()) t.write_block_table = r.pool.write[i];
    }
    for (const auto& x : r.views.indexer) {
        if (x.layer < 0 || static_cast<uint32_t>(x.layer) >= num_layers) continue;
        LayerKvTarget& t = targets[static_cast<size_t>(x.layer)];
        t.idx_key_source      = x.key_source;
        t.idx_ratio           = x.ratio;
        t.idx_head_dim        = x.head_dim;
        t.idx_blocks_per_slot = x.blocks;
        t.idx_keys_va         = x.keys_va;
    }
    for (const auto& ct : r.views.tails) {
        if (ct.layer < 0 || static_cast<uint32_t>(ct.layer) >= num_layers) continue;
        LayerKvTarget& t = targets[static_cast<size_t>(ct.layer)];
        t.tail_ring      = ct.ring;
        t.kv_state_va    = ct.kv_state_va;
        t.score_state_va = ct.score_state_va;
    }
    return targets;
}

// With pages every slot shares chat slot `slot`'s compressed rows and index keys sit behind the
// slot's own tables, the ones the replay writes (chat_tables). Without shared pages nothing changes.
template <class R>
inline bool page_kv_targets(const R& r, uint32_t slot, std::vector<LayerKvTarget>& targets,
                                std::string& err) {
    if (r.cfg->kv_pages == nullptr) return true;
    std::vector<typename R::TableWrite> tables;
    if (!chat_tables(r, r.views, slot, tables, err)) return false;
    auto table_at = [&tables](uint64_t va) -> const std::vector<int32_t>* {
        const auto it = std::find_if(tables.begin(), tables.end(), [va](const auto& t) { return t.va == va; });
        return va != 0u && it != tables.end() ? &it->values : nullptr;
    };
    auto missing = [&err, slot](const char* what, int32_t layer) {
        err = std::string("kv targets: no ") + what + " table of layer " + std::to_string(layer) + " for slot " +
              std::to_string(slot);
        return false;
    };
    for (const auto& kv : r.views.kv) {
        if (kv.layer < 0 || size_t(kv.layer) >= targets.size() || kv.ratio == 0u) continue;
        const std::vector<int32_t>* w = table_at(kv.table_va);
        if (w == nullptr) return missing("write", kv.layer);
        targets[size_t(kv.layer)].write_block_table = *w;
        targets[size_t(kv.layer)].tables_absolute   = true;
    }
    for (const auto& x : r.views.indexer) {
        if (x.layer < 0 || size_t(x.layer) >= targets.size() || x.key_source != x.layer) continue;
        const std::vector<int32_t>* k = table_at(x.table_va);
        if (k == nullptr) return missing("index key", x.layer);
        targets[size_t(x.layer)].idx_block_table = *k;
    }
    return true;
}

// BANZ_CORE_PROMPT_DUMP: reads `bytes` of card memory at `va` into `dst` through the card's host scratch.
template <class Dev>
inline bool prompt_dump_read(Dev& dev, uint64_t va, uint8_t* dst, uint64_t bytes, std::string* err) {
    const uint64_t cap = dev.scratch_bytes();
    if (cap == 0ULL || dev.scratch_host_ptr() == nullptr) return (*err = "prompt dump: no host scratch", false);
    for (uint64_t off = 0ULL; off < bytes; off += cap) {
        const uint64_t chunk = std::min<uint64_t>(cap, bytes - off);
        if (!dev.memcpy_d2h(dev.scratch_dev_va(), va + off, chunk, nullptr, err)) return false;
        std::memcpy(dst + off, dev.scratch_host_ptr(), size_t(chunk));
    }
    return true;
}

// One part of a prompt dump: the rows at `vas` (`row_bytes` each, read run by run) to its file, one meta line
// "<part> rows=<n> row_bytes=<b> unplaced=<k>" (an unplaced row stays zero in the file).
template <class R>
inline bool prompt_dump_part(R& r, int prompt, const std::string& part, const std::vector<uint64_t>& vas,
                             uint64_t row_bytes, std::string& meta, std::string* err) {
    const PromptDumpConfig& c = prompt_dump_config();
    std::vector<uint8_t>                buf(vas.size() * size_t(row_bytes), 0u);
    size_t                              unplaced = 0u;
    for (const auto& [first, count] : contiguous_runs(vas, row_bytes)) {
        if (vas[first] == 0ULL) {
            ++unplaced;
            continue;
        }
        if (!prompt_dump_read(r.card.dev(), vas[first], buf.data() + first * row_bytes, count * row_bytes, err)) {
            return false;
        }
    }
    meta += part + " rows=" + std::to_string(vas.size()) + " row_bytes=" + std::to_string(row_bytes) +
            " unplaced=" + std::to_string(unplaced) + "\n";
    return write_dump_part(prompt_dump_path(c.dir, prompt, r.rank, part), buf.data(),
                                       buf.size(), err);
}

// The rows layer `t` holds for positions [0, end) of `slot`: the window ring's last `window_rows` rows (at most the
// ring, oldest first), the compressed rows of a kv source layer, and its index keys.
template <class R>
inline bool prompt_dump_layer(R& r, int prompt, uint32_t slot, uint32_t end, const LayerKvTarget& t,
                              uint32_t window_rows, std::string& meta, std::string* err) {
    const std::string at   = "L" + std::to_string(t.layer) + "_";
    const uint64_t    row  = uint64_t(t.kv_row) * 2ULL;
    const uint32_t    keep = std::min(t.ring, window_rows);
    std::vector<uint64_t> vas;
    for (uint32_t p = end > keep ? end - keep : 0u; keep != 0u && p < end; ++p) {
        vas.push_back(t.window_ring_row_va(slot, p));
    }
    if (!vas.empty() && !prompt_dump_part(r, prompt, at + "window", vas, row, meta, err)) return false;
    vas.clear();
    for (uint32_t ci = 0u; t.ratio != 0u && t.kv_source == t.layer && ci < end / t.ratio; ++ci) {
        vas.push_back(t.compressed_kv_row_va(slot, ci));
    }
    if (!vas.empty() && !prompt_dump_part(r, prompt, at + "comp", vas, row, meta, err)) return false;
    vas.clear();
    const uint32_t ir = t.effective_idx_ratio();
    for (uint32_t ci = 0u; t.idx_keys_va != 0ULL && t.idx_key_source == t.layer && ir != 0u && ci < end / ir; ++ci) {
        vas.push_back(t.index_key_row_va(slot, ci));
    }
    return vas.empty() || prompt_dump_part(r, prompt, at + "idxkey", vas, uint64_t(t.idx_head_dim) * 2ULL, meta, err);
}

// BANZ_CORE_PROMPT_DUMP: the drafter's input rows (the hidden taps the tap sink hands on, a row a position), kept per
// worker and slot for the dump; the ring's worth and some more.
template <class R>
inline RowStore& prompt_dump_taps() {
    static RowStore store(2u * R::kDraft.ring);
    return store;
}

// BANZ_CORE_PROMPT_DUMP: wraps the worker's tap sink once so every tap row it hands the drafter is also kept (read a
// second time from the same buffers, debug only). A worker with no tap sink (no drafter) is left alone.
template <class R>
inline void prompt_dump_wrap_taps(R& r) {
    using Stage = decltype(r.tap_wb);
    static std::mutex                 mu;
    static std::set<const void*>      wrapped;
    const std::lock_guard<std::mutex> lock(mu);
    if (!r.tap_sink || !wrapped.insert(&r).second) return;
    r.tap_sink = [inner = std::move(r.tap_sink), &card = r.card, rank = r.rank](
                     const auto& d, uint64_t arena, const std::vector<TapRow>& fed, std::string& err) {
        if (!inner(d, arena, fed, err)) return false;
        std::vector<uint16_t> one;
        for (const TapRow& t : fed) {
            if (!read_taps(card, d, arena, t.row, 1u, one, err, static_cast<Stage*>(nullptr), 1u)) return false;
            prompt_dump_taps<R>().put(rank, t.slot, t.position, one);
        }
        return true;
    };
}

// The answer of the prompt's last row on this worker: its logits shard when it asked for logits, its shard's argmax
// and top k (value and shard id, one line each) when it asked for those.
template <class R, class Best, class Top>
inline bool prompt_dump_answer(R& r, int prompt, size_t i, const std::vector<std::vector<float>>& out,
                               const std::vector<Best>* argmax_out, const std::vector<Top>* topk_out,
                               std::string& meta, std::string* err) {
    const PromptDumpConfig& c = prompt_dump_config();
    if (i < out.size() && !out[i].empty()) {
        const std::string lg = prompt_dump_path(c.dir, prompt, r.rank, "logits");
        if (!write_dump_part(lg, out[i].data(), out[i].size() * sizeof(float), err)) return false;
        meta += "logits rows=1 floats=" + std::to_string(out[i].size()) + "\n";
    }
    std::string text;
    if (argmax_out != nullptr && i < argmax_out->size()) {
        const Best& a = (*argmax_out)[i];
        text += "argmax " + std::to_string(a.best_val) + " " + std::to_string(a.best_local_id) + " " +
                std::to_string(a.shard_elems) + "\n";
    }
    if (topk_out != nullptr && i < topk_out->size()) {
        const Top& t = (*topk_out)[i];
        for (uint32_t k = 0u; k < t.count && k < Top::kMaxK; ++k) {
            text += "topk " + std::to_string(t.cands[k].val) + " " + std::to_string(t.cands[k].id) + " " +
                    std::to_string(t.shard_elems) + "\n";
        }
    }
    meta += "answer lines=" + std::to_string(std::count(text.begin(), text.end(), '\n')) + "\n";
    const std::string ap = prompt_dump_path(c.dir, prompt, r.rank, "answer");
    return write_dump_part(ap, text.data(), text.size(), err);
}

// The drafter's input rows of positions [end - ring, end) of `slot` (empty on a worker with no tap sink): rows to
// "drafter_taps", their positions (int32) to "drafter_pos".
template <class R>
inline bool prompt_dump_drafter(R& r, int prompt, uint32_t slot, uint32_t end, std::string& meta, std::string* err) {
    const PromptDumpConfig& c    = prompt_dump_config();
    const int32_t                       from = int32_t(end) - int32_t(R::kDraft.ring);
    const RowStore::Taken   got  = prompt_dump_taps<R>().take(r.rank, slot, from, int32_t(end));
    meta += "drafter rows=" + std::to_string(got.positions.size()) + " values=" + std::to_string(got.rows.size()) +
            "\n";
    const std::string tp = prompt_dump_path(c.dir, prompt, r.rank, "drafter_taps");
    const std::string pp = prompt_dump_path(c.dir, prompt, r.rank, "drafter_pos");
    return write_dump_part(tp, got.rows.data(), got.rows.size() * sizeof(uint16_t), err) &&
           write_dump_part(pp, got.positions.data(), got.positions.size() * sizeof(int32_t), err);
}

// One prompt's dump on this worker: every layer's rows, the answer, the drafter's input, then the meta file.
// Every layer's rows of positions [0, end) of `slot` (each window part `window_rows` rows at most, 0: the ring's last
// window) into `meta` and the part files.
template <class R>
inline bool prompt_dump_layers(R& r, int prompt, uint32_t slot, uint32_t end, uint32_t window_rows, std::string& meta,
                               std::string& err) {
    uint32_t num_layers = 0u;
    for (const auto& kv : r.views.kv) {
        num_layers = std::max(num_layers, uint32_t(std::max(kv.layer + 1, 0)));
    }
    std::vector<LayerKvTarget> targets = layer_kv_targets(r, num_layers);
    if (!page_kv_targets(r, slot, targets, err)) return false;
    for (const LayerKvTarget& t : targets) {
        const uint32_t w = window_rows != 0u ? window_rows : t.window;
        if (t.layer >= 0 && !prompt_dump_layer(r, prompt, slot, end, t, w, meta, &err)) return false;
    }
    return true;
}

template <class R, class Best, class Top>
inline bool prompt_dump_one(R& r, int prompt, size_t i, const BatchRow& row,
                            const std::vector<std::vector<float>>& out, const std::vector<Best>* argmax_out,
                            const std::vector<Top>* topk_out, std::string& err) {
    const PromptDumpConfig& c   = prompt_dump_config();
    const uint32_t                      end = uint32_t(row.position) + 1u;
    std::string meta = "slot=" + std::to_string(row.slot_id) + " end=" + std::to_string(end) + "\n";
    if (!prompt_dump_layers(r, prompt, row.slot_id, end, std::numeric_limits<uint32_t>::max(), meta, err)) return false;
    if (!prompt_dump_answer(r, prompt, i, out, argmax_out, topk_out, meta, &err) ||
        !prompt_dump_drafter(r, prompt, row.slot_id, end, meta, &err)) {
        return false;
    }
    const std::string mp = prompt_dump_path(c.dir, prompt, r.rank, "meta");
    if (!write_dump_part(mp, meta.data(), meta.size(), &err)) return false;
    std::fprintf(stderr, "[INFO] prompt dump: worker %u prompt %d slot %u end %u -> %s\n", r.rank, prompt,
                 row.slot_id, end, c.dir.c_str());
    return true;
}

// A piece end dump (BANZ_CORE_PROMPT_DUMP_AT): each layer's last window of rows of positions [0, end) of `slot` (what
// the next piece reads), the compressed rows and the index keys; meta line "piece=1", no answer.
template <class R>
inline bool prompt_dump_piece(R& r, int prompt, uint32_t slot, uint32_t end, std::string& err) {
    const PromptDumpConfig& c    = prompt_dump_config();
    std::string                         meta = "slot=" + std::to_string(slot) + " end=" + std::to_string(end) + "\npiece=1\n";
    if (!prompt_dump_layers(r, prompt, slot, end, 0u, meta, err)) return false;
    const std::string mp = prompt_dump_path(c.dir, prompt, r.rank, "meta");
    if (!write_dump_part(mp, meta.data(), meta.size(), &err)) return false;
    std::fprintf(stderr, "[INFO] prompt dump: worker %u piece %d slot %u end %u -> %s\n", r.rank, prompt, slot, end,
                 c.dir.c_str());
    return true;
}

// The rows of one slot in a step: whether one asks no answer (a prompt row) and the index of its last row.
struct PromptDumpSlotRows {
    bool   prompt_rows = false;
    size_t last        = 0u;
};

inline std::map<uint32_t, PromptDumpSlotRows> prompt_dump_slot_rows(const BatchRow* rows, size_t n) {
    std::map<uint32_t, PromptDumpSlotRows> out;
    for (size_t i = 0u; i < n; ++i) {
        const auto [it, first] = out.try_emplace(rows[i].slot_id, PromptDumpSlotRows{false, i});
        if (!answer_row(rows[i].want_logits, rows[i].want_greedy, rows[i].want_topk)) {
            it->second.prompt_rows = true;
        }
        if (!first && rows[i].position >= rows[it->second.last].position) it->second.last = i;
    }
    return out;
}

// BANZ_CORE_PROMPT_DUMP=<folder>: after a step that ends a prompt of at least BANZ_CORE_PROMPT_DUMP_MIN rows (an answer
// row whose step carried its slot's prompt rows: PromptDumpLatch), each worker writes what the prompt left (every
// layer's rows, the last row's answer, the drafter's input rows) and a meta file, so two ways of reading one prompt
// compare on the host; with BANZ_CORE_PROMPT_DUMP_AT also after the piece ending there. Debug only; the worker fails
// when a write fails.
template <class R, class Best, class Top>
inline bool prompt_dump_after(R& r, const BatchRow* rows, size_t n, const std::vector<std::vector<float>>& out,
                              const std::vector<Best>* argmax_out, const std::vector<Top>* topk_out,
                              std::string& err) {
    const PromptDumpConfig& c = prompt_dump_config();
    if (!c.on()) return true;
    PromptDumpLatch&                 latch = prompt_dump_latch();
    const std::map<uint32_t, PromptDumpSlotRows> slots = prompt_dump_slot_rows(rows, n);
    for (size_t i = 0u; i < n; ++i) {
        if (!answer_row(rows[i].want_logits, rows[i].want_greedy, rows[i].want_topk)) continue;
        const uint32_t end    = uint32_t(rows[i].position) + 1u;
        const int      prompt = latch.take(r.rank, rows[i].slot_id, end, slots.at(rows[i].slot_id).prompt_rows, c);
        if (prompt >= 0 && !prompt_dump_one(r, prompt, i, rows[i], out, argmax_out, topk_out, err)) return false;
    }
    for (const auto& [slot, s] : slots) {
        const BatchRow& last  = rows[s.last];
        const bool      ans   = answer_row(last.want_logits, last.want_greedy, last.want_topk);
        const int       piece = latch.take_piece(r.rank, uint32_t(last.position) + 1u, ans, c);
        if (piece >= 0 && !prompt_dump_piece(r, piece, slot, uint32_t(last.position) + 1u, err)) return false;
    }
    return true;
}

}  // namespace banz::core::session
