// SPDX-License-Identifier: Apache-2.0
#pragma once
// Rows of a big host table that some layers of a step read (a row a position, chosen by the chat's last tokens): the
// first rank gathers them once for the whole crew into host memory every card maps, the layers that come later in the
// step get theirs while the card already runs, and the next piece of a prompt is gathered ahead. No model: `T` names
// the table's types,
//
//   T::Host   the table (gather_pool.hpp), T::State a chat's look back {recent, seen}
//   T::hash(tables, state, tokens, n, out, err)   the row ids of the next `n` tokens; advances `state`
//
// and FeedSpec the two layers whose rows may come late.
#include "banz/core/host_pages.hpp"
#include "banz/core/session/gather_pool.hpp"
#include "banz/core/session/launch_rows.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace banz::core::session {

inline constexpr size_t               kLateParts = 2u;
inline constexpr std::chrono::seconds kFeedWait{10};

// The table's first and second layer may get their rows late when they are these layers and the layer before each ends
// in the sum `sum_op` (the card is busy up to there).
struct FeedSpec {
    uint32_t                         min_rows = 1u;  // the mapped buffer holds at least this many rows
    std::array<uint32_t, kLateParts> late_layer{};
    const char*                      sum_op = "";
};

using RowSet = std::vector<std::vector<uint16_t>>;

// One late layer's rows of the crew's current launch.
struct LatePart {
    uint64_t    key      = 0ull;
    uint64_t    gen      = 0ull;
    bool        ok       = false;
    bool        ready    = true;
    bool        deferred = false;
    std::string err;

    bool holds(uint64_t k, uint64_t g) const noexcept { return ready && key == k && gen == g; }
};

// What the ranks of a crew share: the last launch's rows (one gather for all ranks, keyed by a hash of the launch) in a
// host buffer of two slots each card maps once, and one background worker.
template <class T>
struct RowCrew {
    using Host   = typename T::Host;
    using State  = typename T::State;
    using States = std::unordered_map<uint32_t, State>;

    std::mutex                         mu;
    std::condition_variable            cv;
    uint64_t                           last_key = 0ull;
    uint64_t                           gen      = 0ull;
    bool                               ok       = false;
    std::string                        err;
    std::shared_ptr<const RowSet>      rows;
    std::unique_ptr<GatherPool<Host>>  pool;
    std::array<LatePart, kLateParts>   late;
    // The mapped buffer: slots used in turn, a slot a row block a table layer.
    void*                              dma_host_ptr     = nullptr;
    size_t                             dma_bytes        = 0u;
    size_t                             dma_slot_stride  = 0u;
    size_t                             dma_layer_stride = 0u;
    uint32_t                           dma_layers       = 0u;
    uint32_t                           active_slot      = 0u;
    bool                               dma_ready        = false;
    bool                               dma_failed       = false;
    // The background worker (used by the first rank only): late rows, then the next piece's rows ahead of it.
    std::mutex                         bg_mu;
    std::condition_variable            bg_cv;
    std::thread                        bg_th;
    std::function<void()>              bg_task;
    bool                               bg_busy    = false;
    bool                               bg_stop    = false;
    bool                               bg_started = false;
    std::vector<int64_t>               bg_ids;
    uint64_t                           pf_key   = 0ull;
    uint32_t                           pf_slot  = 0u;
    size_t                             pf_bkt   = 0u;
    bool                               pf_ok    = false;
    bool                               pf_valid = false;
    std::function<void()>              deferred_pf_starter;

    void start_bg_worker_locked() {
        if (bg_started) return;
        bg_stop = false;
        bg_th = std::thread([this] {
            for (;;) {
                std::function<void()> fn;
                {
                    std::unique_lock<std::mutex> lk(bg_mu);
                    bg_cv.wait(lk, [&] { return bg_stop || bg_task != nullptr; });
                    if (bg_stop && bg_task == nullptr) return;
                    fn      = std::move(bg_task);
                    bg_task = nullptr;
                }
                fn();
                {
                    const std::lock_guard<std::mutex> lk(bg_mu);
                    bg_busy = false;
                }
                bg_cv.notify_all();
            }
        });
        bg_started = true;
    }

    void ensure_bg_worker() {
        const std::lock_guard<std::mutex> lk(bg_mu);
        start_bg_worker_locked();
    }

    void dispatch_bg(std::function<void()> fn) {
        {
            std::unique_lock<std::mutex> lk(bg_mu);
            bg_cv.wait(lk, [&] { return !bg_busy; });
            start_bg_worker_locked();
            bg_task = std::move(fn);
            bg_busy = true;
        }
        bg_cv.notify_one();
    }

    void ensure_dma(uint32_t cap_rows, uint32_t layers, size_t row_bytes) noexcept {
#if defined(__linux__)
        const std::lock_guard<std::mutex> lk(mu);
        if (dma_failed || dma_host_ptr != nullptr || cap_rows == 0u || layers == 0u || row_bytes == 0u) return;
        const size_t lstride = (size_t(cap_rows) * row_bytes + 4095u) & ~size_t(4095u);
        const size_t sstride = lstride * size_t(layers);
        const size_t total_b = (2u * sstride + ((2ULL << 20u) - 1u)) & ~((2ULL << 20u) - 1u);
        void*        p       = banz::core::map_host_pages(total_b, 0u, banz::core::huge_hint(), "the row feed");
        dma_failed           = p == nullptr;
        if (dma_failed) return;
        dma_host_ptr     = p;
        dma_bytes        = total_b;
        dma_slot_stride  = sstride;
        dma_layer_stride = lstride;
        dma_layers       = layers;
#else
        (void)cap_rows;
        (void)layers;
        (void)row_bytes;
#endif
    }

    // Whether the mapped buffer holds `rows` rows of every one of `layers` layers.
    bool dma_fits(uint32_t layers, size_t bytes) const noexcept {
        return dma_host_ptr != nullptr && dma_layers == layers && bytes <= dma_layer_stride;
    }

    std::vector<uint16_t*> slot_layers(uint32_t slot, uint32_t layers) const {
        std::vector<uint16_t*> out(layers);
        uint8_t* const         base = static_cast<uint8_t*>(dma_host_ptr) + size_t(slot) * dma_slot_stride;
        for (uint32_t li = 0; li < layers; ++li) out[li] = reinterpret_cast<uint16_t*>(base + size_t(li) * dma_layer_stride);
        return out;
    }

    void ensure_pool(const Host& host, uint32_t workers) {
        if (!pool || pool->workers() != workers) pool = std::make_unique<GatherPool<Host>>(host, workers);
    }

    void join_eg() {
        std::unique_lock<std::mutex> lk(bg_mu);
        bg_cv.wait(lk, [&] { return !bg_busy; });
    }

    void join_prefetch() {
        join_eg();
        deferred_pf_starter = nullptr;
    }

    // The launch's last late rows are in: the next piece's rows, held back so far, may be gathered now.
    void start_next() {
        join_eg();
        if (!deferred_pf_starter) return;
        auto fn             = std::move(deferred_pf_starter);
        deferred_pf_starter = nullptr;
        fn();
    }

    void shutdown_bg() {
        std::thread to_join;
        {
            std::unique_lock<std::mutex> lk(bg_mu);
            bg_cv.wait(lk, [&] { return !bg_busy; });
            if (bg_started) {
                bg_stop    = true;
                bg_started = false;
                to_join    = std::move(bg_th);
            }
        }
        if (to_join.joinable()) {
            bg_cv.notify_all();
            to_join.join();
        }
    }

    // One late part's rows are in, or failed with `why`.
    void publish(size_t part, uint64_t key, uint64_t launch_gen, bool good, std::string why) {
        {
            const std::lock_guard<std::mutex> lk(mu);
            LatePart& p = late[part];
            p.ok        = good;
            p.err       = std::move(why);
            p.ready     = true;
            p.key       = key;
            p.gen       = launch_gen;
        }
        cv.notify_all();
    }

    // Waits for late part `part` of launch (`key`, `launch_gen`); false with the reason, naming the input.
    bool wait_late(size_t part, uint64_t key, uint64_t launch_gen, const std::string& name, std::string* why) {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, kFeedWait, [&] { return late[part].holds(key, launch_gen); })) {
            if (why != nullptr) *why = "deferred " + name + " timed out";
            return false;
        }
        return late_ok(part, name, why);
    }

    // Under `mu`, the part being ready.
    bool late_ok(size_t part, const std::string& name, std::string* why) const {
        if (late[part].ok) return true;
        if (why != nullptr) *why = late[part].err.empty() ? "deferred " + name + " failed" : late[part].err;
        return false;
    }

    static void join_for_crew(const void* crew_key) {
        if (crew_key != nullptr) {
            auto sp = for_crew(crew_key);
            sp->join_prefetch();
            sp->shutdown_bg();
        }
    }

    ~RowCrew() {
        join_prefetch();
        shutdown_bg();
#if defined(__linux__)
        if (dma_host_ptr != nullptr && dma_bytes > 0u) {
            ::munmap(dma_host_ptr, dma_bytes);
            dma_host_ptr = nullptr;
            dma_bytes    = 0u;
        }
#endif
    }

    static std::shared_ptr<RowCrew> for_crew(const void* crew_key) {
        static std::mutex g_mu;
        static std::unordered_map<const void*, std::shared_ptr<RowCrew>> g_map;
        const std::lock_guard<std::mutex> lk(g_mu);
        auto& sp = g_map[crew_key];
        if (!sp) sp = std::make_shared<RowCrew>();
        return sp;
    }

    // The launch as every rank sees it: its size, its slots' look back and its tokens.
    static uint64_t hash_launch(const BatchRow* rows, const Launch& l, const std::vector<State>& states,
                                uint32_t world) noexcept {
        uint64_t h = 14695981039346656037ULL;
        const auto mix = [&](uint64_t v) noexcept { h = (h ^ v) * 1099511628211ULL; };
        mix(l.at.size());
        mix(l.bucket);
        mix(world);
        std::array<uint32_t, 64> seen_slots{};
        size_t seen_cnt = 0u;
        for (const size_t i : l.at) {
            const BatchRow& w = rows[i];
            if (std::find(seen_slots.begin(), seen_slots.begin() + std::ptrdiff_t(seen_cnt), w.slot_id) ==
                seen_slots.begin() + std::ptrdiff_t(seen_cnt)) {
                if (seen_cnt < seen_slots.size()) seen_slots[seen_cnt++] = w.slot_id;
                mix(0x9E3779B97F4A7C15ULL ^ w.slot_id);
                if (w.slot_id < states.size()) {
                    mix(states[w.slot_id].seen);
                    for (const auto v : states[w.slot_id].recent) mix(static_cast<uint64_t>(v));
                }
            }
            mix((static_cast<uint64_t>(w.slot_id) << 32u) ^ static_cast<uint32_t>(w.token));
        }
        return h | 1ull;
    }
};

// A late layer's rows on their way to the card: armed with their place, submitted once the host has them, done when
// the copy landed. Never waits for the card's compute.
template <class T>
struct LateCopy {
    std::shared_ptr<RowCrew<T>> crew;  // set only while the background gather may still run
    std::string name;                  // the step input
    uint64_t    key       = 0ULL;
    uint64_t    gen       = 0ULL;
    uint64_t    dst_off   = 0ULL;
    uint64_t    src_va    = 0ULL;
    size_t      nbytes    = 0u;
    uint32_t    rank      = 0u;
    size_t      part      = 0u;
    bool        last      = false;  // no late part follows: the next piece may start
    bool        armed     = false;
    bool        cpu_ready = false;
    bool        submitted = false;
    bool        completed = false;
    uint64_t    pdma_tgt  = 0ULL;

    void reset() noexcept {
        crew.reset();
        key = gen = dst_off = src_va = pdma_tgt = 0ULL;
        nbytes = 0u;
        armed = cpu_ready = submitted = completed = false;
    }

    void rows_in() {
        cpu_ready = true;
        if (rank == 0u && last) crew->start_next();
    }
};

// Submits an armed copy once its rows are in the host slot; true with nothing done while they are not.
template <class Dev, class T>
inline bool late_try_submit(Dev& dev, LateCopy<T>& slot, uint64_t arena_va, std::string* err) {
    if (!slot.armed || slot.submitted || slot.completed) return true;
    if (!slot.cpu_ready && !slot.crew) slot.cpu_ready = true;
    if (!slot.cpu_ready) {
        {
            const std::lock_guard<std::mutex> lk(slot.crew->mu);
            if (!slot.crew->late[slot.part].holds(slot.key, slot.gen)) return true;
            if (!slot.crew->late_ok(slot.part, slot.name, err)) return false;
        }
        slot.rows_in();
    }
    constexpr uint64_t kMaxChunk = 64ULL * 1024ULL * 1024ULL;
    uint64_t           off = 0ULL, tgt = 0ULL;
    while (off < slot.nbytes) {
        const uint64_t chunk = std::min<uint64_t>(kMaxChunk, slot.nbytes - off);
        if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, arena_va + slot.dst_off + off, slot.src_va + off, chunk, &tgt,
                                   err)) {
            if (off > 0ULL) {
                std::string drain_err;
                (void)dev.wait_pdma_cg(::ge::kPdmaHost2Dev, tgt, 5000.0, &drain_err);
            }
            return false;
        }
        off += chunk;
    }
    slot.pdma_tgt  = tgt;
    slot.submitted = true;
    return true;
}

// Completes an armed copy right before the card reads the rows: waits for the gather only if it still runs, submits if
// nothing did yet, then waits for this copy alone.
template <class Dev, class T>
inline bool late_finish(Dev& dev, LateCopy<T>& slot, uint64_t arena_va, std::string* err) {
    if (slot.armed && !slot.completed) {
        if (!slot.cpu_ready && slot.crew) {
            if (!slot.crew->wait_late(slot.part, slot.key, slot.gen, slot.name, err)) return false;
            slot.rows_in();
        }
        if (!slot.submitted && !late_try_submit(dev, slot, arena_va, err)) return false;
        if (slot.submitted && !dev.wait_pdma_cg(::ge::kPdmaHost2Dev, slot.pdma_tgt, 5000.0, err)) return false;
    }
    slot.reset();
    return true;
}

// A rank's side of the row feed.
template <class T>
struct RowFeed {
    using Traits = T;
    using Crew   = RowCrew<T>;
    // this rank's own workers, for launches the crew does not share
    std::unique_ptr<GatherPool<typename T::Host>> pool;
    std::vector<int64_t>            ids;                 // row ids of the last launch, kept allocated
    void*                           host = nullptr;      // the crew's buffer as mapped on this card
    uint64_t                        dev_va = 0ULL;
    size_t                          bytes  = 0u;
    bool                            map_failed = false;
    uint64_t                        gen        = 0ull;   // the crew's last launch this rank saw
    void (*join)(const void*)                  = nullptr;
    std::array<LateCopy<T>, kLateParts> late;
    std::array<std::function<bool(uint64_t, std::string*)>, kLateParts> hook;  // a late part's copy inside the step
    const OpDispatchRecord*         trace_data = nullptr;
    size_t                          trace_size = 0u;
    std::array<bool, kLateParts>    has_sum{};           // the layer before each late layer ends in a sum

    template <class Dev>
    void unmap(Dev& dev) {
        if (dev_va != 0ULL && dev.is_open()) dev.unmap_host(dev_va);
        dev_va = 0ULL;
    }

    // Maps the crew's buffer on this card, again when the buffer moved. A refusal is not retried.
    template <class Dev>
    void map(Dev& dev, void* p, size_t n) {
        if (map_failed || !dev.is_open() || (host == p && bytes == n)) return;
        unmap(dev);
        std::string merr;
        dev_va     = dev.map_host(p, n, &merr);
        map_failed = dev_va == 0ULL;
        if (map_failed) return;
        host  = p;
        bytes = n;
    }

    template <class Dev>
    bool try_submit(Dev& dev, size_t part, uint64_t arena_va, std::string* err) {
        return late_try_submit(dev, late[part], arena_va, err);
    }

    // Both late copies ended or forgotten: nothing of them reaches the next step.
    template <class Dev>
    void drain(Dev& dev) noexcept {
        for (LateCopy<T>& slot : late) {
            if (slot.submitted && !slot.completed && dev.is_open()) {
                std::string ign;
                (void)dev.wait_pdma_cg(::ge::kPdmaHost2Dev, slot.pdma_tgt, 5000.0, &ign);
            }
            slot.reset();
        }
    }
};

// Advances the look back of every slot in `l` as T::hash would, a run of rows at a time and without the hash.
template <class Tables, class State>
inline bool advance_states(const Tables& t, std::vector<State>& states, const BatchRow* rows, const Launch& l,
                           std::string& err) {
    const size_t   n         = l.at.size();
    const uint32_t keep_back = t.max_ngram > 1u ? (t.max_ngram - 1u) : 0u;
    const size_t   vocab_sz  = t.token_map.size();
    const auto     code      = [&](size_t k) { return static_cast<int64_t>(t.token_map[size_t(rows[l.at[k]].token)]); };
    for (size_t j = 0u; j < n;) {
        const uint32_t sid = rows[l.at[j]].slot_id;
        if (sid >= states.size()) return (err = "no n-gram history for slot " + std::to_string(sid), false);
        size_t end = j + 1u;
        while (end < n && rows[l.at[end]].slot_id == sid) ++end;
        for (size_t k = j; k < end; ++k) {
            const int32_t tok = rows[l.at[k]].token;
            if (tok >= 0 && static_cast<size_t>(tok) < vocab_sz) continue;
            return (err = "row feed: token " + std::to_string(tok) + " at " + std::to_string(k - j) +
                          " is outside the tokenizer's " + std::to_string(vocab_sz) + " ids", false);
        }
        State& st = states[sid];
        if (keep_back > 0u && end - j >= keep_back) {
            for (uint32_t b = 0u; b < keep_back; ++b) st.recent[b] = code(end - 1u - b);
        } else if (keep_back > 0u) {
            for (size_t k = j; k < end; ++k) {
                for (uint32_t b = keep_back - 1u; b > 0u; --b) st.recent[b] = st.recent[b - 1u];
                st.recent[0] = code(k);
            }
        }
        st.seen += end - j;
        j = end;
    }
    return true;
}

// The slots and tokens of a launch's rows as the hash takes them.
struct FeedTokens {
    std::vector<uint32_t> slots;
    std::vector<int64_t>  tokens;

    FeedTokens(const BatchRow* rows, const Launch& l) : slots(l.at.size()), tokens(l.at.size()) {
        for (size_t j = 0u; j < l.at.size(); ++j) {
            slots[j]  = rows[l.at[j]].slot_id;
            tokens[j] = rows[l.at[j]].token;
        }
    }
};

// The row ids of `in` from the slots' `states`, a run of one slot's rows a hash call.
template <class T, class Tables>
inline bool hash_runs(const Tables& t, typename RowCrew<T>::States& states, const FeedTokens& in, int64_t* out,
                      std::string* err) {
    const size_t stride = size_t(t.layers()) * t.cols(), n = in.slots.size();
    for (size_t j = 0u; j < n;) {
        const uint32_t sid = in.slots[j];
        size_t         end = j + 1u;
        while (end < n && in.slots[end] == sid) ++end;
        const auto it = states.find(sid);
        if (it == states.end()) {
            if (err != nullptr) *err = "row feed: missing snapshot for slot " + std::to_string(sid);
            return false;
        }
        if (!T::hash(t, it->second, in.tokens.data() + j, end - j, out + j * stride, err)) return false;
        j = end;
    }
    return true;
}

// The late parts' copies inside the step: each right after the sum of the layer before its own, which needs no wait for
// the card (nothing reads those rows earlier). Takes the armed hooks out of the rank's feed; the caller has kept the
// step's hooks.
inline void install_late_hooks(banz::StepOpHooks& hooks, const FeedSpec& spec, uint64_t arena,
                               std::array<std::function<bool(uint64_t, std::string*)>, kLateParts>& armed) {
    std::array<std::function<bool(uint64_t, std::string*)>, kLateParts> fns;
    fns.swap(armed);
    std::array<int32_t, kLateParts> layer{};
    for (size_t p = 0u; p < kLateParts; ++p) layer[p] = fns[p] ? static_cast<int32_t>(spec.late_layer[p]) - 1 : INT32_MIN;
    const char* sum = spec.sum_op;
    hooks.async_after = [orig = std::move(hooks.async_after), layer, sum](const banz::OpDispatchRecord& rec) -> bool {
        if (orig && orig(rec)) return true;
        return (rec.layer_idx == layer[0] || rec.layer_idx == layer[1]) && rec.op_name == sum;
    };
    hooks.after = [orig = std::move(hooks.after), layer, sum, arena, fns = std::move(fns)](const banz::OpDispatchRecord& rec,
                                                                                         std::string* e) -> bool {
        if (orig && !orig(rec, e)) return false;
        for (size_t p = 0u; p < kLateParts; ++p) {
            if (rec.layer_idx == layer[p] && rec.op_name == sum) return fns[p](arena, e);
        }
        return true;
    };
}

}  // namespace banz::core::session
