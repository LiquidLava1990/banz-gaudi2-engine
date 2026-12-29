// SPDX-License-Identifier: Apache-2.0
#pragma once
// The step inputs of one launch of several rows, packed straight into the plan's buffers: tokens, positions, slots and
// flags, and the host table rows of the crew's feed (row_feed.hpp), on the card without a copy where they are mapped,
// late where their layer allows it. No model: `R` is the caller's rank (cfg, card, driver, views, ngram, feed, reduce,
// step_in_dev_va, chunk, max_bucket), with
//
//   R::kFeed, R::kInputs                the late layers and the step inputs' names
//   row_table(r)                        the host table, nullptr without one
//   feed_threads(r), feed_shared_on(r), late_copies_on(r)   its switches
//   one_row(r, w, in, err)              one row's inputs, its table rows with them
//   finish_rows(r, per_row, n, plan, in, err)   `n` rows' inputs padded and merged into `in`
#include "banz/activation_plan.hpp"
#include "banz/core/session/chat_memory.hpp"
#include "banz/core/session/row_feed.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace banz::core::session {

// The names a plan gives its step inputs; `group` and `rows` follow "L<layer>".
struct InputNames {
    const char* token    = "step.token_ids";
    const char* position = "step.positions";
    const char* slot     = "step.row_slots";
    const char* image    = "step.is_image";
    const char* keep     = "step.eg_keep";
    const char* mix      = "step.ffn_pre";
    const char* group    = ".csa_positions";
    const char* rows     = ".eg_rows";
};

inline std::string layer_input(int64_t layer, const char* name) { return "L" + std::to_string(layer) + name; }

// The step inputs of one text row at position `p` but its table rows: the token, the position, its chat slot, the
// identity mix of `streams` copies (copy 0) and each kv source of `views` its compressor RoPE position (the group's
// first token, clamped at 0 for a group not yet complete, which writes nothing).
template <class Views>
inline Inputs text_row(const Views& views, const InputNames& names, uint32_t streams, int32_t p, int32_t token,
                       uint32_t slot) {
    std::vector<float> mix(std::max(1u, streams), 0.0f);
    mix[0]       = 1.0f;
    const auto one = [](int32_t v) { return raw_bytes(std::vector<int32_t>{v}); };
    Inputs     in  = {{names.token, one(token)}, {names.position, one(p)}, {names.slot, one(int32_t(slot))},
                      {names.image, one(0)},     {names.keep, one(1)},     {names.mix, raw_bytes(mix)}};
    for (const auto& kv : views.kv) {
        if (kv.ratio > 0u) in[layer_input(kv.layer, names.group)] = one(std::max(0, p + 1 - int32_t(kv.ratio)));
    }
    return in;
}

// Where a launch's table rows are: in the crew's mapped buffer (`host`, on the card `dev`) or in `own`.
template <class T>
struct FedRows {
    std::shared_ptr<const RowSet>   own;
    std::shared_ptr<RowCrew<T>>     crew;
    uint64_t                        key = 0ull, gen = 0ull;
    std::array<bool, kLateParts>    late{};         // rows the background worker still gathers
    const uint8_t*                  host   = nullptr;
    uint64_t                        dev    = 0ULL;
    size_t                          stride = 0u;
    bool                            hashed = false;  // feed.ids holds this launch's row ids
    typename RowCrew<T>::States     first;           // each slot's look back before the launch
};

// One launch as the feed sees it.
struct FeedLaunch {
    const BatchRow* rows;
    const Launch&   l;
    size_t          row_bytes;
    size_t n() const noexcept { return l.at.size(); }
    size_t bucket() const noexcept { return l.bucket; }
};

// Whether the driver's step ends layer `layer` in op `name`.
template <class Driver>
inline bool has_layer_op(const Driver& d, int32_t layer, const char* name) noexcept {
    for (const auto& op : d.trace().ops) {
        if (op.layer_idx == layer && op.op_name == name) return true;
    }
    return false;
}

// Whether table layer `part` of this rank is the spec's late layer `part`, with a sum before it.
template <class R, class Tables>
inline bool late_layer(R& r, const Tables& t, size_t part) {
    const auto& ops = r.driver.trace().ops;
    if (r.feed.trace_data != ops.data() || r.feed.trace_size != ops.size()) {
        r.feed.trace_data = ops.data();
        r.feed.trace_size = ops.size();
        for (size_t i = 0; i < kLateParts; ++i) {
            r.feed.has_sum[i] = has_layer_op(r.driver, int32_t(R::kFeed.late_layer[i]) - 1, R::kFeed.sum_op);
        }
    }
    const uint32_t layer = R::kFeed.late_layer[part];
    const bool     there = part == 0u ? t.layers() >= 1u : t.layers() == kLateParts;
    return there && t.layer_ids[part] == layer && r.driver.graph().spec().num_hidden_layers > layer &&
        r.feed.has_sum[part];
}

template <class R>
inline uint32_t crew_workers(const R& r) { return std::max(feed_threads(r), 24u); }

// Layer `part`'s rows of `n` positions into `out`, the bucket's padding rows zeros.
template <class T>
inline bool gather_part(RowCrew<T>& crew, size_t part, const int64_t* ids, size_t n, size_t bucket, uint32_t world,
                        size_t row_bytes, uint16_t* out, std::string* err) {
    if (!crew.pool->gather_layer(uint32_t(part), ids, n, world, out, err)) return false;
    if (n < bucket) std::memset(reinterpret_cast<uint8_t*>(out) + n * row_bytes, 0, (bucket - n) * row_bytes);
    return true;
}

// Every layer's rows of `n` positions into `outs`, padding rows zeros when `pad`.
template <class T>
inline bool gather_all(RowCrew<T>& crew, const int64_t* ids, size_t n, size_t bucket, uint32_t world, size_t row_bytes,
                       const std::vector<uint16_t*>& outs, bool pad, std::string* err) {
    if (!crew.pool->gather(ids, n, world, outs.data(), err)) return false;
    for (uint16_t* out : outs) {
        if (pad && n < bucket) std::memset(reinterpret_cast<uint8_t*>(out) + n * row_bytes, 0,
                                           (bucket - n) * row_bytes);
    }
    return true;
}

// The late parts gathered in the background, in layer order; the row ids first when nothing hashed them yet.
template <class R, class Tables, class T>
inline void gather_late(R& r, const Tables& t, const FeedLaunch& f, FedRows<T>& fed,
                        const std::vector<uint16_t*>& outs) {
    std::array<uint16_t*, kLateParts> out{};
    for (size_t i = 0; i < kLateParts; ++i) out[i] = fed.late[i] ? outs[i] : nullptr;
    if (fed.hashed) fed.crew->bg_ids = r.feed.ids;
    fed.crew->dispatch_bg([crew = fed.crew.get(), tp = &t, first = fed.first, in = FeedTokens(f.rows, f.l), out,
                           hashed = fed.hashed, n = f.n(), bucket = f.bucket(), row_bytes = f.row_bytes,
                           world = r.cfg->world, key = fed.key, gen = fed.gen]() mutable {
        std::string why;
        bool        ok = true;
        if (!hashed) {
            crew->bg_ids.resize(n * size_t(tp->layers()) * tp->cols());
            ok = hash_runs<T>(*tp, first, in, crew->bg_ids.data(), &why);
        }
        for (size_t i = 0; i < kLateParts; ++i) {
            if (out[i] == nullptr) continue;
            ok = ok && gather_part(*crew, i, crew->bg_ids.data(), n, bucket, world, row_bytes, out[i], &why);
            crew->publish(i, key, gen, ok, ok ? std::string{} : why);
        }
    });
}

// The next piece's rows into the idle slot of the mapped buffer while the card runs this one; after this launch's late
// rows when it has any. Left out when a row of it cannot be read ahead.
template <class R, class Tables, class T>
inline void gather_next(R& r, const Tables& t, const typename T::Host& host, const FeedLaunch& next, FedRows<T>& fed,
                        uint32_t slot) {
    RowCrew<T>& crew = *fed.crew;
    if (next.n() < 4u || next.bucket() * next.row_bytes > crew.dma_layer_stride) return;
    typename RowCrew<T>::States first;
    for (const size_t i : next.l.at) {
        const BatchRow& w = next.rows[i];
        if (w.slot_id >= r.ngram.size() || w.token < 0 || static_cast<size_t>(w.token) >= t.token_map.size()) return;
        first.emplace(w.slot_id, r.ngram[w.slot_id]);
    }
    crew.ensure_pool(host, crew_workers(r));
    const uint32_t to    = (slot ^ 1u) & 1u;
    auto           start = [c = &crew, tp = &t, first = std::move(first), in = FeedTokens(next.rows, next.l), to,
                  key = RowCrew<T>::hash_launch(next.rows, next.l, r.ngram, r.cfg->world), n = next.n(),
                  bucket = next.bucket(), row_bytes = next.row_bytes, world = r.cfg->world]() mutable {
        c->pf_key   = key;
        c->pf_slot  = to;
        c->pf_bkt   = bucket;
        c->pf_ok    = false;
        c->pf_valid = true;
        c->dispatch_bg([c, tp, first = std::move(first), in = std::move(in), to, n, bucket, row_bytes,
                        world]() mutable {
            std::string why;
            c->bg_ids.resize(n * size_t(tp->layers()) * tp->cols());
            c->pf_ok = hash_runs<T>(*tp, first, in, c->bg_ids.data(), &why) &&
                       gather_all(*c, c->bg_ids.data(), n, bucket, world, row_bytes, c->slot_layers(to, tp->layers()),
                                  true,
                                  &why);
        });
    };
    if (fed.late[0] || fed.late[1]) crew.deferred_pf_starter = std::move(start);
    else start();
}

// A free row set of the crew's (its last one when no rank still reads it), `n` rows a layer.
template <class T>
inline std::shared_ptr<RowSet> free_rows(RowCrew<T>& crew, uint32_t layers, size_t values) {
    std::shared_ptr<RowSet> buf;
    {
        const std::lock_guard<std::mutex> lk(crew.mu);
        if (crew.rows && crew.rows.use_count() == 1) {
            buf = std::const_pointer_cast<RowSet>(crew.rows);
            crew.rows.reset();
        }
    }
    if (!buf || buf->size() != layers) buf = std::make_shared<RowSet>(layers);
    for (auto& rows : *buf) {
        if (rows.size() < values) rows.resize(values);
    }
    return buf;
}

// The rows gathered on this thread, but a late second layer.
template <class R, class Tables, class T>
inline bool gather_now(R& r, const Tables& t, const typename T::Host& host, const FeedLaunch& f, bool mapped,
                       const std::vector<uint16_t*>& outs, FedRows<T>& fed, std::string* why) {
    r.feed.ids.resize(f.n() * size_t(t.layers()) * t.cols());
    auto states = fed.first;
    if (!hash_runs<T>(t, states, FeedTokens(f.rows, f.l), r.feed.ids.data(), why)) return (fed.late[1] = false);
    fed.hashed = true;
    fed.crew->ensure_pool(host, crew_workers(r));
    if (!mapped || !fed.late[1]) {
        fed.late[1] = false;
        return gather_all(*fed.crew, r.feed.ids.data(), f.n(), f.bucket(), r.cfg->world, f.row_bytes, outs, mapped,
                          why);
    }
    fed.late[1] = gather_part(*fed.crew, 0u, r.feed.ids.data(), f.n(), f.bucket(), r.cfg->world, f.row_bytes, outs[0],
                              why);
    return fed.late[1];
}

// What the crew's other ranks read of this launch.
template <class T>
inline void publish_launch(RowCrew<T>& crew, FedRows<T>& fed, uint32_t slot, bool mapped, bool good,
                           const std::string& why, std::shared_ptr<RowSet> buf) {
    {
        const std::lock_guard<std::mutex> lk(crew.mu);
        fed.gen          = ++crew.gen;
        crew.last_key    = fed.key;
        crew.ok          = good;
        crew.err         = why;
        crew.rows        = (good && !mapped) ? std::move(buf) : nullptr;
        crew.active_slot = slot;
        crew.dma_ready   = good && mapped;
        for (size_t i = 0; i < kLateParts; ++i) {
            crew.late[i] = LatePart{fed.key, fed.gen, good, !fed.late[i], fed.late[i], {}};
        }
    }
    crew.cv.notify_all();
}

// The first rank's part: this launch's rows from the slot gathered ahead, late in the background, or now; then the next
// piece's. `fed.late` comes in as what may be late and leaves as what is.
template <class R, class Tables, class T>
inline bool feed_lead(R& r, const Tables& t, const typename T::Host& host, const FeedLaunch& f, const FeedLaunch* next,
                      FedRows<T>& fed, std::string& err) {
    RowCrew<T>&    crew   = *fed.crew;
    const uint32_t layers = t.layers();
    crew.ensure_dma(std::max({r.max_bucket, r.chunk, R::kFeed.min_rows, f.l.bucket}), layers, f.row_bytes);
    const bool mapped = crew.dma_fits(layers, f.bucket() * f.row_bytes);
    crew.join_prefetch();
    const bool ahead = mapped && crew.pf_valid && crew.pf_key == fed.key && crew.pf_bkt == f.bucket() && crew.pf_ok;
    crew.pf_valid    = false;
    const uint32_t          slot = ahead ? crew.pf_slot : mapped ? (crew.active_slot ^ 1u) & 1u : 0u;
    std::shared_ptr<RowSet> buf;
    std::vector<uint16_t*>  outs;
    std::string             why;
    bool                    good = true;
    if (ahead) {
        fed.late = {};
    } else if (mapped && fed.late[0]) {
        outs = crew.slot_layers(slot, layers);
        crew.ensure_pool(host, crew_workers(r));
    } else {
        fed.late[0] = false;
        if (mapped) {
            outs = crew.slot_layers(slot, layers);
        } else {
            buf = free_rows(crew, layers, f.n() * t.width());
            for (auto& rows : *buf) outs.push_back(rows.data());
        }
        good = gather_now(r, t, host, f, mapped, outs, fed, &why);
    }
    publish_launch(crew, fed, slot, mapped, good, why, buf);
    r.feed.gen = fed.gen;
    if (!good) return (err = std::move(why), false);
    if (fed.late[0] || fed.late[1]) gather_late(r, t, f, fed, outs);
    if (!mapped) return (fed.own = std::move(buf), true);
    fed.host   = static_cast<const uint8_t*>(crew.dma_host_ptr) + size_t(slot) * crew.dma_slot_stride;
    fed.stride = crew.dma_layer_stride;
    if (next != nullptr) gather_next(r, t, host, *next, fed, slot);
    return true;
}

// Every other rank's part: the first rank's rows of the same launch; none within kFeedWait leaves `fed` empty (this
// rank then gathers its own).
template <class R, class T>
inline bool feed_follow(R& r, uint32_t layers, const FeedLaunch& f, FedRows<T>& fed, std::string& err) {
    RowCrew<T>& crew = *fed.crew;
    fed.late         = {};
    std::unique_lock<std::mutex> lk(crew.mu);
    if (!crew.cv.wait_for(lk, kFeedWait,
                          [&] { return crew.gen != r.feed.gen && crew.last_key == fed.key; })) return true;
    r.feed.gen = fed.gen = crew.gen;
    if (!crew.ok) return (err = crew.err, false);
    if (!crew.dma_ready || !crew.dma_fits(layers, f.bucket() * f.row_bytes)) return (fed.own = crew.rows, true);
    fed.host   = static_cast<const uint8_t*>(crew.dma_host_ptr) + size_t(crew.active_slot) * crew.dma_slot_stride;
    fed.stride = crew.dma_layer_stride;
    for (size_t i = 0; i < kLateParts; ++i) {
        fed.late[i] = crew.late[i].deferred && crew.late[i].key == fed.key && crew.late[i].gen == fed.gen;
    }
    return true;
}

// The look back of every slot in the launch before it, into `fed.first`.
template <class R, class T>
inline bool snapshot(const R& r, const FeedLaunch& f, FedRows<T>& fed, std::string& err) {
    for (const size_t i : f.l.at) {
        const uint32_t sid = f.rows[i].slot_id;
        if (sid >= r.ngram.size()) return (err = "no n-gram history for slot " + std::to_string(sid), false);
        fed.first.emplace(sid, r.ngram[sid]);
    }
    return true;
}

// The launch's rows from the crew's feed. A small bucket's first layer is not late: its rows ride in the step's one
// input copy, which is quicker than a copy of their own.
template <class R, class Tables, class T>
inline bool feed_shared(R& r, const Tables& t, const typename T::Host& host, const FeedLaunch& f,
                        const FeedLaunch* next,
                        bool on_host, FedRows<T>& fed, std::string& err) {
    r.feed.join = &RowCrew<T>::join_for_crew;
    fed.crew    = RowCrew<T>::for_crew(r.reduce);
    if (!snapshot(r, f, fed, err)) return false;
    fed.key = RowCrew<T>::hash_launch(f.rows, f.l, r.ngram, r.cfg->world);
    if (!advance_states(t, r.ngram, f.rows, f.l, err)) return false;
    const bool                             async = late_copies_on(r);
    const std::array<size_t, kLateParts>   least = {async ? 32u : 128u, async ? 4u : 128u};
    for (size_t i = 0; i < kLateParts; ++i) fed.late[i] = !on_host && f.bucket() >= least[i] && late_layer(r, t, i);
    if (!(r.rank == 0u ? feed_lead(r, t, host, f, next, fed, err)
          : feed_follow(r, t.layers(), f, fed, err))) return false;
    if (fed.host == nullptr || r.feed.map_failed || !r.card.dev().is_open()) return true;
    r.feed.map(r.card.dev(), fed.crew->dma_host_ptr, fed.crew->dma_bytes);
    if (r.feed.dev_va != 0ULL) {
        fed.dev = r.feed.dev_va + uint64_t(fed.host - static_cast<const uint8_t*>(fed.crew->dma_host_ptr));
    }
    return true;
}

// The launch's rows gathered by this rank alone; its slots' look back advances here unless the crew's part did.
template <class R, class Tables, class T>
inline bool feed_alone(R& r, const Tables& t, const typename T::Host& host, const FeedLaunch& f, FedRows<T>& fed,
                       std::string& err) {
    if (!fed.hashed) {
        const bool advanced = !fed.first.empty();
        if (!advanced && !snapshot(r, f, fed, err)) return false;
        r.feed.ids.resize(f.n() * size_t(t.layers()) * t.cols());
        if (!hash_runs<T>(t, fed.first, FeedTokens(f.rows, f.l), r.feed.ids.data(), &err)) return false;
        if (!advanced) {
            for (const auto& [sid, state] : fed.first) r.ngram[sid] = state;
        }
    }
    auto                   buf = std::make_shared<RowSet>(t.layers(), std::vector<uint16_t>(f.n() * t.width()));
    std::vector<uint16_t*> outs;
    for (auto& rows : *buf) outs.push_back(rows.data());
    if (const uint32_t workers = feed_threads(r); workers > 1u) {
        if (!r.feed.pool || r.feed.pool->workers() != workers) {
            r.feed.pool = std::make_unique<GatherPool<typename T::Host>>(host, workers);
        }
        if (!r.feed.pool->gather(r.feed.ids.data(), f.n(), r.cfg->world, outs.data(), &err)) return false;
    } else {
        for (uint32_t li = 0; li < t.layers(); ++li) {
            if (!host.gather(li, r.feed.ids.data(), f.n(), r.cfg->world, 1u, outs[li], &err)) return false;
        }
    }
    fed.own = std::move(buf);
    return true;
}

// Table layer `li`'s input `pb` on the card: a late copy of its own, a copy behind the late gather, or the mapped rows
// themselves.
template <class R, class Tables, class T>
inline void place_on_card(R& r, const Tables& t, uint32_t li, const act::PlannedBuffer& pb, const FeedLaunch& f,
                          FedRows<T>& fed) {
    const uint64_t src  = fed.dev + uint64_t(li) * fed.stride;
    const bool     late = li < kLateParts && fed.late[li];
    const bool own_copy = late_copies_on(r) && r.card.dev().is_open() && li < kLateParts && late_layer(r, t, li) &&
                          (late || (fed.crew != nullptr && (li > 0u || f.bucket() >= 32u)));
    r.step_in_dev_va[pb.name] = own_copy || late ? ~0ULL : src;
    if (!own_copy && !late) return;
    const bool last = li > 0u || !fed.late[1];
    if (!own_copy) {
        r.feed.hook[li] = [crew = fed.crew, li, name = pb.name, key = fed.key, gen = fed.gen, off = pb.offset, src,
                           bytes = pb.bytes, next = r.rank == 0u && last, &dev = r.card.dev()](uint64_t arena_va,
                                                                                             std::string* e) {
            if (!crew->wait_late(li, key, gen, name, e)) return false;
            if (next) crew->start_next();
            return dev.memcpy_h2d(arena_va + off, src, bytes, nullptr, e);
        };
        return;
    }
    LateCopy<T>& slot = r.feed.late[li];
    slot.reset();
    slot.crew      = late ? fed.crew : nullptr;
    slot.name      = pb.name;
    slot.key       = fed.key;
    slot.gen       = fed.gen;
    slot.dst_off   = pb.offset;
    slot.src_va    = src;
    slot.nbytes    = pb.bytes;
    slot.rank      = r.rank;
    slot.part      = li;
    slot.last      = last;
    slot.armed     = true;
    slot.cpu_ready = !late;
    r.feed.hook[li] = [&r, li](uint64_t arena_va, std::string* e) {
        return late_finish(r.card.dev(), r.feed.late[li], arena_va, e);
    };
}

// Table layer `li`'s input `pb` from the host rows, padding rows zeros.
template <class T>
inline bool place_on_host(uint32_t li, const act::PlannedBuffer& pb, const FeedLaunch& f, FedRows<T>& fed, Inputs& in,
                          std::string& err) {
    if (li < kLateParts && fed.late[li] && !fed.crew->wait_late(li, fed.key, fed.gen, pb.name, &err)) return false;
    Bytes& buf = in[pb.name];
    if (buf.size() != pb.bytes) buf.resize(pb.bytes);
    const size_t copy_b = f.n() * f.row_bytes;
    const void*  from   = fed.host != nullptr ? static_cast<const void*>(fed.host + size_t(li) * fed.stride)
                                              : static_cast<const void*>((*fed.own)[li].data());
    std::memcpy(buf.data(), from, copy_b);
    if (copy_b < pb.bytes) std::memset(buf.data() + copy_b, 0, pb.bytes - copy_b);
    return true;
}

// The I32 inputs a row holds one value of; false when `pb` is none of them or its size is off.
template <class R>
inline bool place_ints(const R& r, const act::PlannedBuffer& pb, const FeedLaunch& f, Inputs& in) {
    const InputNames& names = R::kInputs;
    const auto        fill  = [&](int32_t pad, auto value) {
        if (f.bucket() * 4u != pb.bytes) return false;
        Bytes& buf = in[pb.name];
        if (buf.size() != pb.bytes) buf.resize(pb.bytes);
        int32_t* p = reinterpret_cast<int32_t*>(buf.data());
        for (size_t j = 0; j < f.n(); ++j) p[j] = value(f.rows[f.l.at[j]]);
        std::fill(p + f.n(), p + f.bucket(), pad);
        return true;
    };
    if (pb.name == names.token) return fill(0, [](const BatchRow& w) { return w.token; });
    if (pb.name == names.position) return fill(-1, [](const BatchRow& w) { return w.position; });
    if (pb.name == names.slot) return fill(int32_t(slots_of(r)), [](const BatchRow& w) { return int32_t(w.slot_id); });
    if (pb.name == names.image) return fill(0, [](const BatchRow& w) { return w.embed != nullptr ? 1 : 0; });
    if (pb.name == names.keep) return fill(0, [](const BatchRow& w) { return w.embed != nullptr ? 0 : 1; });
    for (const auto& kv : r.views.kv) {
        if (kv.ratio == 0u || pb.name != layer_input(kv.layer, names.group)) continue;
        return fill(0, [ratio = int32_t(kv.ratio)](const BatchRow& w) { return std::max(0, w.position + 1 - ratio); });
    }
    return false;
}

// The identity mix of `streams` copies: ones for copy 0 of every row (row fastest), or one row's where the plan holds
// one row.
inline bool place_mix(const act::PlannedBuffer& pb, size_t bucket, uint32_t streams, Inputs& in) {
    const size_t rows = pb.bytes == bucket * streams * 4u ? bucket : 1u;
    if (pb.bytes != rows * streams * 4u) return false;
    Bytes& buf = in[pb.name];
    if (buf.size() != pb.bytes) buf.resize(pb.bytes);
    std::memset(buf.data(), 0, pb.bytes);
    std::fill_n(reinterpret_cast<float*>(buf.data()), rows, 1.0f);
    return true;
}

template <class R>
inline uint32_t streams_of(const R& r) { return std::max(1u, r.driver.graph().spec().residual.hc_mult); }

// Every step input of `plan` in place; `known` false at the first one of another name or size.
template <class R, class Tables, class T>
inline bool place_inputs(R& r, const Tables& t, const act::ActivationPlan& plan, const FeedLaunch& f, bool on_host,
                         FedRows<T>& fed, Inputs& in, bool& known, std::string& err) {
    for (const act::PlannedBuffer& pb : plan.buffers) {
        if (pb.kind != act::Role::StepIn) continue;
        uint32_t li = 0u;
        while (li < t.layers() && pb.name != layer_input(t.layer_ids[li], R::kInputs.rows)) ++li;
        if (li == t.layers()) {
            known = pb.name == R::kInputs.mix ? place_mix(pb, f.bucket(), streams_of(r), in) : place_ints(r, pb, f, in);
        } else if (pb.bytes != f.bucket() * f.row_bytes) {
            known = false;
        } else if (!on_host && fed.dev != 0ULL) {
            place_on_card(r, t, li, pb, f, fed);
        } else if (!place_on_host(li, pb, f, fed, in, err)) {
            return false;
        }
        if (!known) return true;
    }
    return true;
}

// A plan with a step input of another shape: each row's inputs alone, then padded and merged.
template <class R, class Tables, class T>
inline bool rows_apart(R& r, const Tables& t, const act::ActivationPlan& plan, const FeedLaunch& f,
                       const FedRows<T>& fed,
                       Inputs& in, std::string& err) {
    if (fed.own == nullptr) return (err = "row inputs: the plan's inputs do not fit the mapped rows", false);
    std::vector<Inputs> per_row(f.bucket());
    for (size_t j = 0; j < f.n(); ++j) {
        const BatchRow& w = f.rows[f.l.at[j]];
        per_row[j]        = text_row(r.views, R::kInputs, streams_of(r), w.position, w.token, w.slot_id);
        for (uint32_t li = 0; li < t.layers(); ++li) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>((*fed.own)[li].data()) + j * f.row_bytes;
            per_row[j][layer_input(t.layer_ids[li], R::kInputs.rows)].assign(base, base + f.row_bytes);
        }
    }
    return finish_rows(r, per_row, f.n(), plan, in, err);
}

// The step inputs of launch `l` of `rows`; `next_l` of `next_rows` is the prompt piece that follows it (its table rows
// are gathered ahead). `on_host`: every input in `in`, none on the card by itself.
template <class R>
inline bool batch_inputs(R& r, const BatchRow* rows, const Launch& l, const act::ActivationPlan& plan, Inputs& in,
                         std::string& err, const BatchRow* next_rows = nullptr, const Launch* next_l = nullptr,
                         bool on_host = false) {
    using T = typename decltype(r.feed)::Traits;
    r.feed.drain(r.card.dev());
    r.step_in_dev_va.clear();
    for (auto& hook : r.feed.hook) hook = nullptr;
    const typename T::Host* host = row_table(r);
    if (l.at.size() < 2u || host == nullptr || host->tables().layers() == 0u) {
        std::vector<Inputs> per_row(l.bucket);
        for (size_t j = 0; j < l.at.size(); ++j) {
            if (!one_row(r, rows[l.at[j]], per_row[j], err)) return false;
        }
        return finish_rows(r, per_row, l.at.size(), plan, in, err);
    }
    const auto&      t = host->tables();
    const FeedLaunch f{rows, l, size_t(t.width()) * sizeof(uint16_t)};
    FedRows<T>       fed;
    if (feed_shared_on(r) && r.cfg->world > 1u && r.reduce != nullptr && f.n() >= 4u) {
        const FeedLaunch next{next_rows != nullptr ? next_rows : rows, next_l != nullptr ? *next_l : l, f.row_bytes};
        if (!feed_shared(r, t, *host, f, next_l != nullptr ? &next : nullptr, on_host, fed, err)) return false;
    }
    if (fed.host == nullptr && !fed.own && !feed_alone(r, t, *host, f, fed, err)) return false;
    bool known = true;
    if (!place_inputs(r, t, plan, f, on_host, fed, in, known, err)) return false;
    return known || rows_apart(r, t, plan, f, fed, in, err);
}

// The feed set up at boot at the full width of `top` rows, mapped on this rank's card, so that no first piece waits for
// host pages, a mapping or the workers' start.
template <class R>
inline void prewarm_feed(R& r, uint32_t top) {
    using T = typename decltype(r.feed)::Traits;
    const typename T::Host* host = row_table(r);
    if (!feed_shared_on(r) || host == nullptr || r.cfg->world <= 1u || r.reduce == nullptr ||
        host->tables().layers() == 0u) {
        return;
    }
    r.feed.join     = &RowCrew<T>::join_for_crew;
    const auto crew = RowCrew<T>::for_crew(r.reduce);
    crew->ensure_dma(std::max({top, r.max_bucket, r.chunk, R::kFeed.min_rows}), host->tables().layers(),
                     size_t(host->tables().width()) * sizeof(uint16_t));
    void*  p = nullptr;
    size_t n = 0u;
    {
        const std::lock_guard<std::mutex> lk(crew->mu);
        if (r.rank == 0u) crew->ensure_pool(*host, crew_workers(r));
        p = crew->dma_host_ptr;
        n = crew->dma_bytes;
    }
    if (r.rank == 0u) crew->ensure_bg_worker();
    if (p != nullptr && n > 0u) r.feed.map(r.card.dev(), p, n);
}

}  // namespace banz::core::session
