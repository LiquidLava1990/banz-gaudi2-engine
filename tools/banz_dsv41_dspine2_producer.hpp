// SPDX-License-Identifier: Apache-2.0
#pragma once
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#include "banz/core/key_search/list_need.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <vector>
#include <type_traits>
#include <utility>

namespace banz::dsv41::dspine2::producer {
using VA = std::uint64_t;
inline bool reject(std::string& err, const std::string& why) {
    err = "DSpine2: " + why;
    return false;
}
inline bool bf16_only(bool quant, std::string& err) {
    return !quant || reject(err, "BANZ_DSV41_KV_QUANT=1 is unsupported, require BF16 KV pages");
}
inline constexpr unsigned ring_rows(unsigned requested) { return std::max(136u, requested); }
// Before page_slots and plan binding, use only verified padding in the
// 128-row-aligned BF16 pool. Do not change the 128-entry logical window.
template<class Views, class Pool>
bool enforce_rings(Views& v, const Pool& pool, VA base, VA slot_bytes, std::string& err) {
    if (!base || v.kv.empty() || v.kv.size()!=pool.ring_row.size() ||
        v.kv.size()!=pool.write.size() || VA(pool.rows)*1024 > slot_bytes ||
        slot_bytes > UINT64_MAX-base) return reject(err,"invalid BF16 ring allocation");
    for (size_t i=0; i<v.kv.size(); ++i) {
        const auto& k = v.kv[i];
        const VA first = pool.ring_row[i], end = first+ring_rows(k.ring);
        if (k.kv_row!=512 || k.window!=128 || k.ring<128 || k.comp_va ||
            end>pool.rows || k.cache_va!=base+first*1024 || (k.read_ratio && !k.read_split))
            return reject(err,"need split reads and a physical 136-row BF16 ring");
        for (size_t j=0; j<v.kv.size(); ++j) {
            const VA other = pool.ring_row[j];
            if (j!=i && first < other+ring_rows(v.kv[j].ring) && other < end)
                return reject(err,"window expansion overlaps another ring");
            if (pool.write[j].empty()) continue;
            const auto ratio = v.kv[j].ratio;
            if (!ratio || 128%ratio) return reject(err,"invalid KV block geometry");
            const VA width = 128/ratio;
            for (auto b : pool.write[j])
                if (b >= 0 && VA(b)*width < end && (VA(b)+1)*width > first)
                    return reject(err,"window expansion overlaps compressed KV");
        }
    }
    for (auto& k : v.kv) k.ring = ring_rows(k.ring);
    return true;
}
inline constexpr VA aligned(VA n) { return (n + 255) & ~VA(255); }
inline constexpr bool compression(unsigned r) { return r==1 || r==2 || r==4 || r==8; }
inline constexpr VA snapshot_bytes(VA positions, unsigned ratio) {
    // Round up both directory capacities, including the empty-prefix root.
    return aligned(55808 + 4*positions) + aligned(8*std::max<VA>(1,positions/ratio)) +
           aligned(4*std::max<VA>(1,(positions+127)/128));
}

struct Weights { VA embed{}, head{}; };
template<class Slots, class Addrs, class Type, class Use>
bool weights(const Slots& slots, const Addrs& a, Type bf16, Use param, Use gemm,
             VA vocab, Weights& out, std::string& err) {
    if (!vocab || vocab%4 || vocab > UINT32_MAX/10240u) return reject(err,"invalid TP4 vocabulary");
    Weights w;
    for (const auto& s : slots) {
        const bool emb = s.key == "embedding_lookup|emb_table";
        if (!emb && s.key != "lm_head_sram_shortlist") continue;
        const VA rows = emb ? vocab : vocab/4;
        if (s.use != (emb ? param : gemm) || s.tensor != (emb ? "embed.weight" : "head.weight") ||
            s.dtype != bf16 || s.shape != std::vector<int64_t>{int64_t(rows),5120})
            return reject(err,"wrong BF16 weight layout for " + s.key);
        const auto& map = emb ? a.params : a.op_weight_vas;
        const auto found = map.find(s.key);
        auto& va = emb ? w.embed : w.head;
        if (va || found == map.end() || !found->second || found->second%2 ||
            found->second > UINT64_MAX-rows*10240) return reject(err,"invalid weight VA for " + s.key);
        va = found->second;
    }
    if (!w.embed || !w.head || (w.embed < w.head+vocab/4*10240 && w.head < w.embed+vocab*10240))
        return reject(err,"missing or overlapping embedding and head");
    out = w;
    return true;
}

// The group guard serializes the scheduler's publish/propose with rank zero's
// reset. Request numbers can repeat. Only this counter creates target epochs.
class Epochs {
    struct State { VA request{}, epoch{}; uint32_t end{}; };
    std::vector<State> slots;
    VA last{};
public:
    explicit Epochs(size_t n) : slots(n) {}
    void reset(unsigned slot) { if (slot < slots.size()) slots[slot] = {}; }
    void clear() { for (auto& s : slots) s = {}; }
    void rollback(unsigned slot, VA kept) {
        if (slot < slots.size() && slots[slot].end > kept) reset(slot);
    }
    bool resolve(unsigned slot, VA request, int32_t position, VA& epoch, std::string& err) const {
        if (slot >= slots.size() || position <= 0) return reject(err,"invalid proposal position");
        const auto& s = slots[slot];
        if (!s.epoch || s.request != request || s.end != unsigned(position))
            return reject(err,"no matching published target epoch");
        epoch = s.epoch;
        return true;
    }
    template<class Publish>
    bool advance(unsigned slot, VA request, unsigned first, size_t end, Publish publish, std::string& err) {
        if (slot >= slots.size() || end <= first || end > INT32_MAX)
            return reject(err,"invalid publication range");
        auto& s = slots[slot];
        if (s.epoch && (s.request != request || s.end != first))
            return reject(err,"stale request or discontinuous publication");
        if (!s.epoch && last == UINT64_MAX) return reject(err,"epoch overflow");
        const VA epoch = s.epoch ? s.epoch : ++last;
        if (!publish(epoch)) { s = {}; return false; }
        s = {request,epoch,uint32_t(end)};
        return true;
    }
};

// A launch can leave a rank without a list row that rank never reads itself. With BANZ_CORE_LIST_NEED=2 and
// BANZ_CORE_EARLY_SHARD_LIST=1 a step of 512 rows or more makes on each rank only the key list rows of that rank's
// attention shard (core/session/attention_step.hpp). The drafter reads the last prompt row on all four ranks, so on
// three of them it finds what the memory held before: zeros (the "i=0 id=0" of rows 1554 and 2047) or an older list.
// A rank cannot tell its own row from an old one, so rows of such launches are stored as unproven and pin_linear
// settles them over the four ranks: the rank that owns the row always holds a valid copy.
using IndexList = std::array<int32_t,512>;
inline constexpr int32_t kNoIndex = -1;
inline constexpr int32_t kUnmadeRow = std::numeric_limits<int32_t>::min();

inline bool lists_may_be_cut() noexcept {
    namespace ks = ::banz::core::key_search;
    return ks::list_need_mode() >= 2u && ks::early_shard_list_on();
}
inline constexpr bool launch_may_cut(bool enabled, unsigned rows) noexcept {
    return enabled && rows >= ::banz::core::key_search::kTraceEmitMinRows;
}
// Unproven ids are stored as -2-id, so a reader that skips negative ids never takes one for a real row.
inline constexpr int32_t unproven(int32_t id) noexcept { return id < 0 ? id : -2 - id; }
inline constexpr int32_t proven(int32_t id) noexcept { return id < kNoIndex ? -2 - id : id; }

enum class ListState { final, unproven, unmade };
inline ListState list_state(std::span<const int32_t,512> ids) noexcept {
    if (ids[0] == kUnmadeRow) return ListState::unmade;
    return ids[0] < kNoIndex ? ListState::unproven : ListState::final;
}

// Card ids carry the 128 window rows in front. Returns the first bad entry, or 512 with every id made absolute.
inline unsigned to_absolute(IndexList& ids, int32_t limit) noexcept {
    for (unsigned i=0; i<ids.size(); ++i)
        if (ids[i] != kNoIndex && (ids[i] < 128 || ids[i]-128 >= limit)) return i;
    for (auto& id : ids) if (id != kNoIndex) id -= 128;
    return unsigned(ids.size());
}
// With 512 rows or fewer behind it a query picks every row, so the list is known without reading it.
inline void every_row(IndexList& ids, int32_t limit) noexcept {
    for (int32_t i=0; i<int32_t(ids.size()); ++i) ids[size_t(i)] = i < limit ? i : kNoIndex;
}

enum class Settled { untouched, agreed, lost };
// One chat's list as the four ranks stored it. An old copy that differs from the owner's leaves two candidates: then
// the list is dropped and the drafter runs on its windows alone, which costs accepted tokens but never reads a wrong row.
inline bool settle_list(const std::array<std::span<const int32_t,512>,4>& copies, IndexList& out, Settled& how,
                        std::string& err) {
    unsigned finals = 0;
    const std::span<const int32_t,512>* kept = nullptr;
    bool agree = true;
    for (const auto& copy : copies) {
        const auto state = list_state(copy);
        finals += state == ListState::final;
        if (state != ListState::unproven) continue;
        if (kept) agree = agree && std::equal(copy.begin(),copy.end(),kept->begin());
        else kept = &copy;
    }
    how = Settled::untouched;
    if (finals == copies.size()) return true;
    if (finals) return reject(err,"ranks disagree on whether a prompt launch was cut");
    how = kept && agree ? Settled::agreed : Settled::lost;
    out.fill(kNoIndex);
    if (how == Settled::agreed) std::transform(kept->begin(),kept->end(),out.begin(),proven);
    return true;
}

struct Capture {
    std::vector<uint16_t> taps;
    std::array<uint16_t,5120> final_hidden;
    std::array<IndexList,2> lists;
    std::array<float,64> phase;
    int32_t limit{};
};
struct Directory {
    unsigned ratio{};
    std::vector<VA> leaves;
    std::vector<int32_t> pages;
};

// The write table is authoritative even for a permuted pool. Page ids are
// logical-to-physical token pages, not layer-specific BF16 pool block ids.
template<class KV>
bool directory(const KV& k, VA pool, VA bytes, unsigned slot, unsigned end,
               std::span<const int32_t> blocks, std::span<const int32_t> mapping,
               bool paged, Directory& out, std::string& err) {
    if (k.layer != 20 || !compression(k.ratio) || k.comp_va || k.kv_row != 512 || slot >= k.slots ||
        !pool || pool%2 || pool != k.pool_va || bytes > UINT64_MAX-pool || !end || end > INT32_MAX ||
        VA(k.pool_rows)*1024 > bytes || !k.write_blocks || blocks.size() != k.write_blocks)
        return reject(err,"invalid layer 20 BF16 write table");
    const unsigned count = (end+127)/128, limit = end/k.ratio, rows = 128/k.ratio;
    if (blocks.size() < count || (paged && mapping.size() < count))
        return reject(err,"short logical page map");
    Directory d;
    d.ratio = k.ratio;
    d.pages.reserve(count);
    d.leaves.reserve(limit);
    for (unsigned i=0; i<count; ++i) {
        const int64_t page = paged ? int64_t(mapping[i]) : int64_t(slot)*k.write_blocks+i;
        if (page < 0 || page > INT32_MAX || blocks[i] < 0 ||
            (VA(blocks[i])+1)*rows > k.pool_rows)
            return reject(err,"unmapped or out-of-pool page");
        d.pages.push_back(int32_t(page));
        const VA start = VA(blocks[i])*rows;
        for (unsigned j=0; j<rows && d.leaves.size()<limit; ++j)
            d.leaves.push_back(pool+(start+j)*1024);
    }
    out = std::move(d);
    return true;
}

template<class Views>
auto layer20(const Views& views) {
    using K = typename std::remove_cvref_t<decltype(views.kv)>::value_type;
    const K* result = nullptr;
    for (const auto& k : views.kv) if (k.layer == 20) {
        if (result) return static_cast<const K*>(nullptr);
        result = &k;
    }
    return result;
}

// Bind the real target post-final-norm buffer written by final_norm and read by lm_head_sram_shortlist.
// On large prefill buckets (rows > epi_max_verify_rows), step.final may hold epi_rows < rows; return the covered row count.
inline constexpr char final_output[] = "step.final";
template<class Plan>
VA final_base(const Plan& plan, VA arena, unsigned rows, std::string& err, unsigned* final_rows_out = nullptr) {
    const auto* b = plan.find(final_output);
    if (!b || !rows || b->bytes < 10240 || b->bytes % 10240 != 0 || b->offset > plan.arena_bytes ||
        b->bytes > plan.arena_bytes-b->offset || !arena || arena > UINT64_MAX-plan.arena_bytes ||
        (arena+b->offset)%2) {
        reject(err,"missing pinned BF16 step.final from the target head");
        return 0;
    }
    const unsigned covered = static_cast<unsigned>(std::min<VA>(rows, b->bytes / 10240));
    if (!covered) {
        reject(err,"missing pinned BF16 step.final from the target head");
        return 0;
    }
    if (final_rows_out) *final_rows_out = covered;
    return arena+b->offset;
}

// Read launch storage before the next use of its arena or index lists.
// The last eight speculative rows may be discarded after this copy.
// RoPE rows in rope_table.cpp have width 128 floats (512 bytes): cos at [32..63], sin at [96..127].
// core_dspine2_swa_residual_bf16.c reads 64 floats as interleaved [cos_0, sin_0, ..., cos_31, sin_31].
template<class Device, class Views>
bool capture(Device& dev, const Views& views, unsigned row, int32_t p, unsigned final_rows,
             VA final, VA rope, unsigned positions, Capture& dst, std::string& err,
             bool cut_lists = lists_may_be_cut()) {
    const auto* kv = layer20(views);
    if (!kv || !compression(kv->ratio) || kv->kv_row != 512 || kv->comp_va || !final_rows || row >= final_rows ||
        p < 0 || p == INT32_MAX || unsigned(p) >= positions || !final || final%2 ||
        final > UINT64_MAX-VA(final_rows)*10240 || !rope || rope%4 || rope > UINT64_MAX-VA(positions)*512)
        return reject(err,"invalid layer 20, final or phase geometry");
    dst.limit = (p+1)/int32_t(kv->ratio);
    std::array<float, 128> rope_row{};
    if (!dev.read(final+VA(row)*10240,dst.final_hidden.data(),10240,err) ||
        !dev.read(rope+VA(p)*512,rope_row.data(),512,err)) return false;
    for (unsigned i = 0; i < 32u; ++i) {
        dst.phase[2u * i]      = rope_row[32u + i];
        dst.phase[2u * i + 1u] = rope_row[96u + i];
    }
    unsigned seen = 0;
    for (const auto& idx : views.indexer) {
        if (idx.layer != 36 && idx.layer != 32) continue;
        const unsigned at = idx.layer == 36 ? 0 : 1;
        if (seen & (1u<<at) || idx.ratio != kv->ratio || idx.pages || idx.key_source < 0 ||
            (idx.list_width) < 640 || row >= idx.table_rows || !idx.list_va || idx.list_va%4 ||
            VA(row+1)*idx.list_width > (UINT64_MAX-idx.list_va)/4)
            return reject(err,"incompatible index source, compression grid or launch stride");
        seen |= 1u<<at;
        const auto sink = std::find_if(views.kv.begin(),views.kv.end(),
                                      [&](const auto& k){return k.layer == idx.layer;});
        if (sink == views.kv.end() || sink->window != 128 || sink->read_ratio != kv->ratio ||
            sink->kv_source != idx.key_source || sink->comp_va)
            return reject(err,"index source does not match its attention grid");
        // Same compression ratio means the same absolute group ordinal on
        // every KV source. Only the logical window prefix is removed.
        auto& list = dst.lists[at];
        const bool cut = launch_may_cut(cut_lists,idx.table_rows);
        if (cut && dst.limit <= int32_t(list.size())) {
            every_row(list,dst.limit);
            continue;
        }
        list.fill(kNoIndex);
        const unsigned n = std::min(512u,unsigned(dst.limit));
        if (n && !dev.read(idx.list_va+(VA(row)*idx.list_width+sink->window)*4,list.data(),n*4,err))
            return false;
        const unsigned bad = to_absolute(list,dst.limit);
        if (cut) {
            if (bad < list.size() || list[0] == kNoIndex) list.fill(kUnmadeRow);
            else std::transform(list.begin(),list.end(),list.begin(),unproven);
        } else if (bad < list.size()) {
            return reject(err,"out-of-range compressed index (L"+std::to_string(idx.layer)+" row="+std::to_string(row)+
                              " p="+std::to_string(p)+" lim="+std::to_string(dst.limit)+" i="+std::to_string(bad)+
                              " id="+std::to_string(list[bad])+")");
        }
    }
    return seen == 3 || reject(err,"missing layer 36 or 32 indexer");
}
} // namespace banz::dsv41::dspine2::producer
#endif
