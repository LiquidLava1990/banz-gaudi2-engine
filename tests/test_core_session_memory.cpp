// SPDX-License-Identifier: Apache-2.0
// The chat memory, step tables and row copies of banz/core/session on a made up model (core_session_toy.hpp): every
// address inside its own pool, a slot's reset and stop touch no other slot, tables written only for rows that moved.
#include "core_session_toy.hpp"

#include <algorithm>

namespace cs = banz::core::session;
namespace ps = banz::core::serve::prefix_stops;
using toy::check;

namespace {

struct Rules {
    bool row(const toy::Kv& kv, int32_t p, bool card_topk, std::vector<int32_t>& seq, std::vector<int32_t>& list,
             std::string&) const {
        const int32_t groups = kv.read_ratio > 0u ? (p + 1) / int32_t(kv.read_ratio) : 0;
        seq                  = {int32_t(kv.window) + groups, p, 0, int32_t(kv.window) + std::min(groups, 5)};
        list.assign(card_topk && groups > 0 ? kv.window : kv.list_width, -1);
        for (uint32_t k = 0; k < kv.window; ++k) {
            const int32_t s = (p % int32_t(kv.window) + 1 + int32_t(k)) % int32_t(kv.window);
            list[k]         = s > p ? -1 : s;
        }
        return true;
    }
};

using Bucket = cs::BucketPlan<toy::Views, toy::Driver, toy::Write>;

std::vector<int32_t> ints(toy::Rank& r, uint64_t va, size_t n) {
    std::vector<int32_t> v(n);
    std::memcpy(v.data(), r.card.d.at(va), n * 4u);
    return v;
}

void memory() {
    toy::Config cfg;
    cfg.max_slots = 3u;
    toy::Rank   r;
    std::string err;
    check(toy::open(r, cfg, err), "toy memory: " + err);
    check(cs::ring_rows(r) == 20u && cs::slice_pages(r) == 2u && cs::tail_rows(12u, 3u, 2u) == 14u, "toy sizes");
    check(r.pool.ring_row == std::vector<uint32_t>({0u, 32u, 64u}) && r.pool.rows == 112u, "rings of 20 rows take two blocks");
    check(r.pool.read[0] == std::vector<int32_t>({12, 13}) && r.pool_bytes == 3u * 112u * 8u, "tables move with the rings");
    check(r.list_slice == std::vector<size_t>({0u, 1u, 0u}) && r.views.kv[2].mask_va == r.views.kv[0].mask_va, "a shared list");
    check(r.views.indexer[1].keys_va == r.views.indexer[0].keys_va && r.key_pools.size() == 1u, "a shared key pool");
    std::memset(r.card.d.at(r.pool_va), 0x55, r.pool_bytes);
    check(cs::zero_slot(r, 1u, false, err), "slot 1 reset: " + err);
    const uint8_t* p = r.card.d.at(r.pool_va);
    const auto     all = [&](uint64_t slot, uint8_t v) {
        return std::all_of(p + slot * r.slot_bytes, p + (slot + 1u) * r.slot_bytes, [v](uint8_t b) { return b == v; });
    };
    check(all(0u, 0x55) && all(1u, 0u) && all(2u, 0x55), "only slot 1 is zeroed");
    check(cs::zero_slot(r, 0u, true, err) && all(0u, 0x55), "keep_rows leaves the rows");
    check(!cs::zero_slot(r, 3u, false, err) && err.find("max_slots 3") != std::string::npos, "a slot past the room");
    check(cs::zero_chats(r, err) && all(0u, 0u) && all(2u, 0u), "a new sequence zeroes every slot");
    check(cs::held_bytes(r.card) > r.pool_bytes, "held bytes count");
}

void one_row() {
    toy::Config cfg;
    toy::Rank   r;
    std::string err;
    check(toy::open(r, cfg, err), "toy memory: " + err);
    check(cs::write_meta(r, 9, true, Rules{}, err), "one row's tables: " + err);
    check(ints(r, r.views.kv[0].meta_va, 4u) == std::vector<int32_t>({13, 9, 0, 13}), "row counts of layer 1");
    check(ints(r, r.views.kv[1].mask_va, 8u) == std::vector<int32_t>({2, 3, 4, 5, 6, 7, 0, 1}), "the ring's list");
    r.table_slot = 7u;
    check(cs::point_tables(r, 0u, err) && r.table_slot == 0u && ints(r, r.views.kv[0].block_va, 2u) == r.pool.read[0], "tables");
}

void batch_tables() {
    toy::Config cfg;
    cfg.max_slots = 3u;
    toy::Rank   r;
    std::string err;
    check(toy::open(r, cfg, err), "toy memory: " + err);
    Bucket           b;
    const cs::TakeFn take = [&](uint64_t n) { return r.card.alloc(n, err); };
    check(cs::bucket_views(r.views, r.list_slice, 4u, take, 16u, b, err), "bucket views: " + err);
    check(b.views.kv[0].table_rows == 4u && b.views.kv[0].block_va != r.views.kv[0].block_va, "the bucket's own tables");
    check(cs::point_batch_tables(r, b, {2, 0, 1, -1}, err), "batch tables: " + err);
    check(ints(r, b.views.kv[0].block_va, 8u) == std::vector<int32_t>({40, 41, 12, 13, 26, 27, -1, -1}), "a slot a row");
    const uint32_t before = r.card.batches;
    check(cs::point_batch_tables(r, b, {2, 0, 1, -1}, err) && r.card.batches == before, "the same slots write nothing");
    const uint64_t bytes = r.card.batch_bytes;
    check(cs::point_batch_tables(r, b, {2, 0, 2, -1}, err), "one row moves");
    check(ints(r, b.views.kv[0].block_va, 6u) == std::vector<int32_t>({40, 41, 12, 13, 40, 41}), "its row is new");
    check(r.card.batch_bytes - bytes <= 3u * 8u, "only that row is written");
    const std::vector<int32_t> pos = {9, -1, 3, 4};
    check(cs::write_batch_meta(r, b, pos, true, Rules{}, err), "batch rows: " + err);
    std::vector<int32_t> whole = ints(r, b.views.kv[0].meta_va, 16u);
    check(std::vector<int32_t>(whole.begin(), whole.begin() + 8) == std::vector<int32_t>({13, 9, 0, 13, 0, -1, 0, 0}), "counts");
    std::memset(r.card.d.at(b.meta_va), 0, b.slab->size());
    check(cs::write_batch_meta(r, b, pos, false, Rules{}, err), "row by row: " + err);
    check(ints(r, b.views.kv[0].meta_va, 16u) == whole, "both ways write the same counts");
}

// A slab copy left for later is sent once, with the ring entries of the launch rows filled then: the card holds what a
// copy at once writes. A step that does not need it sends nothing.
void late_copy() {
    toy::Config cfg;
    cfg.max_slots = 3u;
    cfg.indexer   = true;
    toy::Rank   r;
    std::string err;
    check(toy::open(r, cfg, err), "toy memory: " + err);
    Bucket           b;
    const cs::TakeFn take = [&](uint64_t n) { return r.card.alloc(n, err); };
    check(cs::bucket_views(r.views, r.list_slice, 4u, take, 16u, b, err), "bucket views: " + err);
    const std::vector<int32_t> pos   = {9, -1, 3, 40};
    const size_t               words = b.slab->size() / 4u;
    const auto                 wipe  = [&] { std::memset(r.card.d.at(b.meta_va), 0, words * 4u), b.slab->clear(); };
    wipe();
    check(cs::write_batch_meta(r, b, pos, true, Rules{}, err) && !b.meta_h2d_deferred, "at once: " + err);
    const std::vector<int32_t> once = ints(r, b.meta_va, words), none(words, 0);
    check(std::count(once.begin(), once.end(), -1) > 0, "a short chat's lists have empty entries");
    wipe();
    check(cs::write_batch_meta(r, b, pos, true, Rules{}, err, true) && b.meta_h2d_deferred, "left for later: " + err);
    check(ints(r, b.meta_va, words) == none, "nothing sent yet");
    check(cs::put_deferred_meta(r, b, true, pos.data(), pos.size(), err) && !b.meta_h2d_deferred, "sent: " + err);
    check(ints(r, b.meta_va, words) == once, "the card holds what a copy at once writes");
    wipe();
    check(cs::put_deferred_meta(r, b, true, pos.data(), pos.size(), err) && ints(r, b.meta_va, words) == none, "sent once");
    check(cs::write_batch_meta(r, b, pos, true, Rules{}, err, true) &&
              cs::put_deferred_meta(r, b, false, pos.data(), pos.size(), err) && !b.meta_h2d_deferred,
          "a step without a reader");
    check(ints(r, b.meta_va, words) == none, "sends nothing");
}

void merge() {
    banz::act::ActivationPlan plan;
    banz::act::PlannedBuffer  a, b;
    a.name = "ids", a.kind = banz::act::Role::StepIn, a.bytes = 8u;
    b.name = "mix", b.kind = banz::act::Role::StepIn, b.bytes = 16u;
    plan.buffers = {a, b};
    std::vector<cs::Inputs> rows(2u);
    rows[0]["ids"] = cs::raw_bytes(std::vector<int32_t>{5}), rows[0]["mix"] = cs::raw_bytes(std::vector<int32_t>{1, 2});
    rows[1]["ids"] = cs::raw_bytes(std::vector<int32_t>{6}), rows[1]["mix"] = cs::raw_bytes(std::vector<int32_t>{3, 4});
    cs::Inputs  in;
    std::string err;
    check(cs::merge_rows(rows, plan, [](const std::string& n) { return n == "mix"; }, in, err), "merge: " + err);
    check(in["ids"] == cs::raw_bytes(std::vector<int32_t>{5, 6}), "row after row");
    check(in["mix"] == cs::raw_bytes(std::vector<int32_t>{1, 3, 2, 4}), "row fastest");
    static constexpr const char* kSame[] = {"mix"};
    const cs::Inputs             pad     = cs::padding_row(rows[0], 9u, kSame);
    check(pad.at("mix") == rows[0]["mix"] && pad.at("ids") == cs::Bytes(4u, 0u), "padding keeps what it is told to");
}

void stops() {
    toy::Config cfg;
    cfg.max_slots = 2u;
    toy::Rank   r;
    std::string err;
    check(toy::open(r, cfg, err), "toy memory: " + err);
    uint8_t* p = r.card.d.at(r.pool_va);
    for (uint64_t i = 0; i < r.slot_bytes; ++i) p[i] = uint8_t(1u + i % 251u);
    ps::Order o;
    o.donor = 0u, o.target = 1u, o.depth = 16u;
    ps::Snapshot window;
    o.window = &window;
    o.window->ranks.resize(1u);
    o.kind = ps::Order::Kind::Save;
    check(cs::prefix_stop(r, o, err), "save: " + err);
    check(o.window->ranks[0].size() == 3u * 8u * 8u, "eight ring rows a layer");
    o.kind = ps::Order::Kind::Copy;
    check(cs::prefix_stop(r, o, err), "copy: " + err);
    const uint64_t row = 8u, s = r.slot_bytes;
    check(std::memcmp(p + 8u * row, p + s + 8u * row, 8u * row) == 0, "the window rows before the stop");
    check(std::memcmp(p + 96u * row, p + s + 96u * row, 8u * row) == 0, "the compressed rows of 16 tokens");
    check(p[s] == 0u && p[s + 104u * row] == 0u, "nothing past them");
    r.page_va = 1u;
    check(!cs::prefix_stop(r, o, err) && err.find("toy: dense slices only") != std::string::npos, "pages keep it off");
}

void host_pages() {
    toy::Config cfg;
    cfg.max_slots = 2u;
    toy::Rank   r;
    std::string err;
    check(toy::open(r, cfg, err), "toy memory: " + err);
    std::vector<banz::core::kvhost::PagedRegion> regions;
    check(cs::host_page_regions(r, regions, err) && regions.size() == 2u, "one region a pool: " + err);
    check(regions[0].block_bytes == 64u && regions[1].block_bytes == 32u, "a page's bytes in each");
    check(cs::map_host_frames(r, 0u, err) && r.host_frames.count() == 0u, "no host memory asked, none mapped");
    check(cs::stop_ratios(r) == std::vector<uint32_t>({2u, 0u, 0u, 2u, 2u, 2u}), "ratios");
    cs::HostIo<toy::Rank> io{r};
    r.card.d.busy = true;
    uint32_t tries = 1u;
    while (!io.idle()) ++tries;
    check(tries == 32u, "a busy card is waited for every 32nd time");
}

}  // namespace

int main() {
    memory();
    one_row();
    batch_tables();
    late_copy();
    merge();
    stops();
    host_pages();
    return toy::done("core session memory");
}
