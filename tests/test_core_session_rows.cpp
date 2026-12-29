// SPDX-License-Identifier: Apache-2.0
// The rows of a step and their launches (banz/core/session/launch_rows.hpp) with a made up window of 8, rings of 12 and
// tails of 7 rows: buckets by name and by size, pieces inside every ring and tail, one piece a slot a launch.
#include "core_session_toy.hpp"

namespace cs = banz::core::session;
using toy::check;

namespace {

std::vector<cs::BatchRow> prompt(uint32_t slot, int32_t from, uint32_t n) {
    std::vector<cs::BatchRow> rows(n);
    for (uint32_t i = 0; i < n; ++i) rows[i].slot_id = slot, rows[i].position = from + int32_t(i);
    return rows;
}

toy::Views views() {
    toy::Views v;
    v.kv = toy::layers();
    for (toy::Kv& kv : v.kv) kv.ring = 12u;
    toy::Tail t;
    t.ring = 7u;
    v.tails.push_back(t);
    return v;
}

void buckets() {
    const std::vector<uint32_t> all = {1u, 4u, 8u, 16u};
    check(cs::named_buckets("8, 4,4,5,x,16", all) == std::vector<uint32_t>({4u, 8u, 16u}), "named buckets");
    std::vector<cs::BatchRow> held(40u);
    std::vector<size_t>       at(40u);
    for (size_t i = 0u; i < held.size(); ++i) at[i] = i, held[i].slot_id = i % 2u == 0u ? 3u : 5000u;
    check(!cs::slot_has_more(held.data(), at, 20u) && cs::slot_has_more(held.data(), at, 19u), "twenty rows a slot, a small and a large slot number");
    held[0].slot_id = 5000u;
    check(cs::slot_has_more(held.data(), at, 20u), "a slot number past the table is counted too");
    at.resize(1u);
    check(!cs::slot_has_more(held.data(), at, 1u), "only the launch's own rows count");
    check(cs::named_buckets(nullptr, all).empty() && cs::named_buckets("7", all).empty(), "no name, no bucket");
    check(cs::bucket_for(all, 5u, 0u, 16u) == 8u && cs::bucket_for(all, 2u, 9u, 16u) == 16u, "smallest bucket that holds");
    check(cs::bucket_for(all, 9u, 0u, 8u) == 0u && cs::bucket_for(all, 0u, 0u, 16u) == 0u, "past the cap: none");
    check(cs::launch_rows_max(3u, 9u) == 9u && cs::launch_rows_max(0u, 0u) == 1u, "largest launch");
}

void limits() {
    const cs::ChunkLimits l = cs::chunk_limits(views(), 32u, 32u, 8u);
    check(l.tail_room == 6u && l.ring == 12u && l.ring_room == 5u, "tail and ring rooms of the toy sizes");
    check(cs::piece_rows(l, 0, 100u) == 6u && cs::piece_rows(l, 20, 100u) == 5u && cs::piece_rows(l, 5, 2u) == 2u,
          "a piece keeps inside both");
    const cs::ChunkLimits none = cs::chunk_limits(toy::Views{}, 4u, 4u, 8u);
    check(none.ring == 8u && none.ring_room == 1u, "no layers: the window alone");
}

void launches() {
    const cs::ChunkLimits     l    = cs::chunk_limits(views(), 32u, 8u, 8u);
    std::vector<cs::BatchRow> rows = prompt(1u, 0, 14u);
    rows.push_back(prompt(0u, 40, 1u).front());
    const cs::BatchSplit split = cs::split_rows(rows.data(), rows.size(), 2u);
    check(split.serial.empty() && split.batched.size() == 15u, "both slots run batched");
    const std::vector<uint32_t> all = {1u, 2u, 4u, 8u};
    const auto                  ls  = cs::launches(rows.data(), split.batched, 0u, l, all);
    size_t                      n   = 0u;
    int32_t                     at  = 0;
    for (const cs::Launch& x : ls) {
        check(x.at.size() <= x.bucket && x.bucket <= 8u, "a launch fits its bucket");
        n += x.at.size();
        for (const size_t i : x.at) {
            if (rows[i].slot_id == 1u) check(rows[i].position == at++, "slot 1 in order");
        }
        const auto slots = cs::launch_slots(rows.data(), x), pos = cs::launch_positions(rows.data(), x);
        check(slots.size() == x.bucket && (x.at.size() == x.bucket || (slots.back() == -1 && pos.back() == -1)), "padding is -1");
    }
    check(n == rows.size() && ls.size() == 3u, "every row once, three launches");
    rows[1].position = 7;
    const cs::BatchSplit bad = cs::split_rows(rows.data(), rows.size(), 2u);
    check(bad.serial.size() == 14u && bad.why.find("slot 1") == 0u, "a gap goes serial and says so");
}

void words() {
    std::vector<cs::BatchRow> rows = prompt(0u, 4, 2u);
    std::string               err;
    check(cs::check_rows(rows.data(), 2u, 1u, 6u, err) && !cs::check_rows(rows.data(), 2u, 1u, 5u, err), "room in positions");
    cs::Launch l;
    l.at = {0u, 1u}, l.bucket = 4u;
    check(cs::launch_label(l, 2u, 9u) == "launch 3 of 9 (2 rows in the 4 row bucket)", "label");
    bool differs = true;
    (void)cs::launch_rope_positions(rows.data(), l, differs);
    check(!differs, "no rope positions of their own");
    rows[1].rope_position = 9;
    check(cs::launch_rope_positions(rows.data(), l, differs) == std::vector<int32_t>({4, 9, -1, -1}) && differs, "rope");
    check(cs::list_copies(5u, 2u, 3u).size() == 2u && cs::list_copies(5u, 2u, 5u).front().second == 10u, "list copies");
}

}  // namespace

int main() {
    buckets();
    limits();
    launches();
    words();
    return toy::done("core session rows");
}
