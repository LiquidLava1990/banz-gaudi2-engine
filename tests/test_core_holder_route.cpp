// CPU unit test: the second holder hook (banz/core/experts/holder_route.hpp) through the expert copy plan and router
// (banz/core/experts/holder_copies.hpp), behind BANZ_CORE_HOLDER_LIST.
//
// Checked here:
//   1. the list from the switch: both lists written from the ec2 record parse with their digests; refusals for a
//      list of another model (layers, experts, cards), a missing or wrong digest, a file that cannot be read, more
//      than 16 copies a layer; unset is off with no word, 1 card is off with its reason; one table a process;
//   2. slots: the owner runs e in e / cards, the extra card in n_local + k (k = place among its copies of the layer);
//   3. the plan from the list equals a plan written by hand (counts, copy ops, budget, generation);
//   4. the router with the list: every (row, pick) on exactly one card, a copied expert never split, both and neither
//      holder never, the card the choice names, a copied expert with 0 rows run by nobody, an evicted chat (padding
//      ids) changes nothing, chunked prompt pieces of 2,048 rows choose over every chunk by rows, 1 to 24 chats at 2,
//      4 and 8 cards;
//   5. off: without the list the router gives nothing (the loop routes by owner), and the gate is off;
//   6. the proof lines: the counter's first line and one every 64 steps with the experts moved;
//   7. BANZ_CORE_HOLDER_ROUTE by turns: on its off side every expert runs on its owner, the copies stay in, no pair is lost;
//      a depth N of 2 and more routes by the first N copies of every layer, the others on their owners;
//   8. a list too long for the cards (banz/core/experts/guest_records.hpp): the busiest copies that fit stay, the first of every
//      layer before the second of any, no card over its room, and the router follows the plan's own shorter list.

#include "banz/core/experts/holder_route.hpp"
#include "banz/core/experts/holder_copies.hpp"
#include "banz/core/experts/guest_records.hpp"
#include "banz/core/experts/holder_device.hpp"
#include "banz/core/sha256.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace ex = banz::core::experts;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        if (g_fails <= 25) std::printf("FAIL: %s\n", msg.c_str());
    }
}

std::string digest_of(const std::string& text) {
    banz::core::Sha256 h;
    h.update(text.data(), text.size());
    return h.hex();
}

std::string data_path(const char* name) { return std::string(HOLDER_DATA_DIR) + "/" + name; }

ex::EplbGeometry geom(uint32_t layers, uint32_t experts, uint32_t cards) {
    ex::EplbGeometry g{};
    g.num_layers  = layers;
    g.num_experts = experts;
    g.world       = cards;
    g.n_local     = experts / cards;
    g.hidden      = 64u;
    g.inter       = 64u;
    return g;
}

ex::HolderState table_of(const std::string& text, uint32_t layers, uint32_t experts, uint32_t cards,
                         ex::HolderTable& t, std::string& why) {
    return ex::holder_table_from_text(text, digest_of(text), layers, experts, cards, t, why);
}

void test_lists_from_record() {
    struct Want {
        const char* file;
        const char* digest;
        size_t      copies;
        uint32_t    r, slots;
    };
    const Want wants[] = {
        {"holders_r8.txt", "297ffe346f7cbd20fd03ae3d5cec7cb0414205e73aa1b5cfa46298d5b04a3414", 320u, 8u, 3u},
        {"holders_r12.txt", "0e630d3f3225bc30c47fd5be3f0eaa597ffcd7fa4a12e9070c55f1810c370502", 480u, 12u, 4u},
        {"holders_r16.txt", "d64f9075d8bfcb583b31e19540610213d97ee8d7e54895fce5f53530f4008e2d", 640u, 16u, 5u},
    };
    for (const Want& w : wants) {
        ex::HolderTable t;
        std::string     why;
        const std::string path = data_path(w.file);
        const ex::HolderState st = ex::holder_table_load(path.c_str(), w.digest, 40u, 384u, 4u, t, why);
        check(st == ex::HolderState::kOn, std::string(w.file) + " parses with its digest: " + why);
        check(t.list.entries.size() == w.copies && t.most_per_layer() == w.r && t.list.most_slots() == w.slots,
              std::string(w.file) + ": copies, R and slots most a card and layer");
        check(t.n_local == 96u && t.extra_slot.size() == w.copies, std::string(w.file) + ": slots filled");
        check(ex::holder_table_load(path.c_str(), w.digest, 40u, 384u, 8u, t, why) == ex::HolderState::kRefused &&
                  why.find("this expert set runs 40 layers, 384 experts, 8 cards") != std::string::npos,
              std::string(w.file) + " refused on 8 cards: " + why);
    }
}

// The long list begins every layer with the shorter one's copies, expert and card, so its first 8 are that list.
void test_long_list_holds_the_short() {
    ex::HolderTable r8, r16;
    std::string     text, why;
    check(ex::holder_detail::read_file(data_path("holders_r8.txt").c_str(), text), "read r8");
    check(table_of(text, 40u, 384u, 4u, r8, why) == ex::HolderState::kOn, "r8: " + why);
    check(ex::holder_detail::read_file(data_path("holders_r16.txt").c_str(), text), "read r16");
    check(table_of(text, 40u, 384u, 4u, r16, why) == ex::HolderState::kOn, "r16: " + why);
    bool same = r8.list.entries.size() == 320u && r16.list.entries.size() == 640u;
    for (uint32_t l = 0u; l < 40u && same; ++l) {
        for (uint32_t d = 0u; d < 8u; ++d) {
            const ex::HolderEntry& a = r8.list.entries[r8.list.layer_begin[l] + d];
            const ex::HolderEntry& b = r16.list.entries[r16.list.layer_begin[l] + d];
            same = same && a.expert == b.expert && a.extra == b.extra;
        }
    }
    check(same, "the first 8 of every layer are the short list's");
}

void test_refusals() {
    const std::string text = "holders 2 16 4\n0 5 2\n0 6 0\n1 5 3\n";
    ex::HolderTable   t;
    std::string       why;
    check(table_of(text, 2u, 16u, 4u, t, why) == ex::HolderState::kOn, "small list on: " + why);
    check(table_of(text, 3u, 16u, 4u, t, why) == ex::HolderState::kOtherSet && why.find("3 layers") != std::string::npos,
          "other layer count: another expert set (a draft), off for it with the numbers: " + why);
    check(table_of(text, 2u, 32u, 4u, t, why) == ex::HolderState::kOtherSet && why.find("32 experts") != std::string::npos,
          "other expert count: another expert set, off for it: " + why);
    check(table_of(text, 2u, 16u, 2u, t, why) == ex::HolderState::kRefused && why.find("2 cards") != std::string::npos,
          "other card count refused with the numbers: " + why);
    check(ex::holder_table_from_text(text, std::string(64, '0'), 2u, 16u, 4u, t, why) == ex::HolderState::kRefused &&
              why.find("digest") != std::string::npos,
          "wrong digest refused: " + why);
    const std::string path = data_path("holders_r8.txt");
    check(ex::holder_table_load(path.c_str(), nullptr, 40u, 384u, 4u, t, why) == ex::HolderState::kRefused &&
              why.find(ex::kHolderDigestEnv) != std::string::npos,
          "missing digest refused: " + why);
    check(ex::holder_table_load("/nonexistent/holders.txt", "ab", 40u, 384u, 4u, t, why) ==
              ex::HolderState::kRefused,
          "unreadable file refused");
    std::string many = "holders 1 64 4\n";
    for (uint32_t e = 0u; e < 17u; ++e) many += "0 " + std::to_string(e) + " " + std::to_string((e + 1u) % 4u) + "\n";
    check(table_of(many, 1u, 64u, 4u, t, why) == ex::HolderState::kRefused && why.find("at most 16") != std::string::npos,
          "17 copies a layer refused: " + why);
    check(ex::holder_table_load(nullptr, nullptr, 40u, 384u, 4u, t, why) == ex::HolderState::kOff && why.empty(),
          "unset: off, no word");
    check(ex::holder_table_load("", "", 40u, 384u, 4u, t, why) == ex::HolderState::kOff && why.empty(),
          "empty: off, no word");
    check(ex::holder_table_load(path.c_str(), "x", 40u, 384u, 1u, t, why) == ex::HolderState::kOff &&
              why.find("1 card") != std::string::npos,
          "1 card: off with its reason");
}

void test_shared_table() {
    const std::string path = data_path("holders_r8.txt");
    ::setenv(ex::kHolderListEnv, path.c_str(), 1);
    ::setenv(ex::kHolderDigestEnv, "297ffe346f7cbd20fd03ae3d5cec7cb0414205e73aa1b5cfa46298d5b04a3414", 1);
    ex::HolderState s1 = ex::HolderState::kOff, s2 = ex::HolderState::kOff;
    std::string     w1, w2;
    auto a = ex::shared_holder_table(40u, 384u, 4u, s1, w1);
    auto b = ex::shared_holder_table(40u, 384u, 4u, s2, w2);
    check(a != nullptr && a == b && s1 == ex::HolderState::kOn && s2 == s1, "one table a process, read once");
    check(ex::eplb_applies(false, 4u) && !ex::eplb_applies(true, 4u) && !ex::eplb_applies(false, 1u),
          "the list opens the copy plan on an EP pack only");
    auto c = ex::shared_holder_table(40u, 384u, 2u, s1, w1);
    check(c == nullptr && s1 == ex::HolderState::kRefused, "same list on 2 cards refused (and kept refused)");
    auto draft = ex::shared_holder_table(3u, 128u, 4u, s1, w1);
    check(draft == nullptr && s1 == ex::HolderState::kOtherSet, "a draft's expert set in the same process: off for it");
    check(ex::shared_holder_table(40u, 384u, 4u, s2, w2) == a && s2 == ex::HolderState::kOn,
          "the main expert set keeps its table beside the draft");
    ::setenv(ex::kHolderDigestEnv, std::string(64, 'a').c_str(), 1);
    auto d = ex::shared_holder_table(40u, 384u, 4u, s1, w1);
    check(d == nullptr && s1 == ex::HolderState::kRefused, "wrong digest in the environment refused");
    ::unsetenv(ex::kHolderListEnv);
    ::unsetenv(ex::kHolderDigestEnv);
    check(!ex::eplb_applies(false, 4u), "unset: the gate is off");
}

void test_slots() {
    // Card 2 holds copies of 5 and 9 in layer 0 (slots 4, 5), card 0 a copy of 6 (slot 4); layer 1 card 3 copy of 5.
    const std::string text = "holders 2 16 4\n0 5 2\n0 6 0\n0 9 2\n1 5 3\n";
    ex::HolderTable   t;
    std::string       why;
    check(table_of(text, 2u, 16u, 4u, t, why) == ex::HolderState::kOn, "slots list: " + why);
    check(t.extra_slot == std::vector<uint16_t>{4u, 4u, 5u, 4u}, "copy slots packed by layer and card, list order");
    check(ex::holder_slot(t, 0u, 5u, 1u) == 1u && ex::holder_slot(t, 0u, 5u, 2u) == 4u &&
              ex::holder_slot(t, 0u, 9u, 2u) == 5u && ex::holder_slot(t, 0u, 9u, 1u) == 2u,
          "owner slot e / cards, extra slot from the list");
    check(ex::holder_slot(t, 0u, 5u, 3u) == ex::kHolderNoSlot && ex::holder_slot(t, 1u, 9u, 2u) == ex::kHolderNoSlot,
          "a card that does not hold it has no slot");
    check(t.copies_on(2u) == 2u && t.copies_on(0u) == 1u && t.most_copies_a_card() == 2u, "copies a card");
    check(ex::holder_load_for(96u) == ex::HolderLoad::kExperts && ex::holder_load_for(144u) == ex::HolderLoad::kExperts,
          "writing steps up to 24 chats (144 rows) weigh experts present, as priced");
    check(ex::holder_load_for(2048u) == ex::HolderLoad::kRows, "a prompt piece weighs rows");
}

void test_plan_equals_hand_plan() {
    const std::string text = "holders 2 16 4\n0 5 2\n0 6 0\n0 9 2\n1 5 3\n";
    ex::HolderTable   t;
    std::string       why;
    (void)table_of(text, 2u, 16u, 4u, t, why);
    const ex::EplbGeometry g    = geom(2u, 16u, 4u);
    const ex::EplbReplicaPlan p = ex::eplb_plan_from_holders(t, g);
    const uint64_t rep          = g.expert_replica_bytes();

    ex::EplbReplicaPlan hand{};
    hand.init_identity(g, 2u * ex::eplb_detail::align_up_256(rep), 1ULL);
    auto add = [&](uint32_t l, uint32_t dst) {
        hand.layer_has_rep[l] = 1u;
        ++hand.layer_rank_reps[size_t(l) * 4u + dst];
        hand.rank_used_bytes[dst] += rep;
    };
    add(0u, 2u);
    add(0u, 0u);
    add(0u, 2u);
    add(1u, 3u);
    check(p.layer_has_rep == hand.layer_has_rep &&
              p.layer_rank_reps == hand.layer_rank_reps && p.rank_used_bytes == hand.rank_used_bytes,
          "counts equal the hand plan");
    check(p.active && p.generation == 1ULL && p.budget_bytes_per_rank == hand.budget_bytes_per_rank,
          "active, generation 1, budget the busiest card's copies");
    check(p.copies.size() == 4u && p.copies[2].expert_id == 9u && p.copies[2].src_rank == 1u &&
              p.copies[2].src_local_idx == 2u && p.copies[2].dst_rank == 2u && p.copies[2].dst_local_slot == 5u &&
              p.copies[2].total_bytes == rep,
          "copy ops from the list");
    const ex::EplbReplicaPlan other = ex::eplb_plan_from_holders(t, geom(2u, 16u, 2u));
    check(!other.active && other.copies.empty(), "a table for another geometry gives the identity plan");
}

struct Emit {
    uint32_t rank = 0u, tk = 0u, tok = 0u, eid = 0u, slot = 0u;
    float    w    = 0.0f;
};

std::string random_list(std::mt19937& rng, uint32_t layers, uint32_t experts, uint32_t cards, uint32_t per_layer) {
    std::string text = "holders " + std::to_string(layers) + " " + std::to_string(experts) + " " +
                       std::to_string(cards) + "\n";
    for (uint32_t l = 0u; l < layers; ++l) {
        std::vector<uint32_t> slots(cards, 0u);
        std::set<uint32_t>    used;
        for (uint32_t n = 0u; n < per_layer;) {
            const uint32_t e     = rng() % experts;
            const uint32_t extra = (e % cards + 1u + rng() % (cards - 1u)) % cards;
            if (used.count(e) != 0u || slots[extra] >= ex::kHolderSlotCap) continue;
            used.insert(e);
            ++slots[extra];
            text += std::to_string(l) + " " + std::to_string(e) + " " + std::to_string(extra) + "\n";
            ++n;
        }
    }
    return text;
}

struct Rig {
    ex::HolderTable                                table;
    std::shared_ptr<const ex::HolderTable>         shared;
    std::shared_ptr<const ex::EplbReplicaPlan>     plan;
    std::vector<ex::EplbRouter>                    routers;
    uint32_t                                       cards = 0u;

    Rig(const std::string& text, uint32_t layers, uint32_t experts, uint32_t cards_in, bool holders = true)
        : cards(cards_in) {
        std::string why;
        (void)table_of(text, layers, experts, cards, table, why);
        shared = std::make_shared<ex::HolderTable>(table);
        plan   = std::make_shared<ex::EplbReplicaPlan>(ex::eplb_plan_from_holders(table, geom(layers, experts, cards)));
        routers.resize(cards);
        for (auto& r : routers) {
            r.install_plan(plan);
            if (holders) r.install_holders(shared);
        }
    }

    std::vector<Emit> route(uint32_t layer, const int32_t* ids, const float* w, uint32_t rows, uint32_t top_k) {
        std::vector<Emit> out;
        for (uint32_t rank = 0u; rank < cards; ++rank) {
            routers[rank].route_layer(layer, rank, ids, w, rows, top_k,
                                      [&](uint32_t tk, uint32_t tok, uint32_t eid, uint32_t slot, float wt) {
                                          out.push_back({rank, tk, tok, eid, slot, wt});
                                      });
        }
        return out;
    }

    // Chunks of `chunk_rows` rows, `active[c]` of them live (the rest stale ids that must be ignored).
    std::vector<Emit> route_chunks(uint32_t layer, const int32_t* ids, const float* w,
                                   const std::vector<uint32_t>& active, uint32_t chunk_rows, uint32_t top_k) {
        std::vector<Emit> out;
        const uint32_t chunks = static_cast<uint32_t>(active.size());
        for (uint32_t rank = 0u; rank < cards; ++rank) {
            routers[rank].begin_holder_chunks(layer, ids, chunks, chunk_rows, active.data(), top_k);
            for (uint32_t c = 0u; c < chunks; ++c) {
                const size_t base = size_t(c) * chunk_rows * top_k;
                routers[rank].route_layer(layer, rank, ids + base, w + base, active[c], top_k,
                                          [&](uint32_t tk, uint32_t tok, uint32_t eid, uint32_t slot, float wt) {
                                              out.push_back({rank, static_cast<uint32_t>(base) + tk,
                                                             c * chunk_rows + tok, eid, slot, wt});
                                          });
            }
            routers[rank].end_holder_chunks();
        }
        return out;
    }
};

// Every live pair once, on the card the choice names, in that card's slot; no expert on two cards.
void check_once(const Rig& rig, uint32_t layer, const std::vector<int32_t>& ids, const std::vector<float>& w,
                const std::vector<uint32_t>& live_tk, const ex::HolderStep& want, const std::vector<Emit>& got,
                const std::string& at) {
    std::map<uint32_t, int>                 seen;
    std::map<uint32_t, std::set<uint32_t>> cards_of;
    bool where_ok = true;
    for (const Emit& e : got) {
        ++seen[e.tk];
        cards_of[e.eid].insert(e.rank);
        where_ok = where_ok && e.eid == static_cast<uint32_t>(ids[e.tk]) && e.w == w[e.tk] &&
                   e.rank == ex::card_of(rig.table.list, layer, e.eid, want) &&
                   e.slot == ex::holder_slot(rig.table, layer, e.eid, e.rank);
    }
    bool once = seen.size() == live_tk.size();
    for (uint32_t tk : live_tk) once = once && seen.count(tk) == 1u && seen[tk] == 1;
    bool whole = true;
    for (const auto& kv : cards_of) whole = whole && kv.second.size() == 1u;
    check(once, at + ": every live pair on exactly one card (both and neither never)");
    check(where_ok, at + ": on the card the choice names, in its slot");
    check(whole, at + ": an expert never splits");
}

void test_router_counts() {
    std::mt19937 rng(1224u);
    const uint32_t top_k = 6u, layers = 3u;
    for (uint32_t cards : {2u, 4u, 8u}) {
        const uint32_t experts = 32u * cards;
        Rig rig(random_list(rng, layers, experts, cards, cards == 2u ? 6u : 12u), layers, experts, cards);
        check(rig.plan->active, "plan active at " + std::to_string(cards) + " cards");
        for (uint32_t chats = 1u; chats <= 24u; ++chats) {
            const uint32_t rows = chats * 6u;  // a chat writes 6 rows a step (draft and its checks)
            std::vector<int32_t> ids(size_t(rows) * top_k);
            std::vector<float>   w(ids.size());
            std::vector<uint32_t> live;
            for (size_t i = 0u; i < ids.size(); ++i) {
                ids[i] = static_cast<int32_t>(rng() % (experts / 4u));  // skewed to the low experts
                w[i]   = static_cast<float>(i % 97u) / 97.0f;
                live.push_back(static_cast<uint32_t>(i));
            }
            const uint32_t layer = chats % layers;
            ex::HolderStep want;
            (void)ex::choose_holders(rig.table.list, layer, ids.data(), rows, top_k, ex::holder_load_for(rows), want);
            const std::string at = std::to_string(chats) + " chats, " + std::to_string(cards) + " cards";
            check_once(rig, layer, ids, w, live, want, rig.route(layer, ids.data(), w.data(), rows, top_k), at);
        }
    }
}

void test_router_planted() {
    // 4 cards, 16 experts: copied 5 (owner 1, extra 2) and 9 (owner 1, extra 2). Card 1 owns 1, 5, 9, 13.
    const std::string text = "holders 1 16 4\n0 5 2\n0 9 2\n";
    Rig rig(text, 1u, 16u, 4u);
    const uint32_t top_k = 2u;
    // Rows: 1+5, 13+9, 5+0, 9+2: card 1 has 1 and 13 not copied (2 experts), card 2 has 2, card 0 has 0.
    const std::vector<int32_t> ids = {1, 5, 13, 9, 5, 0, 9, 2};
    const std::vector<float>   w   = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    const std::vector<Emit>    got = rig.route(0u, ids.data(), w.data(), 4u, top_k);
    std::map<uint32_t, uint32_t> card_of_e;
    for (const Emit& e : got) card_of_e[e.eid] = e.rank;
    // planned: card 0 = 1 (expert 0), card 1 = 2 (1, 13), card 2 = 1 (2). Expert 5 (list first): card 2 (1 < 2) ->
    // card 2 = 2; expert 9: card 2 (2) vs card 1 (2): tie to the owner, card 1.
    check(card_of_e[5] == 2u && card_of_e[9] == 1u, "planted: 5 moves to its extra card, 9 ties back to its owner");
    uint32_t slot5 = 0u, slot9 = 0u;
    for (const Emit& e : got) {
        if (e.eid == 5u) slot5 = e.slot;
        if (e.eid == 9u) slot9 = e.slot;
    }
    check(slot5 == 4u && slot9 == 2u, "planted: the copy runs in slot n_local + 0, the owner in e / cards");
    check(got.size() == 8u, "planted: 8 pairs, 8 emits");

    // 0 rows: 9 absent, nobody runs it and no copy slot is touched for it.
    const std::vector<int32_t> ids0 = {1, 5, 13, 0};
    const std::vector<float>   w0   = {1.f, 1.f, 1.f, 1.f};
    bool none9 = true;
    for (const Emit& e : rig.route(0u, ids0.data(), w0.data(), 2u, top_k)) none9 = none9 && e.eid != 9u;
    ex::HolderStep st;
    (void)ex::choose_holders(rig.table.list, 0u, ids0.data(), 2u, top_k, ex::HolderLoad::kExperts, st);
    check(none9 && st.choice.size() == 2u && st.choice[1] == -1 && st.present == 1u, "0 rows: run by nobody");

    // Evicted chat: its rows padded with -1 ids give the same emits as the live rows alone.
    std::vector<int32_t> padded = ids;
    std::vector<float>   wp     = w;
    padded.insert(padded.end(), {-1, -1, -1, -1});
    wp.insert(wp.end(), {0.f, 0.f, 0.f, 0.f});
    const std::vector<Emit> got_p = rig.route(0u, padded.data(), wp.data(), 6u, top_k);
    bool same = got_p.size() == got.size();
    for (size_t i = 0u; same && i < got.size(); ++i) {
        same = got_p[i].rank == got[i].rank && got_p[i].tk == got[i].tk && got_p[i].slot == got[i].slot;
    }
    check(same, "evicted chat: padding changes nothing");
}

void test_router_chunks() {
    std::mt19937 rng(2048u);
    const uint32_t top_k = 6u, cards = 4u, experts = 384u, chunk_rows = 512u;
    Rig rig(random_list(rng, 2u, experts, cards, 12u), 2u, experts, cards);
    const std::vector<uint32_t> active = {512u, 512u, 512u, 512u};  // a 2,048 row prompt piece
    for (const std::vector<uint32_t>& act : {active, std::vector<uint32_t>{512u, 300u, 0u, 17u}}) {
        std::vector<int32_t>  ids(size_t(act.size()) * chunk_rows * top_k);
        std::vector<float>    w(ids.size());
        std::vector<uint32_t> live;
        for (size_t i = 0u; i < ids.size(); ++i) {
            ids[i] = static_cast<int32_t>((rng() % 7u == 0u) ? rng() % 8u : rng() % experts);
            w[i]   = 0.5f;
        }
        ex::HolderStep want;
        ex::holder_begin(rig.table.list, 1u, want);
        uint32_t rows = 0u;
        for (uint32_t c = 0u; c < act.size(); ++c) {
            ex::holder_add_rows(rig.table.list, ids.data() + size_t(c) * chunk_rows * top_k, act[c], top_k, want);
            for (uint32_t r = 0u; r < act[c] * top_k; ++r) live.push_back(c * chunk_rows * top_k + r);
            rows += act[c];
        }
        (void)ex::holder_decide(rig.table.list, ex::holder_load_for(rows), want);
        check(ex::holder_load_for(rows) == ex::HolderLoad::kRows, "prompt piece weighs rows");
        const std::string at = "chunks of " + std::to_string(rows) + " rows";
        check_once(rig, 1u, ids, w, live, want, rig.route_chunks(1u, ids.data(), w.data(), act, chunk_rows, top_k),
                   at);
    }
}

// The choice said plainly, one copied expert after the other in list order: what holder_decide has to give.
ex::HolderStep plain_choice(const ex::HolderList& hl, uint32_t layer, const std::vector<int32_t>& ids, ex::HolderLoad load) {
    ex::HolderStep st;
    st.layer = layer;
    std::map<uint32_t, uint64_t> rows;
    for (int32_t e : ids) if (e >= 0) ++rows[static_cast<uint32_t>(e)];
    const auto cost = [&](uint32_t e) { return load == ex::HolderLoad::kRows ? rows[e] : 1u; };
    for (const auto& kv : rows) if (hl.copied_index(layer, kv.first) < 0) st.planned[kv.first % hl.cards] += cost(kv.first);
    for (uint32_t i = hl.layer_begin[layer]; i < hl.layer_begin[layer + 1u]; ++i) {
        const uint32_t e = hl.entries[i].expert;
        if (rows.count(e) != 0u) st.planned[e % hl.cards] += cost(e);
    }
    for (uint32_t i = hl.layer_begin[layer]; i < hl.layer_begin[layer + 1u]; ++i) {
        const uint32_t e = hl.entries[i].expert, owner = e % hl.cards, extra = hl.entries[i].extra;
        if (rows.count(e) == 0u) { st.choice.push_back(-1); continue; }
        ++st.present;
        // The copied experts still to come weigh nothing yet; they stand in planned until here only for this sum.
        uint64_t to_come[2] = {0u, 0u};
        for (uint32_t k = i; k < hl.layer_begin[layer + 1u]; ++k) {
            const uint32_t o = hl.entries[k].expert;
            if (rows.count(o) != 0u && o % hl.cards == owner) to_come[0] += cost(o);
            if (rows.count(o) != 0u && o % hl.cards == extra) to_come[1] += cost(o);
        }
        const bool moves = st.planned[extra] - to_come[1] < st.planned[owner] - to_come[0];
        if (moves) st.planned[owner] -= cost(e), st.planned[extra] += cost(e), ++st.moved;
        st.choice.push_back(static_cast<int8_t>(moves ? extra : owner));
    }
    return st;
}

// One router over many steps whose routes change: nothing of a step may stay for the next, also after a layer no copied
// expert has a row in, and with either load.
void test_route_history() {
    std::mt19937   rng(1226u);
    const uint32_t top_k = 6u, layers = 4u, experts = 96u;
    uint32_t       empty = 0u, moved = 0u, stayed = 0u;
    for (uint32_t cards : {2u, 4u, 8u}) {
        Rig rig(random_list(rng, layers, experts, cards, cards == 2u ? 8u : 14u), layers, experts, cards);
        const ex::HolderList& hl = rig.table.list;
        for (uint32_t step = 0u; step < 400u; ++step) {
            const uint32_t layer = rng() % layers, rows = step % 40u == 39u ? 200u : 1u + rng() % 96u;
            const uint32_t span  = step % 7u == 0u ? experts : 1u + rng() % experts;
            std::vector<int32_t>  ids(size_t(rows) * top_k);
            std::vector<uint32_t> live;
            for (size_t i = 0u; i < ids.size(); ++i) {
                ids[i] = static_cast<int32_t>(rng() % span);
                if (step % 5u == 0u && hl.copied_index(layer, static_cast<uint32_t>(ids[i])) >= 0) ids[i] = -1;
                if (ids[i] >= 0) live.push_back(static_cast<uint32_t>(i));
            }
            const std::vector<float> w(ids.size(), 0.5f);
            const ex::HolderLoad     load = ex::holder_load_for(rows);
            const ex::HolderStep     want = plain_choice(hl, layer, ids, load);
            ex::HolderStep           got;
            (void)ex::choose_holders(hl, layer, ids.data(), rows, top_k, load, got);
            const std::string at = "step " + std::to_string(step) + ", " + std::to_string(cards) + " cards";
            check(got.choice == want.choice && got.present == want.present && got.moved == want.moved &&
                      got.planned == want.planned, at + ": the plain choice");
            check_once(rig, layer, ids, w, live, want, rig.route(layer, ids.data(), w.data(), rows, top_k), at);
            empty += want.present == 0u, moved += want.moved, stayed += want.present - want.moved;
        }
    }
    check(empty > 100u && moved > 500u && stayed > 500u, "history: empty layers, copies in use and owners all came up");
}

// The route takes turns inside one start: side 1 as without the switch, side 0 every pair on its expert's owner.
void test_route_turns() {
    std::mt19937   rng(36u);
    const uint32_t top_k = 6u, cards = 4u, experts = 64u, rows = 96u;
    Rig            rig(random_list(rng, 1u, experts, cards, 12u), 1u, experts, cards);
    std::vector<int32_t>  ids(size_t(rows) * top_k);
    std::vector<uint32_t> live;
    for (size_t i = 0u; i < ids.size(); ++i) {  // card 0's experts are the busy ones, so the choice has work to move
        ids[i] = static_cast<int32_t>(cards * (rng() % 16u) + (rng() % 16u == 0u ? rng() % cards : 0u));
        live.push_back(static_cast<uint32_t>(i));
    }
    const std::vector<float>    w(ids.size(), 0.25f);
    const std::vector<uint32_t> chunks = {48u, 48u};
    ex::HolderStep chosen, owners;
    (void)ex::choose_holders(rig.table.list, 0u, ids.data(), rows, top_k, ex::holder_load_for(rows), chosen);
    ex::holder_begin(rig.table.list, 0u, owners);
    check(chosen.moved > 0u, "turns: the choice moves experts");
    std::string why;
    check(ex::g_holder_route_turns.open("0", "1", why), "turns: the route may change while running");
    for (const uint32_t side : {0u, 1u, 0u}) {
        ex::g_holder_route_turns.turn(side);
        const ex::HolderStep& want = side == 1u ? chosen : owners;
        const std::string     at   = "turns, side " + std::to_string(side);
        check_once(rig, 0u, ids, w, live, want, rig.route(0u, ids.data(), w.data(), rows, top_k), at);
        check_once(rig, 0u, ids, w, live, want, rig.route_chunks(0u, ids.data(), w.data(), chunks, 48u, top_k), at + ", chunks");
        check(rig.routers[0].holders_on() && rig.routers[0].has_layer_replicas(0u), at + ": the copies stay in");
    }
    ex::g_holder_route_turns.close();
    check_once(rig, 0u, ids, w, live, chosen, rig.route(0u, ids.data(), w.data(), rows, top_k), "no turns: by the choice");
}

// A depth: the first N copies of a layer take part, the rest run on their owners, exactly as with the list of N.
void test_route_depth() {
    std::mt19937         rng(39u);
    const uint32_t       top_k = 6u, cards = 4u, experts = 64u, rows = 96u, first = 5u;
    const std::string    text = random_list(rng, 1u, experts, cards, 12u);
    std::string          head;
    std::istringstream   in(text);
    std::string          line;
    for (uint32_t n = 0u; n < first + 1u && std::getline(in, line); ++n) head += line + "\n";
    Rig rig(text, 1u, experts, cards), small(head, 1u, experts, cards);
    std::vector<int32_t>  ids(size_t(rows) * top_k);
    std::vector<uint32_t> live;
    for (size_t i = 0u; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(cards * (rng() % 16u) + (rng() % 8u == 0u ? rng() % cards : 0u)), live.push_back(static_cast<uint32_t>(i));
    const std::vector<float> w(ids.size(), 0.5f);
    ex::HolderStep           want;
    (void)ex::choose_holders(small.table.list, 0u, ids.data(), rows, top_k, ex::holder_load_for(rows), want);
    std::string why;
    check(ex::g_holder_route_turns.open(std::to_string(first), "1", why), "depth: a number of 2 and more is a value: " + why);
    ex::g_holder_route_turns.turn(0u);
    const std::vector<uint32_t> chunks = {48u, 48u};
    check_once(small, 0u, ids, w, live, want, rig.route(0u, ids.data(), w.data(), rows, top_k), "depth 5 of 12");
    check_once(small, 0u, ids, w, live, want, rig.route_chunks(0u, ids.data(), w.data(), chunks, 48u, top_k), "depth 5 of 12, chunks");
    ex::g_holder_route_turns.turn(1u);
    ex::HolderStep all;
    (void)ex::choose_holders(rig.table.list, 0u, ids.data(), rows, top_k, ex::holder_load_for(rows), all);
    check_once(rig, 0u, ids, w, live, all, rig.route(0u, ids.data(), w.data(), rows, top_k), "value 1: the whole list");
    ex::g_holder_route_turns.close();
    check(!ex::g_holder_route_turns.open("x", "1", why) && !ex::g_holder_route_turns.open("17", "1", why), "no number, or past 16: refused");
}

ex::HolderTable record_table(const char* file) {
    std::string text, why;
    ex::HolderTable t;
    check(ex::holder_detail::read_file(data_path(file).c_str(), text), std::string("read ") + file);
    check(table_of(text, 40u, 384u, 4u, t, why) == ex::HolderState::kOn, "record list: " + why);
    return t;
}

// The room of a layer holds a card's copies in slot order: copy k is record n_local + k and the list's own slot, so the
// loader, the expert loop and the chain name one place.
void check_guests(const ex::HolderTable& t, const std::string& what) {
    size_t total = 0u;
    bool   slots = true, foreign = true;
    for (uint32_t c = 0u; c < t.list.cards; ++c) {
        size_t on = 0u;
        for (uint32_t l = 0u; l < t.list.layers; ++l) {
            const std::vector<uint32_t> g = ex::guests_of(t, l, c);
            for (uint32_t k = 0u; k < g.size(); ++k) {
                slots   = slots && ex::holder_slot(t, l, g[k], c) == t.n_local + k;
                foreign = foreign && g[k] % t.list.cards != c;
            }
            on += g.size();
        }
        check(on == t.copies_on(c), what + ": every copy of card " + std::to_string(c));
        total += on;
    }
    check(total == t.list.entries.size() && slots && foreign, what + ": all copies, each in its slot, none the card's own");
}

void test_guest_records() {
    for (const char* f : {"holders_r8.txt", "holders_r12.txt", "holders_r16.txt"}) check_guests(record_table(f), f);
    std::mt19937 rng(11u);
    for (uint32_t cards : {2u, 4u, 8u}) {
        ex::HolderTable t;
        std::string     why;
        check(table_of(random_list(rng, 3u, 64u, cards, 6u), 3u, 64u, cards, t, why) == ex::HolderState::kOn, "random list: " + why);
        check_guests(t, std::to_string(cards) + " cards");
    }
    auto t = std::make_shared<ex::HolderTable>(record_table("holders_r8.txt"));
    const auto at = [&](uint32_t l, uint32_t e) {  // card 1's records, 64 bytes each: the own ones, the copies behind them
        const uint32_t place = e % 4u == 1u ? e / 4u : ex::holder_slot(*t, l, e, 1u);
        const uint64_t b     = (uint64_t(l) << 32u) + place * 64u;
        return ex::ExpertRecordVas{b + 1u, b + 2u, b + 3u, b + 4u, b + 5u, b + 6u};
    };
    std::string why;
    const auto  g = ex::find_guest_records(t, 1u, {4u, 5u}, at, why);
    check(g != nullptr && g->holders == t && g->of(3).empty() && g->of(-1).empty() && g->of(400).empty(), "only the layers named");
    const std::vector<uint32_t> want = ex::guests_of(*t, 4u, 1u);
    check(g->of(4).size() == want.size() && !want.empty() && g->of(4)[0].w1_weight_va == at(4u, want[0]).w1_weight_va, "each at its own address");
    check(g->most == std::max(want.size(), ex::guests_of(*t, 5u, 1u).size()), "the rows a table adds: the fullest layer's");
    std::vector<uint64_t> up(192u, 7u), dn(96u, 7u);
    ex::add_guest_scales(*g, 4, up, dn);
    check(up.size() == 192u + 2u * g->most && dn.size() == 96u + g->most && up[192] == g->of(4)[0].w1_scale_va &&
              up[193] == g->of(4)[0].w3_scale_va && dn[96] == g->of(4)[0].w2_scale_va, "scale sources behind the own ones");
    ex::add_guest_scales(*g, 3, up, dn);
    check(dn.back() == 0u, "a layer without copies: rows with no source");
    const auto gone = ex::find_guest_records(t, 1u, {4u}, [&](uint32_t l, uint32_t e) { auto v = at(l, e); v.w3_scale_va = 0u; return v; }, why);
    check(gone == nullptr && why.find("is not on card 1") != std::string::npos, "a part missing is refused by name: " + why);
    const auto off_row = [&](uint32_t l, uint32_t e) {
        auto v = at(l, e);
        v.w2_scale_va += e % 4u == 1u ? 0u : 64u;
        return v;
    };
    const auto far = ex::find_guest_records(t, 1u, {4u}, off_row, why);
    check(far == nullptr && why.find("does not lie behind") != std::string::npos, "a copy out of the row is refused: " + why);
}

// The words a card's pack program reads: every copy of the list under its slot, depth cuts them, depth 0 is all unused.
void test_device_words() {
    std::mt19937 rng(11u);
    Rig rig(random_list(rng, 3u, 64u, 4u, 8u), 3u, 64u, 4u);
    const ex::HolderTable& t = *rig.shared;
    check(ex::holder_device_fits(t), "a list of 8 on 4 cards fits");
    const auto w = ex::holder_device_words(t, ex::kHolderWholeList, {1u, 0u, 0u, 3u});
    check(w.size() == 3u * ex::kHolderDeviceWords, "256 bytes a layer");
    for (uint32_t l = 0u; l < 3u; ++l) {
        const uint32_t* v = &w[l * ex::kHolderDeviceWords];
        const uint32_t  n = t.list.layer_begin[l + 1u] - t.list.layer_begin[l];
        for (uint32_t i = 0u; i < n; ++i) {
            const auto&    e = t.list.entries[t.list.layer_begin[l] + i];
            const uint32_t s = v[i] >> 16u;
            check((v[i] & 1023u) == e.expert && ((v[i] >> 10u) & 7u) == e.expert % 4u && ((v[i] >> 13u) & 7u) == e.extra, "id, owner, extra");
            const auto guests = ex::guests_of(t, l, e.extra);
            check(s >= t.n_local && s - t.n_local < guests.size() && guests[s - t.n_local] == e.expert, "the slot is the record's place");
        }
        for (uint32_t i = n; i < ex::kHolderDeviceEntries; ++i) check(v[i] == ~0u, "unused ends the list");
        check(v[ex::kHolderDeviceFixedAt] == 0x03000001u && v[ex::kHolderDeviceFixedAt + 1u] == 0u, "fixed work, a byte a card");
    }
    const auto two = ex::holder_device_words(t, 2u, {}), off = ex::holder_device_words(t, 0u, {});
    check(two[1] == w[1] && two[2] == ~0u && off[0] == ~0u && off[64] == ~0u, "depth 2 keeps two copies, depth 0 none");
}

void test_off_byte_equal() {
    std::mt19937 rng(7u);
    const uint32_t top_k = 6u, cards = 4u, experts = 64u, rows = 48u;
    const std::string text = random_list(rng, 2u, experts, cards, 8u);
    Rig off(text, 2u, experts, cards, false);
    std::vector<int32_t> ids(size_t(rows) * top_k);
    std::vector<float>   w(ids.size());
    for (size_t i = 0u; i < ids.size(); ++i) {
        ids[i] = static_cast<int32_t>(rng() % 12u);
        w[i]   = static_cast<float>(i) * 0.01f;
    }
    const std::vector<Emit> got = off.route(0u, ids.data(), w.data(), rows, top_k);
    check(got.empty() && !off.routers[0].holders_on(), "no list: the router gives nothing");
    ex::EplbRouter bare;
    bare.install_holders(off.shared);
    check(!bare.holders_on(), "a list without an active plan routes nothing by it");
}

void test_counter_lines() {
    const std::string text = "holders 1 16 4\n0 5 2\n0 9 2\n";
    Rig rig(text, 1u, 16u, 4u);
    const std::vector<int32_t> ids = {1, 5, 13, 9, 5, 0, 9, 2};
    const std::vector<float>   w(8u, 1.0f);
    std::string line;
    std::vector<uint64_t> due;
    for (uint64_t step = 1u; step <= 128u; ++step) {
        rig.routers[0].route_layer(0u, 0u, ids.data(), w.data(), 4u, 2u,
                                   [](uint32_t, uint32_t, uint32_t, uint32_t, float) {});
        if (rig.routers[0].holder_counter().close_step(line)) due.push_back(step);
    }
    check(due == std::vector<uint64_t>{1u, 64u, 128u}, "a line on the first step and every 64");
    check(line.find("[core holder] step 128: moved 1 of 2 copied experts present") != std::string::npos &&
              line.find("busiest card planned 4 before, 3 after") != std::string::npos &&
              line.find("128 moved since start") != std::string::npos,
          "the line: moved, present, busiest card before and after: " + line);
    std::vector<uint64_t> read;
    ex::HolderCounter     c;
    for (c.steps = 1u; c.steps <= 1024u; ++c.steps)
        if (c.reading_due()) read.push_back(c.steps);
    check(read == std::vector<uint64_t>{64u, 256u, 512u, 768u, 1024u}, "free memory is read early and then every 256 steps");
    check(ex::holder_scratch_text(64u, 0u, 1ull << 31u, 1ull << 32u) ==
              "[core holder] step 64: card 0 largest free block 2.00 GiB, 4.00 GiB kept at the start", "the reading's line");
    check(ex::holder_scratch_text(64u, 3u, 1ull << 31u, 1ull << 32u).find(": card 3 largest") != std::string::npos, "every card has its reading");
    std::string none;
    check(!rig.routers[0].holder_counter().close_step(none), "a step that routed nothing gives no line");
    check(ex::holder_start_text(rig.table).find("R=2 copies 2 (most 2 a card), slots most 2") != std::string::npos,
          "start text: " + ex::holder_start_text(rig.table));
    const std::string on = ex::holder_on_text("copies installed: x", 1638400u, 2u, 40u);
    check(on == "[core holder] on: copies installed: x; chat floor 1638400 tokens kept; hot FP8 slots 80 (2 a layer x "
                "40 layers)",
          "the start line shows the chat floor and the hot slots: " + on);
    check(ex::holder_on_text("y", 0u, 2u, 40u).find("no chat floor set") != std::string::npos,
          "without the floor switch the line says so");
}

}  // namespace

int main() {
    test_lists_from_record();
    test_long_list_holds_the_short();
    test_refusals();
    test_shared_table();
    test_slots();
    test_plan_equals_hand_plan();
    test_router_counts();
    test_router_planted();
    test_router_chunks();
    test_route_history();
    test_route_turns();
    test_route_depth();
    test_guest_records();
    test_device_words();
    test_off_byte_equal();
    test_counter_lines();
    std::printf("core_holder_route: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
