// Host test of what a hybrid model (state layers beside attention layers) takes from the core: the layer list
// (banz/core/layer_list.hpp), a chat's recurrent state on the card (banz/core/state/chat_state.hpp) and the store of
// saved states (banz/core/state/checkpoint_store.hpp). A small made up model runs on a card in host memory: a chat that
// goes back to a saved state must write the same words as one that read its whole prompt. Argument: the source root.
#include "banz/core/layer_list.hpp"
#include "banz/core/state/chat_state.hpp"
#include "banz/core/state/checkpoint_store.hpp"
#include "banz/core/state/state_places.hpp"
#include "banz/layer_graph.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace {
namespace core = banz::core;
namespace st   = banz::core::state;
using core::Feeding;
using core::LayerKind;
using core::LayerList;
using core::Mixing;

int g_failed = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

constexpr LayerKind kStateX{Mixing::kState, Feeding::kExperts}, kFullX{Mixing::kFull, Feeding::kExperts};
constexpr LayerKind kStateD{Mixing::kState, Feeding::kDense}, kWindowD{Mixing::kWindow, Feeding::kDense};

// ---- the layer list ----
ge::ModelGraphSpec made_up_spec() {
    ge::ModelGraphSpec s;
    s.num_hidden_layers                        = 6u;
    s.layer_schedule.recurrent_layers          = {0u, 1u, 3u, 4u};
    s.layer_schedule.attention_layers          = {2u, 5u};
    s.layer_schedule.sliding_attention_layers  = {2u};
    s.layer_schedule.ffn_dense_layers          = {0u, 1u, 2u};
    s.layer_schedule.ffn_moe_layers            = {3u, 4u, 5u};
    return s;
}

void test_layer_list() {
    std::string why;
    const auto  l = LayerList::of(made_up_spec(), &why);
    check(l.has_value(), "the made up description gives a list: " + why);
    if (!l) return;
    check(l->size() == 6u && l->at(0u) == kStateD && l->at(2u) == kWindowD && l->at(3u) == kStateX && l->at(5u) == kFullX,
          "each layer has its kind");
    check(l->count(Mixing::kState) == 4u && l->count(Mixing::kFull) == 1u && l->count(Mixing::kSparse) == 0u,
          "the kinds are counted");
    check(l->index(0u) == 0u && l->index(1u) == 1u && l->index(2u) == 0u && l->index(4u) == 3u && l->index(5u) == 0u,
          "a layer knows how manieth of its kind it is");
    check(l->layer_of(Mixing::kState, 2u) == 3u && l->layer_of(Mixing::kFull, 0u) == 5u && l->layer_of(Mixing::kFull, 1u) == 6u,
          "the n-th layer of a kind is found, size() for none");

    ge::ModelGraphSpec gap = made_up_spec(), two = made_up_spec(), ffn = made_up_spec(), none;
    gap.layer_schedule.recurrent_layers = {0u, 1u, 3u};
    two.layer_schedule.recurrent_layers.push_back(5u);
    ffn.layer_schedule.ffn_moe_layers.push_back(0u);
    check(!LayerList::of(gap, &why) && why.find("layer 4") != std::string::npos, "a layer without a kind is refused: " + why);
    check(!LayerList::of(two, &why) && why.find("layer 5") != std::string::npos, "a layer of two kinds is refused: " + why);
    check(!LayerList::of(ffn, &why) && why.find("layer 0") != std::string::npos, "a layer of two feedings is refused: " + why);
    check(!LayerList::of(none, &why), "no layers are refused");
    none.num_hidden_layers = LayerList::kMostLayers + 1u;
    check(!LayerList::of(none, &why), "more layers than the list holds are refused");
}

void test_repeating() {
    constexpr std::array<LayerKind, 4> pattern{kStateX, kStateX, kStateX, kFullX};
    constexpr LayerList                l = LayerList::repeating(pattern, 10u);
    static_assert(l.count(Mixing::kState) == 8u && l.count(Mixing::kFull) == 2u && l.size() == 10u);
    static_assert(l.is(3u, Mixing::kFull) && l.is(8u, Mixing::kState) && l.index(8u) == 6u && l.index(7u) == 1u);
    ge::ModelGraphSpec s;
    s.num_hidden_layers = 10u;
    for (uint32_t i = 0u; i < 10u; ++i) {
        (i % 4u == 3u ? s.layer_schedule.attention_layers : s.layer_schedule.recurrent_layers).push_back(i);
        s.layer_schedule.ffn_moe_layers.push_back(i);
    }
    const auto same = LayerList::of(s, nullptr);
    check(same.has_value() && *same == l, "a repeated pattern and the description that spells it out give one list");
}

// Every description in the tree that names its layers gives a list.
void test_descriptions(const std::string& root) {
    for (const char* name : {"qwen4_35b_a3b", "glm53_flash", "deepseek_v4_1_flash_1214", "minimax_m3"}) {
        ge::ModelGraphSpec s;
        std::string        why;
        check(ge::ModelGraphSpec::load_file(root + "/models/" + name + ".json", s, &why), std::string(name) + " loads: " + why);
        const auto l = LayerList::of(s, &why);
        check(l.has_value() && l->size() == s.num_hidden_layers, std::string(name) + " gives a layer list: " + why);
        if (!l) continue;
        for (uint32_t i = 0u; i < l->size(); ++i) {
            check(l->is(i, Mixing::kState) == s.is_recurrent_layer(i) && l->experts(i) == s.is_moe_layer(i), "a layer's kind");
        }
    }
}

// ---- the made up model: four state layers, a window layer and a full attention layer, on a card in host memory ----
constexpr uint32_t kSeats = 3u, kPlaces = 2u, kMaxRows = 64u;  // a chat's state steps between two places
constexpr uint32_t kMem = 6u, kConv = 3u, kEdge = 5u;          // words of a chat: state, last inputs, one layer's own part

struct Card {
    std::vector<uint32_t>    mem = std::vector<uint32_t>(1u << 14u, 0xDEADu);
    std::vector<std::string> log;  // what was copied, in order
    uint32_t                 fail_at = UINT32_MAX;

    uint32_t* at(uint64_t va) { return mem.data() + va / 4u; }
    bool      go(const char* what, uint64_t va, uint64_t n) {
        log.push_back(std::string(what) + " " + std::to_string(va) + " " + std::to_string(n));
        return log.size() != fail_at;
    }
    bool read(void* dst, uint64_t va, uint64_t n) { std::memcpy(dst, at(va), n); return go("read", va, n); }
    bool write(uint64_t va, const void* src, uint64_t n) { std::memcpy(at(va), src, n); return go("write", va, n); }
    bool zero(uint64_t va, uint64_t n) { std::memset(at(va), 0, n); return go("zero", va, n); }
    bool copy(uint64_t dst, uint64_t src, uint64_t n) { std::memmove(at(dst), at(src), n); return go("copy", dst, n); }
};

class MadeUp {
public:
    LayerList             layers = *LayerList::of(made_up_spec(), nullptr);
    Card                  card;
    std::vector<uint64_t> mem_at, conv_at, edge_at, keys_at;
    std::array<uint32_t, kSeats>             place{}, rows{};
    std::array<uint64_t, kSeats>             epoch{};
    std::array<std::vector<int32_t>, kSeats> held;
    uint64_t                                 epochs = 0u;

    MadeUp() {
        uint64_t next = 256u;
        const auto room = [&](uint64_t words) { const uint64_t at = next; next += words * 4u; return at; };
        for (uint32_t i = 0u; i < layers.count(Mixing::kState); ++i) {
            conv_at.push_back(room(kConv * kSeats));
            mem_at.push_back(room(kMem * kSeats * kPlaces));
        }
        edge_at.push_back(room(kEdge * kSeats));
        for (uint32_t i = 0u; i < layers.size() - layers.count(Mixing::kState); ++i) keys_at.push_back(room(kMaxRows * kSeats));
    }
    st::StateLayout layout() const {
        return st::StateLayout({{"mem", mem_at, kMem * 4u, true}, {"conv", conv_at, kConv * 4u, false}, {"edge", edge_at, kEdge * 4u, false}});
    }
    st::ChatPlace at(uint32_t seat) const { return {seat, seat * kPlaces + place[seat]}; }

    bool fresh(uint32_t seat) {
        rows[seat]  = 0u;
        epoch[seat] = ++epochs;
        held[seat].clear();
        return layout().clear_fixed(seat, 1u, [&](uint64_t va, uint64_t n) { return card.zero(va, n); });
    }
    // One token through every layer; returns the word it writes.
    uint32_t step(uint32_t seat, int32_t token) {
        uint32_t       h    = uint32_t(token) * 2654435761u + 17u;
        const uint32_t next = (place[seat] + 1u) % kPlaces, row = rows[seat]++;
        uint32_t       attn = 0u;
        for (uint32_t l = 0u; l < layers.size(); ++l) {
            if (layers.is(l, Mixing::kState)) h = state_layer(seat, layers.index(l), next, row, h);
            else h = attention_layer(seat, keys_at[attn++], layers.is(l, Mixing::kWindow) ? 4u : kMaxRows, row, h);
            if (layers.experts(l)) h ^= h >> 7u;
        }
        uint32_t* edge = card.at(edge_at[0]) + seat * kEdge;
        h ^= edge[row % kEdge];
        edge[row % kEdge] = h;
        place[seat] = next;
        held[seat].push_back(token);
        return h;
    }
    uint32_t read(uint32_t seat, std::span<const int32_t> ids) {
        uint32_t w = 0u;
        for (const int32_t t : ids) w = step(seat, t);
        return w;
    }
    void copy_keys(uint32_t from, uint32_t to, uint32_t n) {
        for (const uint64_t at : keys_at) std::memcpy(card.at(at) + to * kMaxRows, card.at(at) + from * kMaxRows, n * 4u);
    }

private:
    uint32_t state_layer(uint32_t seat, uint32_t i, uint32_t next, uint32_t row, uint32_t h) {
        uint32_t*       conv = card.at(conv_at[i]) + seat * kConv;
        const uint32_t* was  = card.at(mem_at[i]) + (seat * kPlaces + place[seat]) * kMem;
        uint32_t*       now  = card.at(mem_at[i]) + (seat * kPlaces + next) * kMem;
        for (uint32_t k = 0u; k < kMem; ++k) now[k] = (row == 0u ? 0u : was[k] * 31u) + h * (k + 3u) + conv[k % kConv];
        for (uint32_t k = 0u; k + 1u < kConv; ++k) conv[k] = conv[k + 1u];
        conv[kConv - 1u] = h;
        return h ^ now[row % kMem];
    }
    uint32_t attention_layer(uint32_t seat, uint64_t at, uint32_t window, uint32_t row, uint32_t h) {
        uint32_t* keys = card.at(at) + seat * kMaxRows;
        keys[row]      = h;
        uint32_t sum   = 0u;
        for (uint32_t r = row + 1u > window ? row + 1u - window : 0u; r <= row; ++r) sum = sum * 16777619u ^ keys[r];
        return h + sum;
    }
};

std::vector<int32_t> prompt_of(uint32_t n, int32_t seed) {
    std::vector<int32_t> p;
    for (uint32_t i = 0u; i < n; ++i) p.push_back(int32_t((i * 7919u + uint32_t(seed)) % 1000u));
    return p;
}

st::Checkpoint saved_at(MadeUp& m, uint32_t seat, const std::string& id) {
    st::Checkpoint c;
    const auto     layout = m.layout();
    c.epoch         = m.epoch[seat];
    c.seat          = seat;
    c.seq_len       = m.rows[seat];
    c.tokens        = m.held[seat];
    c.shape         = layout.shape();
    c.checkpoint_id = id;
    check(layout.keep(m.at(seat), c.parts, [](size_t n) { return std::vector<uint8_t>(n); },
                      [&](uint8_t* dst, const st::Slice& s) { return m.card.read(dst, s.va, s.bytes); }),
          "a state is saved");
    return c;
}
bool put_back(MadeUp& m, const st::Checkpoint& c, uint32_t seat) {
    return m.layout().go_back(m.at(seat), c.parts, [&](const st::Slice& s, const uint8_t* src) { return m.card.write(s.va, src, s.bytes); });
}

void test_walk_order() {
    MadeUp m;
    m.place[1] = 1u;
    check(m.fresh(1u), "a seat is cleared");
    const auto layout = m.layout();
    check(m.card.log.size() == 5u && m.card.log[0] == "zero " + std::to_string(m.conv_at[0] + 12u) + " 12", "only the parts that stay in place are cleared");
    m.card.log.clear();
    (void)saved_at(m, 1u, "1");
    std::vector<std::string> want;
    for (uint32_t i = 0u; i < 4u; ++i) {
        want.push_back("read " + std::to_string(m.mem_at[i] + 3u * kMem * 4u) + " 24");
        want.push_back("read " + std::to_string(m.conv_at[i] + kConv * 4u) + " 12");
    }
    want.push_back("read " + std::to_string(m.edge_at[0] + kEdge * 4u) + " 20");
    check(m.card.log == want, "parts of the same layers go layer by layer, the moving part from the chat's place");
    check(layout.shape() == std::vector<uint64_t>{96u, 48u, 20u} && layout.bytes() == 164u, "the shape is the bytes of each part");
    m.card.log.clear();
    check(layout.clear_fixed(0u, 3u, [&](uint64_t va, uint64_t n) { return m.card.zero(va, n); }) &&
              m.card.log[0] == "zero " + std::to_string(m.conv_at[0]) + " 36", "many seats are cleared in one run a layer");
    m.card.log.clear();
    check(layout.clear_moving(5u, [&](uint64_t va, uint64_t n) { return m.card.zero(va, n); }) && m.card.log.size() == 4u &&
              m.card.log[3] == "zero " + std::to_string(m.mem_at[3] + 5u * 24u) + " 24", "a moving part is cleared at its place");
}

// Going back to a saved state, on the same seat and from another chat's, writes the words of a whole read.
void test_go_back() {
    MadeUp     m;
    const auto p = prompt_of(40u, 5), other = prompt_of(30u, 77);
    const std::span<const int32_t> ids(p);
    st::CheckpointStore store(4u, 1u << 20u);
    check(m.fresh(0u), "fresh");
    (void)m.read(0u, ids.first(25u));
    check(store.save(saved_at(m, 0u, "9")), "the store keeps it");
    const uint32_t want = m.read(0u, ids.subspan(25u));

    // The same seat wrote on past the point; its keys below it still stand.
    const auto  shape = m.layout().shape();
    const auto  own   = [&](const st::Checkpoint& c) { return c.epoch == m.epoch[0] && m.held[0].size() >= c.tokens.size(); };
    const auto* hit   = store.find({ids, shape}, own);
    check(hit != nullptr && hit->seq_len == 25u, "the prompt finds its saved beginning");
    if (hit == nullptr) return;
    check(put_back(m, *hit, 0u), "the state goes back");
    m.rows[0] = 25u;
    m.held[0].resize(25u);
    check(m.read(0u, ids.subspan(25u)) == want, "the chat goes on as if it had read its whole prompt");

    // Another seat, that held another chat, starts from it with the keys copied over.
    check(m.fresh(2u), "fresh");
    (void)m.read(2u, other);
    check(m.fresh(2u), "fresh again");
    m.copy_keys(0u, 2u, 25u);
    check(put_back(m, *hit, 2u), "the state goes to another seat");
    m.rows[2] = 25u;
    check(m.read(2u, ids.subspan(25u)) == want, "a chat on another seat goes on from it too");

    // Without the state the words differ: the keys alone are not enough for a hybrid model.
    check(m.fresh(1u), "fresh");
    m.copy_keys(0u, 1u, 25u);
    m.rows[1] = 25u;
    check(m.read(1u, ids.subspan(25u)) != want, "the keys without the state write other words");
}

// Card to card: a chat's state copied to another seat, and laid out part by part in one block and read from there.
void test_copies() {
    MadeUp     m;
    const auto p = prompt_of(33u, 3);
    check(m.fresh(0u) && m.fresh(1u), "fresh");
    (void)m.read(0u, p);
    const auto layout = m.layout();
    check(layout.copy(m.at(0u), m.at(1u), [&](uint64_t dst, uint64_t src, uint64_t n) { return m.card.copy(dst, src, n); }), "copied");
    m.copy_keys(0u, 1u, 33u);
    m.rows[1] = 33u;
    const auto     direct = saved_at(m, 0u, "1").parts;
    const uint64_t block  = 40000u;
    check(layout.each(m.at(0u), [&](const st::Slice& s) { return m.card.copy(block + layout.start(s.part) + s.off, s.va, s.bytes); }), "to a block");
    std::vector<uint8_t> all(layout.bytes()), joined;
    check(m.card.read(all.data(), block, all.size()), "read in one go");
    for (const auto& d : direct) joined.insert(joined.end(), d.begin(), d.end());
    check(all == joined, "a block laid out by the walk holds the parts one after another");
    check(m.step(0u, 5) == m.step(1u, 5), "both chats go on alike");
}

void test_faults() {
    MadeUp m;
    check(m.fresh(0u), "fresh");
    (void)m.read(0u, prompt_of(9u, 1));
    st::Checkpoint c      = saved_at(m, 0u, "1");
    const auto     layout = m.layout();
    for (uint32_t k = 1u; k <= 9u; ++k) {
        m.card.log.clear();
        m.card.fail_at = k;
        check(!put_back(m, c, 0u) && m.card.log.size() == k, "a failed copy ends the way back at once");
    }
    m.card.fail_at = UINT32_MAX;
    m.card.log.clear();
    st::Checkpoint cut = c;
    cut.parts[1].pop_back();
    check(!put_back(m, cut, 0u) && m.card.log.empty(), "a part of another size is not written at all");
    st::CheckpointStore store(4u, 1u << 20u);
    check(!store.save(cut), "nor kept");
    cut = c;
    cut.parts.pop_back();
    check(!put_back(m, cut, 0u) && !store.save(cut), "a missing part neither");
    cut = c;
    cut.tokens.pop_back();
    check(!store.save(cut), "tokens of another length neither");
}
// ---- the places of a moving state ----
void test_places() {
    for (const st::StatePlaces p : {st::StatePlaces{16u, 0u, 8u, 8u}, st::StatePlaces{16u, 4u, 16u, 8u}, st::StatePlaces{12u, 4u, 8u, 0u}, st::StatePlaces{1u, 1u, 3u, 0u}}) {
        uint32_t place = 0u, tried = 0u, most = 0u;
        bool     ok = true;
        for (uint32_t seat = 0u; seat < p.chats; ++seat) {  // every chat's places start where the last one's ended
            ok = ok && p.place(seat) == place && p.try_place(seat) == tried;
            place += 1u + p.tries_of(seat);
            tried += p.tries_of(seat);
            most = std::max(most, p.tries_of(seat));
        }
        check(ok && p.places() == place && p.try_places() == tried && p.most_tries() == most, "places of " + std::to_string(p.chats) + " chats");
    }
}

}  // namespace

int main(int argc, char** argv) {
    test_layer_list();
    test_repeating();
    test_descriptions(argc > 1 ? argv[1] : ".");
    test_walk_order();
    test_places();
    test_go_back();
    test_copies();
    test_faults();
    std::printf("core_hybrid_state: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
