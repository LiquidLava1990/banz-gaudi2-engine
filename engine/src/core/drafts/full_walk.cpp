// Drafter walk over the whole vocabulary (full_walk.hpp): the switch, the vocabulary parts, the ordered pair dot, the
// FP8 tables, one card's best word, the slot pick and the chats' walks as the card chain runs them, for the exact
// (FP32 from BF16) and the FP8 tables through one table view each.
#include "banz/core/drafts/full_walk.hpp"

#include "banz/core/ab_switch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace banz::core::drafts {
namespace {

constexpr uint32_t kLanes = 16u;  // one AVX-512 register of FP32
constexpr uint32_t kBlock = 64u;  // the host dot's 4 registers a pass
constexpr float    kFp8Max = 240.0f;

bool fail(std::string* err, std::string text) {
    if (err != nullptr) *err = std::move(text);
    return false;
}

// The 16 lanes folded as the AVX-512 reduce does: halves 8, then 4, then lanes (0 + 2) and (1 + 3), then the two.
float fold16(const std::array<float, kLanes>& t) noexcept {
    std::array<float, 8> h{};
    for (uint32_t l = 0u; l < 8u; ++l) h[l] = t[l] + t[l + 8u];
    std::array<float, 4> q{};
    for (uint32_t l = 0u; l < 4u; ++l) q[l] = h[l] + h[l + 4u];
    return (q[0] + q[2]) + (q[1] + q[3]);
}


// FP32 of every FP8_143 code (NaN codes as 0: the encoder never writes them).
const std::array<float, 256>& fp8_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (uint32_t c = 0u; c < 256u; ++c) {
            const float v = fp8_143_value(uint8_t(c));
            t[c]          = std::isfinite(v) ? v : 0.0f;
        }
        return t;
    }();
    return table;
}

// The exact tables: pair = u . succ[w]; the slot row is pred[w].
struct ExactView {
    const banz::spec::PairTables& t;
    uint32_t rank() const noexcept { return t.rank; }
    uint32_t vocab() const noexcept { return t.vocab; }
    bool     ready() const noexcept { return t.ready(); }
    float    pair(uint32_t w, const float* u) const noexcept {
        return pair_dot_ordered(u, t.succ + size_t(w) * t.rank, t.rank);
    }
    void pred_row(uint32_t w, float* out) const noexcept { std::memcpy(out, t.pred + size_t(w) * t.rank, t.rank * 4u); }
};

// The FP8 tables: pair = succ_scale[w] x (u . codes of w as FP32); the slot row is each pred code x pred_scale[w].
struct Fp8View {
    const Fp8Pairs& t;
    uint32_t rank() const noexcept { return t.rank; }
    uint32_t vocab() const noexcept { return t.vocab; }
    bool     ready() const noexcept { return t.ready(); }
    float    pair(uint32_t w, const float* u) const noexcept {
        thread_local std::vector<float> row;
        row.resize(t.rank);
        const auto& lut = fp8_table();
        for (uint32_t k = 0u; k < t.rank; ++k) row[k] = lut[t.succ[size_t(w) * t.rank + k]];
        return pair_dot_ordered(u, row.data(), t.rank) * t.succ_scale[w];
    }
    void pred_row(uint32_t w, float* out) const noexcept {
        const auto& lut = fp8_table();
        for (uint32_t k = 0u; k < t.rank; ++k) out[k] = lut[t.pred[size_t(w) * t.rank + k]] * t.pred_scale[w];
    }
};

template <typename View>
void part_best_view(const View& v, VocabPart part, const float* row, const float* u, float* slot) noexcept {
    float   best = -std::numeric_limits<float>::infinity();
    int64_t id   = -1;
    for (uint32_t i = 0u; row != nullptr && i < part.count; ++i) {
        if (!std::isfinite(row[i]) || part.first + i >= v.vocab()) continue;  // a non finite logit: no finite score
        const float z = row[i] + (u != nullptr ? v.pair(part.first + i, u) : 0.0f);
        if (!std::isfinite(z)) continue;
        if (id < 0 || z > best) best = z, id = int64_t(part.first) + i;  // ascending ids: a tie keeps the lower
    }
    slot[0] = best;
    slot[1] = id < 0 ? kFullWalkNoWord : float(id);
    if (id < 0) {
        std::memset(slot + 2, 0, size_t(v.rank()) * 4u);
    } else {
        v.pred_row(uint32_t(id), slot + 2);
    }
}

template <typename View>
std::vector<std::vector<int32_t>> walk_view(const View& v, uint32_t world, std::span<const float* const> rows,
                                            std::span<const int32_t> anchors, uint32_t steps) {
    std::vector<std::vector<int32_t>> out(anchors.size());
    if (!v.ready() || world == 0u || rows.size() < world) return out;
    const uint32_t     stride = full_walk_slot_floats(v.rank());
    std::vector<float> slots(size_t(world) * stride), u(v.rank());
    for (size_t chat = 0u; chat < anchors.size(); ++chat) {
        const bool has = anchors[chat] >= 0 && uint32_t(anchors[chat]) < v.vocab();
        if (has) v.pred_row(uint32_t(anchors[chat]), u.data());
        const float* prev = has ? u.data() : nullptr;
        for (uint32_t s = 0u; s < steps; ++s) {
            const size_t at = chat * steps + s;
            for (uint32_t c = 0u; c < world; ++c) {
                const VocabPart part = vocab_part(v.vocab(), world, c);
                part_best_view(v, part, rows[c] + at * part.count, prev, slots.data() + size_t(c) * stride);
            }
            const int32_t win = pick_slot(slots.data(), world, v.rank());
            if (win < 0) break;
            const float* w = slots.data() + size_t(win) * stride;
            out[chat].push_back(int32_t(w[1]));
            std::memcpy(u.data(), w + 2, size_t(v.rank()) * 4u);
            prev = u.data();
        }
    }
    return out;
}

// One table's rows as FP8 codes with a scale a row (largest |x| / 240, 1 for a zero row).
void quantize_rows(const float* src, uint32_t vocab, uint32_t rank, std::vector<uint8_t>& codes,
                   std::vector<float>& scales) {
    codes.resize(size_t(vocab) * rank);
    scales.resize(vocab);
    for (uint32_t w = 0u; w < vocab; ++w) {
        const float* row  = src + size_t(w) * rank;
        float        peak = 0.0f;
        for (uint32_t k = 0u; k < rank; ++k) peak = std::max(peak, std::fabs(row[k]));
        scales[w] = peak > 0.0f ? peak / kFp8Max : 1.0f;
        for (uint32_t k = 0u; k < rank; ++k) {
            codes[size_t(w) * rank + k] = fp8_143_code(row[k] / scales[w]);
        }
    }
}

// One position of the card chain on every card: card c's buffer [chats][world][slot] holds zeros but its own slot,
// which its part kernel and slot kernel fill (part_best after the winner of `prev`; a chat stopped at an earlier
// position writes {-inf, -1, zeros}).
void card_walk_position(const Fp8Pairs& t, uint32_t world, std::span<const float* const> rows, uint32_t chats,
                        uint32_t steps, uint32_t s, const std::vector<float>& prev,
                        std::vector<std::vector<float>>& card) {
    const uint32_t stride = full_walk_slot_floats(t.rank);
    for (uint32_t c = 0u; c < world; ++c) {
        const VocabPart part = vocab_part(t.vocab, world, c);
        std::fill(card[c].begin(), card[c].end(), 0.0f);
        for (uint32_t chat = 0u; chat < chats; ++chat) {
            const float*  slots = prev.data() + size_t(chat) * world * stride;
            const int32_t win   = pick_slot(slots, world, t.rank);
            float*        mine  = card[c].data() + (size_t(chat) * world + c) * stride;
            if (s > 0u && win < 0) {
                mine[0] = -std::numeric_limits<float>::infinity(), mine[1] = kFullWalkNoWord;
                continue;
            }
            const float* u = win < 0 ? nullptr : slots + size_t(win) * stride + 2u;
            part_best(t, part, rows[c] + (size_t(chat) * steps + s) * part.count, u, mine);
        }
    }
}

ab::Live<uint32_t> g_walk_chats_turns{kWalkChatsEnv, parse_walk_chats};

// The switch, read once a process; a text walk_chats_ok refuses counts as unset.
uint32_t own_walk_chats() noexcept {
    static const uint32_t own = [] {
        const char* text = std::getenv(kWalkChatsEnv);
        uint32_t    n    = kCardWalkMaxChats;
        return text != nullptr && parse_walk_chats(text, n) ? n : kCardWalkMaxChats;
    }();
    return own;
}

}  // namespace

bool full_walk_wide(const char* lever_text) noexcept { return lever_text != nullptr && std::strcmp(lever_text, "2") == 0; }

bool full_walk_wide_from_env() noexcept { return full_walk_wide(std::getenv(kFullWalkLever)); }

bool resolve_full_walk(const char* lever_text, bool& on, std::string* err) {
    on = false;
    if (lever_text == nullptr || lever_text[0] == '\0' || std::strcmp(lever_text, "0") == 0) return true;
    if (std::strcmp(lever_text, "1") == 0 || full_walk_wide(lever_text)) return (on = true);
    return fail(err, std::string(kFullWalkLever) + "=" + lever_text + " is none of 0, 1, 2");
}

bool full_walk_from_env(bool& on, std::string* err) { return resolve_full_walk(std::getenv(kFullWalkLever), on, err); }

VocabPart vocab_part(uint32_t vocab, uint32_t world, uint32_t card) noexcept {
    if (world == 0u || card >= world) return VocabPart{};
    const uint32_t base = vocab / world, rest = vocab % world;
    return VocabPart{card * base + (card < rest ? card : rest), base + (card < rest ? 1u : 0u)};
}

float pair_dot_ordered(const float* a, const float* b, uint32_t n) noexcept {
    std::array<float, kBlock> p{};
    uint32_t                  i = 0u;
    for (; i + kBlock <= n; i += kBlock) {
        for (uint32_t j = 0u; j < kBlock; ++j) p[j] = std::fma(a[i + j], b[i + j], p[j]);
    }
    std::array<float, kLanes> t{};
    for (uint32_t l = 0u; l < kLanes; ++l) t[l] = (p[l] + p[l + 16u]) + (p[l + 32u] + p[l + 48u]);
    for (; i + kLanes <= n; i += kLanes) {
        for (uint32_t l = 0u; l < kLanes; ++l) t[l] = std::fma(a[i + l], b[i + l], t[l]);
    }
    float sum = fold16(t);
    for (; i < n; ++i) sum = std::fma(a[i], b[i], sum);
    return sum;
}

float fp8_143_value(uint8_t c) noexcept {
    const uint32_t e = (c >> 3u) & 0xFu, m = c & 0x7u;
    if (e == 15u) return std::numeric_limits<float>::quiet_NaN();
    const float mag = e == 0u ? std::ldexp(float(m), -9) : std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return (c & 0x80u) != 0u ? -mag : mag;
}

uint8_t fp8_143_code(float x) noexcept {
    if (!std::isfinite(x)) return 0u;
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const float   ax   = std::min(std::fabs(x), kFp8Max);
    int           e    = 0;
    std::frexp(ax, &e);  // ax = f x 2^e, f in [0.5, 1): the FP8 exponent is e - 1
    long q = 0;
    if (ax == 0.0f || e - 1 < -6) {
        q = std::lrint(std::ldexp(ax, 9));  // subnormal steps of 2^-9; 8 is the smallest normal's code
    } else {
        q = long(e - 1 + 7) * 8 + std::lrint((std::ldexp(ax, -(e - 1)) - 1.0f) * 8.0f);  // a carry steps the exponent
    }
    return uint8_t(sign | uint8_t(std::min(q, 0x77L)));
}

bool quantize_pairs_fp8(const banz::spec::PairTables& t, Fp8Pairs& out, std::string* err) {
    out = Fp8Pairs{};
    if (!t.ready()) return fail(err, "full walk FP8: the pair tables are not loaded");
    quantize_rows(t.pred, t.vocab, t.rank, out.pred, out.pred_scale);
    quantize_rows(t.succ, t.vocab, t.rank, out.succ, out.succ_scale);
    out.rank  = t.rank;
    out.vocab = t.vocab;
    return true;
}

void part_best(const banz::spec::PairTables& t, VocabPart part, const float* row, const float* u, float* slot) noexcept {
    part_best_view(ExactView{t}, part, row, u, slot);
}

void part_best(const Fp8Pairs& t, VocabPart part, const float* row, const float* u, float* slot) noexcept {
    part_best_view(Fp8View{t}, part, row, u, slot);
}

int32_t pick_head(const float* heads, uint32_t world, uint32_t stride) noexcept {
    int32_t win = -1;
    for (uint32_t c = 0u; heads != nullptr && c < world; ++c) {
        const float* s = heads + size_t(c) * stride;
        if (s[1] < 0.0f || !std::isfinite(s[0])) continue;
        const float* w = win < 0 ? nullptr : heads + size_t(win) * stride;
        if (w == nullptr || s[0] > w[0] || (s[0] == w[0] && s[1] < w[1])) win = int32_t(c);
    }
    return win;
}

int32_t pick_slot(const float* slots, uint32_t world, uint32_t rank) noexcept {
    return pick_head(slots, world, full_walk_slot_floats(rank));
}

namespace {
// The card kernels take rank kCardWalkRank and a part inside the table.
bool card_part_ok(const uint8_t* codes, size_t code_count, uint32_t rank, VocabPart part, std::string* err) {
    if (rank != kCardWalkRank) {
        return fail(err, "full walk card rows: rank " + std::to_string(rank) + ", the card kernels take 256");
    }
    if (codes == nullptr || (size_t(part.first) + part.count) * rank > code_count) {
        return fail(err, "full walk card rows: words " + std::to_string(part.first) + " + " + std::to_string(part.count) +
                             " pass the table's " + std::to_string(code_count / rank) + " words");
    }
    return true;
}
}  // namespace

bool fp8_card_rows(const uint8_t* codes, size_t code_count, uint32_t rank, VocabPart part, std::vector<uint8_t>& out,
                   std::string* err) {
    out.clear();
    if (!card_part_ok(codes, code_count, rank, part, err)) return false;
    out.resize(size_t(part.count) * rank);
    for (uint32_t w = 0u; w < part.count; ++w) {
        const uint8_t* src = codes + size_t(part.first + w) * rank;
        uint8_t*       dst = out.data() + size_t(w) * rank;
        for (uint32_t e = 0u; e < rank; ++e) dst[e] = src[fp8_card_k(e)];
    }
    return true;
}

bool wide_card_rows(const uint8_t* codes, size_t code_count, uint32_t rank, VocabPart part, std::vector<uint16_t>& out,
                    std::string* err) {
    out.clear();
    if (!card_part_ok(codes, code_count, rank, part, err)) return false;
    std::array<uint16_t, 256> bf16{};
    for (uint32_t c = 0u; c < 256u; ++c) bf16[c] = uint16_t(std::bit_cast<uint32_t>(fp8_143_value(uint8_t(c))) >> 16);
    out.assign(size_t((part.count + kWideWords - 1u) / kWideWords) * rank * kWideWords, 0u);
    for (uint32_t w = 0u; w < part.count; ++w) {
        const uint8_t* src = codes + size_t(part.first + w) * rank;
        const uint32_t in  = w % kWideWords;
        uint16_t*      dst = out.data() + size_t(w / kWideWords) * rank * kWideWords + 2u * (in % 64u) + in / 64u;
        for (uint32_t r = 0u; r < rank; ++r) dst[size_t(r) * kWideWords] = bf16[src[wide_card_k(r)]];
    }
    return true;
}

void anchor_slots(const Fp8Pairs& t, std::span<const int32_t> anchors, uint32_t world, std::vector<float>& out) {
    const uint32_t stride = full_walk_slot_floats(t.rank);
    out.assign(anchors.size() * world * stride, 0.0f);
    for (size_t chat = 0u; chat < anchors.size(); ++chat) {
        float* chat_slots = out.data() + chat * world * stride;
        for (uint32_t c = 0u; c < world; ++c) chat_slots[size_t(c) * stride + 1u] = kFullWalkNoWord;
        const bool has = t.ready() && world > 0u && anchors[chat] >= 0 && uint32_t(anchors[chat]) < t.vocab;
        if (!has) continue;
        chat_slots[1] = float(anchors[chat]);
        Fp8View{t}.pred_row(uint32_t(anchors[chat]), chat_slots + 2);
    }
}

std::vector<std::vector<int32_t>> drafts_from_heads(std::span<const float> heads, uint32_t steps, uint32_t chats,
                                                    uint32_t world) {
    std::vector<std::vector<int32_t>> out(chats);
    if (heads.size() < size_t(steps) * chats * world * 2u) return out;
    for (uint32_t chat = 0u; chat < chats; ++chat) {
        for (uint32_t s = 0u; s < steps; ++s) {
            const float*  at  = heads.data() + (size_t(s) * chats + chat) * world * 2u;
            const int32_t win = pick_head(at, world, 2u);
            if (win < 0) break;
            out[chat].push_back(int32_t(at[size_t(win) * 2u + 1u]));
        }
    }
    return out;
}

CardWalkCounts card_walk_counts(uint32_t world, uint32_t chats, uint32_t steps, uint32_t rank) noexcept {
    CardWalkCounts n;
    n.exchanges      = steps;
    n.exchange_bytes = uint64_t(chats) * world * full_walk_slot_floats(rank) * 4u;
    n.read_bytes     = uint64_t(steps) * chats * world * 8u;
    return n;
}

bool parse_walk_chats(const std::string& text, uint32_t& out) {
    uint32_t n = 0u;
    return ab::parse_u32(text, n) && n >= 1u && n <= kCardWalkChatsCap && ((out = n), true);
}

bool walk_chats_ok(std::string* err) {
    const char* text = std::getenv(kWalkChatsEnv);
    uint32_t    n    = 0u;
    return text == nullptr || parse_walk_chats(text, n) ||
           fail(err, std::string(kWalkChatsEnv) + "=" + text + " is not a number from 1 to " +
                         std::to_string(kCardWalkChatsCap));
}

uint32_t walk_chats() noexcept { return g_walk_chats_turns.pick(own_walk_chats()); }

uint32_t walk_chats_room() noexcept {
    uint32_t room = kCardWalkChatsCap;
    while (room > 1u && !g_walk_chats_turns.any(own_walk_chats(), [room](uint32_t n) { return n >= room; })) --room;
    return room;
}

bool card_walk_shape_ok(const CardWalkShape& s, std::string* err) {
    const std::string at = "full walk on the cards: ";
    if (s.world == 0u || s.world > 8u || s.card >= s.world || s.vocab < s.world) {
        return fail(err, at + "card " + std::to_string(s.card) + " of " + std::to_string(s.world) + " (1 to 8 cards)");
    }
    if (s.max_chats > kCardWalkChatsCap || s.chats == 0u || s.chats > s.max_chats) {
        return fail(err, at + std::to_string(s.chats) + " chats at the limit " + std::to_string(s.max_chats) + " (1 to " +
                             std::to_string(kCardWalkChatsCap) + ")");
    }
    if (s.steps == 0u || s.steps > kCardWalkRowsPerChat || uint64_t(s.rows) < uint64_t(s.chats) * kCardWalkRowsPerChat) {
        return fail(err, at + std::to_string(s.steps) + " positions in " + std::to_string(s.rows) + " rows for " +
                             std::to_string(s.chats) + " chats (5 rows a chat, 1 to 5 positions)");
    }
    return true;
}

CardWalkBytes card_walk_bytes(const CardWalkShape& s) noexcept {
    const VocabPart p = vocab_part(s.vocab, s.world, s.card);
    CardWalkBytes   b;
    b.codes    = uint64_t(p.count) * kCardWalkRank;
    b.scales   = uint64_t(p.count) * 4u;
    b.exchange = uint64_t(s.chats) * s.world * full_walk_slot_floats(kCardWalkRank) * 4u;
    b.boxes    = uint64_t(s.chats) * kCardWalkBoxes * 2u * 4u;
    b.wide_codes = uint64_t((p.count + kWideWords - 1u) / kWideWords) * kWideWords * kCardWalkRank * 2u;
    return b;
}

std::array<uint32_t, 4> card_walk_part_srfs(const CardWalkShape& s, uint32_t step) noexcept {
    return {step, kCardWalkRowsPerChat, vocab_part(s.vocab, s.world, s.card).first, kCardWalkBoxes};
}

std::array<uint32_t, 3> card_walk_slot_srfs(const CardWalkShape& s) noexcept {
    return {s.card, vocab_part(s.vocab, s.world, s.card).first, kCardWalkBoxes};
}

std::vector<std::vector<int32_t>> card_walk_host(const Fp8Pairs& t, uint32_t world, std::span<const float* const> rows,
                                                 std::span<const int32_t> anchors, uint32_t steps) {
    const uint32_t chats = uint32_t(anchors.size());
    if (!t.ready() || world == 0u || rows.size() < world) return std::vector<std::vector<int32_t>>(chats);
    const uint32_t     stride = full_walk_slot_floats(t.rank);
    const size_t       floats = size_t(chats) * world * stride;
    std::vector<float> prev, heads(size_t(steps) * chats * world * 2u, 0.0f), sum(floats);
    std::vector<std::vector<float>> card(world, std::vector<float>(floats));
    anchor_slots(t, anchors, world, prev);
    for (uint32_t s = 0u; s < steps; ++s) {
        card_walk_position(t, world, rows, chats, steps, s, prev, card);
        std::fill(sum.begin(), sum.end(), 0.0f);
        for (uint32_t c = 0u; c < world; ++c) {  // the exchange: rank order FP32 sum
            for (size_t i = 0u; i < floats; ++i) sum[i] = c == 0u ? card[c][i] : sum[i] + card[c][i];
        }
        for (size_t slot = 0u; slot < size_t(chats) * world; ++slot) {
            std::memcpy(&heads[size_t(s) * chats * world * 2u + slot * 2u], &sum[slot * stride], 8u);
        }
        prev.swap(sum);
    }
    return drafts_from_heads(heads, steps, chats, world);
}

std::vector<std::vector<int32_t>> full_walk_chats(const banz::spec::PairTables& t, uint32_t world,
                                                  std::span<const float* const> rows,
                                                  std::span<const int32_t> anchors, uint32_t steps) {
    return walk_view(ExactView{t}, world, rows, anchors, steps);
}

std::vector<std::vector<int32_t>> full_walk_chats(const Fp8Pairs& t, uint32_t world, std::span<const float* const> rows,
                                                  std::span<const int32_t> anchors, uint32_t steps) {
    return walk_view(Fp8View{t}, world, rows, anchors, steps);
}

}  // namespace banz::core::drafts
