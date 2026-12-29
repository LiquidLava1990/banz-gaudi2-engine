// Drafter walk over the whole vocabulary (common core), in the form a card chain runs it. Each draft position s
// scores every word w as unary[s][w] + pred[prev] . succ[w] (the guesser's low rank pair term after the word before)
// and takes the best; the walk today scores only the top `width` words of each row (walk_width.hpp).
// The cards split the vocabulary as the vocab parallel head does (vocab_part). Per position each card finds its own
// best word (part_best) and fills one exchange slot: score, word id, the word's pred row. The slots of all cards
// cross the cards (an all-reduce sum of zero padded slots is an all-gather bit for bit: x + 0 is exact), every card
// picks the same winner (pick_slot) and uses its pred row for the next position. The winner is the one the host walk
// over all words picks: best finite score, ties to the lower id (compute_top2_softmax's rule), and the pair dot is
// summed in the host walk's order (pair_dot_ordered), so the sums are equal bit for bit.
// Switch BANZ_DRAFT_FULL_WALK: unset, empty or 0 off (today's walk), 1 on, 2 on with the
// part kernel that takes 128 words across the lanes (wide_card_rows; same words); other text is refused with the reason.
#pragma once

#include "banz/core/drafts/spec_verify.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace banz::core::drafts {

inline constexpr const char* kFullWalkLever = "BANZ_DRAFT_FULL_WALK";
inline constexpr float       kFullWalkNoWord = -1.0f;  // the id of a slot without a word

// False with the reason for a lever text other than unset, empty, 0, 1 or 2.
bool resolve_full_walk(const char* lever_text, bool& on, std::string* err);
bool full_walk_from_env(bool& on, std::string* err);
// The part kernel with the words across the lanes: lever text 2.
bool full_walk_wide(const char* lever_text) noexcept;
bool full_walk_wide_from_env() noexcept;

// Card `card` of `world`: words first .. first + count - 1. V / world each; a remainder goes one each to the first
// cards. Count 0 for world 0 or a card outside the world.
struct VocabPart {
    uint32_t first = 0u;
    uint32_t count = 0u;
};
VocabPart vocab_part(uint32_t vocab, uint32_t world, uint32_t card) noexcept;

// a . b in the order of the host walk's 16 lane dot: 64 FMA partials over blocks of 64 (partial j takes the terms
// j, j + 64, ...), the partials folded (p + p16) + (p32 + p48), then 16 lane FMA over blocks of 16, then the 16 lanes
// folded 8, 4, 2, 1, then any tail one term at a time. The card kernel sums in this order too.
float pair_dot_ordered(const float* a, const float* b, uint32_t n) noexcept;

// The pair tables as card memory holds them: Gaudi 2 FP8_143 (bias 7, largest 240), per word `rank` codes and one
// FP32 scale (largest |x| of the row / 240; 1 for a zero row), token major like PairTables. A drafter needs no exact
// pair term (the verify decides every word); the FP8 form halves the bytes a position reads.
struct Fp8Pairs {
    std::vector<uint8_t> pred, succ;
    std::vector<float>   pred_scale, succ_scale;
    uint32_t             rank  = 0u;
    uint32_t             vocab = 0u;

    bool ready() const noexcept {
        return rank > 0u && vocab > 0u && pred.size() == size_t(vocab) * rank && succ.size() == pred.size() &&
               pred_scale.size() == vocab && succ_scale.size() == vocab;
    }
};

// One FP8_143 code as FP32 (NaN for the codes with exponent 15) and the code of an FP32 value (round half to even,
// clipped to +-240, 0 for NaN and infinities).
float   fp8_143_value(uint8_t c) noexcept;
uint8_t fp8_143_code(float x) noexcept;

// The FP8 form of `t` (round half to even, as f32_to_fp8_143_rhne). False with the reason when `t` is not loaded.
bool quantize_pairs_fp8(const banz::spec::PairTables& t, Fp8Pairs& out, std::string* err);

// FP32 values of one card's exchange slot: score, word id (exact in FP32 below 2^24), pred row of the word.
constexpr uint32_t full_walk_slot_floats(uint32_t rank) noexcept { return 2u + rank; }

// One card's best word of one draft row: `row` holds part.count unary logits (word part.first + i at i), `u` the
// word before's pred row (nullptr: no pair term). Words with a score that is not finite are skipped. Writes `slot`
// (full_walk_slot_floats values): score -inf, id kFullWalkNoWord and a zero row when no word is left.
void part_best(const banz::spec::PairTables& t, VocabPart part, const float* row, const float* u, float* slot) noexcept;

// The FP8 form: pair term succ_scale[w] x (u . the codes of w as FP32, pair_dot_ordered); the slot row is each pred
// code as FP32 times pred_scale[w]. The card kernels compute the same.
void part_best(const Fp8Pairs& t, VocabPart part, const float* row, const float* u, float* slot) noexcept;

// The index of the slot that wins over `world` slots back to back (best score, ties to the lower id), -1 when none
// holds a word.
int32_t pick_slot(const float* slots, uint32_t world, uint32_t rank) noexcept;

// The greedy walks of `anchors.size()` chats over `world` cards, as the card chain runs them: rows[c] is card c's
// logits [chats * steps][part count], chat i's position s at row i * steps + s. A chat's first pair term is after its
// anchor (none when the anchor is not a word); a walk stops at a position without a finite word.
std::vector<std::vector<int32_t>> full_walk_chats(const banz::spec::PairTables& t, uint32_t world,
                                                  std::span<const float* const> rows,
                                                  std::span<const int32_t> anchors, uint32_t steps);
std::vector<std::vector<int32_t>> full_walk_chats(const Fp8Pairs& t, uint32_t world, std::span<const float* const> rows,
                                                  std::span<const int32_t> anchors, uint32_t steps);

// ---- The card chain (walk hook) ----
// The rank the card kernels take (kernels/common/banz_pair_walk.h PW_RANK).
inline constexpr uint32_t kCardWalkRank = 256u;

// The FP8 card order of one row (banz_pair_walk.h pw_load_row_fp8): byte e = 4l + b holds rank index k = 64b + l, so
// one INT32 load gives every lane l its four codes k = l, 64 + l, 128 + l, 192 + l.
constexpr uint32_t fp8_card_k(uint32_t e) noexcept { return 64u * (e % 4u) + e / 4u; }

// The rows of `part` of one FP8 code table (token major, `rank` codes a row) in the FP8 card order, as the boot upload
// writes each card's part. False with the reason for a rank other than kCardWalkRank or a part past the codes' end.
bool fp8_card_rows(const uint8_t* codes, size_t code_count, uint32_t rank, VocabPart part, std::vector<uint8_t>& out,
                   std::string* err);

// The words across the lanes form of one table part (kernel banz_pair_walk_part_wide): blocks of kWideWords words, each
// `rank` rows of kWideWords BF16 values (every FP8 code is exact in BF16). Row r holds rank index wide_card_k(r): the
// order in which the kernel adds the 64 partials of the host walk's dot, so it keeps only the sums still open. Word
// 64h + l of a block sits at element 2l + h, so one FP32 convert gives words 0..63 and 64..127 in lane order.
inline constexpr uint32_t kWideWords = 128u;
constexpr uint32_t wide_card_k(uint32_t r) noexcept {
    const uint32_t leaf = r % 8u, term = r / 8u % 4u, pair = r / 32u;  // 8 partials, their 4 terms, 8 groups of partials
    return 64u * term + 16u * (leaf % 2u) + 32u * (leaf / 2u % 2u) + 8u * (leaf / 4u) + 4u * (pair % 2u) +
           2u * (pair / 2u % 2u) + pair / 4u;
}
// The part's blocks in that order, zeros for words past the part. False with the reason as fp8_card_rows.
bool wide_card_rows(const uint8_t* codes, size_t code_count, uint32_t rank, VocabPart part, std::vector<uint16_t>& out,
                    std::string* err);

// The exchange buffer of position 0 that the host writes with the draft inputs, [chats][world][slot]: slot 0 of a chat
// holds {0, anchor, the anchor's FP8 pred row} and every other slot {0, -1, zeros}; a chat whose anchor is not a word
// has no slot with a word (its first position has no pair term).
void anchor_slots(const Fp8Pairs& t, std::span<const int32_t> anchors, uint32_t world, std::vector<float>& out);

// The best slot of `world` {score, id} pairs `stride` floats apart (best score, ties to the lower id), -1 when none holds
// a word. pick_slot is this with stride full_walk_slot_floats(rank); the host's one read keeps stride 2.
int32_t pick_head(const float* heads, uint32_t world, uint32_t stride) noexcept;

// The drafts from the one read at the end of the chain: heads[s][chat][card] = {score, id} of position s's exchange
// buffer; a chat's walk stops at the first position without a word.
std::vector<std::vector<int32_t>> drafts_from_heads(std::span<const float> heads, uint32_t steps, uint32_t chats,
                                                    uint32_t world);

// What the card chain does per draft, counted: exchanges (one a position), bytes each card sends and receives a
// position, and the bytes of the host's one read.
struct CardWalkCounts {
    uint32_t exchanges      = 0u;
    uint64_t exchange_bytes = 0u;  // one exchange buffer: chats x world x slot floats x 4
    uint64_t read_bytes     = 0u;  // the heads of every position: steps x chats x world x 8
};
CardWalkCounts card_walk_counts(uint32_t world, uint32_t chats, uint32_t steps, uint32_t rank) noexcept;

// The card chain on the host, as the cards run it, for the proof against full_walk_chats and the recorded calls:
// position 0's buffer from anchor_slots; per position every card's part kernel and slot kernel (part_best into its
// own slot of its [chats][world][slot] buffer, zeros elsewhere), then the exchange as the core exchange's rank order
// FP32 sum (((b0 + b1) + b2) + ...) of the cards' buffers, which zeros make an all-gather bit for bit; the next
// position picks its word before from the summed buffer (pick_slot). At the end the heads of every position's buffer
// are read once (drafts_from_heads). rows as full_walk_chats.
std::vector<std::vector<int32_t>> card_walk_host(const Fp8Pairs& t, uint32_t world, std::span<const float* const> rows,
                                                 std::span<const int32_t> anchors, uint32_t steps);

// One card's launches of the chain (kernels banz_pair_walk_part_fp8 and banz_pair_walk_slot_fp8). The draft graph's
// logits [rows][part] hold chat c's position s at row c x kCardWalkRowsPerChat + s.
inline constexpr uint32_t kCardWalkRowsPerChat = 5u;   // the drafter's rows a chat (anchor plus 4 noise ids)
inline constexpr uint32_t kCardWalkMaxChats    = 4u;   // chats a launch unless kWalkChatsEnv says another limit
inline constexpr uint32_t kCardWalkChatsCap    = 16u;  // the largest limit
inline constexpr uint32_t kCardWalkBoxes       = 24u;  // TPC engines a card
// The most chats of one draft launch whose walk runs on the cards; launches of more chats keep the host walk. Switch
// BANZ_CORE_WALK_CHATS: 1 to 16, unset is kCardWalkMaxChats; its values may take turns in one start (BANZ_CORE_AB).
inline constexpr const char* kWalkChatsEnv = "BANZ_CORE_WALK_CHATS";
// False for any text but a number from 1 to kCardWalkChatsCap.
bool parse_walk_chats(const std::string& text, uint32_t& out);
// The switch's own text: false with the reason when it is set to something else (the start stops there).
bool walk_chats_ok(std::string* err);
// The limit now, and the largest limit of this start: what the card buffers are made for.
uint32_t walk_chats() noexcept;
uint32_t walk_chats_room() noexcept;

struct CardWalkShape {
    uint32_t vocab = 0u, world = 0u, card = 0u, chats = 0u, rows = 0u, steps = 0u;
    uint32_t max_chats = kCardWalkMaxChats;
};
// False with the reason unless 1 to 8 cards, the card inside, 1 to max_chats chats (at most kCardWalkChatsCap), 1 to 5
// positions and rows for every chat's positions.
bool card_walk_shape_ok(const CardWalkShape& s, std::string* err);
// Bytes of the card's buffers: codes of one table part (rank bytes a word), its scales, one exchange buffer
// [chats][world][slot] FP32, the succ codes in the words across the lanes form, the boxes' {score, id} [chats][boxes][2] FP32.
struct CardWalkBytes {
    uint64_t codes = 0u, scales = 0u, exchange = 0u, boxes = 0u, wide_codes = 0u;
};
CardWalkBytes card_walk_bytes(const CardWalkShape& s) noexcept;
// SRFs in the kernels' order: part {step, rows a chat, part first, boxes}, slot {card, part first, boxes}.
std::array<uint32_t, 4> card_walk_part_srfs(const CardWalkShape& s, uint32_t step) noexcept;
std::array<uint32_t, 3> card_walk_slot_srfs(const CardWalkShape& s) noexcept;

}  // namespace banz::core::drafts
