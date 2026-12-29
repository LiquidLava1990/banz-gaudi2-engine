// SPDX-License-Identifier: Apache-2.0
// CTest test_core_decoder_chain: a row decoder's step as core step list chains with the card to card sums inside, held
// bit for bit against the same step launched one by one. The chains are compiled by the engine's own compiler; the
// made up card runs the ops of a launched chain in order over simulated memory and sums over the ranks at each sum op.
// 1, 2 and 4 ranks, prompt pieces, decode rows, a mixed step, sums split over ring slots and chains, both wait orders, a
// rank without chains (all launch one by one), a failing launch. The model and rig are test_core_decoder.cpp's.
#define main test_core_decoder_main
#include "test_core_decoder.cpp"
#undef main

#include "decoder_chain_card.hpp"

#include "banz/core/decoder/decoder_crew.hpp"
#include "banz/core/decoder/decoder_joins.hpp"

namespace {

constexpr uint32_t kContext = 256u, kSlots = 8u, kStepRows = 48u;

struct Ranks {
    Setup                                   how;
    banz::RankOrderReduce                   reduce;
    std::vector<std::unique_ptr<Rig>>       rigs;
    std::vector<std::unique_ptr<ChainCard>> cards;
    dec::DecoderCrew                        crew;

    Ranks(const Shape& m, const Setup& h) : how(h), reduce(h.world), rigs(h.world), cards(h.world) {
        const MemorySource w(m);
        std::string        err;
        const auto         open = [&](uint32_t r, dec::CrewRank& out, std::string* e) {
            dec::RankOptions o;
            o.world = how.world, o.rank = r, o.context = kContext, o.slots = kSlots, o.max_rows = kStepRows;
            rigs[r] = std::make_unique<Rig>();
            if (!rigs[r]->start(spec_text(m), w, o, *e)) return false;
            cards[r] = std::make_unique<ChainCard>(*rigs[r], reduce, how, r);
            if (how.mode != sc::StepListMode::kOff) rigs[r]->rank.set_chain(cards[r]->link());
            out.model = &rigs[r]->rank;
            out.port  = &rigs[r]->port;
            out.free_bytes = [this, r] { return rigs[r]->room.free_bytes(); };
            if (how.world == 1u) return true;
            out.sum = [this, r](uint64_t va, uint64_t values, std::string* why) {
                return reduce.all_reduce(r, const_cast<uint8_t*>(rigs[r]->hbm.at(va, values * 2u)), values * 2u,
                                         banz::ReduceDtype::Bf16, why);
            };
            return true;
        };
        check(crew.start(how.world, open, [this] { reduce.abort(); }, &err), "crew: " + err);
    }
};

struct Step {
    std::vector<dec::StepRow> rows;
    uint32_t                  logit_rows = 0u;
};

// A whole prompt, a second chat's beside a decode row, then decode rows of both, twice at one size. `n`: rows of a prompt.
std::vector<Step> script(uint32_t vocab, uint32_t n = 40u) {
    const auto a = text_of(60u, 7u, vocab), b = text_of(60u, 8u, vocab);
    std::vector<Step> s;
    s.push_back({rows_of(a, 0u, n, 0), 1u});
    Step mixed{rows_of(a, n, n + 1u, 0), 1u};
    for (const dec::StepRow& r : rows_of(b, 0u, n, 1)) mixed.rows.push_back(r);
    s.push_back(mixed);
    for (uint32_t i = 0u; i < 4u; ++i) {
        Step both{rows_of(a, n + 1u + i, n + 2u + i, 0), 2u};
        both.rows.push_back(rows_of(b, n + i, n + 1u + i, 1).front());
        s.push_back(both);
    }
    return s;
}

using Logits = std::vector<std::vector<float>>;

std::vector<Logits> play(Ranks& r, const std::vector<Step>& steps, const std::string& tag) {
    std::vector<Logits> out;
    for (const Step& s : steps) {
        std::string err;
        out.emplace_back();
        const bool ok = r.crew.step(s.rows, s.logit_rows, out.back(), &err);
        check(ok, tag + ": " + err);
    }
    return out;
}

void same_as_singles(const Shape& m, const Setup& how, const std::vector<Logits>& want, const std::string& tag) {
    Ranks       r(m, how);
    const auto  steps = script(m.vocab);
    const auto  got   = play(r, steps, tag);
    check(got == want, tag + ": every logit equals the step launched one by one");
    const dec::StepChains* c = r.rigs[0]->rank.last_chains();
    check(c != nullptr && c->launches() > 0u && c->sums() == (how.world > 1u ? 2u * m.theta.size() : 0u),
          tag + ": the last step ran as chains, two sums a layer");
    check(r.cards[0]->waits == steps.size(), tag + ": one host wait a step");
    check(r.cards[0]->ordered, tag + ": every op of a chain waits for the one before it");
    check(r.cards[0]->log.committed == r.cards[0]->log.prepared, tag + ": every staged sum is committed");
    if (c == nullptr) return;
    std::printf("[INFO] %s: a decode step is %u launches and %u sums in %u submits; %u submits in %zu steps\n",
                tag.c_str(), c->launches(), c->sums(), c->chains(), r.cards[0]->launches, steps.size());
}

void one_rank_without(const Shape& m, uint32_t world, const std::vector<Logits>& want) {
    Ranks r(m, {world, sc::StepListMode::kBarrier, static_cast<int>(world / 2u)});
    check(play(r, script(m.vocab), "no arena on one rank") == want, "a rank without chains: all launch one by one, same logits");
    for (const auto& c : r.cards) check(c->launches == 0u, "no rank launched a chain");
}

void failing_launch(const Shape& m, uint32_t world) {
    Ranks       r(m, {world, sc::StepListMode::kBarrier});
    const auto  steps = script(m.vocab);
    Logits      logits;
    std::string err;
    check(r.crew.step(steps[0].rows, 1u, logits, &err), "a good step first: " + err);
    r.cards[1]->fail_next = true;
    check(!r.crew.step(steps[1].rows, 1u, logits, &err) && err.find("launch refused") != std::string::npos,
          "a refused launch fails the step on every rank: " + err);
    check(r.cards[1]->log.aborted == 1u, "and aborts the collective");
}

// Chains of a model of 52 layers: what a submit holds at that depth. A ring slot takes four rows here, as it does for a
// width of 6,656 at 64 KiB, so 8 and 16 rows split a sum in 2 and 4.
void full_depth(Shape m, uint32_t world) {
    m.theta.assign(52u, 500000.0);
    for (size_t l = 3u; l < m.theta.size(); l += 4u) m.theta[l] = 0.0;
    Ranks      one(m, {world}), r(m, {world, sc::StepListMode::kBarrier, -1, 4u * m.hidden * 2u});
    const auto text = text_of(16u, 3u, m.vocab);
    size_t     before = 0u;
    for (const uint32_t rows : {1u, 8u, 16u}) {
        const std::string tag = std::to_string(world) + " cards, 52 layers, " + std::to_string(rows) + " rows";
        const Step        step{rows_of(text, 0u, rows, 0), 1u};
        const auto        want = play(one, {step}, tag), got = play(r, {step}, tag);
        const auto*       c    = r.rigs[0]->rank.last_chains();
        const uint32_t    parts = rows <= 4u ? 1u : rows / 4u;
        check(got == want && c != nullptr && c->sums() == (world > 1u ? 104u * parts : 0u), tag + ": same logits, every sum inside");
        check(r.cards[0]->ordered, tag + ": every op of a chain waits for the one before it");
        if (c == nullptr) return;
        const size_t used = r.cards[0]->arena->used_bytes();
        std::printf("[INFO] %s: %u launches, %u sums, %u submits, %.2f MiB of images\n", tag.c_str(), c->launches(),
                    c->sums(), c->chains(), double(used - before) / (1u << 20u));
        before = used;
    }
}

// A pool that holds the images of some step sizes, not of all: a size that finds no room takes that of the sizes before
// it, on every rank, and every step still runs as chains. A size no pool of this card can hold runs launch by launch.
void small_pool(Shape m, uint32_t world) {
    m.theta.assign(24u, 500000.0);
    const auto        text  = text_of(16u, 3u, m.vocab);
    const std::string at    = std::to_string(world) + " cards, small pool: ";
    std::vector<Step> script;
    for (const uint32_t rows : {8u, 16u, 8u, 8u}) script.push_back({rows_of(text, 0u, rows, 0), 1u});
    Ranks      one(m, {world}), all(m, {world, sc::StepListMode::kBarrier});
    const auto want = play(one, script, at + "one by one");
    play(all, {script[0], script[1]}, at + "no bound");
    const size_t need = all.cards[0]->arena->capacity_bytes();
    Ranks        r(m, {world, sc::StepListMode::kBarrier, -1, 65536u, 0u, need - 1u});
    for (size_t i = 0u; i < script.size(); ++i) {
        const auto got = play(r, {script[i]}, at + "step " + std::to_string(i));
        check(got.front() == want[i], at + "same logits at step " + std::to_string(i));
        check(r.rigs[0]->rank.last_chains() != nullptr, at + "chains at step " + std::to_string(i));
        for (const auto& c : r.cards) check(c->arena->capacity_bytes() < need, at + "the pool's bound holds");
    }
    Ranks none(m, {world, sc::StepListMode::kBarrier, -1, 65536u, 0u, 4u << 20u});
    check(play(none, script, at + "no size fits") == want, at + "a pool too small for a size: same logits");
    check(none.rigs[0]->rank.last_chains() == nullptr, at + "and that size runs launch by launch");
}

// The images of one step of `rows` rows, and its logits.
struct Images {
    double              mib = 0.0;
    uint32_t            chains = 0u, launches = 0u;
    std::vector<Logits> logits;
};
Images images_of(const Shape& m, uint32_t world, uint32_t rows, const std::string& tag) {
    Ranks      r(m, {world, sc::StepListMode::kBarrier});
    const auto text = text_of(rows, 3u, m.vocab);
    Images     out;
    out.logits    = play(r, {{rows_of(text, 0u, rows, 0), 1u}, {rows_of(text, 0u, rows, 1), 1u}}, tag);
    const auto* c = r.rigs[0]->rank.last_chains();
    check(c != nullptr && r.cards[0]->ordered, tag + ": runs as chains, every op after the one before it");
    if (c != nullptr) out.chains = c->chains(), out.launches = c->launches();
    out.mib = double(r.cards[0]->arena->used_bytes()) / (1u << 20u);
    return out;
}

// BANZ_CHAIN_DELTA_COMPACTION: the same launches in far smaller images, cut into submits of 640; a step with sums in it
// keeps its whole packets.
void small_images(Shape m, uint32_t world) {
    m.theta.assign(52u, 500000.0);
    const std::string tag = std::to_string(world) + " cards, small images";
    const Images      whole = images_of(m, world, 4u, tag + " off");
    setenv("BANZ_CHAIN_DELTA_COMPACTION", "1", 1);
    const Images small = images_of(m, world, 4u, tag + " on");
    unsetenv("BANZ_CHAIN_DELTA_COMPACTION");
    std::printf("[INFO] %s: %u launches, %.2f MiB in %u chains, small %.2f MiB in %u chains\n", tag.c_str(),
                whole.launches, whole.mib, whole.chains, small.mib, small.chains);
    check(whole.logits == small.logits && whole.launches == small.launches, tag + ": same launches and logits");
    if (world > 1u) return check(whole.mib == small.mib && whole.chains == small.chains, tag + ": sums keep their form");
    check(small.mib * 3.0 < whole.mib, tag + ": a third of the room at most");
    check(small.chains == (small.launches + 639u) / 640u, tag + ": at most 640 launches a submit");
}

// The matrix attention inside a chain: its groups run side by side there, the values are those of one launch at a time.
void matrix_chain(const Shape& m, uint32_t world, const char* form) {
    const std::string tag = std::to_string(world) + " cards, matrix attention " + form;
    setenv("BANZ_CORE_DECODER_MATRIX_ATTN", form, 1);
    Ranks one(m, {world}), r(m, {world, sc::StepListMode::kBarrier});
    unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
    const auto steps = script(m.vocab);
    const auto want = play(one, steps, tag + " one by one"), got = play(r, steps, tag);
    const auto* c = r.rigs[0]->rank.last_chains();
    check(got == want && c != nullptr, tag + ": same logits as chains");
    check(r.rigs[0]->port.launches[ge::kRingAttnKernel] == 0 && r.rigs[0]->port.launches[dec::kMatrixSoftmaxKernel] > 0, tag + ": runs");
}

// BANZ_CORE_DECODER_MATRIX_CUT: matrix products of few rows as pieces along their outputs, side by side in a chain; the
// logits are those of whole products, steps of more rows keep them whole.
void matrix_cut(const Shape& m, uint32_t world) {
    const std::string tag = std::to_string(world) + " cards, matrix cut";
    setenv("BANZ_CORE_DECODER_MATRIX_CUT", "2:128:1", 1);
    Ranks one(m, {world}), r(m, {world, sc::StepListMode::kBarrier}), deps(m, {world, sc::StepListMode::kDeps});
    unsetenv("BANZ_CORE_DECODER_MATRIX_CUT");
    Ranks      whole(m, {world, sc::StepListMode::kBarrier});
    const auto steps = script(m.vocab);
    const auto want = play(one, steps, tag + " one by one");
    check(play(r, steps, tag) == want && play(deps, steps, tag + ", dependency order") == want, tag + ": same logits");
    play(whole, steps, tag + " off");
    const auto *c = r.rigs[0]->rank.last_chains(), *w = whole.rigs[0]->rank.last_chains();
    if (c == nullptr || w == nullptr) return check(false, tag + ": runs as chains");
    // Pieces of the last step, two rows: every product of n outputs is ceil(n / 128) launches.
    uint32_t   more  = 0u;
    const auto parts = [&](uint32_t n) { more += (n + 127u) / 128u - 1u; };
    for (size_t l = 0u; l < m.theta.size(); ++l) {
        for (const uint32_t n : {m.heads * m.hd / world, m.kv_heads * m.hd / std::min(world, m.kv_heads), m.kv_heads * m.hd / std::min(world, m.kv_heads),
                                 m.heads * m.hd / world, m.hidden, 2u * m.ffn / world, m.hidden}) parts(n);
    }
    check(c->launches() >= w->launches() + more && r.cards[0]->waits == steps.size(), tag + ": " + std::to_string(c->launches()) + " launches for " +
          std::to_string(w->launches()) + ", at least " + std::to_string(more) + " more");
    dec::MatrixCut cut;
    std::string    err;
    check(dec::matrix_cut_from("", cut, &err) && cut.rows == 0u && dec::matrix_cut_from("0", cut, &err) && cut.rows == 0u, "unset or 0 is off");
    check(dec::matrix_cut_from("1:1024", cut, &err) && cut.outputs == 1024u && cut.least_bytes == dec::kLeastPieceBytes, "rows and outputs");
    for (const char* bad : {"1", "1:", "1:100", "0:128", "1:128x", "1:128:", "1:128:1:1"}) check(!dec::matrix_cut_from(bad, cut, &err) && cut.rows == 0u, std::string("refused: ") + bad);
}

// BANZ_CORE_DECODER_STEP_LEVELS: launches that share no memory run side by side, in any order with the same logits; more of
// them than without it, and with cut matrix products too.
void step_levels(const Shape& m, uint32_t world) {
    const std::string tag = std::to_string(world) + " cards, step levels";
    Ranks whole(m, {world, sc::StepListMode::kBarrier});
    setenv("BANZ_CORE_DECODER_STEP_LEVELS", "1", 1);
    Ranks r(m, {world, sc::StepListMode::kBarrier}), back(m, {world, sc::StepListMode::kBarrier}), deps(m, {world, sc::StepListMode::kDeps});
    setenv("BANZ_CORE_DECODER_MATRIX_CUT", "2:128:1", 1);
    setenv("BANZ_CORE_DECODER_MATRIX_ATTN", "1", 1);
    Ranks cut(m, {world, sc::StepListMode::kBarrier}), one(m, {world});
    unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
    unsetenv("BANZ_CORE_DECODER_MATRIX_CUT");
    unsetenv("BANZ_CORE_DECODER_STEP_LEVELS");
    for (Ranks* p : {&back, &cut}) for (auto& c : p->cards) c->reverse_groups = true;
    const auto steps = script(m.vocab);
    const auto want  = play(whole, steps, tag + " off");
    check(play(r, steps, tag) == want, tag + ": same logits");
    check(play(back, steps, tag + ", groups last first") == want, tag + ": same logits when a group runs last first");
    check(play(deps, steps, tag + ", dependency order") == want, tag + ": same logits in dependency order");
    check(play(cut, steps, tag + ", matrix cut") == play(one, steps, tag + ", launch by launch"), tag + ": same logits with cut products and matrix attention");
    const auto *c = r.rigs[0]->rank.last_chains(), *w = whole.rigs[0]->rank.last_chains();
    check(c != nullptr && w != nullptr && c->launches() == w->launches(), tag + ": the same launches");
    std::printf("[INFO] %s: %u launches side by side, %u without\n", tag.c_str(), r.cards[0]->side_by_side, whole.cards[0]->side_by_side);
    check(whole.cards[0]->side_by_side == 0u && r.cards[0]->side_by_side >= 6u * m.theta.size() * 3u, tag + ": at least 6 a layer and step size join a group");
}

// BANZ_CORE_DECODER_PIECE_ATTN on a chain: the launches of a group in any order, with step levels too, give the logits of
// the step launched one by one.
void whole_pieces(const Shape& m, uint32_t world) {
    const std::string tag = std::to_string(world) + " cards, whole pieces";
    setenv("BANZ_CORE_DECODER_MATRIX_ATTN", "1", 1);
    setenv("BANZ_CORE_DECODER_PIECE_ATTN", "1", 1);
    Ranks one(m, {world}), back(m, {world, sc::StepListMode::kBarrier});
    setenv("BANZ_CORE_DECODER_STEP_LEVELS", "1", 1);
    Ranks levels(m, {world, sc::StepListMode::kBarrier}), deps(m, {world, sc::StepListMode::kDeps});
    for (const char* name : {"BANZ_CORE_DECODER_STEP_LEVELS", "BANZ_CORE_DECODER_PIECE_ATTN", "BANZ_CORE_DECODER_MATRIX_ATTN"}) unsetenv(name);
    for (Ranks* p : {&back, &levels}) for (auto& c : p->cards) c->reverse_groups = true;
    const auto steps = script(m.vocab, 33u);  // one row with logits and two groups: they fit a step
    const auto want  = play(one, steps, tag + ", launch by launch");
    const auto& at_card = one.rigs[0]->port.launches;
    const bool  whole   = m.heads / std::max(m.kv_heads, world) % 4u == 0u;  // four heads a key head on a card, else groups of rows
    check((at_card.count(ge::kPieceAttnKernel) > 0u) == whole && (at_card.count(dec::kMatrixSoftmaxKernel) > 0u), tag + ": the form that covers the heads");
    check(play(back, steps, tag + ", groups last first") == want, tag + ": same logits when a group runs last first");
    check(play(levels, steps, tag + ", step levels last first") == want, tag + ": same logits with step levels");
    check(play(deps, steps, tag + ", dependency order") == want, tag + ": same logits in dependency order");
}

// Chains built before the first step: nothing is launched for them, the steps then build none and give the same logits. A
// pool without room for all of them ends the work early, and every step still runs.
void warm(const Shape& m, uint32_t world) {
    const std::string tag = std::to_string(world) + " cards, warm";
    const auto        steps = script(m.vocab);
    std::vector<dec::WarmStep> sizes;
    for (const Step& s : steps) sizes.push_back({s.rows, s.logit_rows});
    std::string err;
    Ranks       cold(m, {world, sc::StepListMode::kBarrier}), r(m, {world, sc::StepListMode::kBarrier});
    const auto  want = play(cold, steps, tag + " off");
    check(r.crew.warm(sizes, &err), tag + ": " + err);
    const size_t built = r.cards[0]->compiled();
    check(built == cold.cards[0]->compiled() && built > 0u && r.cards[0]->launches == 0u, tag + ": all chains built, none launched");
    check(play(r, steps, tag) == want, tag + ": same logits");
    check(r.cards[0]->compiled() == built, tag + ": the steps build no chains");
    Ranks small(m, {world, sc::StepListMode::kBarrier, -1, 65536u, 0u, cold.cards[0]->arena->capacity_bytes() / 2u});
    check(small.crew.warm(sizes, &err) && small.cards[0]->launches == 0u, tag + ", small pool: ends early " + err);
    Ranks off(m, {world});
    check(off.crew.warm(sizes, &err) && play(off, steps, tag + ", no chains") == want, tag + ": without chains nothing changes");
}

// The list itself: every step fits the server, and the sizes a prompt of 1,071 tokens met on the card are in it.
void warm_list() {
    const auto steps = dec::warm_steps({16u, 272u, 128u, 4096u, 1100u});
    const auto has   = [&](size_t rows, uint32_t logits, int32_t last) {
        return std::any_of(steps.begin(), steps.end(), [&](const dec::WarmStep& s) {
            int32_t most = 0;
            for (const dec::StepRow& r : s.rows) most = std::max(most, r.position);
            return s.rows.size() == rows && s.logit_rows == logits && most == last;
        });
    };
    check(has(272u, 1u, 271) && has(272u, 1u, 543) && has(272u, 1u, 1087) && has(257u, 1u, 1099), "warm: full pieces and a last one");
    check(has(1u, 1u, 256) && has(1u, 1u, 1100) && has(16u, 16u, 1100) && has(132u, 4u, 1100) && has(260u, 4u, 1100), "warm: writers, alone and beside prompts");
    for (const dec::WarmStep& s : steps) {
        check(!s.rows.empty() && s.rows.size() <= 272u && s.logit_rows >= 1u && s.logit_rows <= s.rows.size(), "warm: a step fits");
        for (const dec::StepRow& r : s.rows) check(r.position >= 0 && r.position < 4096 && r.slot >= 0 && r.slot < 16, "warm: inside the rings");
    }
    const auto alone = dec::warm_steps({16u, 257u, 64u, 4096u, 1100u, 0u, 256u});  // prompt steps of 256 rows where 257 fit
    check(alone.size() > 4u && alone[0].rows.size() == 256u && alone[3].rows.back().position == 1023 && alone[4].rows.size() == 17u,
          "warm: prompt steps of the size the server takes");
    check(dec::warm_steps({16u, 272u, 128u, 4096u, 0u}).empty(), "warm: off builds nothing");
    const auto checked = dec::warm_steps({16u, 272u, 128u, 4096u, 1100u, 16u});
    bool       whole   = checked.size() == steps.size() + 16u;
    for (size_t i = steps.size(); whole && i < checked.size(); ++i) {
        const auto rows = 16u * uint32_t(i - steps.size() + 1u);
        whole = checked[i].rows.size() == rows && checked[i].logit_rows == rows && checked[i].rows.back().slot == int32_t(rows / 16u) - 1;
    }
    check(whole, "warm: 1 to 16 chats that check 16 rows each come last");
    uint32_t    tokens = 7u;
    std::string err;
    check(dec::warm_tokens_from("", tokens, &err) && tokens == 0u && dec::warm_tokens_from("1100", tokens, &err) && tokens == 1100u, "warm: the number");
    for (const char* bad : {"x", "12a", "-1", " 5"}) check(!dec::warm_tokens_from(bad, tokens, &err) && tokens == 0u, std::string("refused: ") + bad);
}

// BANZ_CORE_FUSED_ROW_QUANT_F8 and BANZ_CORE_ONCARD_SAMPLE on chains, beside the other fusions: the same logits and tokens as
// launched one by one, with step levels and a group's launches last first too. One rank names its tokens on the card; more
// ranks leave them to the host. In both the tokens are those of the logits.
void fused_and_sampled(const Shape& m, uint32_t world) {
    const std::string tag = std::to_string(world) + " cards, fused quants and card tokens";
    const auto        all = {"BANZ_CORE_FUSE_LAUNCHES", "BANZ_CORE_FUSED_ROW_QUANT_F8", "BANZ_CORE_ONCARD_SAMPLE", "BANZ_CORE_DECODER_STEP_LEVELS"};
    setenv("BANZ_CORE_FUSED_ROW_QUANT_F8", "1", 1), setenv("BANZ_CORE_ONCARD_SAMPLE", "1", 1);
    for (const char* fusions : {"0", "norms,act,plain"}) {
        setenv("BANZ_CORE_FUSE_LAUNCHES", fusions, 1), unsetenv("BANZ_CORE_DECODER_STEP_LEVELS");
        Ranks one(m, {world}), plain(m, {world, sc::StepListMode::kBarrier});
        setenv("BANZ_CORE_DECODER_STEP_LEVELS", "1", 1);
        Ranks back(m, {world, sc::StepListMode::kBarrier}), deps(m, {world, sc::StepListMode::kDeps});
        for (auto& c : back.cards) c->reverse_groups = true;
        std::vector<Logits> want;
        for (Ranks* r : {&one, &plain, &back, &deps}) {
            std::vector<Logits> got;
            for (const Step& s : script(m.vocab)) {
                std::vector<int32_t>       picks;
                const std::vector<uint8_t> full(s.logit_rows, 1u);
                std::string                err;
                got.emplace_back();
                check(r->crew.step_picked(s.rows, s.logit_rows, full, got.back(), picks, &err), tag + ": " + err);
                for (size_t k = 0u; k < got.back().size() && k < picks.size(); ++k) {
                    const auto& row = got.back()[k];
                    check(picks[k] == int32_t(std::max_element(row.begin(), row.end()) - row.begin()), tag + ": a row's token");
                }
            }
            if (r == &one) want = got;
            else check(got == want && r->rigs[0]->rank.last_chains() != nullptr, tag + " beside '" + fusions + "': same logits on chains");
        }
        auto& at_card = one.rigs[0]->port.launches;
        check(at_card[banz::binders::kFusedSigmoidMulRowQuantKernel] > 0 && at_card[banz::binders::kFusedScaleNormRowQuantKernel] > 0, tag + ": both kinds fuse");
        check((at_card[dec::oncard::kArgmaxFinishKernel] > 0) == (world == 1u), tag + ": the card names tokens on one rank only");
    }
    for (const char* name : all) unsetenv(name);
}

int report() {
    std::printf("%s test_core_decoder_chain: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

}  // namespace

// The argument is the card count, 1, 2 or 4, and "fused" for that test alone: CTests of their own, so they run side by side. A test over this rig names it otherwise.
#ifndef BANZ_DECODER_CHAIN_MAIN
#define BANZ_DECODER_CHAIN_MAIN main
#endif
int BANZ_DECODER_CHAIN_MAIN(int argc, char** argv) {
    Shape m;
    m.theta = {500000.0, 0.0, 500000.0};
    const uint32_t    world = argc > 1 ? static_cast<uint32_t>(std::stoul(argv[1])) : 1u;
    const std::string at    = std::to_string(world) + " cards, ";
    if (argc > 2 && std::string(argv[2]) == "fused") return fused_and_sampled(m, world), report();
    {
        Ranks      single(m, {world});
        const auto want = play(single, script(m.vocab), at + "one by one");
        check(single.rigs[0]->rank.last_chains() == nullptr && single.cards[0]->launches == 0u, at + "no link, no chain");
        same_as_singles(m, {world, sc::StepListMode::kBarrier}, want, at + "barrier order");
        same_as_singles(m, {world, sc::StepListMode::kDeps}, want, at + "dependency order");
        full_depth(m, world);
        small_pool(m, world);
        small_images(m, world);
        for (const char* form : {"1", "pick"}) matrix_chain(m, world, form);
        matrix_cut(m, world);
        step_levels(m, world);
        whole_pieces(m, world);
        warm(m, world);
        warm_list();
        if (world == 1u) return report();
        same_as_singles(m, {world, sc::StepListMode::kBarrier, -1, 65536u, 2u}, want, at + "two sums a chain");
        same_as_singles(m, {world, sc::StepListMode::kBarrier, -1, 8192u}, want, at + "small ring slots");
        one_rank_without(m, world, want);
    }
    failing_launch(m, world);
    return report();
}
