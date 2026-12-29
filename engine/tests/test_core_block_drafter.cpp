// SPDX-License-Identifier: Apache-2.0
// CTest core_block_drafter: a made up drafter that fills a block of tokens (engine/include/banz/core/decoder/
// block_drafter_rank.hpp) beside the made up decoder of test_core_decoder.cpp, every launch computed from its
// descriptors, against a plain reference written from the formulas: the block's rows after the last layer and the drafts
// of 1 and 3 chats, inside the window and past it, after refused rows, and in a padded step.
#define main test_core_decoder_main
#include "test_core_decoder.cpp"
#undef main

#include "block_drafter_reference.hpp"
#include "decoder_chain_card.hpp"

namespace {

using banz::testing::BlockReference;

// A target whose step sizes' chain images do not fit one slab together.
Shape deep_target() {
    Shape m = banz::testing::drafted_target();
    m.theta.resize(16u, 500000.0);
    return m;
}

struct DraftRig {
    Shape        m;
    MemorySource w{m};
    banz::testing::DrafterShape d;
    banz::testing::DrafterSource dw{d, m.hidden, m.vocab};
    Rig          rig{2ull << 30u};

    explicit DraftRig(Shape target = banz::testing::drafted_target()) : m(std::move(target)) {}

    bool start(uint32_t slots, uint32_t rows, std::string& err) {
        dec::RankOptions o;
        o.context = 512u, o.slots = slots, o.max_rows = rows, o.row_buckets = true, o.block_drafts = true;
        return rig.start(banz::testing::with_drafter(spec_text(m), d), w, o, err) &&
               rig.rank.load_drafter(dw, 2u, &err);
    }
    // Feeds `rows`, all of slot `slot`, and keeps what the reference needs of them.
    bool feed(BlockReference& ref, const std::vector<dec::StepRow>& rows, std::string& err) {
        std::vector<Matrix> taps(d.taps.size(), Matrix(rows.size()));
        dec::StepWatch      watch;
        watch.stream = [&](int32_t layer, uint64_t va, uint64_t bytes, std::string*) {
            const auto   got   = rig.values(va, bytes / 2u);
            const size_t width = m.hidden;
            for (size_t t = 0u; t < d.taps.size(); ++t) {
                if (layer != int32_t(d.taps[t])) continue;
                for (size_t r = 0u; r < rows.size(); ++r) {
                    const auto at = got.begin() + std::ptrdiff_t(r * width);
                    taps[t][r].assign(at, at + std::ptrdiff_t(width));
                }
            }
            return true;
        };
        if (!rig.rank.step(rows, 1u, rig.port, {}, watch, &err)) return false;
        for (size_t r = 0u; r < rows.size(); ++r) {
            std::vector<float> joined;
            for (const Matrix& t : taps) joined.insert(joined.end(), t[r].begin(), t[r].end());
            ref.feed(size_t(rows[r].position), joined);
        }
        return true;
    }
};

BlockReference reference_of(DraftRig& r) {
    return {r.d, r.dw, r.w.at("model.text.embed_tokens.weight"), r.w.at("lm_head.weight")};
}

Matrix last_rows(DraftRig& r, size_t seat) {
    const auto all = r.rig.values(r.rig.rank.drafter()->buffer("x"), (seat + 1u) * r.d.block * r.m.hidden);
    Matrix     rows;
    for (size_t b = 0u; b < r.d.block; ++b) {
        const auto at = all.begin() + std::ptrdiff_t((seat * r.d.block + b) * r.m.hidden);
        rows.emplace_back(at, at + std::ptrdiff_t(r.m.hidden));
    }
    return rows;
}
double worst_row(const Matrix& got, const Matrix& want) {
    double worst = 0.0;
    for (size_t b = 0u; b < got.size(); ++b) worst = std::max(worst, off(got[b], want[b]));
    return worst;
}

// The drafts of a seat against the reference from the same kept rows. The rows may differ by what test_core_decoder.cpp
// allows (4 bit keys and values near the middle of two codes); the drafts are those of the engine's own rows.
void hold(DraftRig& r, BlockReference& ref, const dec::DraftSeat& seat, const std::vector<int32_t>& got, size_t row,
          uint32_t depth, const std::string& tag) {
    const auto   whole = ref.draft(seat.token, size_t(seat.position), depth);
    const Matrix rows  = last_rows(r, row);
    const double worst = worst_row(rows, ref.stream);
    check(worst < kNear, tag + ": the block's last rows are off by " + std::to_string(worst));
    check(got == ref.walk(rows, seat.token, depth), tag + ": the drafts are not those of the block's rows");
    std::printf("[INFO] %s: worst row %.5f off, %zu drafts%s\n", tag.c_str(), worst, got.size(),
                got == whole ? "" : ", another draft in the reference's own rows");
}

void one_chat_drafts() {
    DraftRig    r;
    std::string err;
    if (!r.start(1u, 40u, err)) return check(false, "drafter start: " + err);
    BlockReference ref  = reference_of(r);
    const auto     text = text_of(220u, 9u, r.m.vocab);
    for (uint32_t at = 0u, n = 0u; at < 200u; at += n) {
        n = std::min(at == 0u ? 33u : 40u, 200u - at);  // 33 rows run padded
        if (!r.feed(ref, rows_of(text, at, at + n, 0), err)) return check(false, "feed: " + err);
        std::vector<std::vector<int32_t>> got;
        const dec::DraftSeat              seat{0, int32_t(at + n), text[at + n]};
        const uint32_t                    depth = at == 0u ? r.d.block - 1u : 3u;
        if (!r.rig.rank.draft({&seat, 1u}, depth, r.rig.port, got, &err)) return check(false, "draft: " + err);
        hold(r, ref, seat, got.at(0), 0u, depth, "one chat at " + std::to_string(at + n));
    }
}

// Rows the verify refused are fed again with other tokens; the drafts follow the chat's real rows only.
void refused_rows() {
    DraftRig    r;
    std::string err;
    if (!r.start(1u, 40u, err)) return check(false, "refused start: " + err);
    BlockReference ref  = reference_of(r);
    const auto     text = text_of(80u, 9u, r.m.vocab), other = text_of(80u, 10u, r.m.vocab);
    bool           ok   = r.feed(ref, rows_of(text, 0u, 30u, 0), err) && r.feed(ref, rows_of(other, 30u, 38u, 0), err) &&
              r.feed(ref, rows_of(text, 32u, 35u, 0), err);
    std::vector<std::vector<int32_t>> got;
    const dec::DraftSeat              seat{0, 35, text[35]};
    ok = ok && r.rig.rank.draft({&seat, 1u}, 5u, r.rig.port, got, &err);
    if (!ok) return check(false, "refused rows: " + err);
    hold(r, ref, seat, got.at(0), 0u, 5u, "after refused rows");
}

// `sizes`: three chats run as three, without a copy of the last one.
void three_chats(bool sizes) {
    DraftRig    r;
    std::string err;
    if (sizes) setenv("BANZ_CORE_DRAFTER_SEAT_SIZES", "1", 1);
    const bool started = r.start(4u, 40u, err);
    unsetenv("BANZ_CORE_DRAFTER_SEAT_SIZES");
    if (!started) return check(false, "three chats start: " + err);
    check(r.rig.rank.run_seats(3u) == (sizes ? 3u : 4u), "the size a draft for three chats runs at");
    std::vector<BlockReference>       refs(3u, reference_of(r));
    std::vector<dec::DraftSeat>       seats;
    std::vector<std::vector<int32_t>> got;
    for (int32_t c = 0; c < 3; ++c) {
        const auto     text = text_of(60u, 30u + uint32_t(c), r.m.vocab);
        const uint32_t n    = 20u + 9u * uint32_t(c);
        if (!r.feed(refs[size_t(c)], rows_of(text, 0u, n, 3 - c), err)) return check(false, "three chats: " + err);
        seats.push_back({3 - c, int32_t(n), text[n]});
    }
    if (!r.rig.rank.draft(seats, 4u, r.rig.port, got, &err)) return check(false, "three chats draft: " + err);
    for (size_t c = 0u; c < 3u; ++c) hold(r, refs[c], seats[c], got.at(c), c, 4u, "chat " + std::to_string(c) + " of three");
}

// Steps and drafts as chains leave the same bytes as launch by launch: the logits, the block's rows, the drafts.
void chained() {
    DraftRig    one, chain;
    std::string err;
    if (!one.start(2u, 40u, err) || !chain.start(2u, 40u, err)) return check(false, "chained start: " + err);
    banz::RankOrderReduce alone(1u);
    Setup                 how;
    how.mode = sc::StepListMode::kBarrier;
    ChainCard card(chain.rig, alone, how, 0u);
    chain.rig.rank.set_chain(card.link());
    const auto text = text_of(90u, 9u, one.m.vocab);
    for (uint32_t at = 0u; at < 80u; at += 40u) {
        std::vector<std::vector<int32_t>> got[2];
        std::vector<float>                logits[2];
        const dec::DraftSeat              seats[2] = {{0, int32_t(at) + 40, text[at + 40u]}, {1, 0, 7}};
        for (DraftRig* r : {&one, &chain}) {
            const size_t i  = r == &chain ? 1u : 0u;
            const bool   ok = r->rig.rank.step(rows_of(text, at, at + 40u, 0), 1u, r->rig.port, {}, {}, &err) &&
                            r->rig.rank.logits(0u, logits[i], &err) && r->rig.rank.draft(seats, 5u, r->rig.port, got[i], &err);
            check(ok, "chained: " + err);
        }
        check(chain.rig.rank.last_chains() != nullptr && one.rig.rank.last_chains() == nullptr, "the step ran as chains");
        check(card.launches == (at / 40u + 1u) * 2u && card.waits == card.launches, "a chain a step and one a draft, one wait each");
        check(logits[0] == logits[1] && got[0] == got[1] && last_rows(one, 1u) == last_rows(chain, 1u), "the same bytes as one by one");
    }
    chain.rig.rank.set_chain(nullptr);
}

// A step size that finds no room takes the images of the others, the drafter's among them: its chains are built anew,
// never launched from memory that was given back, and the bytes stay those of launch by launch.
void small_pool() {
    std::string err;
    const auto  text = text_of(90u, 9u, banz::testing::drafted_target().vocab);
    struct Side {
        DraftRig                          r{deep_target()};
        banz::RankOrderReduce             alone{1u};
        std::unique_ptr<ChainCard>        card;
        std::vector<std::vector<int32_t>> got;
    };
    const auto open = [&](Side& s, bool chains, size_t room) {
        if (!s.r.start(2u, 40u, err)) return check(false, "small pool start: " + err);
        if (!chains) return;
        Setup how;
        how.mode = sc::StepListMode::kBarrier, how.room = room;
        s.card = std::make_unique<ChainCard>(s.r.rig, s.alone, how, 0u);
        s.r.rig.rank.set_chain(s.card->link());
    };
    const auto turn = [&](Side& s, uint32_t from, uint32_t to) {
        const dec::DraftSeat seat{0, int32_t(to), text[to]};
        check(s.r.rig.rank.step(rows_of(text, from, to, 0), 1u, s.r.rig.port, {}, {}, &err) &&
                  s.r.rig.rank.draft({&seat, 1u}, 5u, s.r.rig.port, s.got, &err), "small pool: " + err);
    };
    Side free, one, tight;
    open(free, true, 0u), open(one, false, 0u);
    turn(free, 0u, 32u), turn(free, 32u, 40u);
    const size_t need = free.card->arena->capacity_bytes();
    open(tight, true, need - 1u);
    turn(one, 0u, 32u), turn(tight, 0u, 32u);
    check(tight.r.rig.rank.last_chains() != nullptr && !tight.card->refused, "small pool: the first size runs as chains");
    const uint32_t before = tight.card->compiles;
    turn(one, 32u, 40u), turn(tight, 32u, 40u);
    check(tight.card->compiles >= before + 2u, "small pool: the new step size and the drafter are both compiled");
    check(tight.card->refused && tight.r.rig.rank.last_chains() != nullptr, "small pool: without room for both, the new size runs as chains");
    check(tight.card->arena->capacity_bytes() < need, "small pool: the bound holds");
    check(one.got == tight.got && last_rows(one.r, 0u) == last_rows(tight.r, 0u), "small pool: the same bytes as one by one");
    for (Side* s : {&free, &tight}) s->r.rig.rank.set_chain(nullptr);
}

// Steps of 40, 8 and 40 rows with a draft after each, as chains in a pool of `room` bytes (0: no bound).
// Returns the drafts; `need` gets the pool's size at the end.
std::vector<std::vector<int32_t>> pooled(size_t room, size_t& need, bool& refused, const std::string& tag) {
    DraftRig    r{deep_target()};
    std::string err;
    std::vector<std::vector<int32_t>> out;
    if (!r.start(2u, 40u, err)) return check(false, tag + " start: " + err), out;
    banz::RankOrderReduce alone(1u);
    Setup                 how;
    how.mode = sc::StepListMode::kBarrier, how.room = room;
    ChainCard card(r.rig, alone, how, 0u);
    r.rig.rank.set_chain(card.link());
    const auto text = text_of(100u, 3u, r.m.vocab);
    uint32_t   at   = 0u;
    for (const uint32_t rows : {40u, 8u, 40u}) {
        const dec::DraftSeat              seat{0, int32_t(at + rows), text[at + rows]};
        std::vector<std::vector<int32_t>> got;
        const bool stepped = r.rig.rank.step(rows_of(text, at, at + rows, 0), 1u, r.rig.port, {}, {}, &err);
        check(stepped && r.rig.rank.last_chains() != nullptr, tag + ": the step runs as chains " + err);
        const bool drafted = stepped && r.rig.rank.draft({&seat, 1u}, 5u, r.rig.port, got, &err);
        check(drafted, tag + ": the draft " + err);
        if (!drafted) break;
        const uint32_t before = card.launches;
        check(r.rig.rank.draft({&seat, 1u}, 5u, r.rig.port, got, &err) && card.launches > before, tag + ": the draft runs as a chain " + err);
        out.push_back(got.front());
        at += rows;
    }
    need = card.arena->capacity_bytes(), refused = card.refused;
    r.rig.rank.set_chain(nullptr);
    return out;
}

// A pool without room for every step size: the sizes and the drafts give their images back together, so a draft never
// launches an image whose memory is gone, and all of them still run as chains.
void pool_of_three_sizes() {
    size_t     need = 0u, held = 0u;
    bool       refused = false;
    const auto want = pooled(0u, need, refused, "no bound");
    const auto got  = pooled(need - 1u, held, refused, "small pool");
    std::printf("[INFO] small pool: %zu of %zu bytes\n", held, need);
    check(refused && held < need, "the small pool gave images back: " + std::to_string(held) + " of " + std::to_string(need));
    check(want.size() == 3u && got == want, "the same drafts from a small pool");
}

// The check itself: a drafter with one trait changed is far off.
void planted_faults() {
    DraftRig    r;
    std::string err;
    if (!r.start(1u, 40u, err)) return check(false, "planted start: " + err);
    const auto                                                text = text_of(60u, 9u, r.m.vocab);
    std::vector<std::pair<const char*, BlockReference>>       wrong;
    const auto plant = [&](const char* what, auto change) {
        auto d = r.d;
        change(d);
        wrong.emplace_back(what, BlockReference{d, r.dw, r.w.at("model.text.embed_tokens.weight"), r.w.at("lm_head.weight")});
    };
    using D = banz::testing::DrafterShape;
    plant("window", [](D& d) { d.window = 30u; });
    plant("mask token", [](D& d) { d.mask = 4; });
    plant("rope", [](D& d) { d.theta = 10000.0; });
    plant("rope pairing", [](D& d) { d.pairs = true; });
    plant("block", [](D& d) { d.block = 4u; });
    BlockReference right = reference_of(r);
    for (uint32_t at = 0u; at < 50u; at += 25u) {
        if (!r.feed(right, rows_of(text, at, at + 25u, 0), err)) return check(false, "planted feed: " + err);
        for (auto& w : wrong) if (!r.feed(w.second, rows_of(text, at, at + 25u, 0), err)) return check(false, "planted: " + err);
    }
    std::vector<std::vector<int32_t>> got;
    const dec::DraftSeat              seat{0, 50, text[50]};
    if (!r.rig.rank.draft({&seat, 1u}, 3u, r.rig.port, got, &err)) return check(false, "planted draft: " + err);
    const Matrix rows = last_rows(r, 0u);
    for (auto& [what, ref] : wrong) {
        ref.draft(seat.token, 50u, 3u);
        const Matrix first(rows.begin(), rows.begin() + std::ptrdiff_t(ref.stream.size()));
        const double worst = worst_row(first, ref.stream);
        check(worst > 2.0 * kNear, std::string("a wrong ") + what + " shows only " + std::to_string(worst));
        std::printf("[INFO] planted, a wrong %s: %.4f\n", what, worst);
    }
}

void refusals_and_off() {
    DraftRig                          r;
    std::string                       err;
    std::vector<std::vector<int32_t>> got;
    if (!r.start(2u, 40u, err)) return check(false, "refusals start: " + err);
    const auto refused = [&](std::vector<dec::DraftSeat> s, uint32_t depth, const std::string& what) {
        err.clear();
        check(!r.rig.rank.draft(s, depth, r.rig.port, got, &err) && !err.empty(), what + " is refused");
    };
    refused({}, 3u, "no seat");
    refused({{0, 1, 1}}, r.d.block, "more drafts than the block holds");
    refused({{0, 1, 1}}, 0u, "no drafts");
    refused({{2, 1, 1}}, 3u, "a slot outside");
    refused({{0, 512, 1}}, 3u, "a position past the context");
    refused({{0, 1, 1}, {0, 1, 1}}, 3u, "a slot twice");
    // Off, a spec that names a drafter launches what the spec without one does.
    std::map<std::string, int> launches[2];
    for (const int with : {0, 1}) {
        Rig              rig;
        dec::RankOptions o;
        o.context = 512u, o.max_rows = 40u;
        const std::string text = with == 1 ? banz::testing::with_drafter(spec_text(r.m), r.d) : spec_text(r.m);
        const bool ok = rig.start(text, r.w, o, err) &&
                        rig.rank.step(rows_of(text_of(9u, 1u, r.m.vocab), 0u, 9u, 0), 1u, rig.port, {}, {}, &err);
        check(ok && rig.rank.drafter() == nullptr, "off: " + err);
        launches[with] = rig.port.launches;
    }
    check(launches[0] == launches[1] && !launches[0].empty(), "a drafter in the spec alone changes no launch");
}

}  // namespace

// The drafter's attention on the matrix engine, a block as one group: the same bounds, and as chains the same bytes.
void on_the_matrix_engine() {
    setenv("BANZ_CORE_DECODER_MATRIX_ATTN", "pick", 1);
    setenv("BANZ_CORE_DRAFTER_MATRIX_ATTN", "1", 1);
    one_chat_drafts();
    refused_rows();
    three_chats(false), three_chats(true);
    chained();
    DraftRig    r;
    std::string err;
    const dec::DraftSeat              seat{0, 0, 5};
    std::vector<std::vector<int32_t>> got;
    const bool ok = r.start(1u, 40u, err) && r.rig.rank.draft({&seat, 1u}, 3u, r.rig.port, got, &err);
    check(ok && r.rig.port.launches[ge::kRingAttnKernel] == 0 && r.rig.port.launches[dec::kMatrixSoftmaxKernel] > 0,
          "a draft runs no vector attention: " + err);
    unsetenv("BANZ_CORE_DRAFTER_MATRIX_ATTN");
    unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
}

// "pool" runs the small pool alone, "matrix" the matrix form: CTests of their own beside the others.
int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "pool") {
        pool_of_three_sizes();
    } else if (argc > 1 && std::string(argv[1]) == "matrix") {
        on_the_matrix_engine();
    } else {
        one_chat_drafts();
        refused_rows();
        three_chats(false), three_chats(true);
        chained();
        small_pool();
        planted_faults();
        refusals_and_off();
    }
    std::printf("%s test_core_block_drafter: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
