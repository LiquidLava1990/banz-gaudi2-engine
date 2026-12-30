// SPDX-License-Identifier: Apache-2.0
// The rescore of the DSpine2-b8 drafter (Op::rescore) on the matrix engine, on a CPU: one GEMM a card over its part of the
// target's head, then the host looks up the shortlisted ids. The simulated cards, the kernel source and the made-up head,
// whose rows repeat and so make exact ties, are those of test_dspine2_mme_head.cpp.
//   descriptors               every batch size: native descriptor, alignment, workspace, command bytes, refusals
//   pick                      the host's pick on scores made to be hard, against the scalar kernel (phase 37)
//   parity <chats> <scratch>  slots 1 to 7 through dspine2_compile against the scalar kernels (phases 26 and 37) and a sort
#define main head_tests_main
#include <test_dspine2_mme_head.cpp>  // a system include, see cmake/ds52_l15.cmake

namespace {
constexpr unsigned kMostChats = 16, kFirstSlot = 1, kSlots = 8;

// ---------------------------------------------------------------- descriptors

void rescore_descriptors() {
    constexpr Bytes hidden = Bytes(1) << 40, head = Bytes(3) << 40, code = Bytes(5) << 40, work = Bytes(6) << 40;
    constexpr unsigned span = kVocab / 4;
    w44::Matrices matrices;
    Bytes most = 0, all = 0;
    const auto tensors = [&](unsigned chats) {
        return std::pair{w44::Tensor{hidden, kHidden, chats, w44::bf}, w44::Tensor{head, kHidden, span, w44::bf}};
    };
    for (unsigned chats = 1; chats <= kMostChats; ++chats) {
        // The smallest workspace a binding of this many chats has.
        const Bytes end = work + w44::workspace(8 * chats, kVocab);
        const auto [x, weight] = tensors(chats);
        w44::Schedule plan(work, end, kVocab);
        const auto scores = plan.all_scores(x, weight);
        CHECK(plan.steps.size() == 1 && scores.type == w44::fp && scores.w == span && scores.h == chats);
        CHECK(scores.va % 256 == 0 && scores.va >= work && scores.va + scores.bytes() <= end);

        std::vector<ge::ChainOpSpec> ops;
        w44::emit(plan, ops, matrices, code, {ds::lower::magic, 0, 0, chats, 0, 0, 1, 0, kVocab});
        CHECK(ops.size() == 1 && ops[0].engine_group == ge::kScalGroupMme && ops[0].mme_addr_a == hidden &&
              ops[0].mme_addr_b == head && ops[0].mme_addr_c == scores.va);
        const auto& made = *ops[0].mme_tmpl;
        std::string why;
        CHECK_NOTE(ge::validate_gaudi2_mme_desc(made, &why, false), why);
        CHECK(!made.descs.empty() && made.key.m == chats && made.key.k == kHidden && made.key.n == span &&
              made.key.dtype == ge::MmeDType::BF16 && made.key.out_dtype == ge::MmeDType::FP32);
        const Bytes bytes = 7 * ds::mme_lower::chain_bytes(ops);  // each slot keeps its own chain
        most = std::max(most, bytes);
        all += bytes;
    }
    CHECK(matrices.cache.size() == kMostChats);
    CHECK(all <= ds::mme_lower::kHbmSharedCap);

    const auto refused = [&](w44::Tensor x, w44::Tensor weight, unsigned vocab = kVocab) {
        return has(refusal([&] {
            w44::Schedule plan(work, work + w44::workspace(8 * kMostChats, vocab), vocab);
            plan.all_scores(x, weight);
        }), "rescore head shape");
    };
    const auto [x, weight] = tensors(kMostChats);
    CHECK(!refused(x, weight));
    auto bad = x;
    bad.h = 0;
    CHECK(refused(bad, weight));
    bad.h = kMostChats + 1;
    CHECK(refused(bad, weight));
    bad = x;
    bad.va += 128;
    CHECK(refused(bad, weight));
    bad = weight;
    bad.va += 128;
    CHECK(refused(x, bad));
    bad = weight;
    bad.h -= 1;
    CHECK(refused(x, bad));
    CHECK(refused(x, weight, kVocab + 4));
    std::printf("descriptors: %zu validated, commands of all batch sizes %.3f MiB, at most %.3f MiB a batch size\n",
                matrices.cache.size(), double(all) / 1048576., double(most) / 1048576.);
}

// ---------------------------------------------------------------- the host's pick

// `rows` rows of scores through best_listed and through phase 37, which reads the score of each candidate by its place.
void pick_rows(unsigned span, unsigned rank, const Fill& fill, const std::string& what) {
    constexpr unsigned rows = 16;
    const unsigned first = rank * span, slot = 1 + rank * 2;
    Memory memory(Bytes(1) << 40);
    std::mt19937 random(span * 7 + rank);
    const auto tensor = [&](unsigned type, unsigned w, unsigned h) { return Tensor{memory.make(Bytes(w) * h * 4), type, w, h}; };
    const auto dots = tensor(ge::kTpcDtFp32, kTop, rows), lists = tensor(ge::kTpcDtInt32, 2 * kTop, 8 * rows),
               out = tensor(ge::kTpcDtInt32, 2, rows);
    auto* by_place = memory.view<float>(dots.va, size_t(kTop) * rows);
    auto* list = memory.view<Candidate>(lists.va, size_t(kTop) * 8 * rows);
    std::vector<float> scores(size_t(span) * rows);
    for (auto& score : scores) score = fill(random);
    for (unsigned row = 0; row < rows; ++row) {
        std::vector<int32_t> ids(4 * span);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), random);
        if (row % 4 == 1) std::iota(ids.begin(), ids.begin() + kTop, int32_t(first));                 // this rank's first ids
        if (row % 4 == 2) std::iota(ids.begin(), ids.begin() + kTop, int32_t(first + span - kTop));   // and its last ones
        if (row % 4 == 3) std::iota(ids.begin(), ids.begin() + kTop, int32_t((rank + 1) % 4 * span)); // none of its ids
        if (row == 4) std::fill_n(ids.begin() + 5, kTop - 5, -1);                                     // padding
        for (unsigned z = 0; z < kTop; ++z) {
            const int32_t id = ids[z];
            const bool mine = id >= int32_t(first) && id < int32_t(first + span);
            list[size_t(8 * row + slot) * kTop + z] = {id, 1.f};
            by_place[size_t(row) * kTop + z] = mine ? scores[size_t(row) * span + size_t(id) - first] : kNone.score;
        }
    }
    run_kernel(memory, std::vector{dots, lists, out}, {ds::lower::magic, 37, rank, rows, 0, 0, slot, 26, 4 * span}, rows);
    const auto* scalar = memory.view<Candidate>(out.va, rows);
    for (unsigned row = 0; row < rows; ++row) {
        const auto got = ds::lower::best_listed(std::span(list + size_t(8 * row + slot) * kTop, kTop),
                                                std::span(scores).subspan(size_t(row) * span, span), first);
        CHECK_NOTE(same(got, scalar[row]), what + ", row " + std::to_string(row));
        CHECK(row % 4 != 3 || same(got, kNone));
    }
}

void pick() {
    constexpr float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const auto uniform = [](std::mt19937& r) { return float(int32_t(r())) / 2147483648.f; };
    const std::vector<std::pair<std::string, Fill>> kinds{
        {"spread", [=](std::mt19937& r) { return 40.f * uniform(r); }},
        {"many ties", [](std::mt19937& r) { return float(r() % 7) - 3.f; }},
        {"all equal", [](std::mt19937&) { return -2.5f; }},
        {"both zeros", [](std::mt19937& r) { return r() % 2 ? 0.f : -0.f; }},
        {"below zero", [=](std::mt19937& r) { return -100.f - 50.f * uniform(r); }},
        {"holes", [=](std::mt19937& r) { return r() % 3 == 0 ? nan : r() % 3 == 0 ? inf : r() % 3 == 0 ? -inf : uniform(r); }},
        {"none finite", [=](std::mt19937& r) { return r() % 3 == 0 ? inf : r() % 2 ? -inf : nan; }},
    };
    for (unsigned span : {1024u, 2048u, kVocab / 4})
        for (unsigned rank = 0; rank < 4; ++rank)
            for (const auto& [name, fill] : kinds)
                pick_rows(span, rank, fill, name + ", " + std::to_string(span) + " ids, rank " + std::to_string(rank));
}

// ---------------------------------------------------------------- parity

struct Winners {
    size_t rows = 0, tied = 0, negative = 0;  // compared rows, and those with an exact tie or a negative score at the top
    size_t scalar = 0, matrix = 0, other_order = 0;  // rows whose winner differs from the sort
};

// The shortlists of a rescore, one row a chat, of a kind that changes with the chat and the slot.
std::vector<int32_t> made_list(const Rig& rig, const std::vector<Candidate>& ranking, unsigned kind, std::mt19937& random) {
    const unsigned vocab = rig.vocab, span = vocab / 4;
    std::vector<int32_t> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), random);
    const auto front = [&](int32_t id) { std::iter_swap(ids.begin() + long(random() % kTop), std::find(ids.begin(), ids.end(), id)); };
    switch (kind % 6) {
    case 0: break;  // any ids
    case 1:         // the best ids, as the drafter lists them, so the ids that tie with the best one are all there
        for (unsigned z = 0; z < kTop; ++z) ids[z] = ranking[z].id;
        break;
    case 2:  // the worst ids: every score is negative
        for (unsigned z = 0; z < kTop; ++z) ids[z] = ranking[vocab - 1 - z].id;
        break;
    case 3:  // one card holds them all, from its first id on
        std::iota(ids.begin(), ids.begin() + kTop, int32_t(random() % 4 * span));
        break;
    case 4:  // the last ids of the vocabulary
        std::iota(ids.begin(), ids.begin() + kTop, int32_t(vocab - kTop));
        break;
    default:  // the first and the last id of each card
        for (unsigned r = 0; r < 4; ++r) front(int32_t(r * span)), front(int32_t((r + 1) * span - 1));
    }
    ids.resize(kTop);
    return ids;
}

// The tokens a run left in the slot's column of rank 0. Rig::run already compared the ranks.
std::vector<int32_t> tokens(const Rig& rig, const std::vector<Candidate>& raw, unsigned slot) {
    std::vector<int32_t> all(raw.size() * 2), out;
    std::memcpy(all.data(), raw.data(), raw.size() * sizeof(Candidate));
    for (unsigned chat = 0; chat < rig.chats; ++chat) out.push_back(all.at(size_t(8) * chat + slot));
    // Every other token stays as it was.
    const auto written = std::count_if(all.begin(), all.end(), [](int32_t id) { return id != 0x5a5a5a5a; });
    CHECK(size_t(written) == rig.chats);
    return out;
}
const sp::Quad& rescore_call(const Rig& rig, unsigned slot) {
    for (const auto& q : rig.graph)
        if (q[0].op == Op::rescore && unsigned(q[0].slot) == slot) return q;
    throw std::runtime_error("no rescore of slot " + std::to_string(slot));
}
size_t differing(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    demand(a.size() == b.size(), "compared winners differ in size");
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

// Fills the corrected states and the shortlists of one slot, and returns the winners by a sort over the scalar scores.
std::vector<int32_t> fill_call(Rig& rig, unsigned slot, Winners& totals) {
    const auto& q = rescore_call(rig, slot);
    const unsigned span = rig.vocab / 4, chats = rig.chats;
    std::vector<uint16_t> states(size_t(chats) * kHidden);
    for (unsigned chat = 0; chat < chats; ++chat) fill_row(&states[size_t(chat) * kHidden], 700000000u + 97 * slot + chat);
    std::vector<float> scores(size_t(rig.vocab) * chats);
    split(rig.vocab, 4 * kWorkers, [&](unsigned first, unsigned last) {
        for (unsigned r = 0; r < 4; ++r) {
            const unsigned from = std::max(first, r * span), to = std::min(last, (r + 1) * span);
            if (from < to) dots(states.data(), chats, rig.head_part(r), kHidden, from - r * span, to - r * span,
                                Order::scalar_kernel, &scores[size_t(from) * chats]);
        }
    });
    std::vector<Candidate> lists(size_t(kSlots) * chats * kTop, Candidate{0, 1e9f});  // id 0 with a score no one may read
    std::vector<int32_t> expected;
    std::mt19937 random(1000 * slot + chats);
    for (unsigned chat = 0; chat < chats; ++chat) {
        std::vector<Candidate> ranking;
        for (unsigned id = 0; id < rig.vocab; ++id) ranking.push_back({int32_t(id), scores[size_t(id) * chats + chat]});
        const auto all = ranking;
        std::sort(ranking.begin(), ranking.end(), better);
        std::vector<Candidate> listed;
        for (const int32_t id : made_list(rig, ranking, chat + slot, random)) {
            lists[(size_t(kSlots) * chat + slot) * kTop + listed.size()] = {id, 0.f};
            listed.push_back(all[size_t(id)]);
        }
        bool tied = false;
        const auto top = best(std::move(listed), 1, &tied);
        expected.push_back(top[0].id);
        ++totals.rows;
        totals.tied += tied;
        totals.negative += top[0].score < 0;
    }
    for (unsigned r = 0; r < 4; ++r) {
        auto& memory = rig.crew.dev(r).memory;
        demand(size_t(q[r].inputs[0].shape.width) * q[r].inputs[0].shape.height == states.size() &&
                   size_t(q[r].inputs[1].shape.width) * q[r].inputs[1].shape.height == lists.size() * 2, "rescore inputs");
        std::copy(states.begin(), states.end(), memory.view<uint16_t>(q[r].inputs[0].address, states.size()));
        std::copy(lists.begin(), lists.end(), memory.view<Candidate>(q[r].inputs[1].address, lists.size()));
    }
    return expected;
}

unsigned gemms(Rig& rig) {
    unsigned n = 0;
    for (unsigned r = 0; r < 4; ++r) n += rig.crew.dev(r).matrix_ops;
    return n;
}

void compare_slots(Rig& rig, Winners& totals) {
    for (unsigned slot = kFirstSlot; slot < kSlots; ++slot) {
        const auto expected = fill_call(rig, slot, totals);
        const auto& q = rescore_call(rig, slot);
        const unsigned before = gemms(rig);
        totals.scalar += differing(tokens(rig, rig.run(q, false), slot), expected);
        CHECK(gemms(rig) == before);
        totals.matrix += differing(tokens(rig, rig.run(q, true), slot), expected);
        CHECK(gemms(rig) == before + 4);
        // Another order of additions moves the last bits of a score, so a near tie could change the winner.
        g_order = Order::interleaved;
        totals.other_order += differing(tokens(rig, rig.run(q, true), slot), expected);
        g_order = Order::scalar_kernel;
    }
}

// The chain is built once a card, again when the head moves, and a head the matrix engine cannot read is rescored by the
// scalar kernel, with the same winners.
void kept_and_moved(Rig& rig) {
    constexpr unsigned slot = 3;
    Winners unused;
    const auto expected = fill_call(rig, slot, unused);
    const auto& q = rescore_call(rig, slot);
    const auto plan = rig.compile(q, true);
    auto& dev = rig.crew.dev(2);
    const unsigned prepared = dev.prepared, before = gemms(rig);
    const auto right = [&] { return differing(tokens(rig, rig.run(q, plan), slot), expected) == 0; };
    CHECK(right());
    CHECK(right());
    CHECK(dev.prepared == prepared + 1 && gemms(rig) == before + 8);
    rig.move_heads(128);  // the rig leaves room for 256 bytes in all
    CHECK(right());
    CHECK(dev.prepared == prepared + 2 && gemms(rig) == before + 8);
    rig.move_heads(128);
    CHECK(right());
    CHECK(dev.prepared == prepared + 3 && gemms(rig) == before + 12);
}

// A batch without a descriptor stays on the scalar kernel and says why. Without the switch nothing is asked.
void refused_batch(Rig& rig) {
    auto call = rescore_call(rig, kFirstSlot)[0];
    std::string why;
    rig.binding.matrix_head = true;
    CHECK(rig.binding.scans_head(call, &why) && why.empty());
    call.chats = 0;
    CHECK(!rig.binding.scans_head(call, &why) && !why.empty());
    rig.binding.matrix_head = false;
    why.clear();
    CHECK(!rig.binding.scans_head(call, &why) && why.empty());
}

void rescore_parity(unsigned chats, const std::filesystem::path& scratch) {
    demand(chats >= 1 && chats <= kMostChats, "1 to 16 chats");
    const auto objects = scratch / ("objects_" + std::to_string(chats));
    Winners totals;
    for (const unsigned vocab : {8192u, kVocab}) {
        Rig rig(vocab, chats, objects);
        compare_slots(rig, totals);
        if (vocab == kVocab) continue;
        refused_batch(rig);
        kept_and_moved(rig);
    }
    CHECK(totals.rows == size_t(2) * 7 * chats);
    CHECK(totals.tied > 0 && totals.negative > 0);
    CHECK(totals.scalar == 0);
    CHECK(totals.matrix == 0);
    CHECK(totals.other_order == 0);
    std::printf("parity %u chats: %zu winners, %zu with an exact tie at the top, %zu negative; different from the sort: %zu by the "
                "scalar kernels, %zu by the matrix engine in their order of additions, %zu in another order\n",
                chats, totals.rows, totals.tied, totals.negative, totals.scalar, totals.matrix, totals.other_order);
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    bool known = true;
    const std::string failed = refusal([&] {
        if (mode == "descriptors" && argc == 2) rescore_descriptors();
        else if (mode == "pick" && argc == 2) pick();
        else if (mode == "parity" && argc == 4) rescore_parity(unsigned(std::atoi(argv[2])), argv[3]);
        else known = false;
    });
    if (!known) {
        std::fprintf(stderr, "usage: %s descriptors | pick | parity <chats> <scratch>\n", argv[0]);
        return 2;
    }
    if (!failed.empty()) {
        std::fprintf(stderr, "FAIL: %s\n", failed.c_str());
        ++g_failures;
    }
    std::printf("%s: %d checks, %d failures\n", mode.c_str(), g_checks, g_failures);
    return g_failures ? 1 : 0;
}
