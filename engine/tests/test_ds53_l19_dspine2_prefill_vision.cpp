// SPDX-License-Identifier: Apache-2.0
// CTests ds53_l19_dspine2_<part>: the DSpine2-b8 drafter beside what the serve loop also runs.
//   prompts   pieces of a long prompt (a cut launch, a later leg) run on the generic plan, the draft state their slot held
//             before goes, a writer in the same launch keeps its own, and the last piece publishes the new chat
//   pictures  rows of a picture and turned rows run, and a chat with a picture in its history is committed
//   slab      the buckets of the drafter's checks keep their chains in a 200 MiB slab as full as on the cards
// No card: the store is the real one over host memory, the epochs, the launch and the slab rules are the real ones, and the
// step of a launch is a counter. What the kernels compute is not tested here.
#include "banz_dsv41_session.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace cs = banz::core::session;
namespace hs = banz::core::hbm_slab;
namespace ss = banz::dsv41::session;
namespace ds = banz::dsv41::dspine2;
namespace pr = banz::dsv41::dspine2::producer;

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

// ---- the drafter's state over host memory ----

struct HostDevice {
    std::shared_ptr<std::vector<unsigned char>> last;
    ds::OwnedVA allocate(uint64_t n, std::string&) {
        last            = std::make_shared<std::vector<unsigned char>>(n + 256u);
        const auto base = (reinterpret_cast<uint64_t>(last->data()) + 255u) & ~uint64_t(255u);
        return {base, n, last};
    }
    bool read(uint64_t va, void* to, uint64_t n, std::string&) {
        return std::memcpy(to, reinterpret_cast<const void*>(va), n), true;
    }
    bool write(uint64_t va, void* from, uint64_t n, std::string&) {
        return std::memcpy(reinterpret_cast<void*>(va), from, n), true;
    }
};

constexpr uint32_t kSlots = 8u, kVocab = 129280u, kRatio = 2u;
constexpr int32_t  kPicture = 128815;
constexpr uint64_t kTokensAt = 55808u;  // where a kept row holds its token ids (producer::snapshot_bytes)

struct FakeRank {
    HostDevice                      device;
    ss::PictureStorePtr<HostDevice> committed;
    pr::Epochs                      epochs{kSlots};
    std::vector<uint32_t>           reused;
    FakeRank() { committed = std::make_unique<ds::CommittedStore<HostDevice>>(device, kSlots, 2u, 4u, kVocab); }
    void dspine2_reuse(unsigned slot) {
        reused.push_back(slot);
        committed->reset(slot);
        epochs.reset(slot);
    }
};

pr::Capture capture_at(int32_t p) {
    pr::Capture c{};
    c.taps.assign(4u * 5120u, 1u);
    c.limit = (p + 1) / int32_t(kRatio);
    return c;
}

pr::Directory directory_of(size_t rows) {
    pr::Directory d;
    d.ratio = kRatio;
    d.leaves.assign(rows / kRatio, 256u);
    d.pages.assign((rows + 127u) / 128u, 0);
    return d;
}

// What the runner does with a chat's kept rows (SpecDecoder::publish_rows): an epoch, then the commit under it.
template <class Store>
bool publish(pr::Epochs& epochs, Store& store, uint32_t slot, uint64_t chat, uint32_t first, const std::vector<int32_t>& ids,
             std::string& err) {
    const int32_t newest = int32_t(ids.size()) - 1;
    return store.stage(slot, newest, capture_at(newest), err) &&
           epochs.advance(slot, chat, first, ids.size(), [&](uint64_t epoch) {
               return store.commit(slot, epoch, first, ids, directory_of(ids.size()), err);
           }, err);
}
bool publish(FakeRank& r, uint32_t slot, uint64_t chat, uint32_t first, const std::vector<int32_t>& ids, std::string& err) {
    return publish(r.epochs, *r.committed, slot, chat, first, ids, err);
}
bool drafts(const FakeRank& r, uint32_t slot, uint64_t chat, size_t position) {
    uint64_t    epoch = 0u;
    std::string why;
    return r.epochs.resolve(slot, chat, int32_t(position), epoch, why);
}

// ---- launches ----

struct Rows {
    std::vector<cs::BatchRow> rows;
    cs::Launch                launch;
    void prompt(uint32_t slot, int32_t first, uint32_t n, bool last_piece) {
        for (uint32_t k = 0u; k < n; ++k) {
            cs::BatchRow w{};
            w.slot_id     = slot;
            w.position    = first + int32_t(k);
            w.token       = 100 + int32_t(k);
            w.want_greedy = last_piece && k + 1u == n;
            rows.push_back(w);
        }
    }
    void check_rows(uint32_t slot, int32_t anchor) {  // the drafter's check: the anchor and 8 drafts
        for (int32_t k = 0; k < 9; ++k) {
            cs::BatchRow w{};
            w.slot_id     = slot;
            w.position    = anchor + k;
            w.token       = 7;
            w.want_logits = true;
            rows.push_back(w);
        }
    }
    cs::Launch& all(uint32_t bucket) {
        launch.bucket = bucket;
        launch.at.resize(rows.size());
        for (size_t i = 0u; i < rows.size(); ++i) launch.at[i] = i;
        return launch;
    }
};

struct Ran {
    uint32_t             steps = 0u;
    std::vector<int32_t> rope;
    cs::GivenRows        given;
};

bool launch(FakeRank& r, Rows& at, uint32_t bucket, size_t cut, bool later, Ran& ran, std::string& err) {
    cs::LaunchRun run{at.rows.data(), at.all(bucket), {}};
    run.cut   = cut;
    run.later = later;
    const bool ok = ss::sidecar_launch(
        r, run,
        [&](const cs::LmHeadHint*, const std::vector<int32_t>* rope, const cs::GivenRows* given, std::string&) {
            ++ran.steps;
            if (rope != nullptr) ran.rope = *rope;
            if (given != nullptr) ran.given = *given;
            return true;
        },
        err);
    check(!run.direct, "never the direct decode");
    return ok;
}

std::vector<int32_t> text(size_t n, int32_t from = 1000) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0u; i < n; ++i) ids[i] = from + int32_t(i % 5000u);
    return ids;
}

void long_prompt(size_t cut, bool later, const std::string& name) {
    FakeRank    r;
    std::string err;
    const auto  old = text(64u), writer = text(40u, 9000);
    check(publish(r, 3u, 11u, 0u, old, err) && publish(r, 5u, 12u, 0u, writer, err), name + ": two chats published: " + err);
    // The live failure behind a missed reset: a new chat on a slot that still holds the old one's epoch.
    {
        pr::Epochs  epochs{kSlots};
        FakeRank    stale;
        std::string why;
        check(publish(epochs, *stale.committed, 3u, 11u, 0u, old, why), name + ": published");
        check(!publish(epochs, *stale.committed, 3u, 13u, 0u, text(80u), why), name + ": an old epoch refuses the next chat");
    }
    Ran  ran;
    bool ok = true;
    for (int32_t piece = 0; piece < 4 && ok; ++piece) {
        Rows at;
        at.prompt(3u, piece * 1024, 1024u, false);
        if (piece == 2) at.check_rows(5u, 40);
        ok = launch(r, at, piece == 2 ? 2048u : 1024u, cut, later, ran, err);
        check(!drafts(r, 3u, 11u, old.size()), name + ": the old chat's epoch is gone");
        check(drafts(r, 5u, 12u, writer.size()), name + ": the writer in the launch keeps its own");
    }
    check(ok && err.empty() && ran.steps == 4u, name + ": four pieces, four steps: " + err);
    check(std::count(r.reused.begin(), r.reused.end(), 5u) == 0, name + ": the writer is never reset");
    check(r.reused == std::vector<uint32_t>(4u, 3u), name + ": the reader once a launch");
    Rows last;
    last.prompt(3u, 4096, 1000u, true);
    ok = launch(r, last, 1024u, 0u, false, ran, err);
    const auto ids = text(5096u);
    check(ok && publish(r, 3u, 13u, 0u, ids, err), name + ": the last piece publishes the new chat: " + err);
    check(drafts(r, 3u, 13u, ids.size()) && !drafts(r, 3u, 11u, ids.size()), name + ": and only that chat drafts");
    // Its first check keeps four rows; the launch itself forgets nothing of it.
    Rows verify;
    verify.check_rows(3u, 5096);
    ok = launch(r, verify, 16u, 0u, false, ran, err);
    check(ok && drafts(r, 3u, 13u, ids.size()), name + ": a check keeps the chat's epoch");
    const bool kept = publish(r, 3u, 13u, 5096u, text(5100u), err);
    check(kept && drafts(r, 3u, 13u, 5100u), name + ": four more rows kept: " + err);
}

void legs() {
    FakeRank                  r;
    std::vector<cs::BatchRow> rows(1024u);
    cs::Launch                l;
    l.bucket = 1024u;
    l.at.resize(rows.size());
    for (size_t i = 0u; i < rows.size(); ++i) l.at[i] = i;
    check(!ss::whole_for_capture(r, rows.data(), l), "a piece that reads nothing back may go on in a smaller plan");
    rows.back().want_greedy = true;
    check(ss::whole_for_capture(r, rows.data(), l), "a prompt's last piece runs whole: its taps lie in one plan");
    r.committed.reset();
    check(!ss::whole_for_capture(r, rows.data(), l), "without the sidecar every launch goes as before");
}

int prompts() {
    long_prompt(700u, false, "cut");
    long_prompt(0u, true, "later leg");
    long_prompt(700u, true, "later leg, cut");
    legs();
    return 0;
}

// ---- pictures ----

int pictures() {
    FakeRank                    r;
    std::string                 err;
    const std::vector<uint16_t> image(5120u, 0x3f80u);
    const auto                  old = text(64u);
    check(publish(r, 2u, 20u, 0u, old, err), "an older chat on the slot: " + err);

    // 30 text rows, 196 of a picture, 38 of text, the last one read back.
    std::vector<int32_t> history = text(264u);
    for (int32_t k = 0; k < 196; ++k) history[size_t(30 + k)] = -1000 - k;  // the loop's names of the picture's rows
    Rows at;
    at.prompt(2u, 0, 264u, true);
    for (size_t k = 30u; k < 226u; ++k) at.rows[k].embed = image.data(), at.rows[k].token = kPicture;
    {
        FakeRank    plain;
        std::string why;
        check(!publish(plain, 2u, 21u, 0u, history, why), "before any picture ran, such a history is refused");
        check(why.find("invalid history token") != std::string::npos, "with the reason that ended every chat: " + why);
    }
    Ran        ran;
    const bool ok = launch(r, at, 512u, 0u, false, ran, err);
    check(ok && err.empty() && ran.steps == 1u, "the prompt with a picture runs: " + err);
    check(ran.given.size() == 196u && ran.given.front().first == 30u && ran.given.front().second == image.data(),
          "its 196 rows reach the step");
    check(ran.rope.empty(), "at their own positions");
    check(!drafts(r, 2u, 20u, old.size()), "the older chat's state is gone");
    const bool kept = publish(r, 2u, 21u, 0u, history, err);
    check(kept && drafts(r, 2u, 21u, history.size()), "the chat is committed and drafts: " + err);
    const auto held = [&](size_t n) {
        std::vector<int32_t> ids(n);
        const auto base = (reinterpret_cast<uint64_t>(r.device.last->data()) + 255u) & ~uint64_t(255u);
        std::memcpy(ids.data(), reinterpret_cast<const void*>(base + kTokensAt), n * 4u);
        return ids;
    };
    auto want = history;
    std::replace_if(want.begin(), want.end(), [](int32_t id) { return id < 0; }, kPicture);
    check(held(want.size()) == want, "with the picture token where the cards were fed it, and its own text around it");

    // It writes on; meanwhile another picture with another token is read on another slot.
    Rows other;
    other.prompt(4u, 0, 16u, true);
    other.rows[3].embed = image.data(), other.rows[3].token = 5;
    const bool second = launch(r, other, 16u, 0u, false, ran, err);
    check(second && drafts(r, 2u, 21u, history.size()), "another chat's picture leaves this one alone: " + err);
    history.insert(history.end(), {41, 42, 43});
    want.insert(want.end(), {41, 42, 43});
    const bool grown = publish(r, 2u, 21u, 264u, history, err);
    check(grown && held(want.size()) == want, "its kept rows never change their text: " + err);
    history.push_back(int32_t(kVocab));
    check(!publish(r, 2u, 21u, 267u, history, err), "an id past the vocabulary is refused as before");

    // Rows turned by another position than their own, one of them read back.
    Rows turned;
    turned.prompt(6u, 0, 12u, true);
    for (auto& w : turned.rows) w.rope_position = w.position / 2;
    Ran        t;
    const bool went = launch(r, turned, 16u, 0u, false, t, err);
    check(went && t.steps == 1u && t.rope.size() >= 12u && t.rope[10] == 5, "turned rows run with their positions: " + err);
    const bool turned_kept = publish(r, 6u, 22u, 0u, text(12u), err);
    check(turned_kept && drafts(r, 6u, 22u, 12u), "and their chat is published: " + err);
    return 0;
}

// ---- the slab ----

constexpr uint64_t kMiB  = 1ULL << 20u;
constexpr uint64_t kSlab = 200u * kMiB;
constexpr uint32_t kImages = 80u;  // of one bucket
constexpr std::array<uint32_t, 8> kHot{1u, 6u, 8u, 12u, 16u, 24u, 32u, 48u};
constexpr std::array<uint32_t, 8> kLarge{64u, 72u, 96u, 128u, 256u, 512u, 1024u, 2048u};

// Buckets that keep blocks, as a rank's executors keep chains: a launch makes the ones its bucket lacks.
struct Rig {
    int                                                  buf = 0;
    banz::core::hbm_slab::Slab                           slab;
    hs::Book                                             book;
    uint32_t                                             check_most;
    std::unordered_map<uint32_t, std::vector<hs::Block>> kept;
    std::unordered_map<uint32_t, uint32_t>               let_go, made, in_host;

    explicit Rig(uint32_t most) : check_most(most) { check(slab.add_slab({&buf, 0x1001000040000000ULL, 0x80000000u, kSlab}), "a slab"); }
    static bool give(void* self, uint32_t rows) {
        auto& b = *static_cast<Rig*>(self);
        for (const hs::Block& at : b.kept[rows]) hs::give_back(b.book, b.slab, at);
        b.kept[rows].clear();
        return ++b.let_go[rows], true;
    }
    bool put(uint32_t rows, uint64_t bytes, bool card_only = false) {
        const hs::Block at = hs::place(book, slab, {bytes, card_only}, true, [] { return true; });
        if (at.valid()) kept[rows].push_back(at);
        else ++in_host[rows];
        return at.valid();
    }
    // Images in host memory are kept as well: a bucket is made whole again only after it let go.
    void step(uint32_t rows, uint64_t bucket_bytes) {
        book.enter(this, &give, rows, check_most);
        if (made[rows] == 0u || let_go[rows] == made[rows]) {
            ++made[rows];
            in_host[rows] = 0u;
            for (uint32_t i = 0u; i < kImages; ++i) (void)put(rows, bucket_bytes / kImages);
        }
        book.leave();
    }
    hs::Stats stats() const { return book.stats(slab.stats()); }
    uint32_t  outside(uint32_t from, uint32_t to) const {
        uint32_t n = 0u;
        for (const auto& [rows, images] : in_host) n += rows >= from && rows <= to ? images : 0u;
        return n;
    }
};

uint32_t bucket_of_chats(uint32_t chats) {
    for (const uint32_t b : kLarge)
        if (9u * chats <= b) return 9u * chats <= 48u ? *std::lower_bound(kHot.begin(), kHot.end(), 9u * chats) : b;
    return 0u;
}

// The slab as the cards held it at the end of a run with the drafter: 107 MiB of hot buckets and 58.5 MiB of the larger
// ones, more than the 160 MiB a cold launch may fill. Then a check of 8 to 16 chats makes new chains.
void as_on_the_cards() {
    constexpr uint64_t kHotEach = 107u * kMiB / 8u, kLargeEach = 117u * kMiB / 16u;
    for (const uint32_t most : {0u, 256u}) {
        Rig b(0u);  // the start: every bucket a cold or hot one, in rising order
        for (const uint32_t rows : kHot) b.step(rows, kHotEach);
        b.check_most = most;
        for (const uint32_t rows : kLarge) b.step(rows, kLargeEach);
        const uint32_t outside_at_start = b.outside(1u, 4096u);
        uint32_t       placed = 0u, asked = 0u;
        for (const uint32_t rows : {72u, 96u, 128u, 256u}) {
            b.book.enter(&b, &Rig::give, rows, most);
            for (uint32_t i = 0u; i < 20u; ++i) ++asked, placed += b.put(rows, kHotEach / kImages) ? 1u : 0u;
            b.book.leave();
        }
        const hs::Stats s = b.stats();
        std::printf("LIVE check_most=%u outside_at_start=%u check_images=%u placed=%u %s\n", most, outside_at_start, asked,
                    placed, hs::stats_line(s).c_str());
        if (most == 0u) {
            check(placed < asked, "as one cold bucket among others a check's new images go to host memory");
            continue;
        }
        check(placed == asked, "a check's new images are all on the card");
        for (const uint32_t rows : kHot) check(b.let_go[rows] == 0u, "no hot bucket let go");
        for (const uint32_t rows : {64u, 72u, 96u, 128u, 256u}) check(b.let_go[rows] == 0u, "no check bucket let go");
    }
}

// 1 to 16 chats draft and check while prompts of 2048, 1024 and 512 rows are read: 20000 launches.
void long_run(uint64_t each, bool all_fit) {
    Rig b(256u);
    for (const uint32_t rows : kHot) b.step(rows, each);
    for (const uint32_t rows : kLarge) b.step(rows, each);
    uint64_t seed = 19u;
    const auto draw = [&](uint32_t n) { return uint32_t((seed = seed * 6364136223846793005ULL + 1442695040888963407ULL) >> 33u) % n; };
    int      chats = 1;
    uint32_t refused = 0u, card_only = 0u, most_outside = 0u;
    for (uint32_t turn = 0u; turn < 20000u; ++turn) {
        chats = std::clamp(chats + int(draw(3u)) - 1, 1, 16);
        const uint32_t rows = draw(4u) == 0u ? std::array{512u, 1024u, 2048u}[draw(3u)] : bucket_of_chats(uint32_t(chats));
        b.step(rows, each);
        if (turn % 50u == 0u) {  // an image that may not leave the card, given back at once
            b.book.enter(&b, &Rig::give, rows, b.check_most);
            const hs::Block at = hs::place(b.book, b.slab, {512u << 10u, true}, true, [] { return true; });
            ++card_only, refused += at.valid() ? 0u : 1u;
            if (at.valid()) hs::give_back(b.book, b.slab, at);
            b.book.leave();
        }
        most_outside = std::max(most_outside, b.outside(49u, 256u));
    }
    uint32_t hot_gone = 0u, checks_made = 0u;
    for (const uint32_t rows : kHot) hot_gone += b.let_go[rows];
    for (const uint32_t rows : {64u, 72u, 96u, 128u, 256u}) checks_made += b.made[rows];
    const hs::Stats s  = b.stats();
    const std::string at = std::to_string(each / kMiB) + " MiB a bucket: ";
    std::printf("RUN bucket_mib=%.1f card_only=%u refused=%u hot_let_go=%u check_outside_now=%u check_outside_most=%u "
                "check_buckets_made=%u hot_outside=%u %s\n", double(each) / double(kMiB), card_only, refused, hot_gone,
                b.outside(49u, 256u), most_outside, checks_made, b.outside(1u, 48u), hs::stats_line(s).c_str());
    check(refused == 0u && s.forbidden_host_spill_attempts == 0u, at + "no image that must stay was refused");
    check(hot_gone == 0u && b.outside(1u, 48u) == 0u, at + "the hot buckets stay whole on the card");
    check(s.peak_bytes <= kSlab, at + "within the slab");
    check(checks_made <= 5u + 20000u / hs::kCheckIdle, at + "check buckets are not made anew in turns");
    if (all_fit) check(most_outside == 0u && checks_made == 5u, at + "every check bucket is made once, all on the card");
}

// Who lets go for whom.
void rules() {
    Rig b(256u);
    // Images of 10 MiB, so that room which lets go is room for others; what does not fit whole is given back.
    const auto fill = [&](uint32_t rows, uint64_t mib, bool card_only = false) {
        b.book.enter(&b, &Rig::give, rows, b.check_most);
        const size_t before = b.kept[rows].size();
        bool         ok     = true;
        for (uint64_t i = 0u; i < mib / 10u && ok; ++i) ok = b.put(rows, 10u * kMiB, card_only);
        for (; !ok && b.kept[rows].size() > before; b.kept[rows].pop_back()) hs::give_back(b.book, b.slab, b.kept[rows].back());
        b.book.leave();
        return ok;
    };
    check(fill(2048u, 60u) && fill(96u, 60u) && fill(128u, 50u), "one prompt and two check buckets");
    check(fill(72u, 40u) && b.let_go[2048u] == 1u && b.let_go[96u] == 0u, "the prompt's goes first, though a check's is as old");
    check(!fill(256u, 40u) && b.let_go[96u] + b.let_go[128u] + b.let_go[72u] == 0u, "checks in turns take nothing from each other");
    for (uint32_t i = 0u; i < hs::kCheckIdle; ++i) b.book.enter(&b, &Rig::give, i % 2u == 0u ? 72u : 128u, b.check_most);
    b.book.leave();
    check(fill(256u, 40u) && b.let_go[96u] == 1u && b.let_go[128u] == 0u, "one that sat out long enough lets go");
    check(fill(24u, 60u) && b.let_go[72u] == 1u && b.let_go[128u] == 0u, "a hot bucket's image takes the oldest check bucket's room");
    check(!fill(2048u, 60u), "a prompt's takes nobody's");
    check(b.put(0u, 1u * kMiB) && b.stats().pinned_bytes == 61u * kMiB, "between launches an image counts as a hot one");
    check(fill(512u, 40u, true) && b.let_go[128u] == 0u, "images that must stay fill the last tenth first");
    check(fill(512u, 10u, true) && b.let_go[128u] == 1u && b.let_go[256u] == 0u, "then a check bucket lets go for them");
    check(b.stats().check_most == 256u && hs::stats_line(b.stats()).find("checks=") != std::string::npos, "named in the line");
    check(hs::stats_line(Rig(0u).stats()).find("checks=") == std::string::npos, "which is as before without the drafter");
}

int slab() {
    const std::vector<uint32_t> sizes{1u, 6u, 8u, 12u, 16u, 24u, 32u, 48u, 64u, 72u, 96u, 128u, 256u, 512u, 1024u, 2048u};
    check(ss::check_rows_most(16u, 24u, sizes, 2048u) == 256u, "16 chats, 144 rows: up to 256");
    check(ss::check_rows_most(0u, 24u, sizes, 2048u) == 72u, "8 when unset: 72");
    check(ss::check_rows_most(16u, 4u, sizes, 2048u) == 48u, "4 slots: none above the hot ones");
    check(ss::check_rows_most(16u, 24u, sizes, 128u) == 128u, "at most the largest bucket");
    rules();
    as_on_the_cards();
    long_run(107u * kMiB / 8u, true);
    long_run(16u * kMiB, false);
    long_run(20u * kMiB, false);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string part = argc > 1 ? argv[1] : "";
    const int         rc   = part == "prompts" ? prompts() : part == "pictures" ? pictures() : part == "slab" ? slab() : 2;
    std::printf("%s: %d checks, %d failed\n", part.c_str(), g_checks, g_fails);
    return rc != 0 ? rc : g_fails == 0 ? 0 : 1;
}
