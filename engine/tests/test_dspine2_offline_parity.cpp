// SPDX-License-Identifier: Apache-2.0
// Host contracts of the DSpine2-b8 drafter around its card graph. No device is opened.
//   contracts      the W48 prefill failure (L32 row=1554 p=3602 lim=3603 i=0 id=0) through capture, commit and pin on four
//                  simulated ranks, the cut list rules, RoPE phase order, captured row, and propose to verify alignment
//   pack <folder>  manifest, rank files (SHA-256) and every tensor name, shape and offset the stage runner binds
#include "../../tools/banz_dsv41_dspine2_backend.hpp"
#include "../../tools/banz_dsv41_dspine2_committed.hpp"
#include "banz/rope_table.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <set>

namespace parity {
namespace ds = banz::dsv41::dspine2;
namespace pr = ds::producer;
namespace sp = banz::core::drafts::spine;
namespace sv = banz::core::drafts::spine_verify;
namespace dc = banz::core::drafts::direct_chain;
namespace sc = banz::core::drafts::sidecar;
using ds::Bytes;

int g_checks = 0, g_failures = 0;
void check(bool ok, const char* what, int line, const std::string& note = {}) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL line %d: %s %s\n", line, what, note.c_str());
}
#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)
#define CHECK_OK(cond, note) check(static_cast<bool>(cond), #cond, __LINE__, note)

// ---------------------------------------------------------------- four simulated ranks

// Device memory as separate zeroed blocks. An access outside a block fails as a stray DMA would.
struct Memory {
    std::map<Bytes, std::vector<unsigned char>> blocks;
    Bytes next = 0x1000000;
    unsigned reads = 0, writes = 0;

    Bytes make(Bytes n) {
        const Bytes va = next;
        blocks.emplace(va, std::vector<unsigned char>(n));
        next += (n + 0xFFFF) & ~Bytes(0xFFFF);
        return va;
    }
    ds::OwnedVA allocate(Bytes n, std::string&) { return {make(n), n, std::make_shared<int>(0)}; }
    unsigned char* at(Bytes va, Bytes n) {
        auto it = blocks.upper_bound(va);
        if (it == blocks.begin()) return nullptr;
        --it;
        const Bytes off = va - it->first;
        return off + n <= it->second.size() ? it->second.data() + off : nullptr;
    }
    bool read(Bytes va, void* out, Bytes n, std::string& err) {
        const auto* src = at(va, n);
        if (!src) return (err = "stray read", false);
        ++reads;
        std::memcpy(out, src, n);
        return true;
    }
    bool write(Bytes va, const void* in, Bytes n, std::string& err) {
        auto* dst = at(va, n);
        if (!dst) return (err = "stray write", false);
        ++writes;
        std::memcpy(dst, in, n);
        return true;
    }
};

struct Kv {
    int layer, kv_source;
    unsigned ratio, read_ratio, kv_row, window, ring, slots;
    Bytes comp_va, cache_va;
};
struct Indexer {
    int layer, key_source;
    unsigned ratio, list_width, table_rows;
    const void* pages;
    Bytes list_va;
};
struct Views {
    std::vector<Kv> kv;
    std::vector<Indexer> indexer;
};
struct Group {
    bool locked() const { return true; }
};
struct Card {
    struct Dev {
        bool is_open() const { return true; }
        bool poisoned() const { return false; }
        void mark_poisoned() {}
        std::uint64_t compute_cg_target() const { return 0; }
        bool wait_chain(std::string*) { return true; }
        bool wait_compute_cg(std::uint64_t, double, std::string*) { return true; }
    } device;
    Dev& dev() { return device; }
};

constexpr unsigned kListWidth = 640, kPositions = 8192, kVocab = 129280;

struct Rank {
    unsigned rank = 0;
    Group* reduce = nullptr;
    struct { Group* group = nullptr; } dspine2_target;
    Card card;
    Memory committed_device;
    std::unique_ptr<ds::CommittedStore<Memory>> committed;
    Views views;
    Bytes pool_va = 0, slot_bytes = 0, pool_bytes = 0, rope = 0, final_hidden = 0;
    Bytes lists[2]{};  // layers 36, 32
};
bool dspine2_committed_inputs(const Rank& r, std::span<const sp::Chat> chats, ds::CommittedInputs& out,
                              std::shared_ptr<void>& lease, std::string& err) {
    return r.committed->pin(r, chats, out, lease, err);
}

struct Crew {
    Group group;
    std::vector<std::unique_ptr<Rank>> all;
    const std::vector<std::unique_ptr<Rank>>& ranks() const { return all; }
    template<class Job> bool dspine2_cards(const Job& job, std::string& err) {
        for (unsigned i = 0; i < all.size(); ++i) if (!job(i, err)) return false;
        return true;
    }
};

// One launch of `rows` rows: per rank its final norm output, list buffers and the shared RoPE table.
std::unique_ptr<Crew> make_crew(unsigned rows, const banz::rope::Table& table) {
    auto crew = std::make_unique<Crew>();
    for (unsigned i = 0; i < 4; ++i) {
        auto r = std::make_unique<Rank>();
        auto& m = r->committed_device;
        r->rank = i;
        r->reduce = r->dspine2_target.group = &crew->group;
        r->slot_bytes = r->pool_bytes = 3 * 136 * 1024;
        r->pool_va = m.make(r->pool_bytes);
        r->rope = m.make(Bytes(table.positions) * 512);
        std::string err;
        CHECK(m.write(r->rope, table.values.data(), Bytes(table.positions) * 512, err));
        r->final_hidden = m.make(Bytes(rows) * 10240);
        r->views.kv.push_back({20, 20, 1, 0, 512, 128, 136, 1, 0, 0x10});
        for (int layer : {32, 36}) r->views.kv.push_back({layer, 20, 1, 1, 512, 128, 136, 1, 0, 0x10});
        for (unsigned k = 0; k < 3; ++k)
            r->views.kv.push_back({int(37 + k), 20, 1, 1, 512, 128, 136, 1, 0, r->pool_va + k * 136 * 1024});
        for (unsigned at : {1u, 0u}) {  // layer 32 runs before layer 36
            r->lists[at] = m.make(Bytes(rows) * kListWidth * 4);
            r->views.indexer.push_back({at ? 32 : 36, 20, 1, kListWidth, rows, nullptr, r->lists[at]});
        }
        r->committed = std::make_unique<ds::CommittedStore<Memory>>(m, 1, 2, 4, kVocab);
        crew->all.push_back(std::move(r));
    }
    return crew;
}

// Distinct keys spread over [0, limit), as the reference's absolute compressed ids.
pr::IndexList picks(unsigned layer, int32_t limit, int32_t shift = 0) {
    pr::IndexList ids;
    ids.fill(-1);
    const int32_t n = std::min<int32_t>(512, limit), step = limit / n;
    for (int32_t i = 0; i < n; ++i) ids[size_t(i)] = (i * step + int32_t(layer % step) + shift) % limit;
    return ids;
}
// The card writes ids behind the 128 rows of the layer's own window.
void put_list(Rank& r, unsigned at, unsigned row, const pr::IndexList& ids) {
    pr::IndexList card;
    std::transform(ids.begin(), ids.end(), card.begin(), [](int32_t id) { return id < 0 ? id : id + 128; });
    std::string err;
    CHECK(r.committed_device.write(r.lists[at] + (Bytes(row) * kListWidth + 128) * 4, card.data(), sizeof(card), err));
}
bool take(Rank& r, unsigned row, int32_t p, unsigned rows, pr::Capture& out, std::string& err) {
    return pr::capture(r.committed_device, r.views, row, p, rows, r.final_hidden, r.rope, kPositions, out, err);
}
bool take_whole(Rank& r, unsigned row, int32_t p, unsigned rows, pr::Capture& out, std::string& err) {
    return pr::capture(r.committed_device, r.views, row, p, rows, r.final_hidden, r.rope, kPositions, out, err, false);
}

// Capture, stage and commit on every rank, then the backend's pin. Returns the lists each rank would draft from.
using Held = std::array<std::array<pr::IndexList, 2>, 4>;
bool draft_inputs(Crew& crew, ds::Dsv41DSpine2Backend& backend, unsigned row, int32_t p, unsigned rows, Held& held,
                  std::string& err) {
    std::vector<int32_t> history(size_t(p) + 1, 7);
    pr::Directory directory;
    directory.ratio = 1;
    directory.leaves.assign(size_t(p) + 1, 0x100);
    directory.pages.assign((history.size() + 127) / 128, 0);
    for (auto& r : crew.all) {
        pr::Capture row_data;
        if (!take(*r, row, p, rows, row_data, err)) return false;
        row_data.taps.assign(4 * 5120, 0);
        if (!r->committed->stage(0, p, std::move(row_data), err) ||
            !r->committed->commit(0, 1, 0, history, directory, err)) return false;
    }
    const std::array<sp::Chat, 1> chats{{{0, p + 1, 9, 1}}};
    sp::BatchViews views{};
    if (!backend.pin_linear(crew, chats, ds::Dsv41DSpine2Backend::kMaskToken, views, err)) return false;
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned j = 0; j < 2; ++j)
            if (!crew.all[i]->committed_device.read(views[i].indices[j], held[i][j].data(), 2048, err)) return false;
    backend.release(crew);
    return true;
}

constexpr sp::Settings kSettings{kVocab, 128799, 1, 128, 1, 4};

// ---------------------------------------------------------------- the W48 failure

struct Failure {
    unsigned row, rows;
    int32_t p;
    const char* text;
};
constexpr Failure kFailures[] = {
    {1554, 2048, 3602, "DSpine2: out-of-range compressed index (L32 row=1554 p=3602 lim=3603 i=0 id=0)"},
    {2047, 2048, 4095, "DSpine2: out-of-range compressed index (L32 row=2047 p=4095 lim=4096 i=0 id=0)"},
};

// Rank 3's attention shard holds the last prompt rows, so only its lists were made. The other ranks hold zeros.
void test_w48_failure(const banz::rope::Table& table) {
    for (const auto& f : kFailures) {
        auto crew = make_crew(f.rows, table);
        const pr::IndexList want[2] = {picks(36, f.p + 1), picks(32, f.p + 1)};
        for (unsigned at = 0; at < 2; ++at) put_list(*crew->all[3], at, f.row, want[at]);

        for (unsigned i = 0; i < 4; ++i) {  // the old rule: every rank's own row must be right
            pr::Capture out;
            std::string err;
            CHECK(take_whole(*crew->all[i], f.row, f.p, f.rows, out, err) == (i == 3));
            if (i < 3) CHECK_OK(err == f.text, err);
        }
        ds::Dsv41DSpine2Backend backend(kSettings);
        Held held{};
        std::string err;
        CHECK_OK(draft_inputs(*crew, backend, f.row, f.p, f.rows, held, err), err);
        for (const auto& rank : held) CHECK(rank[0] == want[0] && rank[1] == want[1]);
        CHECK(backend.dropped_lists() == 0);
    }
}

// A rank whose row holds an older, well formed list: the value check alone would draft from wrong rows.
void test_old_list(const banz::rope::Table& table) {
    const auto& f = kFailures[0];
    pr::IndexList none;
    none.fill(-1);
    for (bool same : {false, true}) {
        auto crew = make_crew(f.rows, table);
        for (unsigned at = 0; at < 2; ++at) put_list(*crew->all[3], at, f.row, picks(at ? 32 : 36, f.p + 1));
        put_list(*crew->all[1], 1, f.row, picks(32, f.p + 1, same ? 0 : 1));
        ds::Dsv41DSpine2Backend backend(kSettings);
        Held held{};
        std::string err;
        CHECK_OK(draft_inputs(*crew, backend, f.row, f.p, f.rows, held, err), err);
        for (const auto& rank : held)
            CHECK(rank[0] == picks(36, f.p + 1) && rank[1] == (same ? picks(32, f.p + 1) : none));
        CHECK(backend.dropped_lists() == (same ? 0u : 1u));
    }
}

void test_whole_launches(const banz::rope::Table& table) {
    // A verify step is never cut: all ranks hold the list, nothing is rewritten, and a bad id still fails.
    auto crew = make_crew(9, table);
    for (auto& r : crew->all)
        for (unsigned at = 0; at < 2; ++at) put_list(*r, at, 4, picks(at ? 32 : 36, 3000));
    ds::Dsv41DSpine2Backend backend(kSettings);
    Held held{};
    std::string err;
    CHECK_OK(draft_inputs(*crew, backend, 4, 2999, 9, held, err), err);
    for (const auto& rank : held) CHECK(rank[0] == picks(36, 3000) && rank[1] == picks(32, 3000));
    auto broken = picks(36, 3000);
    broken[17] = 3000;
    put_list(*crew->all[2], 0, 4, broken);
    pr::Capture out;
    CHECK(!take(*crew->all[2], 4, 2999, 9, out, err));
    CHECK_OK(err.find("(L36 row=4 p=2999 lim=3000 i=17 id=3128)") != err.npos, err);

    // Up to 512 rows every row is picked, so a cut launch needs no list from the card.
    auto batch = make_crew(2048, table);
    ds::Dsv41DSpine2Backend other(kSettings);
    pr::IndexList all, most;
    pr::every_row(all, 512);
    pr::every_row(most, 100);
    CHECK(all[0] == 0 && all[511] == 511 && most[99] == 99 && most[100] == -1);
    CHECK_OK(draft_inputs(*batch, other, 300, 511, 2048, held, err), err);
    for (const auto& rank : held) CHECK(rank[0] == all && rank[1] == all);
}

void test_settle_rules() {
    const auto whole = picks(36, 3603);
    pr::IndexList open = whole, unmade, out{};
    std::transform(open.begin(), open.end(), open.begin(), pr::unproven);
    unmade.fill(pr::kUnmadeRow);
    const std::span<const int32_t, 512> f(whole), u(open), n(unmade);
    for (int32_t id : {-1, 0, 1, 3602, 1 << 24}) CHECK(pr::proven(pr::unproven(id)) == id);
    CHECK(std::all_of(open.begin(), open.end(), [](int32_t id) { return id < 0; }));
    pr::Settled how{};
    std::string err;
    CHECK(pr::settle_list({f, f, f, f}, out, how, err) && how == pr::Settled::untouched);
    for (unsigned owner = 0; owner < 4; ++owner) {
        std::array<std::span<const int32_t, 512>, 4> copies{n, n, n, n};
        copies[owner] = u;
        CHECK(pr::settle_list(copies, out, how, err) && how == pr::Settled::agreed && out == whole);
    }
    CHECK(pr::settle_list({n, n, n, n}, out, how, err) && how == pr::Settled::lost && out[0] == -1 && out[511] == -1);
    CHECK(!pr::settle_list({f, f, u, f}, out, how, err) && !err.empty());
    CHECK(pr::launch_may_cut(true, 512) && !pr::launch_may_cut(true, 511) && !pr::launch_may_cut(false, 2048));
}

// ---------------------------------------------------------------- phase, row and token positions

void test_capture_rows(const banz::rope::Table& table) {
    const unsigned rows = 9, row = 6;
    const int32_t p = 3602;
    auto crew = make_crew(rows, table);
    auto& r = *crew->all[0];
    std::string err;
    for (unsigned at = 0; at < 2; ++at) put_list(r, at, row, picks(at ? 32 : 36, p + 1));
    for (unsigned i = 0; i < rows; ++i) {
        const std::vector<uint16_t> hidden(5120, uint16_t(100 + i));
        CHECK(r.committed_device.write(r.final_hidden + Bytes(i) * 10240, hidden.data(), 10240, err));
    }
    pr::Capture out;
    CHECK_OK(take(r, row, p, rows, out, err), err);
    CHECK(out.final_hidden[0] == 100 + row && out.final_hidden[5119] == 100 + row);
    CHECK(out.limit == p + 1);  // the newest committed row is p, the drafted anchor sits at p + 1
    // torch.view_as_complex order: cosine then sine of each of the 32 pairs, at the newest row's position.
    for (unsigned i = 0; i < 32; ++i) {
        const double angle = double(float(p) * float(1.0 / std::pow(10000.0, 2.0 * i / 64.0)));
        CHECK(std::abs(out.phase[2 * i] - std::cos(angle)) < 1e-3 && std::abs(out.phase[2 * i + 1] - std::sin(angle)) < 1e-3);
    }
    CHECK(!take(r, rows, p, rows, out, err) && !take(r, row, int32_t(kPositions), rows, out, err));

    pr::Epochs epochs(1);
    pr::VA epoch = 0;
    CHECK(epochs.advance(0, 5, 0, size_t(p) + 1, [](pr::VA) { return true; }, err));
    CHECK(epochs.resolve(0, 5, p + 1, epoch, err) && epoch == 1);
    CHECK(!epochs.resolve(0, 5, p, epoch, err) && !epochs.resolve(0, 5, p + 2, epoch, err));
    CHECK(!epochs.resolve(0, 6, p + 1, epoch, err));
}

// A deterministic target: its next token is a function of the whole text before it.
sp::Token next_token(const std::vector<sp::Token>& text) {
    std::uint64_t h = 1469598103934665603ull;
    for (auto t : text) h = (h ^ std::uint64_t(t)) * 1099511628211ull;
    return sp::Token(2 + h % 100000);
}
struct SerialTarget {
    const std::vector<sp::Token>& chain;  // [anchor, y0 .. y7]
    int32_t start;
    std::optional<std::vector<sp::Token>> fork(const std::vector<sp::Token>& text) { return text; }
    bool append_direct(std::vector<sp::Token>& text, dc::Row row, sp::Token& next) {
        CHECK(row.token == chain[row.node] && row.position == start + int32_t(row.node) && text.size() == size_t(row.position));
        text.push_back(row.token);
        next = next_token(text);
        return true;
    }
    bool ready(const std::vector<sp::Token>&, const dc::Result&) { return true; }
};
sv::Outcome verify(const std::vector<sp::Token>& committed, sp::Token anchor, std::span<const sp::Token> drafts) {
    std::vector<sp::Token> chain{anchor};
    chain.insert(chain.end(), drafts.begin(), drafts.end());
    const auto start = int32_t(committed.size());
    SerialTarget port{chain, start};
    auto live = committed;
    const auto out = sv::verify_sidecar_chain(sc::DSpine2Config::from("1", "none"), {anchor, drafts, kVocab},
                                              sv::chain_options(start, 128, 1, 1), live, port);
    CHECK(out.status == dc::Status::committed && live.size() == committed.size() + out.kv_rows);
    return out;
}
void test_verify_alignment() {
    std::vector<sp::Token> text(603, 11);
    const size_t p = text.size();
    for (unsigned i = 0; i < 12; ++i) text.push_back(next_token(text));
    const std::vector<sp::Token> committed(text.begin(), text.begin() + long(p));
    const auto drafts = [&](size_t first) {
        const auto at = text.begin() + long(first);
        return std::vector<sp::Token>(at, at + 8);
    };
    // y_j is the token after row p + j, so a perfect drafter keeps all eight and the ninth row gives the bonus.
    const auto full = verify(committed, text[p], drafts(p + 1));
    CHECK(full.accepted == 8 && full.next_anchor == text[p + 9] && full.emitted_count == 9);
    CHECK(verify(committed, text[p], drafts(p)).accepted == 0);      // one early: y0 repeats the anchor
    CHECK(verify(committed, text[p], drafts(p + 2)).accepted == 0);  // one late
    for (unsigned k = 0; k < 8; ++k) {
        auto y = drafts(p + 1);
        y[k] = y[k] == 5 ? 6 : 5;
        const auto cut = verify(committed, text[p], y);
        CHECK(cut.accepted == k && cut.next_anchor == text[p + 1 + k]);
    }
}

int contracts() {
    banz::rope::Table table;
    std::string err;
    ::ge::RopeTableKey key{};
    key.theta = 10000.0;
    key.rotary_dim = 64;
    CHECK_OK(banz::rope::build_table(key, kPositions, table, &err), err);
    CHECK(table.width == 128);
    test_w48_failure(table);
    test_old_list(table);
    test_whole_launches(table);
    test_settle_rules();
    test_capture_rows(table);
    test_verify_alignment();
    return 0;
}

// ---------------------------------------------------------------- the real pack

struct Recorder final : sp::LaunchPort {
    std::array<std::set<std::string_view>, 4> tensors;
    unsigned translators = 0;
    bool prepare(const sp::Quad& q, std::string&) override {
        for (unsigned i = 0; i < 4; ++i)
            for (const auto& v : q[i].inputs)
                if (v.weight) tensors[i].insert(v.name);
        if (q[0].op == sp::Op::translate) {  // both forms of the state reach the lowering
            ++translators;
            CHECK(q[0].inputs[0].name == "state" && q[0].inputs[1].name == "read_norm");
        }
        return true;
    }
    bool pin(std::span<const sp::Chat>, sp::Token, sp::BatchViews&, std::string&) override { return false; }
    bool launch(const sp::Quad&, const sp::BatchViews&, std::string&) override { return false; }
    bool collect(const std::array<sp::View, 4>&, std::span<sp::Tokens>, std::string&) override { return false; }
    void release() noexcept override {}
};

int pack(const char* folder) {
    if (!std::filesystem::exists(std::filesystem::path(folder) / "dspine2_manifest.json")) {
        std::printf("no pack at %s, skipped\n", folder);
        return 77;
    }
    const auto cfg = sc::DSpine2Config::from("1", folder);
    std::array<sc::DSpine2SidecarState, 4> states;
    std::array<std::string, 4> errs;
    std::array<std::future<bool>, 4> jobs;
    for (unsigned i = 0; i < 4; ++i)
        jobs[i] = std::async(std::launch::async, [&, i] { return sc::load_sidecar(cfg, {i, 4, true}, states[i], &errs[i]); });
    bool loaded = true;
    for (unsigned i = 0; i < 4; ++i) {
        const bool ok = jobs[i].get();
        CHECK_OK(ok, errs[i]);
        loaded = loaded && ok;
    }
    if (!loaded) return 1;
    std::array<sp::Rank, 4> ranks;
    for (unsigned i = 0; i < 4; ++i) {
        const auto& s = states[i];
        CHECK(s.tensors.size() == 728 && s.header.world == 4 && s.header.rank == i);
        Bytes end = 0;
        for (const auto& t : s.tensors) {
            CHECK(t.offset % 256 == 0 && t.offset >= end);
            end = t.offset + t.nbytes;
        }
        CHECK(end <= s.header.data_bytes);
        ranks[i] = sp::Rank::loaded(s, 0x100000000ull, 0x200000000ull, 57409024,
                                    sp::Memory{0, s.manifest.replaces_aligned_bytes, s.header.data_bytes, 0, 0});
    }
    Recorder port;
    sp::DSpine2StageRunner runner;
    std::string err;
    CHECK_OK(runner.bind(ranks, {kVocab, 128799, 1, 128, 1, 16}, port, err), err);
    for (const auto& used : port.tensors) CHECK(used.size() == 728);
    CHECK(port.translators == 2);
    return 0;
}
}  // namespace parity

int main(int argc, char** argv) {
    // The switches of the failing W48 run. They are read once, before the first capture.
    setenv("BANZ_CORE_LIST_NEED", "2", 1);
    setenv("BANZ_CORE_EARLY_SHARD_LIST", "1", 1);
    const std::string mode = argc > 1 ? argv[1] : "contracts";
    int status = 2;
    if (mode == "contracts") status = parity::contracts();
    if (mode == "pack" && argc > 2) status = parity::pack(argv[2]);
    if (status == 2) std::fprintf(stderr, "usage: %s contracts | pack <folder>\n", argv[0]);
    std::printf("%s: %d checks, %d failures\n", mode.c_str(), parity::g_checks, parity::g_failures);
    return parity::g_failures ? 1 : status;
}
