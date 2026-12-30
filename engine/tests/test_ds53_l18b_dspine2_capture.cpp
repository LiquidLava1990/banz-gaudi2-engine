// SPDX-License-Identifier: Apache-2.0
// What the DSpine2-b8 drafter reads after live steps, on four simulated ranks. No device is opened.
//
// A made-up target writes each launch row where the cards do: the pinned taps and step.final of the launch's own plan, the
// window rings, the layer 20 pool and the index lists. The tracked capture, stage, epoch, commit, rollback and pin code
// carries the rows on, and every value the drafter would read is compared with the row that belongs there. Refused rows
// and rows of older chats stay in card memory, as they do live, so reading a wrong row shows as a wrong value.
//   live <ring>   prompts, verify steps with every kept count, two chats a launch, reset, prefix rollback
//   epochs        what a proposal and a publication refuse
//   exchange      the TP4 sum, join and candidate merge
//   head          the vocabulary picks of the matrix engine path, with the lane shuffle as the hardware documents it
#include "../../tools/banz_dsv41_dspine2_port_core.hpp"
#include "../../tools/banz_dsv41_dspine2_backend.hpp"
#include "../../tools/banz_dsv41_dspine2_committed.hpp"
#include "banz/core/direct/model_driver.hpp"
#include "banz/core/session/tap_stage.hpp"
#include "banz/core/stream_mean.hpp"
#include "banz/rope_table.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <span>

// ---------------------------------------------------------------- four simulated ranks

namespace sim {
namespace ds = banz::dsv41::dspine2;
using ds::Bytes;

struct Copy {
    void* to;
    const void* from;
    Bytes bytes;
};
// Card memory as separate blocks. An access outside a block fails as a stray DMA would, and an asynchronous copy lands
// only when it is waited for.
struct Device {
    std::map<Bytes, std::vector<unsigned char>> blocks;
    std::map<std::uint64_t, Copy> pending;
    std::vector<unsigned char> scratch = std::vector<unsigned char>(1u << 20);
    Bytes next = 0x1000000;
    std::uint64_t tickets = 0;
    static constexpr Bytes kScratch = Bytes(1) << 40;

    Bytes make(Bytes n) {
        const Bytes va = next;
        blocks.emplace(va, std::vector<unsigned char>(n));
        next += (n + 0xFFFF) & ~Bytes(0xFFFF);
        return va;
    }
    unsigned char* at(Bytes va, Bytes n) {
        auto it = blocks.upper_bound(va);
        if (it == blocks.begin()) return nullptr;
        --it;
        const Bytes off = va - it->first;
        return off + n <= it->second.size() ? it->second.data() + off : nullptr;
    }
    ds::OwnedVA allocate(Bytes n, std::string&) {
        const Bytes va = make(n);
        return {va, n, std::shared_ptr<void>(this, [this, va](void*) { blocks.erase(va); })};
    }
    bool copy(Bytes va, void* host, Bytes n, bool up, std::string& err) {
        auto* card = at(va, n);
        if (!card) return (err = up ? "stray write" : "stray read", false);
        std::memcpy(up ? card : host, up ? host : card, n);
        return true;
    }
    bool read(Bytes va, void* out, Bytes n, std::string& err) { return copy(va, out, n, false, err); }
    bool write(Bytes va, const void* in, Bytes n, std::string& err) { return copy(va, const_cast<void*>(in), n, true, err); }

    bool is_open() const { return true; }
    bool poisoned() const { return false; }
    void mark_poisoned() {}
    std::uint64_t compute_cg_target() const { return 0; }
    bool wait_chain(std::string*) { return true; }
    bool wait_compute_cg(std::uint64_t, double, std::string*) { return true; }
    unsigned char* scratch_host_ptr() { return scratch.data(); }
    Bytes scratch_dev_va() const { return kScratch; }
    Bytes scratch_bytes() const { return scratch.size(); }
    bool memcpy_h2d(Bytes va, Bytes host, Bytes n, void*, std::string* err) {
        return copy(va, scratch.data() + (host - kScratch), n, true, *err);
    }
    bool memcpy_d2h(Bytes host, Bytes va, Bytes n, void*, std::string* err) {
        return copy(va, scratch.data() + (host - kScratch), n, false, *err);
    }
    template<class Direction>
    bool submit_pdma_async(Direction, Bytes to, Bytes from, Bytes n, std::uint64_t* ticket, std::string* err) {
        const auto* card = at(from, n);
        if (!card || to < kScratch || to - kScratch + n > scratch.size()) return (*err = "stray copy", false);
        pending[*ticket = ++tickets] = {scratch.data() + (to - kScratch), card, n};
        return true;
    }
    template<class Direction>
    bool wait_pdma_cg(Direction, std::uint64_t ticket, double, std::string*) {
        const auto it = pending.find(ticket);
        if (it == pending.end()) return true;
        std::memcpy(it->second.to, it->second.from, it->second.bytes);
        pending.erase(it);
        return true;
    }
};

struct Kv {
    int layer, kv_source;
    unsigned ratio, read_ratio, kv_row, window, ring, slots, pool_rows, write_blocks;
    Bytes comp_va, cache_va, pool_va;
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
}  // namespace sim

// The name the lowering knows a rank by.
namespace banz::dsv41::session {
struct Rank {
    unsigned rank = 0;
    int driver = 0, mtp_compact_moe = 0;
    sim::Group* reduce = nullptr;
    struct { sim::Group* group = nullptr; } dspine2_target;
    struct Card {
        sim::Device device;
        sim::Device& dev() { return device; }
    } card;
    sim::Device& committed_device = card.device;
    std::unique_ptr<dspine2::CommittedStore<sim::Device>> committed;
    sim::Views views;
    dspine2::Bytes pool_va = 0, slot_bytes = 0, pool_bytes = 0, rope = 0, arena = 0;
};
inline bool dspine2_committed_inputs(const Rank& r, std::span<const core::drafts::spine::Chat> chats, dspine2::CommittedInputs& out,
                                     std::shared_ptr<void>& lease, std::string& err) {
    return r.committed->pin(r, chats, out, lease, err);
}
}  // namespace banz::dsv41::session
#include "../../tools/banz_dsv41_dspine2_compile.hpp"

namespace {
namespace ds = banz::dsv41::dspine2;
namespace pr = ds::producer;
namespace sp = banz::core::drafts::spine;
namespace cs = banz::core::session;
namespace act = banz::act;
using ds::Bytes;
using banz::dsv41::session::Rank;
using sim::Device;
using sim::Group;

int g_checks = 0, g_failures = 0;
bool check(bool ok, const char* what, int line, const std::string& note = {}) {
    ++g_checks;
    if (!ok && ++g_failures <= 20) std::fprintf(stderr, "FAIL line %d: %s %s\n", line, what, note.c_str());
    return ok;
}
#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)
// The note is read after the condition, which may set it.
#define CHECK_OK(cond, note) \
    [&] { const bool ok = static_cast<bool>(cond); return check(ok, #cond, __LINE__, note); }()

constexpr unsigned kHidden = 5120, kKv = 512, kStreams = 4, kTaps = 4, kWindow = 128, kSlots = 2, kPageRows = 128;
constexpr unsigned kPages = 24, kPositions = kPages * kPageRows, kListWidth = 640, kVocab = 129280;
constexpr int kMask = 128799;
constexpr Bytes kRowBytes = kKv * 2;

struct Crew {
    Group group;
    std::vector<std::unique_ptr<Rank>> all;
    const std::vector<std::unique_ptr<Rank>>& ranks() const { return all; }
    template<class Job> bool dspine2_cards(const Job& job, std::string& err) {
        for (unsigned i = 0; i < all.size(); ++i) if (!job(i, err)) return false;
        return true;
    }
};

// ---------------------------------------------------------------- the plans of the launch sizes

// The buffers a launch of `count` rows keeps to its end, named and pinned by the code the driver uses.
struct Plan {
    struct Spec {
        struct { std::uint32_t hc_mult = kStreams; } residual;
        std::uint32_t hidden_size = kHidden;
    };
    struct Graph {
        Spec s;
        const Spec& spec() const { return s; }
    };
    unsigned count;
    act::ActivationPlan plan;
    std::vector<std::string> taps;
    Graph g;

    explicit Plan(unsigned n) : count(n) {
        for (unsigned l = 0; l < 40; ++l) buffer("L" + std::to_string(l) + ".hc", Bytes(n) * kStreams * kHidden * 2);
        buffer("step.final", Bytes(n) * kHidden * 2);
        plan.arena_bytes = Bytes(n) * kStreams * kHidden * 2;  // the planner reuses the space: every buffer starts at 0
        std::vector<std::uint32_t> executed(40);
        std::iota(executed.begin(), executed.end(), 0u);
        std::string err;
        CHECK_OK(banz::core::direct::hidden_tap_buffers(executed, {21u, 37u, 38u, 39u}, taps, &err), err);
        auto pinned = taps;
        pinned.emplace_back(pr::final_output);
        CHECK_OK(banz::core::direct::pin_buffers(plan, pinned, &err), err);
    }
    void buffer(std::string name, Bytes bytes) {
        act::PlannedBuffer b;
        b.name = std::move(name);
        b.bytes = bytes;
        plan.buffers.push_back(std::move(b));
    }
    const Graph& graph() const { return g; }
    const std::vector<std::string>& tap_buffers() const { return taps; }
    const act::ActivationPlan& activation_plan() const { return plan; }
    unsigned rows() const { return count; }
};

// ---------------------------------------------------------------- the made-up target

enum Kind : unsigned { kTap = 1, kFinal = 8, kKeys = 16, kLatent = 32 };

// A row's values depend on what it is, its position and the launch row (`stamp`) that wrote it.
std::uint64_t seed(unsigned kind, int32_t p, std::uint32_t stamp) {
    std::uint64_t x = (std::uint64_t(kind) << 56) ^ (std::uint64_t(std::uint32_t(p)) << 28) ^ stamp;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
std::vector<uint16_t> raw_row(unsigned kind, int32_t p, std::uint32_t stamp, unsigned width) {
    std::vector<uint16_t> out(width);
    const auto s = seed(kind, p, stamp);
    for (unsigned u = 0; u < width; ++u) out[u] = uint16_t((s >> 7) + u * (2 * (s & 0x3FF) + 1));
    return out;
}
uint16_t bf16(unsigned n) { return uint16_t(std::bit_cast<std::uint32_t>(float(n)) >> 16); }
// Whole numbers whose mean over the four streams is exact.
std::vector<uint16_t> tap_mean(unsigned tap, int32_t p, std::uint32_t stamp) {
    auto out = raw_row(kTap + tap, p, stamp, kHidden);
    for (auto& v : out) v = bf16(32 + v % 64);
    return out;
}
std::vector<uint16_t> tap_streams(unsigned tap, int32_t p, std::uint32_t stamp) {
    static constexpr int off[kStreams] = {-8, 8, -4, 4};
    const auto base = raw_row(kTap + tap, p, stamp, kHidden);
    std::vector<uint16_t> out;
    for (int d : off) for (auto v : base) out.push_back(bf16(unsigned(32 + v % 64 + d)));
    return out;
}
// Up to 512 distinct ids over [0, limit), another set for each layer.
pr::IndexList picks(unsigned layer, int32_t limit) {
    pr::IndexList ids;
    ids.fill(pr::kNoIndex);
    const int32_t n = std::min<int32_t>(512, limit), step = limit / n;
    for (int32_t i = 0; i < n; ++i) ids[size_t(i)] = (i * step + int32_t(layer) % step) % limit;
    return ids;
}
void adjust_keys(std::vector<uint16_t>& row) { for (auto& v : row) v ^= 0x0155; }

struct Row {
    unsigned slot;
    int32_t position, token;
    bool wants;
};
struct ChatText {
    std::uint64_t request = 0;
    std::vector<int32_t> tokens;
    std::vector<std::uint32_t> stamps;  // the launch row that wrote each kept position
    std::set<int32_t> captured, adjusted;
};

struct Target {
    const unsigned ring;
    banz::rope::Table table;
    Crew crew;
    std::map<unsigned, Plan> plans;
    ds::Dsv41DSpine2Backend backend{{kVocab, kMask, 1, 128, 1, kSlots}};
    pr::Epochs epochs{kSlots};
    std::array<ChatText, kSlots> chats;
    std::vector<int32_t> pages;
    std::uint32_t stamp = 0;
    std::uint64_t requests = 0;
    unsigned ring_rows, slice_rows;

    explicit Target(unsigned rows) : ring(rows), ring_rows((rows + 127) / 128 * 128), slice_rows(3 * ring_rows + kPositions) {
        ::ge::RopeTableKey key{};
        key.theta = 10000.0;
        key.rotary_dim = 64;
        std::string err;
        CHECK_OK(banz::rope::build_table(key, kPositions, table, &err), err);
        for (unsigned i = 0; i < kSlots * kPages; ++i) pages.push_back(int32_t((i * 11 + 5) % (kSlots * kPages)));
        Bytes arena = 0;
        for (unsigned n : {12u, 24u, 64u}) arena = std::max(arena, plans.try_emplace(n, n).first->second.plan.arena_bytes);
        for (unsigned i = 0; i < 4; ++i) add_rank(i, arena);
    }
    void add_rank(unsigned i, Bytes arena) {
        auto r = std::make_unique<Rank>();
        auto& m = r->card.device;
        r->rank = i;
        m.make(0x10000 * (i + 1));  // no address is the same on two ranks
        r->reduce = r->dspine2_target.group = &crew.group;
        r->slot_bytes = Bytes(slice_rows) * kRowBytes;
        r->pool_bytes = kSlots * r->slot_bytes;
        r->pool_va = m.make(r->pool_bytes);
        r->arena = m.make(arena);
        r->rope = m.make(Bytes(table.positions) * 512);
        std::string err;
        CHECK_OK(m.write(r->rope, table.values.data(), Bytes(table.positions) * 512, err), err);
        const auto kv = [&](int layer, unsigned read, Bytes at) {
            r->views.kv.push_back({layer, 20, 1, read, kKv, kWindow, ring, kSlots, kSlots * slice_rows, kPages, 0, at, r->pool_va});
        };
        kv(20, 0, r->pool_va);
        kv(32, 1, r->pool_va);
        kv(36, 1, r->pool_va);
        for (unsigned k = 0; k < 3; ++k) kv(int(37 + k), 1, r->pool_va + Bytes(k) * ring_rows * kRowBytes);
        for (int layer : {32, 36})
            r->views.indexer.push_back({layer, 20, 1, kListWidth, 64, nullptr, m.make(64 * kListWidth * 4)});
        r->committed = std::make_unique<ds::CommittedStore<Device>>(m, kSlots, 2, 4, kVocab);
        crew.all.push_back(std::move(r));
    }

    // Slot `slot`'s write table: its pages in an order of their own.
    std::vector<int32_t> blocks(unsigned slot) const {
        std::vector<int32_t> out(kPages);
        for (unsigned b = 0; b < kPages; ++b)
            out[b] = int32_t((slot * slice_rows + 3 * ring_rows) / kPageRows + (b * 7 + 3 + slot) % kPages);
        return out;
    }
    std::span<const int32_t> pages_of(unsigned slot) const { return std::span(pages).subspan(slot * kPages, kPages); }

    // The card's side of one launch. Returns the stamp of its first row.
    std::uint32_t write_rows(const Plan& plan, const std::vector<Row>& rows) {
        const auto first = stamp + 1;
        std::string err;
        const auto put = [&](Rank& r, Bytes va, const auto& v, size_t n) {
            CHECK_OK(r.card.device.write(va, v.data(), n * sizeof v[0], err), err);
        };
        for (unsigned j = 0; j < rows.size(); ++j) {
            const auto& w = rows[j];
            const auto p = w.position;
            ++stamp;
            std::vector<std::vector<uint16_t>> streams, keys;
            for (unsigned t = 0; t < kTaps; ++t) streams.push_back(tap_streams(t, p, stamp));
            for (unsigned k = 0; k < 3; ++k) keys.push_back(raw_row(kKeys + k, p, stamp, kKv));
            const auto final = raw_row(kFinal, p, stamp, kHidden), latent = raw_row(kLatent, p, stamp, kKv);
            const auto block = blocks(w.slot)[size_t(p) / kPageRows];
            for (auto& r : crew.all) {
                for (unsigned t = 0; t < kTaps; ++t)
                    put(*r, r->arena + plan.plan.find(plan.taps[t])->offset + Bytes(j) * kStreams * kHidden * 2, streams[t],
                        kStreams * kHidden);
                put(*r, r->arena + plan.plan.find("step.final")->offset + Bytes(j) * kHidden * 2, final, kHidden);
                for (unsigned k = 0; k < 3; ++k)
                    put(*r, r->views.kv[3 + k].cache_va + w.slot * r->slot_bytes + Bytes(unsigned(p) % ring) * kRowBytes,
                        keys[k], kKv);
                put(*r, r->pool_va + (Bytes(block) * kPageRows + unsigned(p) % kPageRows) * kRowBytes, latent, kKv);
                for (const auto& idx : r->views.indexer) {  // the card writes ids behind the layer's own window rows
                    auto ids = picks(unsigned(idx.layer), p + 1);
                    for (auto& id : ids) if (id >= 0) id += int32_t(kWindow);
                    put(*r, idx.list_va + (Bytes(j) * kListWidth + kWindow) * 4, ids, ids.size());
                }
            }
        }
        return first;
    }

    // The tap sink of a drafter session: the rows a step reads back, with their row number in the launch.
    bool sink(Rank& r, const Plan& plan, const std::vector<Row>& rows, std::string& err) {
        auto& dev = r.card.device;
        unsigned final_rows = 0;
        const auto final = pr::final_base(plan.plan, r.arena, plan.count, err, &final_rows);
        if (!final) return false;
        for (unsigned j = 0; j < rows.size(); ++j) {
            if (!rows[j].wants) continue;
            pr::Capture row;
            cs::TapRead t;
            if (!pr::capture(dev, r.views, j, rows[j].position, final_rows, final, r.rope, table.positions, row, err) ||
                !cs::tap_read(plan, r.arena, j, 1u, t, err)) return false;
            row.taps.resize(size_t(kTaps) * kHidden);
            const cs::HostHalves halves{dev.scratch.data(), Device::kScratch, dev.scratch.size() / 2, {}};
            if (!cs::read_raw_taps(dev, t, halves, row.taps, err) ||
                !r.committed->stage(rows[j].slot, rows[j].position, std::move(row), err)) return false;
        }
        return true;
    }
    std::uint32_t launch(const std::vector<Row>& rows) {
        const auto& plan = plans.lower_bound(unsigned(rows.size()))->second;
        const auto first = write_rows(plan, rows);
        std::string err;
        for (auto& r : crew.all) CHECK_OK(sink(*r, plan, rows, err), err);
        return first;
    }
    // The kept rows become the drafter's, on every rank under one epoch.
    bool publish(unsigned slot, unsigned first, std::string& err) {
        const auto& c = chats[slot];
        return epochs.advance(slot, c.request, first, c.tokens.size(), [&](pr::VA epoch) {
            for (auto& r : crew.all) {
                pr::Directory d;
                const auto table_of = blocks(slot);
                if (!pr::directory(*pr::layer20(r->views), r->pool_va, r->pool_bytes, slot, unsigned(c.tokens.size()), table_of,
                                   pages_of(slot), true, d, err) ||
                    !r->committed->commit(slot, epoch, first, c.tokens, d, err)) return false;
            }
            return true;
        }, err);
    }
    static int32_t token(unsigned slot, int32_t p) { return int32_t((unsigned(p) * 7919u + slot * 31u) % kVocab); }

    // Positions from..to-1 of a prompt in pieces of at most 64 rows. Only the last row is read back.
    void prompt(unsigned slot, unsigned from, unsigned to) {
        auto& c = chats[slot];
        for (unsigned at = from; at < to;) {
            std::vector<Row> rows;
            for (; at < to && rows.size() < 64; ++at) rows.push_back({slot, int32_t(at), token(slot, int32_t(at)), at + 1 == to});
            const auto first = launch(rows);
            for (unsigned j = 0; j < rows.size(); ++j) {
                c.tokens.push_back(rows[j].token);
                c.stamps.push_back(first + j);
            }
        }
        c.captured.insert(int32_t(to) - 1);
        std::string err;
        CHECK_OK(publish(slot, 0, err), err);
    }
    void open(unsigned slot, unsigned length) {
        for (auto& r : crew.all) r->committed->reset(slot);
        epochs.reset(slot);
        chats[slot] = {};
        chats[slot].request = ++requests;
        prompt(slot, 0, length);
    }
    // One step: nine rows a chat, of which each chat keeps the anchor's and those of its accepted drafts.
    void verify(const std::vector<std::pair<unsigned, unsigned>>& kept) {
        std::vector<Row> rows;
        for (const auto& [slot, n] : kept)
            for (int32_t j = 0; j < 9; ++j) {
                const auto p = int32_t(chats[slot].tokens.size()) + j;
                rows.push_back({slot, p, token(slot, p + 3), true});
            }
        const auto first = launch(rows);
        for (unsigned k = 0; k < kept.size(); ++k) {
            auto& c = chats[kept[k].first];
            const auto before = unsigned(c.tokens.size());
            for (unsigned j = 0; j < kept[k].second; ++j) {
                c.captured.insert(int32_t(c.tokens.size()));
                c.tokens.push_back(rows[9 * k + j].token);
                c.stamps.push_back(first + 9 * k + j);
            }
            std::string err;
            CHECK_OK(publish(kept[k].first, before, err), err);
        }
    }
    // Back to a shared prefix, as a returning chat or a cut does: the rest is run again.
    void rollback(unsigned slot, unsigned to) {
        auto& c = chats[slot];
        const bool newer = to < c.tokens.size();
        epochs.rollback(slot, to);
        for (auto& r : crew.all) r->committed->rollback(slot, to);
        std::uint64_t epoch = 0;
        std::string err;
        CHECK(epochs.resolve(slot, c.request, int32_t(c.tokens.size()), epoch, err) == !newer);
        if (!newer) return;
        c.tokens.resize(to);
        c.stamps.resize(to);
        c.captured.clear();
        c.adjusted.clear();
    }

    // ---------------------------------------------------------------- what the drafter would read

    // Row p of one stage's window as the gather should show it.
    std::vector<uint16_t> keys_of(const ChatText& c, unsigned stage, int32_t p) const {
        auto row = raw_row(kKeys + stage, p, c.stamps[size_t(p)], kKv);
        if (c.adjusted.count(p)) adjust_keys(row);
        return row;
    }
    template<class T>
    std::vector<T> read(Rank& r, Bytes va, size_t n) {
        std::vector<T> out(n);
        std::string err;
        CHECK_OK(r.card.device.read(va, out.data(), n * sizeof(T), err), err);
        return out;
    }
    void compare(Rank& r, const sp::TargetViews& v, unsigned at, unsigned slot) {
        const auto& c = chats[slot];
        const auto end = int32_t(c.tokens.size()), p = end - 1;
        const auto s = c.stamps.back();
        const std::string who = "rank " + std::to_string(r.rank) + " slot " + std::to_string(slot) + " end " + std::to_string(end);
        CHECK(v.embed == 2 && v.head == 4);
        for (unsigned t = 0; t < kTaps; ++t)
            CHECK_OK(read<uint16_t>(r, v.taps[t] + at * kHidden * 2, kHidden) == tap_mean(t, p, s), who + " tap " + std::to_string(t));
        CHECK_OK(read<uint16_t>(r, v.final_hidden + at * kHidden * 2, kHidden) == raw_row(kFinal, p, s, kHidden), who);
        CHECK_OK(read<int32_t>(r, v.limits + at * 4, 1)[0] == end, who);
        const auto phase = read<float>(r, v.phase + at * 256, 64);
        double off = 0;
        for (unsigned i = 0; i < 32; ++i) {
            const double angle = double(float(p) * float(1.0 / std::pow(10000.0, 2.0 * i / 64.0)));
            off = std::max({off, std::abs(phase[2 * i] - std::cos(angle)), std::abs(phase[2 * i + 1] - std::sin(angle))});
        }
        CHECK_OK(off < 1e-3, who);
        for (unsigned k = 0; k < 3; ++k) {
            const auto window = read<uint16_t>(r, v.windows[k] + Bytes(at) * kWindow * kRowBytes, kWindow * kKv);
            std::vector<uint16_t> want(window.size());
            for (int32_t q = std::max(0, end - int32_t(kWindow)); q < end; ++q) {
                const auto row = keys_of(c, k, q);
                std::copy(row.begin(), row.end(), want.begin() + long(unsigned(q) % kWindow * kKv));
            }
            CHECK_OK(window == want, who + " window " + std::to_string(37 + k));
        }
        for (unsigned j = 0; j < 2; ++j) {
            const auto ids = read<int32_t>(r, v.indices[j] + at * 2048, 512), want = [&] {
                const auto list = picks(j ? 32 : 36, end);
                return std::vector<int32_t>(list.begin(), list.end());
            }();
            CHECK_OK(ids == want, who + " list " + std::to_string(j ? 32 : 36));
        }
        const auto pointer = [&](Bytes table_va) { return read<Bytes>(r, table_va + at * 8, 1)[0]; };
        const auto leaves = read<Bytes>(r, pointer(v.global), size_t(end));
        bool same = true;
        for (int32_t q = 0; q < end; ++q)
            same = same && read<uint16_t>(r, leaves[size_t(q)], kKv) == raw_row(kLatent, q, c.stamps[size_t(q)], kKv);
        CHECK_OK(same, who + " layer 20 rows");
        const auto page_ids = read<int32_t>(r, pointer(v.pages), size_t(end + 127) / 128);
        CHECK_OK(std::equal(page_ids.begin(), page_ids.end(), pages_of(slot).begin()), who);
        CHECK_OK(read<int32_t>(r, pointer(v.history), size_t(end)) == c.tokens, who);
    }
    // Pins the chats as a proposal does, compares all four ranks, then puts the residual on the rows that lack it.
    void draft(const std::vector<unsigned>& slots) {
        std::vector<sp::Chat> asked;
        std::string err;
        for (auto slot : slots) {
            std::uint64_t epoch = 0;
            const auto end = int32_t(chats[slot].tokens.size());
            CHECK_OK(epochs.resolve(slot, chats[slot].request, end, epoch, err), err);
            asked.push_back({slot, end, 9, epoch});
        }
        sp::BatchViews views{};
        if (!CHECK_OK(backend.pin_linear(crew, asked, kMask, views, err), err)) return;
        for (auto& r : crew.all) for (unsigned i = 0; i < slots.size(); ++i) compare(*r, views[r->rank], i, slots[i]);
        for (unsigned i = 0; i < slots.size(); ++i) {
            auto& c = chats[slots[i]];
            const auto end = int32_t(c.tokens.size());
            std::vector<int32_t> open;
            for (auto p : c.captured) if (p < end - 1 && p >= end - int32_t(kWindow) && !c.adjusted.count(p)) open.push_back(p);
            for (auto& r : crew.all) {
                const auto owed = r->committed->owed(asked[i]);
                std::vector<int32_t> got;
                for (const auto& row : owed) got.push_back(row.position);
                CHECK(got == open);
                for (const auto p : got) {
                    std::vector<uint16_t> keys;
                    for (unsigned k = 0; k < 3; ++k) {
                        const auto row = raw_row(kKeys + k, p, c.stamps[size_t(p)], kKv);
                        keys.insert(keys.end(), row.begin(), row.end());
                    }
                    const auto it = std::find_if(owed.begin(), owed.end(), [&](const auto& row) { return row.position == p; });
                    CHECK(*it->raw == keys);
                    adjust_keys(keys);
                    const std::span<const uint16_t, ds::AdjustedWindow::row_keys> row(keys);
                    CHECK_OK(r->committed->settle(asked[i], p, row, err), err);
                }
            }
            c.adjusted.insert(open.begin(), open.end());
        }
        backend.release(crew);
    }
};

int live(unsigned ring) {
    Target t(ring);
    t.open(0, 44);  // the length of the short live prompts: no ring wrap, every row in the lists
    t.draft({0});
    for (unsigned kept : {1u, 1u, 9u, 3u, 2u, 1u, 9u, 9u, 5u, 1u, 4u, 6u, 7u, 8u}) {
        t.verify({{0, kept}});
        t.draft({0});
    }
    t.open(1, 603);
    for (unsigned i = 0; i < 24; ++i) {  // two chats a launch, in both orders and at different paces
        const unsigned a = i % 2, b = 1 - a;
        t.verify({{a, 1 + i % 9}, {b, 1 + (i * 5 + 3) % 9}});
        t.draft(i % 3 ? std::vector<unsigned>{b, a} : std::vector<unsigned>{a, b});
    }
    t.open(0, unsigned(t.chats[0].tokens.size()));  // the same positions again: no key of the old chat may come back
    t.draft({0});
    const auto old = t.chats[0].request;
    t.open(0, 20);  // a shorter chat in a slot whose ring and pages still hold the old one
    t.draft({0, 1});
    std::uint64_t epoch = 0;
    std::string err;
    CHECK(!t.epochs.resolve(0, old, 20, epoch, err));
    t.rollback(1, unsigned(t.chats[1].tokens.size()));  // nothing newer: the chat stays as it is
    t.draft({1, 0});
    // Back by as many rows as the ring still holds a whole window behind, at most 40, and on with another text.
    const auto back = unsigned(t.chats[1].tokens.size()) - std::min(ring - kWindow, 40u);
    t.rollback(1, back);
    t.prompt(1, back, back + 11);
    t.draft({1});
    t.verify({{1, 2}, {0, 9}});
    t.draft({0, 1});
    t.open(0, 2165);  // the verify steps cross the end of a ring of one prompt chunk and a window (2176 rows)
    t.draft({0});
    for (unsigned kept : {2u, 1u, 9u, 1u, 7u, 9u}) {
        t.verify({{0, kept}});
        t.draft({0});
    }
    return 0;
}

int epochs() {
    Target t(136);
    std::string err;
    std::uint64_t epoch = 0;
    t.open(0, 40);
    const auto id = t.chats[0].request;
    CHECK(t.epochs.resolve(0, id, 40, epoch, err));
    for (int32_t p : {39, 41, 0, -1}) CHECK(!t.epochs.resolve(0, id, p, epoch, err));
    CHECK(!t.epochs.resolve(0, id + 1, 40, epoch, err) && !t.epochs.resolve(1, id, 40, epoch, err));
    const auto yes = [](pr::VA) { return true; };
    CHECK(!t.epochs.advance(0, id, 39, 41, yes, err) && !t.epochs.advance(0, id + 1, 40, 41, yes, err));
    CHECK(!t.epochs.advance(0, id, 40, 40, yes, err));
    // A publication without the kept row's capture fails, and the chat has no epoch until its whole prefix is published.
    t.chats[0].tokens.push_back(5);
    CHECK(!t.publish(0, 40, err) && err.find("missing kept tap") != err.npos);
    CHECK(!t.epochs.resolve(0, id, 41, epoch, err) && !t.epochs.resolve(0, id, 40, epoch, err));
    t.open(0, 40);
    t.verify({{0, 4}});
    t.draft({0});
    return 0;
}

int exchange() {
    namespace lower = ds::lower;
    constexpr unsigned rows = 3, width = 4096, part = width / 4, span = kVocab / 4, wide = 16;
    Crew crew;
    std::array<Bytes, 4> from{}, to{};
    std::string err;
    for (unsigned i = 0; i < 4; ++i) {
        auto r = std::make_unique<Rank>();
        r->rank = i;
        r->card.device.make(0x10000 * (i + 1));
        from[i] = r->card.device.make(Bytes(rows) * width * 2);
        to[i] = r->card.device.make(Bytes(rows) * width * 2);
        crew.all.push_back(std::move(r));
    }
    const auto run = [&](lower::Exchange kind, unsigned mine, auto value, auto want) {
        for (unsigned i = 0; i < 4; ++i) {
            std::vector<uint16_t> data;
            for (unsigned k = 0; k < rows * mine; ++k) data.push_back(bf16(value(i, k / mine, k % mine)));
            CHECK_OK(crew.all[i]->card.device.write(from[i], data.data(), data.size() * 2, err), err);
        }
        lower::combine(crew, kind, from, to, width, rows);
        std::vector<uint16_t> all;
        for (unsigned k = 0; k < rows * width; ++k) all.push_back(bf16(want(k / width, k % width)));
        for (unsigned i = 0; i < 4; ++i) {
            std::vector<uint16_t> got(all.size());
            CHECK_OK(crew.all[i]->card.device.read(to[i], got.data(), got.size() * 2, err), err);
            CHECK(got == all);
        }
    };
    const auto cell = [](unsigned i, unsigned row, unsigned u) { return 1 + (i * 40 + row * 7 + u) % 60; };
    run(lower::Exchange::join, part, cell, [&](unsigned row, unsigned u) { return cell(u / part, row, u % part); });
    run(lower::Exchange::sum, width, cell, [&](unsigned row, unsigned u) {
        return cell(0, row, u) + cell(1, row, u) + cell(2, row, u) + cell(3, row, u);
    });

    // Rank i scores ids i * 32320 on. Ties across ranks go to the smaller id, and every rank's ids can win.
    lower::Shards shards;
    std::vector<lower::Candidate> pool, merged(rows * wide);
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned row = 0; row < rows; ++row)
            for (unsigned j = 0; j < wide; ++j)
                shards[i].push_back({int32_t(i * span + (j * 2011 + row) % span), float((j * 5 + i * (row == 1)) % 11)});
    lower::merge_candidates(shards, 0, rows, wide, kVocab, merged);
    for (unsigned row = 0; row < rows; ++row) {
        pool.clear();
        for (const auto& s : shards) pool.insert(pool.end(), s.begin() + row * wide, s.begin() + (row + 1) * wide);
        std::sort(pool.begin(), pool.end(), [](const auto& a, const auto& b) {
            return a.score > b.score || (a.score == b.score && a.id < b.id);
        });
        std::set<int32_t> ranks;
        for (unsigned j = 0; j < wide; ++j) {
            const auto& got = merged[row * wide + j];
            CHECK(got.id == pool[j].id && got.score == pool[j].score);
            ranks.insert(got.id / int32_t(span));
        }
        CHECK(ranks.size() > 1);
    }
    return 0;
}

// The two launches that pick a row's best ids from matrix engine scores, against a sort. Winners stand in every one of
// the 64 lanes of a vector: the marks hold 16 ids a word, so a lane sum that drops or doubles some shows at once.
struct Launched {
    void* data;
    unsigned width, height;
};
}  // namespace
namespace tpc {
void run_kernel(std::span<const Launched> args, unsigned phase, unsigned rank, unsigned chats, unsigned extra, unsigned vocab,
                unsigned boxes);
}
namespace {
int head() {
    constexpr unsigned span = kVocab / 4, words = ds::w44::mark_words(span);
    std::mt19937 random(53);
    unsigned tied = 0;
    std::set<unsigned> lanes;
    // Few winners far above the rest, many scores, and scores so coarse that a tie runs over the cut.
    for (const char* scene : {"spread", "random", "ties"})
        for (const bool prefix : {false, true}) {
            const unsigned chats = 1, rank = prefix ? 2 : 3, sources = 8 * chats, rows = prefix ? 7 * chats : sources;
            const unsigned want = prefix ? 16 : 1024;
            std::vector<float> scores(size_t(span) * sources);
            std::normal_distribution<float> draw(0.f, 4.f);
            for (float& x : scores) x = scene[0] == 't' ? std::round(draw(random) * 4) / 4 : draw(random);
            if (scene[0] == 's')
                for (unsigned row = 0; row < sources; ++row)
                    for (unsigned j = 0; j < want; ++j) scores[size_t(row) * span + (j * 1009 + row * 16) % span] = 100.f + float(j % 97);
            std::vector<int32_t> keep(span), marks(size_t(words) * rows), out(size_t(2) * want * rows);
            for (unsigned u = 0; u < span; ++u) keep[u] = u % 3 == 1 ? -1 : 0;  // all ones: the id is not in the list
            const unsigned extra = want | (prefix ? 1u << 16 : 0u);
            const Launched logits{scores.data(), span, sources}, mark{marks.data(), words, rows}, listed{keep.data(), span, 1},
                picks{out.data(), 2 * want, rows};
            tpc::run_kernel(std::array{logits, mark, listed}, 45, rank, chats, extra, kVocab, rows);
            tpc::run_kernel(std::array{logits, mark, picks}, 46, rank, chats, extra, kVocab, rows);
            for (unsigned row = 0; row < rows; ++row) {
                const float* from = scores.data() + size_t(span) * row;
                std::vector<int32_t> ids;
                for (unsigned u = 0; u < span; ++u)
                    if (!prefix || keep[u] == 0) ids.push_back(int32_t(u));
                std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) { return from[a] != from[b] ? from[a] > from[b] : a < b; });
                tied += from[ids[want - 1]] == from[ids[want]];
                ids.resize(want);
                std::sort(ids.begin(), ids.end());  // the kernel writes the lowest id first
                unsigned wrong = 0;
                for (unsigned j = 0; j < want; ++j) {
                    const int32_t* got = out.data() + size_t(2) * want * row + 2 * j;
                    wrong += got[0] != int32_t(rank * span) + ids[j] || got[1] != std::bit_cast<int32_t>(from[ids[j]]);
                    lanes.insert(unsigned(ids[j]) % 64);
                }
                check(wrong == 0, "every pick right", __LINE__, std::string(scene) + (prefix ? ", prefix row " : ", head row ") + std::to_string(row) + ": " +
                                      std::to_string(wrong) + " of " + std::to_string(want) + " wrong");
            }
        }
    CHECK(tied > 0);
    CHECK(lanes.size() == 64);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    int status = 2;
    try {
        if (mode == "live" && argc == 3) status = live(unsigned(std::atoi(argv[2])));
        if (mode == "epochs") status = epochs();
        if (mode == "exchange") status = exchange();
        if (mode == "head") status = head();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++g_failures;
    }
    if (status == 2 && !g_failures) std::fprintf(stderr, "usage: %s live <ring> | epochs | exchange | head\n", argv[0]);
    std::printf("%s: %d checks, %d failures\n", mode.c_str(), g_checks, g_failures);
    return g_failures ? 1 : status;
}

// ---------------------------------------------------------------- the scoring kernel's source on the host

// Last in the file, because the kernel's short macro names stay defined after it.
namespace tpc {
using Bytes = std::uint64_t;
struct Bound {
    Bytes va = 0;
    unsigned width = 0, height = 0;
    unsigned type = 0;
};
std::array<Bound, 16> tensors;
int first_box = 0, boxes = 0;
float from_bf16(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }

using tensor = int;
struct int5 { int x = 0, y = 0, z = 0, w = 0, v = 0; };
template<class T, int N> struct Vec {
    T lane[N];
    Vec() = default;
    Vec(T v) { std::fill_n(lane, N, v); }
    template<class S, int M> explicit Vec(const Vec<S, M>& src) {
        static_assert(sizeof(src) == sizeof(lane));
        std::memcpy(lane, src.lane, sizeof(lane));
    }
#define SIM_OP(op) friend Vec operator op(const Vec& a, const Vec& b) { \
        Vec r; for (int i = 0; i < N; ++i) r.lane[i] = T(a.lane[i] op b.lane[i]); return r; }
    SIM_OP(+) SIM_OP(-) SIM_OP(*) SIM_OP(>>) SIM_OP(<<) SIM_OP(&) SIM_OP(|) SIM_OP(^)
#undef SIM_OP
    Vec& operator+=(const Vec& b) { return *this = *this + b; }
};
using float64 = Vec<float, 64>;
using uint64 = Vec<unsigned, 64>;
using int64 = Vec<int, 64>;
using bfloat128 = Vec<uint16_t, 128>;
using uchar256 = Vec<unsigned char, 256>;
struct float128 { float64 v1, v2; };
constexpr int SW_LINEAR = 0, SW_RZ = 1, SW_RHNE = 2;
constexpr int SW_GROUP0_EN = 0, SW_GROUP1_EN = 0, SW_DUAL_GROUP0_EN = 0, SW_DUAL_GROUP1_EN = 0, SW_DUAL_GROUP2_EN = 0,
              SW_DUAL_GROUP3_EN = 0;

uint16_t to_bf16(float x) {
    const auto u = std::bit_cast<uint32_t>(x);
    return std::isnan(x) ? uint16_t((u >> 16) | 64u) : uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
int to_int(float x, int mode) { return int(mode == SW_RZ ? x : std::nearbyint(x)); }
int s_convert_f32_to_i32(float x, int mode) { return to_int(x, mode); }
float s_convert_bf16_to_f32(uint16_t x) { return from_bf16(x); }
uint16_t s_convert_f32_to_bf16(float x, int) { return to_bf16(x); }
uint64 as_uint64(const int64& a) { return uint64(a); }
uint64 as_uint64(const float64& a) { return uint64(a); }
int64 as_int64(const uint64& a) { return int64(a); }
float64 as_float64(const uint64& a) { return float64(a); }
uint64 read_lane_id_4b_b() {
    uint64 a;
    std::iota(a.lane, a.lane + 64, 0u);
    return a;
}
#define SIM_SELECT(name, C, R, op) R name(const C& a, const C& b, const R& x, const R& y) { \
        R r; for (int i = 0; i < 64; ++i) r.lane[i] = a.lane[i] op b.lane[i] ? x.lane[i] : y.lane[i]; return r; }
SIM_SELECT(v_f32_sel_geq_u32_b, uint64, float64, >=)
SIM_SELECT(v_u32_sel_less_u32_b, uint64, uint64, <)
SIM_SELECT(v_u32_sel_eq_u32_b, uint64, uint64, ==)
SIM_SELECT(v_i32_sel_eq_i32_b, int64, int64, ==)
#undef SIM_SELECT
float64 v_convert_i32_to_f32_b(const int64& x) {
    float64 y;
    std::copy_n(x.lane, 64, y.lane);
    return y;
}
int64 v_convert_f32_to_i32_b(const float64& x, int mode) {
    int64 y;
    for (int i = 0; i < 64; ++i) y.lane[i] = to_int(x.lane[i], mode);
    return y;
}
float128 convert_bfloat128_to_float128(const bfloat128& x, int) {
    float128 y;
    for (int i = 0; i < 64; ++i) y.v1.lane[i] = from_bf16(x.lane[i]);
    for (int i = 0; i < 64; ++i) y.v2.lane[i] = from_bf16(x.lane[i + 64]);
    return y;
}
bfloat128 convert_float128_to_bfloat128(const float128& x, int) {
    bfloat128 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = to_bf16(x.v1.lane[i]);
    for (int i = 0; i < 64; ++i) r.lane[i + 64] = to_bf16(x.v2.lane[i]);
    return r;
}
float64 v_f32_mov_group_b(const float64& x, unsigned, int, const float64&) {
    float64 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = x.lane[i ^ 8];
    return r;
}
struct Quarters { int from[4]; };
float64 mov_quarters(const float64& x, const Quarters& q) {
    float64 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = x.lane[16 * q.from[i / 16] + i % 16];
    return r;
}
// The kernels only ever spread one lane of each group of eight over that whole group.
// Index bits 0 to 2 pick one of 8 lanes and bit 5 the group of 8 they are in, of the lane's own 16: one index gives both
// groups the same pick.
float64 v_f32_shuffle_b(const float64& x, const uchar256& pick, int, const float64&) {
    float64 r;
    for (int i = 0; i < 64; ++i) {
        const int at = pick.lane[4 * i];
        r.lane[i] = x.lane[(i & ~15) + ((at & 32) >> 2) + (at & 7)];
    }
    return r;
}

std::array<int, 1> get_index_space_offset() { return {first_box}; }
std::array<int, 1> get_index_space_size() { return {boxes}; }
unsigned get_tensor_base_addr_low(int t) { return unsigned(tensors[size_t(t)].va); }
unsigned get_tensor_base_addr_high(int t) { return unsigned(tensors[size_t(t)].va >> 32); }
void set_tensor_base_addr_low(int t, unsigned v) {
    auto& va = tensors[size_t(t)].va;
    va = (va & ~Bytes(0xffffffffu)) | v;
}
void set_tensor_base_addr_high(int t, unsigned v) {
    auto& va = tensors[size_t(t)].va;
    va = (Bytes(v) << 32) | unsigned(va);
}
void set_dim_size(int t, int, unsigned n) { tensors[size_t(t)].width = n; }
unsigned char* gen_addr(int5 p, int t, int count = 1) {
    const auto& a = tensors[size_t(t)];
    if (p.x < 0 || p.y < 0 || unsigned(p.x + count) > a.width || unsigned(p.y) >= a.height)
        throw std::runtime_error("tensor " + std::to_string(t) + " read or written at " + std::to_string(p.x) + "," +
                                 std::to_string(p.y) + " of " + std::to_string(a.width) + "x" + std::to_string(a.height));
    const unsigned size = a.type == unsigned(::ge::kTpcDtBf16) ? 2u : 4u;
    return reinterpret_cast<unsigned char*>(a.va + (Bytes(p.y) * a.width + unsigned(p.x)) * size);
}
#define SIM_SCALAR(name, T) \
    T s_##name##_ld_g(const unsigned char* p) { T v; std::memcpy(&v, p, sizeof v); return v; } \
    void s_##name##_st_g(unsigned char* p, T v) { std::memcpy(p, &v, sizeof v); }
SIM_SCALAR(i32, int)
SIM_SCALAR(bf16, uint16_t)
SIM_SCALAR(f32, float)
#undef SIM_SCALAR
#define SIM_VECTOR(name, V, N) \
    V v_##name##_ld_tnsr_b(int5 p, int t) { \
        V r; std::memcpy(r.lane, gen_addr(p, t, N), sizeof r.lane); return r; } \
    void v_##name##_st_tnsr_partial(int5 p, int t, const V& v, int last, int off) { \
        std::memcpy(gen_addr(p, t, last + 1), v.lane + off, size_t(last + 1) * sizeof v.lane[0]); } \
    void v_##name##_st_tnsr(int5 p, int t, const V& v) { v_##name##_st_tnsr_partial(p, t, v, N - 1, 0); }
SIM_VECTOR(i32, int64, 64)
SIM_VECTOR(bf16, bfloat128, 128)
SIM_VECTOR(f32, float64, 64)
#undef SIM_VECTOR

// An engine's local memory is its thread's here.
#define MkWrA(...) 0
#define __local__ thread_local
#define v_f32_mov_dual_group_all_b(x, mask, a, b, c, d, write, old) mov_quarters(x, Quarters{{a, b, c, d}})
#define main run
#include <banz_dsv41_dspine2_b8_p3.c>
#undef main

void run_kernel(std::span<const Launched> args, unsigned phase, unsigned rank, unsigned chats, unsigned extra, unsigned vocab,
                unsigned count) {
    tensors = {};
    for (size_t k = 0; k < args.size(); ++k)
        tensors[k] = {reinterpret_cast<Bytes>(args[k].data), args[k].width, args[k].height, unsigned(::ge::kTpcDtFp32)};
    boxes = int(count);
    run(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, M, int(phase), int(rank), int(chats), 0, 0, 0, int(extra), int(vocab));
}
}  // namespace tpc
