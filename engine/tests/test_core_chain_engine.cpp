// CTest core_chain_engine: the core's chain step engine (banz/core/chain/chain_engine.hpp) around two made up models, one
// with a bucket a row count and sum chains, one with a bucket a key. Random lives: buckets prepared all or nothing, a part
// attached to every bucket or to none, layers in two chains with the call between them, epochs on every staged chain, card
// images given back, the arena's bound. What the engine must do is said a second time by plain counting.
#include "banz/core/chain/chain_engine.hpp"
#include "banz/core/chain/made_up_card.hpp"
#include "banz/core/chain/patched_chain.hpp"
#include "banz/core/chain/synthetic_ecb.hpp"

#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

namespace cc = banz::core::chain;
int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok && ++g_fail <= 20) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

constexpr uint64_t kList = 0x1001000200000000ULL;  // where a list in card memory reads its second half

struct NoSites {
    using Site = uint32_t;
    bool va(uint64_t, uint32_t, uint32_t, Site&) const { return false; }
    bool srf(uint32_t, uint32_t, Site&) const { return false; }
};
struct Table {
    std::vector<uint32_t> tpc_sites, mme_sites;
};
struct Values {};
struct Chain : banz::core::PatchedHostChain<Table, Values> {
    uint32_t wave_op9_count = 0u;
};
struct PlainChain : banz::core::PatchedHostChain<Table, Values> {};

template <typename C>
struct Bucket {
    uint32_t       rows = 0u;
    bool           ready = false, part = false;
    std::vector<C> first, rest, sums;
    template <typename Fn> void each_chain(Fn&& fn) { for (auto* v : {&first, &rest}) for (C& c : *v) fn(c); }
    template <typename Fn> void each_sum_chain(Fn&& fn) { for (C& c : sums) fn(c); }
};
struct Templates { bool usable = true; };

template <typename C>
struct Model {
    using State = Bucket<C>;
    using Templates = ::Templates;
    using Backend = cc::ChainBackend;
    using Chain = C;
    using Codec = NoSites;
};

std::vector<ge::ChainOpSpec> ops_of(uint32_t kernel, uint32_t n) {
    std::vector<ge::ChainOpSpec> ops(n);
    for (auto& op : ops) {
        op.engine_group           = ge::kScalGroupTpc;
        op.tpc.kernel_text_hbm_va = 0x0000100020000000ULL + kernel * 0x10000ULL;
        op.tpc.grid_size[0]       = 24u;
        op.tpc.srfs               = {kernel};
    }
    return ops;
}

struct Card {
    uint32_t compiled = 0u, freed = 0u;
    int      refuse   = -1;
    size_t   grow     = 0u;
    cc::ChainBackend back() {
        cc::ChainBackend b{};
        cc::bind_made_up_card(b);
        b.stage_hbm_tpc_fn = [place = b.stage_hbm_tpc_fn, this](const std::vector<uint8_t>& img, ge::PreparedChain& io, std::string* e) {
            io.tpc_scal_buf = this;  // an image of the card's own pool, which only free gives back
            return place(img, io, e);
        };
        b.compile_fn = [this](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& o, ge::CompiledChainImages& out, std::string* e) {
            if (int(compiled++) == refuse) return cc::refusal(e)("compile refused");
            banz::core::SyntheticEcbOptions so{};
            so.tpc_rw_qman_hbm_va = o.tpc_rw_qman_hbm_va;
            if (!banz::core::build_synthetic_chain_ecb(ops, out, so, e)) return false;
            out.tpc_img.resize(out.tpc_img.size() + grow), out.wave_op9_count = uint32_t(ops.size());
            return true;
        };
        b.free_hbm_chain_fn = [this](ge::PreparedChain&) { ++freed; };
        return b;
    }
};

template <typename C>
class Engine final : public cc::ChainEngine<Model<C>> {
public:
    using Base = cc::ChainEngine<Model<C>>;
    uint32_t cleared = 0u, between = 0u;
    ~Engine() { clear(); }
    void clear() noexcept override { ++cleared, this->drop_buckets(); }

    bool open(const cc::ChainBackend& b, std::string* err) {
        this->backend_ = b;
        return this->open_route({}, err) && this->open_arena({1u << 20u, 3u << 20u, 0x0000100080000000ULL, 0x50000000u}, nullptr, err);
    }
    bool stage(const std::vector<ge::ChainOpSpec>& ops, C& out, std::string* err, uint64_t card_list = 0ULL) {
        cc::StepChainChoices pick{};
        pick.tpc_rw_qman_hbm_va = card_list;
        ge::CompiledChainImages img{};
        C mine{};
        mine.uniform_isa = 77u;
        return this->compile_chain(ops, cc::step_chain_options(pick), img, err) && this->stage_compiled(img, mine, out, err);
    }
    bool prepare(const std::vector<uint32_t>& rows, uint32_t layers, std::string* err) {
        return this->prepare_buckets(rows, "no templates for ", [](const Templates& t) { return t.usable; }, [&](uint32_t r, const Templates&, std::string* e) {
            auto s  = std::make_unique<Bucket<C>>();
            s->rows = r;
            const auto halves = [&](uint32_t li, cc::LayerHalves& h) { h.first = ops_of(li + r, 1u + li % 3u), h.rest = ops_of(li, li % 2u); };
            const auto one    = [this](const std::vector<ge::ChainOpSpec>& ops, C& ch, std::string* er) { return stage(ops, ch, er); };
            if (!cc::stage_layer_halves(layers, halves, one, [this](uint32_t, const auto&) { ++between; }, s->first, s->rest, e)) return false;
            this->keep_bucket(r, std::move(s));
            return true;
        }, err);
    }
    bool attach(uint32_t least, int refuse_at, std::string* err) {
        int at = 0;
        return this->attach_each([&](Bucket<C>& b) {
            if (b.rows < least) return cc::Attached::kSkipped;
            if (at++ == refuse_at) return cc::refusal(err)("part refused"), cc::Attached::kRefused;
            b.sums.resize(1u);
            if (!stage(ops_of(b.rows, 2u), b.sums[0], err, kList)) return cc::Attached::kRefused;
            return b.part = true, cc::Attached::kDone;
        }, [this] { undo(); }, "no bucket takes it", err);
    }
    void undo() { this->each_bucket([this](Bucket<C>& b) { this->release_chains(b.sums), b.part = false; }); }
    // Every chain as if staged under another epoch than the engine's.
    void age(uint64_t epoch) {
        const auto old = [epoch](C& c) { c.prepared.kernel_epoch = epoch; };
        this->each_bucket([&](Bucket<C>& b) { b.each_chain(old), b.each_sum_chain(old); });
    }
    auto& banks() { return this->mme_banks_; }
    bool  up() const { return this->initialized_; }
};

template <typename C>
void check_epochs(Engine<C>& e, const std::vector<uint32_t>& rows, uint64_t before, uint64_t now) {
    e.sync_kernel_epoch(0ULL);
    for (const uint64_t want : {before, now, now}) {
        if (want != before) e.sync_kernel_epoch(want);
        for (uint32_t r : rows) {
            Bucket<C> b = *e.bucket_state(r);
            b.each_chain([&](C& c) { check(!c.valid || c.prepared.kernel_epoch == want, "a layer's chain has the epoch"); });
            b.each_sum_chain([&](C& c) { check(!c.valid || c.prepared.kernel_epoch == want, "a sum chain has the epoch"); });
        }
    }
    e.age(7u), e.sync_kernel_epoch(now);  // an epoch it knows: only the sum chains, attached since, take it
    for (uint32_t r : rows) {
        Bucket<C> b = *e.bucket_state(r);
        b.each_chain([&](C& c) { check(c.prepared.kernel_epoch == 7u, "a known epoch leaves a layer's chain"); });
        b.each_sum_chain([&](C& c) { check(!c.valid || c.prepared.kernel_epoch == now, "a known epoch goes on a sum chain"); });
    }
}

template <typename C>
void attach_and_stamp(Engine<C>& e, Card& card, const std::vector<uint32_t>& rows, std::mt19937& rng) {
    const uint32_t least  = 1u + rng() % 6u;
    const int      refuse = rng() % 3u == 0u ? int(rng() % 4u) : -1;
    int            fit    = 0;
    for (uint32_t r : rows) fit += r >= least ? 1 : 0;
    std::string err;
    card.freed    = 0u;
    const bool ok = e.attach(least, refuse, &err), refused = refuse >= 0 && refuse < fit;
    check(ok == (fit > 0 && !refused), "a part is attached to every bucket that takes it, or refused");
    check(err == (refused ? "part refused" : fit == 0 ? "no bucket takes it" : ""), "the refusal says why: " + err);
    check(card.freed == (refused ? uint32_t(refuse) : 0u), "a refusal gives the card images staged so far back");
    for (uint32_t r : rows) check(e.bucket_state(r)->part == (ok && r >= least), "all or nothing");
    check_epochs(e, rows, 1u, 40u + rng() % 9u);
}

template <typename C>
void life(uint32_t seed) {
    std::mt19937          rng(seed);
    Card                  card;
    Engine<C>             e;
    std::string           err;
    std::vector<uint32_t> rows;
    for (uint32_t r = 1u; r <= 5u; ++r) if (rng() % 2u == 0u) rows.push_back(r);
    const uint32_t layers = 1u + rng() % 5u, a_bucket = layers + layers / 2u;
    check(e.open(card.back(), &err) && !e.up() && e.step_route() == nullptr && e.step_route_handoffs() == 0u, "opens without a route");
    for (uint32_t r : rows) e.banks()[r] = {};
    const int lacks = rng() % 4u == 0u && !rows.empty() ? int(rng() % rows.size()) : -1;
    if (lacks >= 0) rng() % 2u == 0u ? void(e.banks().erase(rows[size_t(lacks)])) : void(e.banks()[rows[size_t(lacks)]].usable = false);
    if (rng() % 4u == 0u) card.refuse = int(rng() % 30u);
    const bool refused = card.refuse >= 0 && uint32_t(card.refuse) < a_bucket * uint32_t(lacks >= 0 ? size_t(lacks) : rows.size());
    const bool ok      = e.prepare(rows, layers, &err);
    check(ok == (!rows.empty() && lacks < 0 && !refused) && ok == e.up(), "every bucket or none");
    check(err == (refused ? "compile refused" : lacks >= 0 ? "no templates for " + std::to_string(rows[size_t(lacks)]) : ""), "why: " + err);
    check(e.cleared == (refused || lacks >= 0 ? 1u : 0u), "a refusal clears the engine once");
    if (!ok) return check(rows.empty() || (e.bucket_state(rows[0]) == nullptr && e.mme_bank(rows[0]) == nullptr), "nothing is left");
    check(e.between == layers * rows.size(), "the call between a layer's two chains");
    for (uint32_t r : rows) {
        const Bucket<C>& b = *e.bucket_state(r);
        check(b.ready && b.first.size() == layers && b.rest.size() == layers && b.first[0].uniform_isa == 77u, "a kept bucket");
        for (uint32_t li = 0u; li < layers; ++li) check(b.first[li].valid && b.first[li].op_count == 1u + li % 3u && b.rest[li].valid == (li % 2u == 1u), "its layers");
        if constexpr (requires(C c) { c.wave_op9_count; }) check(b.first[0].wave_op9_count == 1u, "a chain with that count takes it");
    }
    check(e.bucket_state(77u) == nullptr && e.mme_bank(77u) == nullptr && e.host_ecb_used_bytes() > 0u, "no other bucket");
    card.refuse = -1;
    attach_and_stamp(e, card, rows, rng);
}

void arena_bound() {
    Card card;
    card.grow = 900u << 10u;
    Engine<Chain> e;
    std::string   err;
    check(e.open(card.back(), &err), "opens");
    for (uint32_t r = 1u; r <= 9u; ++r) e.banks()[r] = {};
    check(!e.prepare({1u, 2u, 3u, 4u, 5u}, 1u, &err) && err.find("HostEcbArena exhausted staging TPC") != std::string::npos, "the arena's bound holds: " + err);
}

}  // namespace

int main() {
    for (uint32_t s = 1u; s <= 300u; ++s) life<Chain>(s), life<PlainChain>(s);
    arena_bound();
    std::printf("core_chain_engine: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
