// banz_core_swap_probe: one split round of transfers on the cards of a group of 2, 4 or 8 modules, with no model: the
// phased form the row split prompt path runs today against the swap set (every peer and link at once, one wait a
// set), at each rows a card given. It opens the cards, connects them over the engine's direct RoCE (the SHM fallback is
// a failure here), loads the rank order reduce kernel (banz_roce_reduce_bf16) on every card, then for every rows value
// runs the round in both forms, compares every card's output bytes with the host model and prints the time a round,
// the bytes a card sends a round and the rate. Every wait has a limit; on the first failure it stops, closes everything
// it opened and exits. Each card is opened, driven and closed by one lasting thread of its own (core::RankWorkers).
// Use: banz_core_swap_probe --modules 0,1,2,3 --reduce-elf FILE --layer SETS [--src-layer SETS --src-every 2,8,14,20]
//        [--last-layer SETS] [--rows 512,1024] [--layers 21] [--iters 10] [--timeout-ms 5000] [--chunk-bytes N]
//        [--piece-bytes 2097152] [--scratch-bytes 4194304]
// SETS as banz/core/exchange_swap.hpp parse_swap_sets reads them: "seam:180224;gather:r5120,gather:r4;sum:r10240".
// Exit: 0 all equal, 1 setup or compare failure, 2 a wait timed out, 3 bad arguments.
#include "banz/core/exchange_probe.hpp"
#include "banz/core/exchange_swap.hpp"
#include "banz/core/link_probe.hpp"
#include "banz/core/swap_probe.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;

constexpr size_t kBounceBytes = 16u * 1024u * 1024u;

struct Args {
    std::string modules, elf, rows = "512,1024", layer, src_layer, src_every, last_layer;
    uint32_t    layers = 21u, iters = 10u, chunk = 0u, piece = core::kSwapPieceBytes, scratch = 4u * 1024u * 1024u;
    uint32_t    plan_only = 0u;  // 1: the dry replay, plans and counts only, no card
    double      timeout_ms = 5000.0;
};

// What one card does in a round, both forms (the dry replay's counts).
struct RoundCounts {
    uint64_t sets = 0u, swap_bytes = 0u, swap_pieces = 0u, phased_bytes = 0u, phased_steps = 0u, phased_gates = 0u;
};

struct Card {
    std::unique_ptr<ge::DirectScalCard> dev;
    ge::HbmAlloc                        code{};
    std::vector<ge::HbmAlloc>           bufs;
    void*                               host    = nullptr;
    uint64_t                            host_va = 0u, code_hash = 0u;
};

struct Group {
    std::vector<uint32_t>              modules;
    std::vector<Card>                  cards;
    banz::RoceOrShmCollective          coll;
    std::unique_ptr<core::RankWorkers> workers;
};

// Card memory through each card's mapped 16 MiB host page, a page at a time, on the card's own thread.
class CardMemory : public core::ExchangeMemory {
public:
    explicit CardMemory(Group& g) : g_(g) {}
    bool put(uint32_t r, uint64_t va, const uint8_t* data, size_t bytes, std::string* err) override {
        Card& c = g_.cards[r];
        return g_.workers->on(r, [&](std::string* e) {
            for (size_t o = 0u; o < bytes; o += kBounceBytes) {
                const size_t n = std::min(kBounceBytes, bytes - o);
                std::memcpy(c.host, data + o, n);
                if (!c.dev->memcpy_h2d(va + o, c.host_va, n, nullptr, e)) return false;
            }
            return true;
        }, err);
    }
    bool get(uint32_t r, uint64_t va, uint8_t* out, size_t bytes, std::string* err) override {
        Card& c = g_.cards[r];
        return g_.workers->on(r, [&](std::string* e) {
            for (size_t o = 0u; o < bytes; o += kBounceBytes) {
                const size_t n = std::min(kBounceBytes, bytes - o);
                if (!c.dev->memcpy_d2h(c.host_va, va + o, n, nullptr, e)) return false;
                std::memcpy(out + o, c.host, n);
            }
            return true;
        }, err);
    }

private:
    Group& g_;
};

bool number(const char* s, uint32_t& v) {
    char*                    end = nullptr;
    const unsigned long long n   = std::strtoull(s, &end, 10);
    v                            = static_cast<uint32_t>(n);
    return end != s && *end == '\0' && n <= 0xFFFFFFFFull;
}

bool parse_list(const std::string& text, std::vector<uint32_t>& out) {
    out.clear();
    size_t pos = 0u;
    while (!text.empty() && pos <= text.size()) {
        const size_t end = std::min(text.find(',', pos), text.size());
        uint32_t     v   = 0u;
        if (!number(text.substr(pos, end - pos).c_str(), v) || v > 1000000u) return false;
        out.push_back(v);
        pos = end + 1u;
    }
    return true;
}

bool set_arg(Args& a, const std::string& k, const char* v) {
    if (k == "--modules") return (a.modules = v, true);
    if (k == "--reduce-elf") return (a.elf = v, true);
    if (k == "--rows") return (a.rows = v, true);
    if (k == "--layer") return (a.layer = v, true);
    if (k == "--src-layer") return (a.src_layer = v, true);
    if (k == "--src-every") return (a.src_every = v, true);
    if (k == "--last-layer") return (a.last_layer = v, true);
    if (k == "--layers") return number(v, a.layers);
    if (k == "--iters") return number(v, a.iters);
    if (k == "--chunk-bytes") return number(v, a.chunk);
    if (k == "--piece-bytes") return number(v, a.piece);
    if (k == "--scratch-bytes") return number(v, a.scratch);
    if (k == "--plan-only") return number(v, a.plan_only) && a.plan_only <= 1u;
    if (k == "--timeout-ms") return (a.timeout_ms = std::strtod(v, nullptr), true);
    return false;
}

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!set_arg(a, argv[i], argv[i + 1])) return false;
    }
    return argc % 2 == 1 && !a.modules.empty() && !a.elf.empty() && !a.layer.empty() && a.layers >= 1u &&
           a.layers <= 64u && a.iters >= 1u && a.iters <= 1000u && a.piece >= 128u && a.timeout_ms > 0.0 &&
           a.timeout_ms <= 30000.0;
}

uint64_t fnv1a(const std::vector<uint8_t>& b) {
    uint64_t h = 14695981039346656037ULL;
    for (const uint8_t x : b) h = (h ^ x) * 1099511628211ULL;
    return h;
}

bool load_reduce(Card& c, const ge::TpcKernelImage& img, std::string& err) {
    const uint64_t bytes = (img.text_bytes.size() + 255u) & ~uint64_t(255u);
    if (bytes > kBounceBytes) return (err = "reduce kernel text larger than the host page", false);
    c.code = c.dev->alloc_hbm(bytes, &err);
    if (!c.code.valid()) return false;
    std::memset(c.host, 0, bytes);
    std::memcpy(c.host, img.text_bytes.data(), img.text_bytes.size());
    if (!c.dev->memcpy_h2d(c.code.dev_va, c.host_va, bytes, nullptr, &err)) return false;
    c.dev->invalidate_tpc_icache();
    c.code_hash = fnv1a(img.text_bytes);
    return true;
}

// Opens card `c` on module `m`; run on the rank's worker thread, which becomes the card's owner thread.
bool open_card(Card& c, uint32_t m, std::string& err) {
    std::string why;
    if (!ge::DirectScalCard::is_module_allowed(m, nullptr, &why)) return (err = "module not allowed: " + why, false);
    c.dev = std::make_unique<ge::DirectScalCard>();
    if (!c.dev->open(m, &err)) return false;
    c.host = std::aligned_alloc(4096u, kBounceBytes);
    if (c.host == nullptr) return (err = "no host page", false);
    c.host_va = c.dev->map_host(c.host, kBounceBytes, &err);
    return c.host_va != 0u;
}

bool connect(Group& g, const Args& a, std::string& err) {
    banz::RoceCollectiveConfig cfg{};
    cfg.module_ids         = g.modules;
    cfg.prefer_direct_roce = true;
    cfg.links_per_peer     = banz::kG2LinksPerPeer;
    cfg.roce_scratch_bytes = a.scratch;
    std::vector<ge::DirectScalCard*> raw;
    for (auto& c : g.cards) raw.push_back(c.dev.get());
    if (!g.coll.init(cfg, raw, &err)) return false;
    if (g.coll.active_backend() == banz::RoceBackendKind::DirectHblRoce) return true;
    return (err = "direct RoCE did not come up (fell back): " + g.coll.fallback_reason(), false);
}

bool setup(Group& g, const Args& a, std::string& err) {
    auto img = ge::load_tpc_elf_text(a.elf, "banz_roce_reduce_bf16", /*reject_rodata=*/true);
    if (!img) return (err = "cannot read the reduce kernel " + a.elf, false);
    for (uint32_t r = 0u; r < g.modules.size(); ++r) {
        const uint32_t m  = g.modules[r];
        const bool     ok = g.workers->on(r, [&](std::string* e) {
            return open_card(g.cards[r], m, *e) && load_reduce(g.cards[r], *img, *e);
        }, &err);
        if (!ok) return (err = "module " + std::to_string(m) + ": " + err, false);
    }
    return connect(g, a, err) || (err = "connect: " + err, false);
}

// The rank order sum on the rank's own card: banz_roce_reduce_bf16, synchronous (called on the rank's thread).
bool reduce_on_card(Group& g, const banz::DeterministicReduceDesc& d, std::string* err) {
    if (d.local_rank >= g.cards.size()) {
        if (err != nullptr) *err = "reduce: rank " + std::to_string(d.local_rank) + " outside the group";
        return false;
    }
    Card&               c = g.cards[d.local_rank];
    ge::TpcLaunchParams p{};
    if (!banz::build_roce_reduce_tpc_params(banz::RoceReduceKernelKind::BanzRoceReduceBf16, c.code.dev_va, c.code_hash,
                                            d, p, 0ULL, banz::kG2DefaultTpcCores, err)) {
        return false;
    }
    c.dev->reset_recipe_base_trackers();
    return c.dev->launch_tpc_sync(p, nullptr, err);
}

uint64_t alloc_on_card(Group& g, uint32_t r, uint64_t bytes, std::string* err) {
    uint64_t   va = 0u;
    const bool ok = g.workers->on(r, [&](std::string* e) {
        ge::HbmAlloc h = g.cards[r].dev->alloc_hbm(bytes, e);
        if (!h.valid()) return false;
        g.cards[r].bufs.push_back(h);
        va = h.dev_va;
        return true;
    }, err);
    return ok ? va : 0u;
}

void free_bufs(Group& g) {
    g.workers->all([&g](uint32_t r) {
        Card& c = g.cards[r];
        for (ge::HbmAlloc& h : c.bufs) {
            if (h.valid() && c.dev != nullptr) c.dev->free_hbm(h);
        }
        c.bufs.clear();
    });
}

void close_all(Group& g) {
    free_bufs(g);
    g.coll.shutdown();
    g.workers->all([&g](uint32_t r) {
        Card& c = g.cards[r];
        if (c.dev != nullptr) {
            if (c.host_va != 0u) c.dev->unmap_host(c.host_va);
            if (c.code.valid()) c.dev->free_hbm(c.code);
            c.dev->close();
        }
        std::free(c.host);
    });
}

bool make_round(const Args& a, uint32_t rows, core::SwapRound& rd, std::string* err) {
    rd        = core::SwapRound{};
    rd.layers = a.layers;
    if (!core::parse_swap_sets(a.layer, rows, rd.layer, err)) return false;
    if (!a.src_layer.empty() && !core::parse_swap_sets(a.src_layer, rows, rd.src_layer, err)) return false;
    if (!a.last_layer.empty() && !core::parse_swap_sets(a.last_layer, rows, rd.last_layer, err)) return false;
    if (parse_list(a.src_every, rd.src_layers)) return true;
    if (err != nullptr) *err = "--src-every \"" + a.src_every + "\" is not a list of layer numbers";
    return false;
}

// Prints one form; returns 0 equal, 1 differs or failed, 2 timed out.
int report(uint32_t rows, const char* form, uint32_t ways, const core::SwapRoundOutcome& o) {
    if (o.called && o.equal) {
        const double ms = o.times.p50_us / 1000.0, mb = static_cast<double>(o.bytes_out) / 1.0e6;
        std::printf("[SWAP] rows %u %-6s on %u cards: EQUAL, %u rounds, ms min %.2f p50 %.2f p90 %.2f max %.2f, "
                    "%.2f MB out a card a round, %.2f GB/s at p50\n",
                    rows, form, ways, o.times.calls, o.times.min_us / 1000.0, ms, o.times.p90_us / 1000.0,
                    o.times.max_us / 1000.0, mb, ms > 0.0 ? mb / ms : 0.0);
        std::fflush(stdout);
        return 0;
    }
    std::fprintf(stderr, "[SWAP] rows %u %s on %u cards: %s (set %d item %d rank %d byte %lld) %s\n", rows, form, ways,
                 o.timed_out ? "TIMED OUT" : (o.called ? "DIFFERS" : "FAILED"), o.bad_set, o.bad_item, o.bad_rank,
                 static_cast<long long>(o.bad_byte), o.err.c_str());
    return o.timed_out ? 2 : 1;
}

core::SwapCase make_case(Group& g, CardMemory& mem, const Args& a) {
    core::SwapCase c{};
    c.coll        = &g.coll;
    c.mem         = &mem;
    c.workers     = g.workers.get();
    c.alloc       = [&g](uint32_t r, uint64_t b, std::string* e) { return alloc_on_card(g, r, b, e); };
    c.reduce      = [&g](const banz::DeterministicReduceDesc& d, std::string* e) { return reduce_on_card(g, d, e); };
    c.timeout_ms  = a.timeout_ms;
    c.iters       = a.iters;
    c.chunk_bytes = a.chunk != 0u ? a.chunk : static_cast<uint32_t>(g.coll.rx_slot_bytes());
    c.cut.max_piece = a.piece;
    return c;
}

// Counts one set of rank 0 in both forms at 3 links: the swap plan, and the phased steps of every item.
bool count_set(const std::vector<core::SwapItem>& items, uint32_t ways, const Args& a, RoundCounts& k, std::string* err) {
    core::SwapPlan sp;
    core::SwapCut  cut{};
    cut.max_piece = a.piece;
    if (!core::plan_swap(items, ways, banz::kG2LinksPerPeer, cut, core::swap_all_pairs(ways), sp, err)) return false;
    k.sets += 1u;
    k.swap_bytes += sp.bytes_out[0];
    k.swap_pieces += static_cast<uint64_t>(std::count_if(sp.pieces.begin(), sp.pieces.end(),
                                                         [](const core::SwapPiece& p) { return p.src == 0u; }));
    for (const core::SwapItem& it : items) {
        core::PhasedItem pi;
        if (!core::plan_phased_item(core::phased_item(it), ways, banz::kG2LinksPerPeer, a.chunk != 0u ? a.chunk : a.scratch,
                                    pi, err)) {
            return false;
        }
        k.phased_gates += pi.lead_gates;
        for (const core::PhasedStep& st : pi.steps) {
            k.phased_steps += 1u;
            k.phased_gates += st.gate_after ? 1u : 0u;
            k.phased_bytes += st.plan.bytes_out[0];
        }
    }
    return true;
}

// --plan-only 1: the dry replay. Plans every rows value's round for the module count, both forms, and prints what one
// card sends, in how many pieces, steps and gates; no card is opened.
int plan_only(const Args& a, uint32_t ways, const std::vector<uint32_t>& rows) {
    for (const uint32_t n : rows) {
        core::SwapRound rd{};
        RoundCounts     k{};
        std::string     err;
        bool            ok = make_round(a, n, rd, &err);
        for (uint32_t l = 0u; ok && l < rd.layers; ++l) {
            for (const auto& items : core::swap_round_sets(rd, l)) ok = ok && count_set(items, ways, a, k, &err);
        }
        if (!ok) return (std::fprintf(stderr, "[SWAP] plan rows %u: %s\n", n, err.c_str()), 3);
        std::printf("[SWAP] plan rows %u on %u cards, %u layers: %llu sets; swap %.2f MB out a card in %llu pieces, one gate "
                    "a set; phased %.2f MB out a card in %llu steps, %llu gates\n",
                    n, ways, rd.layers, static_cast<unsigned long long>(k.sets), static_cast<double>(k.swap_bytes) / 1.0e6,
                    static_cast<unsigned long long>(k.swap_pieces), static_cast<double>(k.phased_bytes) / 1.0e6,
                    static_cast<unsigned long long>(k.phased_steps), static_cast<unsigned long long>(k.phased_gates));
    }
    std::printf("[SWAP] PLAN OK (no card opened)\n");
    return 0;
}

int run(Group& g, const Args& a, const std::vector<uint32_t>& rows) {
    CardMemory           mem(g);
    const core::SwapCase c    = make_case(g, mem, a);
    const uint32_t       ways = static_cast<uint32_t>(g.cards.size());
    for (const uint32_t n : rows) {
        core::SwapRound rd{};
        std::string     err;
        if (!make_round(a, n, rd, &err)) return (std::fprintf(stderr, "[SWAP] sets: %s\n", err.c_str()), 3);
        const core::SwapRoundOutcome ph = core::run_swap_round(c, rd, true);
        free_bufs(g);
        int rc = report(n, "phased", ways, ph);
        const core::SwapRoundOutcome sw = rc == 0 ? core::run_swap_round(c, rd, false) : core::SwapRoundOutcome{};
        free_bufs(g);
        if (rc == 0) rc = report(n, "swap", ways, sw);
        if (rc != 0) return rc;
        std::printf("[SWAP] rows %u: phased p50 %.2f ms, swap p50 %.2f ms, swap is %.2fx faster (chunk %u B, piece %u B)\n",
                    n, ph.times.p50_us / 1000.0, sw.times.p50_us / 1000.0,
                    sw.times.p50_us > 0.0 ? ph.times.p50_us / sw.times.p50_us : 0.0, c.chunk_bytes, c.cut.max_piece);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args                  a{};
    Group                 g{};
    std::vector<uint32_t> rows;
    std::string           err;
    if (!parse_args(argc, argv, a) || !core::parse_link_group(a.modules, g.modules, &err) || !parse_list(a.rows, rows) ||
        rows.empty()) {
        std::fprintf(stderr, "use: banz_core_swap_probe --modules 0,1,2,3 --reduce-elf FILE --layer SETS [--src-layer SETS "
                             "--src-every 2,8,14,20] [--last-layer SETS] [--rows 512,1024] [--layers 21] [--iters 10] "
                             "[--timeout-ms 5000] [--chunk-bytes N] [--piece-bytes N] [--scratch-bytes N] %s\n",
                     err.c_str());
        return 3;
    }
    if (a.plan_only == 1u) return plan_only(a, static_cast<uint32_t>(g.modules.size()), rows);
    g.workers = std::make_unique<core::RankWorkers>(static_cast<uint32_t>(g.modules.size()));
    g.cards.resize(g.modules.size());
    int rc = 1;
    if (setup(g, a, err)) {
        std::printf("[SWAP] connected %zu cards, %u links a peer, RX slot %zu B, reduce kernel on every card\n",
                    g.cards.size(), g.coll.active_links_per_peer(), g.coll.rx_slot_bytes());
        rc = run(g, a, rows);
    } else {
        std::fprintf(stderr, "[SWAP] setup failed: %s\n", err.c_str());
    }
    close_all(g);
    std::printf("[SWAP] %s (exit %d)\n", rc == 0 ? "ALL EQUAL" : "STOPPED", rc);
    return rc;
}
