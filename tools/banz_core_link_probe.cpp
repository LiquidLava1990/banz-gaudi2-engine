// banz_core_link_probe: the smallest card test of the links between cards, with no reduce and no chain.
// Opens the cards of a group, connects every pair over the engine's RoCE bring-up (RoceOrShmCollective, direct RoCE
// only: the SHM fallback is a failure here), writes a small pattern from each card to each other card, reads it back
// and compares, then closes. Every wait has a time limit; on the first failure it stops, closes everything it opened
// and exits.
// Use: banz_core_link_probe --modules 4,5 [--bytes 4096] [--timeout-ms 2000]
// Exit: 0 all pairs equal, 1 setup or compare failure, 2 a write timed out, 3 bad arguments.
#include "banz/core/link_probe.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string modules;
    uint32_t    bytes      = 4096u;
    double      timeout_ms = 2000.0;
};

// One card's buffers: HBM source and destination, and a mapped host page for the copies.
struct CardBufs {
    ge::HbmAlloc src{}, dst{};
    void*          host    = nullptr;
    uint64_t       host_va = 0u;
};

struct Probe {
    std::vector<uint32_t>                            modules;
    std::vector<std::unique_ptr<ge::DirectScalCard>> cards;
    std::vector<CardBufs>                            bufs;
    banz::RoceOrShmCollective                        coll;
    uint32_t                                         bytes = 0u;
};

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--modules") a.modules = argv[i + 1];
        else if (k == "--bytes") a.bytes = static_cast<uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
        else if (k == "--timeout-ms") a.timeout_ms = std::strtod(argv[i + 1], nullptr);
        else return false;
    }
    return !a.modules.empty() && a.bytes >= 128u && a.bytes <= (1u << 20) && (a.bytes % 128u) == 0u &&
           a.timeout_ms > 0.0;
}

bool open_card(Probe& p, uint32_t m, std::string& err) {
    std::string why;
    if (!ge::DirectScalCard::is_module_allowed(m, nullptr, &why)) {
        err = "module " + std::to_string(m) + " not allowed: " + why;
        return false;
    }
    auto card = std::make_unique<ge::DirectScalCard>();
    if (!card->open(m, &err)) return false;
    CardBufs b{};
    b.src  = card->alloc_hbm(p.bytes, &err);
    b.dst  = card->alloc_hbm(p.bytes, &err);
    b.host = std::aligned_alloc(4096u, (p.bytes + 4095u) & ~4095u);
    if (!b.src.valid() || !b.dst.valid() || b.host == nullptr) return false;
    b.host_va = card->map_host(b.host, (p.bytes + 4095u) & ~4095u, &err);
    p.cards.push_back(std::move(card));
    p.bufs.push_back(b);
    return b.host_va != 0u;
}

bool connect(Probe& p, std::string& err) {
    banz::RoceCollectiveConfig cfg{};
    cfg.module_ids         = p.modules;
    cfg.prefer_direct_roce = true;
    cfg.links_per_peer     = banz::kG2LinksPerPeer;
    std::vector<ge::DirectScalCard*> raw;
    for (auto& c : p.cards) raw.push_back(c.get());
    if (!p.coll.init(cfg, raw, &err)) return false;
    if (p.coll.active_backend() == banz::RoceBackendKind::DirectHblRoce) return true;
    err = "direct RoCE did not come up (fell back): " + p.coll.fallback_reason();
    return false;
}

bool host_to(Probe& p, uint32_t r, uint64_t hbm_va, const std::vector<uint8_t>& data, std::string& err) {
    std::memcpy(p.bufs[r].host, data.data(), data.size());
    return p.cards[r]->memcpy_h2d(hbm_va, p.bufs[r].host_va, data.size(), nullptr, &err);
}

// One write from card `a` to card `b`; returns 0 equal, 1 failure, 2 timeout.
int run_pair(Probe& p, uint32_t a, uint32_t b, double timeout_ms) {
    std::vector<uint8_t> pat(p.bytes), zero(p.bytes, 0u), got(p.bytes);
    banz::core::fill_link_pattern(a, b, pat);
    std::string err;
    if (!host_to(p, a, p.bufs[a].src.dev_va, pat, err) || !host_to(p, b, p.bufs[b].dst.dev_va, zero, err)) {
        std::fprintf(stderr, "[PROBE] %u->%u staging failed: %s\n", p.modules[a], p.modules[b], err.c_str());
        return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!p.coll.rdma_write_striped(a, b, p.bufs[a].src.dev_va, p.bufs[b].dst.dev_va, p.bytes, 0u, timeout_ms, &err)) {
        const bool timed_out = err.find("time") != std::string::npos;
        std::fprintf(stderr, "[PROBE] %u->%u write %s: %s\n", p.modules[a], p.modules[b],
                     timed_out ? "TIMED OUT" : "failed", err.c_str());
        return timed_out ? 2 : 1;
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (!p.cards[b]->memcpy_d2h(p.bufs[b].host_va, p.bufs[b].dst.dev_va, p.bytes, nullptr, &err)) return 1;
    std::memcpy(got.data(), p.bufs[b].host, p.bytes);
    const int64_t bad = banz::core::first_link_mismatch(a, b, got);
    std::printf("[PROBE] %u->%u %u B %.1f us %s\n", p.modules[a], p.modules[b], p.bytes, us,
                bad < 0 ? "EQUAL" : ("DIFFERS at byte " + std::to_string(bad)).c_str());
    return bad < 0 ? 0 : 1;
}

void close_all(Probe& p) {
    p.coll.shutdown();
    for (size_t r = 0u; r < p.cards.size(); ++r) {
        if (p.bufs[r].host_va != 0u) p.cards[r]->unmap_host(p.bufs[r].host_va);
        p.cards[r]->free_hbm(p.bufs[r].src);
        p.cards[r]->free_hbm(p.bufs[r].dst);
        std::free(p.bufs[r].host);
        p.cards[r]->close();
    }
}

int run(Probe& p, const Args& a) {
    std::string err;
    for (const uint32_t m : p.modules) {
        if (!open_card(p, m, err)) {
            std::fprintf(stderr, "[PROBE] open module %u failed: %s\n", m, err.c_str());
            return 1;
        }
    }
    if (!connect(p, err)) {
        std::fprintf(stderr, "[PROBE] connect failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PROBE] connected %zu cards, %u links a peer\n", p.cards.size(), p.coll.active_links_per_peer());
    for (const auto& [x, y] : banz::core::link_pairs(static_cast<uint32_t>(p.modules.size()))) {
        const int rc = run_pair(p, x, y, a.timeout_ms);
        if (rc != 0) return rc;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args        a{};
    std::string err;
    Probe       p{};
    if (!parse_args(argc, argv, a) || !banz::core::parse_link_group(a.modules, p.modules, &err)) {
        std::fprintf(stderr, "use: banz_core_link_probe --modules 4,5 [--bytes 4096] [--timeout-ms 2000] %s\n",
                     err.c_str());
        return 3;
    }
    p.bytes      = a.bytes;
    const int rc = run(p, a);
    close_all(p);
    std::printf("[PROBE] %s (exit %d)\n", rc == 0 ? "ALL PAIRS EQUAL" : "STOPPED", rc);
    return rc;
}
