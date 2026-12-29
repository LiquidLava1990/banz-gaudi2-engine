// CTest test_core_exchange_swap: the core swap set on the host and on the CPU synthetic mesh of 2, 4 and 8 ranks, held
// byte for byte to today's phased exchange. Host: the switch, the phase order (today's six phases at 4 cards), plans
// that deliver every byte of every pair exactly once in 128 B aligned pieces with rounds in queue order, refusals, the
// set parser. Mesh: a split round (gathers, seams, broadcasts, sums; a kv source layer and a keys only last layer) in
// both forms through the same run code the card program uses, both equal to the host model; the two forms' buffers
// byte equal to each other; planted faults caught: a byte changed on the wire, a lost write (ends on its limit, no
// hang). No card.
#include "banz/core/exchange_swap.hpp"
#include "banz/core/swap_probe.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;
using core::SwapForm;
using core::SwapItem;
using Bytes = std::vector<uint8_t>;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

void check_switch() {
    unsetenv("BANZ_CORE_SWAP");
    check(!core::core_swap_on(), "switch off when unset");
    for (const char* v : {"0", "yes", "11", ""}) {
        setenv("BANZ_CORE_SWAP", v, 1);
        check(!core::core_swap_on(), std::string("switch off for \"") + v + "\"");
    }
    setenv("BANZ_CORE_SWAP", "1", 1);
    check(core::core_swap_on(), "switch on for 1");
    unsetenv("BANZ_CORE_SWAP");
}

// Each rank sends to at most one and receives from at most one peer in phase `m`.
bool one_each(uint64_t m, uint32_t w) {
    for (uint32_t r = 0u; r < w; ++r) {
        uint32_t tx = 0u, rx = 0u;
        for (uint32_t q = 0u; q < w; ++q) tx += (m & core::swap_pair_bit(r, q)) != 0u, rx += (m & core::swap_pair_bit(q, r)) != 0u;
        if (tx > 1u || rx > 1u) return false;
    }
    return true;
}

void check_phases() {
    const auto                  b     = core::swap_pair_bit;
    const std::vector<uint64_t> want4 = {b(0, 1) | b(2, 3), b(1, 0) | b(3, 2), b(0, 2) | b(1, 3),
                                         b(2, 0) | b(3, 1), b(0, 3) | b(1, 2), b(3, 0) | b(2, 1)};
    check(core::swap_phases(4u) == want4, "4 cards: today's six phases in today's order");
    for (const uint32_t w : {2u, 4u, 8u}) {
        const std::vector<uint64_t> ph  = core::swap_phases(w);
        uint64_t                    all = 0u;
        bool                        ok  = ph.size() == 2u * (w - 1u);
        for (const uint64_t m : ph) ok = ok && (all & m) == 0u && one_each(m, w), all |= m;
        check(ok && all == core::swap_all_pairs(w), "phases at " + std::to_string(w) + ": every pair once, one each");
    }
    check(core::swap_phases(3u).empty() && core::swap_phases(16u).empty(), "no phases outside 2, 4, 8 cards");
}

// Whether rank r sends item `it` to p, and from where to where (straight from the form, not from a plan).
bool part_of(const SwapItem& it, uint32_t r, uint32_t p, uint64_t& from, uint64_t& to) {
    const uint64_t st = it.stride == 0u ? it.bytes : it.stride;
    from = it.form == SwapForm::kSum ? p * st : 0u;
    to   = (it.form == SwapForm::kGather || it.form == SwapForm::kSum) ? r * st : 0u;
    if (it.form == SwapForm::kSeam) to = (uint64_t(p) - r - 1u) * st;
    if (it.form == SwapForm::kSeam) return p > r && p - r <= it.reach;
    return r != p && (it.form != SwapForm::kBcast || r == it.root);
}

Bytes pattern(uint32_t item, uint32_t rank, uint64_t bytes) {
    Bytes b(bytes);
    for (uint64_t i = 0u; i < bytes; ++i) b[i] = static_cast<uint8_t>((i * 31u + rank * 7u + item * 13u + 1u) & 0xFFu);
    return b;
}

// Every piece within a part sits on 128 B, is at most the cut, queues keep round order, small parts ride one link.
bool pieces_ok(const core::SwapPlan& p, const core::SwapCut& cut) {
    core::SwapCounts seen{};
    uint32_t         last = 0u;
    for (const core::SwapPiece& pc : p.pieces) {
        const bool small = p.items[pc.item].bytes <= cut.one_link_bytes;
        if (pc.bytes == 0u || pc.bytes > cut.max_piece || pc.src_off % 128u != 0u || pc.round < last) return false;
        if (pc.round != seen[pc.src][pc.dst][pc.link]++ || (small && pc.link != pc.item % p.links)) return false;
        last = pc.round;
    }
    return seen == p.count;
}

void check_plan_case(uint32_t w, uint32_t links) {
    const std::vector<SwapItem> items = {{SwapForm::kGather, 3u * 5120u + 64u, 0u, 1u, 0u},
                                         {SwapForm::kSeam, 4096u, 4224u, 1u, 0u},
                                         {SwapForm::kBcast, 9000u, 0u, 1u, w - 1u},
                                         {SwapForm::kSum, 4096u + 256u, 4608u, 1u, 0u},
                                         {SwapForm::kGather, 96u, 0u, 1u, 0u}};
    const core::SwapCut cut{4096u, 1024u};
    core::SwapPlan      plan;
    std::string         err;
    const std::string   at = " at " + std::to_string(w) + " cards, " + std::to_string(links) + " links";
    if (!core::plan_swap(items, w, links, cut, core::swap_all_pairs(w), plan, &err)) return check(false, "plan" + at + ": " + err);
    std::vector<std::vector<Bytes>> src(items.size()), dst(items.size()), want(items.size());
    core::SwapAddrs                 a;
    a.src.assign(items.size(), {});
    a.dst.assign(items.size(), {});
    std::array<uint64_t, 8> out_bytes{};
    for (uint32_t i = 0u; i < items.size(); ++i) {
        const core::SwapItemBytes b = core::swap_item_bytes(items[i], w);
        for (uint32_t r = 0u; r < w; ++r) src[i].push_back(pattern(i, r, b.src)), dst[i].emplace_back(b.dst, 0u);
        want[i] = dst[i];
        for (uint32_t r = 0u; r < w; ++r) a.src[i][r] = reinterpret_cast<uint64_t>(src[i][r].data()), a.dst[i][r] = reinterpret_cast<uint64_t>(dst[i][r].data());
        for (uint32_t k = 0u; k < w * w; ++k) {
            uint64_t from = 0u, to = 0u;
            if (!part_of(items[i], k / w, k % w, from, to)) continue;
            std::memcpy(want[i][k % w].data() + to, src[i][k / w].data() + from, items[i].bytes);
            out_bytes[k / w] += items[i].bytes;
        }
    }
    core::apply_swap_on_host(plan, a);
    bool bytes_ok = dst == want;
    for (uint32_t r = 0u; r < w; ++r) bytes_ok = bytes_ok && plan.bytes_out[r] == out_bytes[r];
    check(bytes_ok, "every byte of every pair exactly once, bytes out a rank" + at);
    check(pieces_ok(plan, cut), "pieces on 128 B, at most the cut, rounds in queue order, small parts on one link" + at);
}

void check_refusals() {
    core::SwapPlan p;
    std::string    err;
    auto refused = [&](const std::vector<SwapItem>& items, uint32_t w, uint32_t links, core::SwapCut cut, const char* word) {
        err.clear();
        const bool ok = !core::plan_swap(items, w, links, cut, core::swap_all_pairs(w), p, &err) &&
                        err.find(word) != std::string::npos;
        check(ok, std::string("refused, naming \"") + word + "\" (" + err + ")");
    };
    const SwapItem g{SwapForm::kGather, 4096u, 0u, 1u, 0u};
    refused({g}, 3u, 3u, {}, "group of 3");
    refused({g}, 4u, 0u, {}, "0 links");
    refused({g}, 4u, 4u, {}, "4 links");
    refused({}, 4u, 3u, {}, "0 items");
    refused({{SwapForm::kGather, 0u, 0u, 1u, 0u}}, 4u, 3u, {}, "size 0");
    refused({{SwapForm::kSum, 4095u, 0u, 1u, 0u}}, 4u, 3u, {}, "even size");
    refused({{SwapForm::kGather, 4096u, 1024u, 1u, 0u}}, 4u, 3u, {}, "below the size");
    refused({{SwapForm::kSeam, 4096u, 0u, 4u, 0u}}, 4u, 3u, {}, "reach 4");
    refused({{SwapForm::kSeam, 4096u, 0u, 0u, 0u}}, 4u, 3u, {}, "reach 0");
    refused({{SwapForm::kBcast, 4096u, 0u, 1u, 4u}}, 4u, 3u, {}, "root 4");
    refused({{SwapForm::kGather, 1u << 20, 0u, 1u, 0u}}, 4u, 1u, {128u, 0u}, "pieces on a link");
    refused({{SwapForm::kGather, 65u * 128u, 0u, 1u, 0u}}, 2u, 1u, {128u, 0u}, "completions on link");
    check(core::plan_swap({{SwapForm::kGather, 64u * 128u, 0u, 1u, 0u}}, 2u, 1u, {128u, 0u}, core::swap_all_pairs(2u), p, &err),
          "64 sends and 64 landings a link fit (" + err + ")");
}

void check_parse() {
    std::vector<std::vector<SwapItem>> s;
    std::string                        err;
    const bool ok = core::parse_swap_sets("seam:180224;gather:r5120,gather:r4,gather:r24,gather:r24;sum:r10240", 1024u, s, &err);
    check(ok && s.size() == 3u && s[0].size() == 1u && s[0][0].form == SwapForm::kSeam && s[0][0].bytes == 180224u &&
              s[0][0].reach == 1u && s[1].size() == 4u && s[1][0].bytes == 5242880u && s[1][1].bytes == 4096u &&
              s[1][3].bytes == 24576u && s[2][0].form == SwapForm::kSum && s[2][0].bytes == 10485760u,
          "parse the split round sets (" + err + ")");
    check(core::parse_swap_sets("seam2:r8,bcast3:64", 16u, s, &err) && s.size() == 1u && s[0][0].reach == 2u &&
              s[0][0].bytes == 128u && s[0][1].form == SwapForm::kBcast && s[0][1].root == 3u && s[0][1].bytes == 64u,
          "parse a reach and a root (" + err + ")");
    for (const char* bad : {"", "gather", "gather:", "gather:x", "gather2:64", "sum:r0", "foo:64", "gather:64;",
                            "gather:99999999999", "seam9:64", ",gather:64"}) {
        err.clear();
        check(!core::parse_swap_sets(bad, 1024u, s, &err) && s.empty() && !err.empty(),
              std::string("refuse sets \"") + bad + "\" (" + err + ")");
    }
}

enum class Wire { kClean, kFlipByte, kDropWrite };

class HostMemory : public core::ExchangeMemory {
public:
    bool put(uint32_t, uint64_t va, const uint8_t* data, size_t bytes, std::string*) override {
        std::memcpy(reinterpret_cast<void*>(va), data, bytes);
        return true;
    }
    bool get(uint32_t, uint64_t va, uint8_t* out, size_t bytes, std::string*) override {
        std::memcpy(out, reinterpret_cast<const void*>(va), bytes);
        return true;
    }
};

// The synthetic mesh with a wire that copies each write and posts both completions (one write at a time), or plants
// a fault on the first write from rank 0 to the last rank; every allocation is kept in order.
struct Mesh {
    banz::RoceOrShmCollective          coll;
    std::unique_ptr<core::RankWorkers> workers;
    HostMemory                         host;
    std::vector<std::unique_ptr<Bytes>> blocks;
    std::mutex                         alloc_mu, wire_mu;
    Wire                               wire = Wire::kClean;
    std::atomic<bool>                  fault_done{false};
};

void wire_write(Mesh& m, uint32_t src_r, uint32_t dst_r, uint32_t src_nic, uint32_t dst_nic, uint32_t src_qpn,
                uint32_t dst_qpn, const banz::G2NicSqWqe& wqe) {
    std::lock_guard<std::mutex> l(m.wire_mu);
    const bool target = !m.fault_done && src_r == 0u && dst_r + 1u == m.coll.world_size() && wqe.size > 1u;
    if (target && m.wire == Wire::kDropWrite) return (void)(m.fault_done = true);
    const uint64_t lva = (uint64_t(wqe.local_address_hi) << 32) | wqe.local_address_lo;
    const uint64_t rva = (uint64_t(wqe.remote_address_hi) << 32) | wqe.remote_address_lo;
    std::memcpy(reinterpret_cast<void*>(rva), reinterpret_cast<const void*>(lva), wqe.size);
    if (target && m.wire == Wire::kFlipByte) {
        reinterpret_cast<uint8_t*>(rva)[1] ^= 0x40u;
        m.fault_done = true;
    }
    banz::G2NicCqeRaw rcqe{}, tcqe{};
    rcqe.data[0] = (1u << 24) | (src_qpn & 0x00FFFFFFu);
    rcqe.data[1] = static_cast<uint32_t>(wqe.wqe_index);
    rcqe.data[3] = static_cast<uint32_t>(wqe.size);
    tcqe.data[0] = (dst_qpn & 0x00FFFFFFu);
    tcqe.data[2] = wqe.tag;
    tcqe.data[3] = static_cast<uint32_t>(wqe.size);
    (void)m.coll.roce_card(src_r)->push_synthetic_cqe_for_test(src_nic, rcqe);
    (void)m.coll.roce_card(dst_r)->push_synthetic_cqe_for_test(dst_nic, tcqe);
}

std::unique_ptr<Mesh> make_mesh(uint32_t ways, Wire wire) {
    auto m  = std::make_unique<Mesh>();
    m->wire = wire;
    banz::RoceCollectiveConfig cfg{};
    cfg.roce_scratch_bytes = 65536u;
    cfg.links_per_peer     = 3u;
    Mesh*       raw        = m.get();
    std::string err;
    auto fn = [raw](uint32_t s, uint32_t d, uint32_t, uint32_t sn, uint32_t dn, uint32_t sq, uint32_t dq,
                    const banz::G2NicSqWqe& w) { wire_write(*raw, s, d, sn, dn, sq, dq, w); };
    if (!m->coll.init_synthetic_mesh_for_cpu_test(cfg, ways, fn, nullptr, nullptr, &err)) {
        check(false, "synthetic mesh of " + std::to_string(ways) + ": " + err);
        return nullptr;
    }
    m->workers = std::make_unique<core::RankWorkers>(ways);
    return m;
}

bool host_reduce(const banz::DeterministicReduceDesc& d, std::string*) {
    const uint16_t* ptrs[ge::kMaxWorldSize]{};
    for (uint32_t s = 0u; s < d.world_size; ++s) ptrs[s] = reinterpret_cast<const uint16_t*>(d.slot_hbm_vas[s]);
    banz::deterministic_reduce_bf16_canonical(ptrs, d.world_size, d.numel, reinterpret_cast<uint16_t*>(d.dst_hbm_va),
                                              nullptr);
    return true;
}

core::SwapCase make_case(Mesh& m, double timeout_ms, uint32_t iters) {
    core::SwapCase c{};
    c.coll    = &m.coll;
    c.mem     = &m.host;
    c.workers = m.workers.get();
    Mesh* raw = &m;
    c.alloc   = [raw](uint32_t, uint64_t bytes, std::string*) -> uint64_t {
        std::lock_guard<std::mutex> l(raw->alloc_mu);
        raw->blocks.push_back(std::make_unique<Bytes>(bytes, 0xEEu));
        return reinterpret_cast<uint64_t>(raw->blocks.back()->data());
    };
    c.reduce      = host_reduce;
    c.timeout_ms  = timeout_ms;
    c.iters       = iters;
    c.chunk_bytes = 16384u;
    c.cut         = {8192u, 4096u};
    return c;
}

core::SwapRound make_round(uint32_t rows, uint32_t layers, bool seams) {
    core::SwapRound   rd{};
    std::string       err;
    const std::string keys = seams ? "seam:2048,gather:r64,gather:r16,bcast1:1024" : "gather:r64,gather:r16,bcast1:1024";
    rd.layers              = layers;
    bool ok = core::parse_swap_sets(std::string(seams ? "seam:2048;" : "") + "gather:r1024,gather:r4,gather:r24,gather:r24;sum:r1024",
                                    rows, rd.layer, &err);
    ok = ok && core::parse_swap_sets(keys + ";gather:r1024,gather:r4,gather:r24,gather:r24;sum:r1024", rows, rd.src_layer, &err);
    ok = ok && core::parse_swap_sets(keys, rows, rd.last_layer, &err);
    rd.src_layers = {1u};
    check(ok, "test round sets parse (" + err + ")");
    return rd;
}

std::string outcome_text(const core::SwapRoundOutcome& o) {
    return " called " + std::to_string(o.called) + " equal " + std::to_string(o.equal) + " set " +
           std::to_string(o.bad_set) + " item " + std::to_string(o.bad_item) + " rank " + std::to_string(o.bad_rank) +
           " byte " + std::to_string(o.bad_byte) + " " + o.err;
}

void check_round(uint32_t w) {
    for (const bool phased : {true, false}) {
        auto m = make_mesh(w, Wire::kClean);
        if (!m) return;
        const core::SwapCase         c = make_case(*m, 2000.0, 2u);
        const core::SwapRoundOutcome o = core::run_swap_round(c, make_round(64u, 3u, true), phased);
        check(o.called && o.equal && o.times.calls == 2u && o.bytes_out > 0u,
              std::string(phased ? "phased" : "swap") + " round at " + std::to_string(w) + outcome_text(o));
    }
}

// The same sets in both forms leave every buffer (inputs, landed blocks, sums) byte equal.
void check_forms_equal(uint32_t w) {
    auto a = make_mesh(w, Wire::kClean), b = make_mesh(w, Wire::kClean);
    if (!a || !b) return;
    const core::SwapRound        rd = make_round(64u, 3u, false);
    const core::SwapRoundOutcome oa = core::run_swap_round(make_case(*a, 2000.0, 1u), rd, true);
    const core::SwapRoundOutcome ob = core::run_swap_round(make_case(*b, 2000.0, 1u), rd, false);
    bool same = oa.equal && ob.equal && !a->blocks.empty() && a->blocks.size() == b->blocks.size();
    for (size_t i = 0u; same && i < a->blocks.size(); ++i) same = *a->blocks[i] == *b->blocks[i];
    check(same, "phased and swap buffers byte equal at " + std::to_string(w) + outcome_text(oa) + outcome_text(ob));
}

void check_faults(uint32_t w) {
    const std::string at = " at " + std::to_string(w);
    auto              m  = make_mesh(w, Wire::kFlipByte);
    if (!m) return;
    const core::SwapRoundOutcome o = core::run_swap_round(make_case(*m, 2000.0, 1u), make_round(64u, 1u, true), false);
    check(m->fault_done && o.called && !o.equal && o.bad_rank >= 0, "changed wire byte caught" + at + outcome_text(o));
    auto d = make_mesh(w, Wire::kDropWrite);
    if (!d) return;
    const auto                   t0 = std::chrono::steady_clock::now();
    const core::SwapRoundOutcome l  = core::run_swap_round(make_case(*d, 100.0, 1u), make_round(64u, 1u, true), false);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(d->fault_done && !l.called && l.timed_out && s < 5.0,
          "lost write ends on the limit" + at + " in " + std::to_string(s) + " s" + outcome_text(l));
}

}  // namespace

int main() {
    check_switch();
    check_phases();
    for (const uint32_t w : {2u, 4u, 8u}) {
        for (const uint32_t links : {1u, 2u, 3u}) check_plan_case(w, links);
    }
    check_refusals();
    check_parse();
    for (const uint32_t w : {2u, 4u, 8u}) {
        check_round(w);
        check_forms_equal(w);
        check_faults(w);
    }
    std::printf("test_core_exchange_swap: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
