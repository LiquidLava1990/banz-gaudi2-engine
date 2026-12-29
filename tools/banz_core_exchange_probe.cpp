// banz_core_exchange_probe: the core exchange on the cards of a group of 2 to 8 modules, with no model. It opens the
// cards, connects them over the engine's direct RoCE (the SHM fallback is a failure here), loads the rank order reduce
// kernel (banz_roce_reduce_bf16) on every card, then for each size runs the BF16 all-reduce in both forms (one hop and
// scatter-gather) and the all-gather, compares every card's output bytes with the host's rank order result and prints
// the time per call. Every call waits at most --timeout-ms; on the first failure it stops, closes everything it opened
// and exits. Each card is opened, driven (copies, exchange calls, reduce launches) and closed by one lasting thread of
// its own (core::RankWorkers), the thread DirectScalCard requires for its launches.
// Use: banz_core_exchange_probe --modules 0,1,2,3,4,5,6,7 --reduce-elf DIR/banz_roce_reduce_bf16.o
//      [--sizes 4096,65536,524288,2097152] [--iters 200] [--timeout-ms 2000]
// Exit: 0 all equal, 1 setup or compare failure, 2 a call timed out, 3 bad arguments.
#include "banz/core/exchange_probe.hpp"
#include "banz/core/link_probe.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/tpc_elf.hpp"

#include "banz/core/exchange_chain.hpp"
#include "banz/core/exchange_sobs.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace banz {
bool stage_sram_write(RoceOrShmCollective&, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t,
                      uint32_t, uint32_t, uint32_t, uint32_t&, std::string*);
namespace core {
bool emit_sram_exchange(const ExchangePlan&, const ExchangeChainBinding&, uint32_t, ExchangeChain&, std::string*);
}
}

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;
using Algo     = banz::DeterministicArAlgorithm;

struct Args {
    std::string modules, sizes = "4096,65536,524288,2097152", elf;
    uint32_t    depth = 0;
    bool        mesh = false;
    uint32_t    iters      = 200u;
    double      timeout_ms = 2000.0;
};

// One card: its buffers, a mapped host bounce page and the reduce kernel's text in HBM.
struct Card {
    std::unique_ptr<ge::DirectScalCard> dev;
    ge::HbmAlloc                        src{}, dst{}, gather{}, code{};
    bool                                small_vlm = false;
    void*                               host    = nullptr;
    uint64_t                            host_va = 0u, code_hash = 0u;
};

// Card r is opened, driven and closed on worker thread r only (the card's ECB owner thread).
struct Group {
    std::vector<uint32_t>              modules;
    std::vector<Card>                  cards;
    banz::RoceOrShmCollective          coll;
    std::unique_ptr<core::RankWorkers> workers;
};

// Card memory through each card's mapped host page, on the card's own thread.
class CardMemory : public core::ExchangeMemory {
public:
    explicit CardMemory(Group& g) : g_(g) {}
    bool put(uint32_t r, uint64_t va, const uint8_t* data, size_t bytes, std::string* err) override {
        Card& c = g_.cards[r];
        return g_.workers->on(r, [&](std::string* e) {
            std::memcpy(c.host, data, bytes);
            return c.dev->memcpy_h2d(va, c.host_va, bytes, nullptr, e);
        }, err);
    }
    bool get(uint32_t r, uint64_t va, uint8_t* out, size_t bytes, std::string* err) override {
        Card& c = g_.cards[r];
        return g_.workers->on(r, [&](std::string* e) {
            if (!c.dev->memcpy_d2h(c.host_va, va, bytes, nullptr, e)) return false;
            std::memcpy(out, c.host, bytes);
            return true;
        }, err);
    }

private:
    Group& g_;
};

bool parse_args(int argc, char** argv, Args& a) {
    bool custom_sizes = false, custom_iters = false;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        custom_sizes |= k == "--sizes";
        custom_iters |= k == "--iters";
        if (k == "--inchain-sram" || k == "--inchain-mesh") {
            char* end = nullptr;
            const auto n = std::strtoul(argv[i + 1], &end, 10);
            const char* gate = std::getenv("BANZ_CORE_ROCE_INCHAIN_SRAM");
            if (a.depth || !gate || std::strcmp(gate, "1") || *end || !n || n > 16) return false;
            a.depth = static_cast<uint32_t>(n);
            a.mesh = k == "--inchain-mesh";
        }
        else if (k == "--modules") a.modules = argv[i + 1];
        else if (k == "--sizes") a.sizes = argv[i + 1];
        else if (k == "--reduce-elf") a.elf = argv[i + 1];
        else if (k == "--iters") a.iters = static_cast<uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
        else if (k == "--timeout-ms") a.timeout_ms = std::strtod(argv[i + 1], nullptr);
        else return false;
    }
    if (a.depth) {
        if (!custom_sizes) a.sizes = "65536,262144,524288,983040,1048576,2097152";
        if (!custom_iters) a.iters = 1;
    }
    return argc % 2 == 1 && !a.modules.empty() && !a.elf.empty() && a.iters >= 1u && a.iters <= 100000u &&
           a.timeout_ms > 0.0 && a.timeout_ms <= 30000.0;
}

uint64_t fnv1a(const std::vector<uint8_t>& b) {
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t x : b) h = (h ^ x) * 1099511628211ULL;
    return h;
}

// Uploads the kernel text to the card; false with the cause.
bool load_reduce(Card& c, const ge::TpcKernelImage& img, std::string& err) {
    const uint64_t bytes = (img.text_bytes.size() + 255u) & ~uint64_t(255u);
    c.code               = c.dev->alloc_hbm(bytes, &err);
    if (!c.code.valid()) return false;
    std::vector<uint8_t> text(bytes, 0u);
    std::memcpy(text.data(), img.text_bytes.data(), img.text_bytes.size());
    std::memcpy(c.host, text.data(), bytes);
    if (!c.dev->memcpy_h2d(c.code.dev_va, c.host_va, bytes, nullptr, &err)) return false;
    c.dev->invalidate_tpc_icache();
    c.code_hash = fnv1a(img.text_bytes);
    return true;
}

// Opens card `c` on module `m`; run on the rank's worker thread, which becomes the card's owner thread.
bool open_card(Card& c, uint32_t m, uint64_t ways, uint64_t host_bytes, std::string& err, uint32_t depth) {
    std::string why;
    if (!ge::DirectScalCard::is_module_allowed(m, nullptr, &why)) return (err = "module not allowed: " + why, false);
    c.dev = std::make_unique<ge::DirectScalCard>();
    if (!c.dev->open(m, &err)) return false;
    const uint64_t capacity = uint64_t(core::kExchangeProbeMaxBytes) * std::max(1u, depth);
    c.src    = c.dev->alloc_hbm(capacity, &err);
    c.dst    = c.dev->alloc_hbm(capacity, &err);
    c.gather = c.dev->alloc_hbm(ways * core::kExchangeProbeMaxBytes, &err);
    c.host   = std::aligned_alloc(4096u, host_bytes);
    if (!c.src.valid() || !c.dst.valid() || !c.gather.valid() || c.host == nullptr) return false;
    c.host_va = c.dev->map_host(c.host, host_bytes, &err);
    return c.host_va != 0u;
}

bool connect(Group& g, std::string& err, bool inchain) {
    banz::RoceCollectiveConfig cfg{};
    if (inchain) cfg.provision_ksob_qps = true;
    cfg.module_ids                = g.modules;
    cfg.prefer_direct_roce        = true;
    cfg.links_per_peer            = banz::kG2LinksPerPeer;
    cfg.roce_scratch_bytes        = core::kExchangeProbeMaxBytes;
    cfg.deterministic_fixed_order = true;
    std::vector<ge::DirectScalCard*> raw;
    for (auto& c : g.cards) raw.push_back(c.dev.get());
    if (!g.coll.init(cfg, raw, &err)) return false;
    if (g.coll.active_backend() == banz::RoceBackendKind::DirectHblRoce) return true;
    return (err = "direct RoCE did not come up (fell back): " + g.coll.fallback_reason(), false);
}

// The rank order reduce runs on the rank's own card, synchronous, after every write of the phase has landed.
void install_reduce(Group& g) {
    g.coll.set_deterministic_reduce_hook(
        [&g](const banz::DeterministicReduceDesc& d, std::string* err) -> bool {
            if (d.local_rank >= g.cards.size()) {
                if (err != nullptr) *err = "reduce: rank " + std::to_string(d.local_rank) + " outside the group";
                return false;
            }
            Card&               c = g.cards[d.local_rank];
            ge::TpcLaunchParams p{};
            if (!banz::build_roce_reduce_tpc_params(banz::RoceReduceKernelKind::BanzRoceReduceBf16, c.code.dev_va,
                                                    c.code_hash, d, p, 0ULL, banz::kG2DefaultTpcCores, err)) {
                return false;
            }
            c.dev->reset_recipe_base_trackers();
            return c.dev->launch_tpc_sync(p, nullptr, err);
        },
        {}, {}, /*hooks_are_synchronous=*/true);
}

bool setup(Group& g, const Args& a, std::string& err) {
    auto img = ge::load_tpc_elf_text(a.elf, a.depth ? "core_roce_reduce_sram_bf16" : "banz_roce_reduce_bf16", /*reject_rodata=*/true);
    if (!img) return (err = "cannot read the reduce kernel " + a.elf, false);
    const uint64_t ways = g.modules.size(), host_bytes = ways * core::kExchangeProbeMaxBytes;
    if (a.depth && (img->text_bytes.empty() || img->text_bytes.size() > host_bytes))
        return err = "invalid SRAM kernel size", false;
    for (uint32_t r = 0u; r < ways; ++r) {
        const uint32_t m  = g.modules[r];
        const bool     ok = g.workers->on(r, [&](std::string* e) {
            g.cards[r].small_vlm = img->small_vlm;
            return open_card(g.cards[r], m, ways, host_bytes, *e, a.depth) && load_reduce(g.cards[r], *img, *e);
        }, &err);
        if (!ok) return (err = "module " + std::to_string(m) + ": " + err, false);
    }
    if (!connect(g, err, a.depth != 0)) return (err = "connect: " + err, false);
    if (!a.depth) install_reduce(g);
    return true;
}

// Closes what was opened, each card on its own thread; a card that never opened has no device.
void close_all(Group& g) {
    g.coll.shutdown();
    g.workers->all([&g](uint32_t r) {
        Card& c = g.cards[r];
        if (c.dev != nullptr) {
            if (c.host_va != 0u) c.dev->unmap_host(c.host_va);
            for (ge::HbmAlloc* h : {&c.src, &c.dst, &c.gather, &c.code}) {
                if (h->valid()) c.dev->free_hbm(*h);
            }
            c.dev->close();
        }
        std::free(c.host);
    });
}

// Prints one case; returns 0 equal, 1 differs or failed, 2 timed out.
int report(const char* what, uint32_t bytes, uint32_t ways, const core::ExchangeOutcome& o) {
    if (o.called && o.equal) {
        std::printf("[XCHG] %-22s %8u B on %u cards: EQUAL, %u calls, us min %.1f p50 %.1f p90 %.1f max %.1f\n", what,
                    bytes, ways, o.times.calls, o.times.min_us, o.times.p50_us, o.times.p90_us, o.times.max_us);
        std::fflush(stdout);
        return 0;
    }
    std::fprintf(stderr, "[XCHG] %s %u B on %u cards: %s (rank %d byte %lld) %s\n", what, bytes, ways,
                 o.timed_out ? "TIMED OUT" : (o.called ? "DIFFERS" : "FAILED"), o.bad_rank,
                 static_cast<long long>(o.bad_byte), o.err.c_str());
    return o.timed_out ? 2 : 1;
}

namespace nic = banz::inchain_roce;
using Clock = std::chrono::steady_clock;
using Sobs = core::ExchangeRingSobs<core::kExchangeBanks * core::kExchangePhases>;

struct Batch {
    Sobs sob{};
    uint32_t sm = 0;
    uint64_t rx = 0;
    ge::PreparedChain chain{};
    ge::LaunchTimingUs timing{};
    std::string err;
    Clock::time_point begin{}, end{};
    bool ok = false;
};
using Team = std::array<Batch, 4>;

// Standalone, exclusive cards. Use the live pool and the second ring slice,
// outside the low guard, the first ring and the 24 compute SOBs.
bool init_batch(Card& c, Batch& b, double timeout) {
    auto& dev = *c.dev;
    ge::ChainSyncConfig sync{};
    if (!dev.get_chain_sync_config(sync, &b.err)) return false;
    const auto window = dev.query_sram_window();
    if (!window || !window->base || window->base % 256) return b.err = "no aligned SRAM window", false;
    b.rx = window->base;
    b.sm = sync.sm_index;
    // Same scal_so_pool_get_info ABI as the chain runtime.
    struct Pool {
        void* scal;
        unsigned smIndex;
        uint64_t smBaseAddr;
        const char* name;
        unsigned size, baseIdx, dcoreIndex;
    } pool{};
    ge::ScalApiTable api{};
    if (!ge::load_scal_api(api, &b.err)) return false;
    auto get = reinterpret_cast<int (*)(void*, const char*, void**)>(api.scal_get_so_pool_handle_by_name);
    auto info = reinterpret_cast<int (*)(void*, Pool*)>(api.scal_so_pool_get_info);
    void* handle = nullptr;
    const bool found = get && info && !get(dev.scal_handle(), "network_gp_sos_2", &handle) &&
                       handle && !info(handle, &pool);
    ge::unload_scal_api(api);
    if (!found || pool.smIndex != b.sm || (pool.smBaseAddr && pool.smBaseAddr != sync.sm_base_addr) ||
        !core::plan_exchange_ring_sobs(b.sm, pool.baseIdx, pool.size, {16, 16, 24, 0xFC107FE0u}, b.sob))
        return b.err = "no compatible network SOB slice", false;

    const uint8_t groups[] = {ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr};
    ge::CommandStreamBuilder cb;
    cb.set_command_alignment(dev.compute_cmd_align());
    cb.emit_alloc_barrier_v2(static_cast<uint8_t>(dev.compute_cg_index()), dev.compute_barrier_target_all(),
                             groups, 4, true, true, 1);
    for (auto addr : b.sob.sob_lbu32) cb.emit_lbw_write(addr, 0u);
    cb.emit_dispatch_barrier(groups, 4);
    cb.pad_to_256();
    uint64_t target = 0;
    return !cb.has_error() && dev.submit_compute_ccb(cb.bytes(), &target, nullptr, &b.err) &&
           dev.wait_compute_cg(target, timeout, &b.err);
}

bool endpoints(Group& g, uint32_t r, uint32_t links, uint32_t wave, core::ExchangeChainBinding& bind,
               std::string& err) {
    auto* card = g.coll.roce_card(r);
    if (!card || !links || links > g.coll.active_links_per_peer()) return err = "missing links", false;
    uint32_t seen = 0;
    for (uint32_t k = 1; k < 4; ++k) {
        const uint32_t peer = (r + k) % 4;
        for (uint32_t link = 0; link < links; ++link) {
            const auto id = g.coll.peer_hw_nic(r, peer, link);
            auto* port = id < banz::kG2MaxNics ? card->port_state(id) : nullptr;
            auto* qp = g.coll.peer_ksob_qp_state(r, peer, link);
            if (!port || !port->ready || !port->fifo_ci_cpu || !qp || !qp->connected ||
                !qp->swq_cpu || !qp->rwq_cpu || qp->hw_nic != id || port->hw_nic != id ||
                qp->wq_depth <= wave || (seen & (1u << id)))
                return err = "dedicated QP or port unavailable", false;
            seen |= 1u << id;
            uint32_t cap = 0, free = 0, addr = 0;
            uint64_t db = 0;
            uint8_t module = 0;
            nic::DoorbellDwords dw{};
            const auto ci = *reinterpret_cast<const volatile uint32_t*>(port->fifo_ci_cpu);
            if (!nic::validate_db_fifo_credits(port->fifo_size, port->fifo_pi, ci, wave, cap, free))
                return err = "insufficient FIFO credits for chain", false;
            if (!nic::derive_and_validate_db_fifo_lbw(g.modules[r], id, port->fifo_num, port->fifo_regs_offset,
                    nic::kNodeAModuleMask, false, 0, db, addr, module, nullptr, &err) ||
                module != g.modules[peer] ||
                !nic::encode_doorbell_dwords(qp->pi, qp->qp_num, id, qp->wq_depth, dw, &err)) return false;
            bind.endpoints.push_back({peer, link, db, dw.dw1});
        }
    }
    return true;
}

// The compiler verifies each original MSG_LONG. Preserve byte offsets, packet
// barriers and the final switch when replacing an intermediate clear with NOPs.
bool keep_count(std::vector<uint8_t>& img, uint32_t offset, uint64_t expected) {
    ge::QmanPacketMsgLong msg{};
    constexpr size_t field = offsetof(ge::QmanPacketMsgLong, addr);
    if (offset < field || offset - field + sizeof(msg) > img.size()) return false;
    auto* at = img.data() + offset - field;
    std::memcpy(&msg, at, sizeof(msg));
    if (msg.opcode != ge::kQmanMsgLong || msg.addr != expected || msg.value || msg.pred || msg.op) return false;
    ge::QmanPacketNop nop[2]{};
    static_assert(sizeof(nop) == sizeof(msg));
    nop[0].opcode = nop[1].opcode = ge::kQmanNop;
    nop[0].eng_barrier = msg.eng_barrier;
    nop[1].msg_barrier = msg.msg_barrier;
    nop[1].swtc = msg.swtc;
    std::memcpy(at, nop, sizeof(nop));
    return true;
}


// One compiler image per rank. Keep every backing ar_specs vector alive until compilation.
bool prepare_batch(Group& g, Team& team, uint32_t r, const Args& a, uint32_t bytes, uint32_t& links) {
    auto& b = team[r];
    auto& c = g.cards[r];
    auto& err = b.err;
    const uint32_t phases = a.mesh ? 1 : 2;
    const uint32_t part = a.mesh ? bytes : bytes / 4;
    core::ExchangeRequest req{};
    req.numel = bytes / 2;
    core::apply_env_exchange_wire_overrides(req.wire);
    req.wire.scatter_gather_min_bytes = a.mesh ? uint64_t(bytes) + 1 : 0;
    core::ExchangeChainBinding bind{};
    bind.sm_dcore = b.sm;
    bind.rx_sob_by_signal.assign(b.sob.sob_id.begin(), b.sob.sob_id.end());
    bind.tx_sync = true;
    bind.reduce = {c.code.dev_va, c.code_hash, c.small_vlm, c.dev->chain_num_tpc()};
    std::vector<core::ExchangeChain> chains(a.depth);
    std::vector<ge::ChainOpSpec> ops;
    std::vector<std::vector<uint32_t>> doorbells(a.depth * phases);
    for (uint32_t i = 0; i < a.depth; ++i) {
        core::ExchangePlan plan{};
        req.bank = i % core::kExchangeBanks;
        if (!core::make_exchange_plan({4, r, 4, 4}, req, plan, &err)) return false;
        if (!i) {
            links = plan.links;
            if (!endpoints(g, r, links, a.depth * phases, bind, err)) return false;
        }
        const auto expected = a.mesh ? core::ExchangeAlgo::kOneHop : core::ExchangeAlgo::kScatterGather;
        if (plan.links != links || plan.algo != expected)
            return err = "inconsistent exchange plan", false;
        bind.input_va = c.src.dev_va + uint64_t(i) * bytes;
        bind.output_va = c.dst.dev_va + uint64_t(i) * bytes;
        bind.slot_va.clear();
        for (uint32_t s = 0; s < 4; ++s) bind.slot_va.push_back(b.rx + (4ull * i + s) * part);
        bind.ar_index = i * phases;
        bind.prev = i ? core::ExchangePrev::kSameChain : core::ExchangePrev::kNone;
        bind.prev_chain = i ? &chains[i - 1] : nullptr;
        if (!core::emit_sram_exchange(plan, bind, i, chains[i], &err)) return false;
        ops.insert(ops.end(), chains[i].ops.begin(), chains[i].ops.end());
        for (const auto& step : plan.steps) {
            if (step.kind != core::ExchangeStepKind::kSend) continue;
            const uint32_t p = step.peer, signal = step.signal;
            if (step.phase >= phases || step.bytes != part || step.stripes.size() != links ||
                signal != core::exchange_signal(req.bank, step.phase)) return err = "unexpected shard", false;
            const uint64_t src = (step.phase ? bind.output_va : bind.input_va) + step.src_offset;
            const uint64_t dst = (step.phase ? g.cards[p].dst.dev_va + uint64_t(i) * bytes
                                             : team[p].rx + (4ull * i + r) * part) + step.dst_offset;
            auto& values = doorbells[bind.ar_index + step.phase];
            for (uint32_t l = 0; l < links; ++l) {
                if (values.size() >= bind.endpoints.size() || bind.endpoints[values.size()].peer != p ||
                    bind.endpoints[values.size()].link != l) return err = "doorbell order mismatch", false;
                const auto stripe = step.stripes[l];
                uint32_t pi = 0;
                if (!banz::stage_sram_write(g.coll, r, p, l, src + stripe.offset, dst + stripe.offset,
                        stripe.bytes, b.sob.sob_lbw27[signal], team[p].sob.sob_lbw27[signal], pi, &err)) return false;
                values.push_back(pi);
            }
        }
    }
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    ge::CompiledChainImages image{};
    if (!c.dev->compile_chain_images(ops, {}, image, &err)) return false;
    if (!image.in_chain_sob_reset || image.mme_op_count || image.op_count != ops.size() ||
        image.roce_inchain_ar_bindings.size() != doorbells.size()) return err = "unexpected chain image", false;
    for (uint32_t j = 0; j < doorbells.size(); ++j) {
        const auto& site = image.roce_inchain_ar_bindings[j];
        const uint32_t i = j / phases, ph = j % phases;
        const auto& spec = chains[i].ar_specs[ph];
        const auto sig = core::exchange_signal(i % core::kExchangeBanks, ph);
        if (site.ar_index != j || site.initial_rx_sob_id != b.sob.sob_id[sig] ||
            site.wait_target != spec.wait_target || site.num_doorbells != doorbells[j].size() ||
            site.num_doorbells != bind.endpoints.size()) return err = "invalid compiled binding", false;
        for (uint32_t d = 0; d < site.num_doorbells; ++d) {
            const size_t off = site.dw0_value_offsets[d];
            if (off + 4 > image.tpc_img.size()) return err = "invalid DW0 offset", false;
            std::memcpy(image.tpc_img.data() + off, &doorbells[j][d], sizeof(uint32_t));
        }
        // Last use retains the compiler's causal clear. All ranks join before the next batch.
        if (i + core::kExchangeBanks < a.depth &&
            !keep_count(image.tpc_img, site.sob_reset_addr_offset, b.sob.sob_lbw64[sig]))
            return err = "unverified SOB clear", false;
    }
    auto& ch = b.chain;
    ch.kernel_epoch = c.dev->kernel_epoch();
    ch.op_count = image.op_count;
    ch.tpc_op_count = image.tpc_op_count;
    ch.tpc_stat_chunks = image.tpc_stat_chunks;
    ch.tpc_eng_off_chunks = image.tpc_eng_off_chunks;
    ch.tpc_single_static = image.tpc_single_static;
    ch.in_chain_sob_reset = image.in_chain_sob_reset;
    ch.used_sobs = image.used_sobs;
    ch.barrier_count = image.barrier_count;
    return c.dev->stage_hbm_tpc_chain_image(image.tpc_img, ch, &err);
}


// Every generation gets independent input, a pre-positioned local shard, and
// a poisoned output. Only the simultaneous launch calls enter the wall sample.
int run_sram(Group& g, const Args& a, const std::vector<uint32_t>& sizes) {
    Team team{};
    CardMemory mem(g);
    std::string err;
    auto fail = [&](uint32_t r, const std::string& why) {
        std::fprintf(stderr, "[XCHG] module %u: %s\n", g.modules[r], why.c_str());
        return why.find("time") == std::string::npos ? 1 : 2;
    };
    for (uint32_t r = 0; r < 4; ++r) {
        if (!g.workers->on(r, [&](std::string*) { return init_batch(g.cards[r], team[r], a.timeout_ms); }, &err))
            return fail(r, team[r].err);
    }
    for (uint32_t bytes : sizes) {
        const uint32_t part = a.mesh ? bytes : bytes / 4;
        const uint64_t footprint = 4ull * part * a.depth;
        std::array<uint32_t, 4> links{};
        std::vector<double> samples;
        double start_skew = 0, outside = 0, submit = 0, completion = 0;
        std::barrier start(4);
        std::vector<uint16_t> poison(bytes / 2, 0x7fc1);
        for (uint32_t r = 0; r < 4; ++r)
            if (footprint > g.cards[r].dev->sram_size_bytes()) return fail(r, "chain exceeds SRAM window");
        for (uint32_t pass = 0; pass <= a.iters; ++pass) {
            std::vector<std::vector<uint16_t>> want(a.depth);
            for (uint32_t i = 0; i < a.depth; ++i) {
                std::vector<std::vector<uint16_t>> in(4);
                for (uint32_t r = 0; r < 4; ++r) {
                    auto& c = g.cards[r];
                    core::fill_exchange_input(r, bytes / 2, in[r]);
                    const auto shift = (i + pass * 17u) % in[r].size();
                    std::rotate(in[r].begin(), in[r].begin() + shift, in[r].end());
                    constexpr uint16_t order[4] = {0x4c00, 0xcc00, 0x3f80, 0};
                    in[r][0] = order[r];
                    in[r][1] = 0x8000;
                    const auto* src = reinterpret_cast<const uint8_t*>(in[r].data());
                    const auto* bad = reinterpret_cast<const uint8_t*>(poison.data());
                    const uint64_t offset = uint64_t(i) * bytes;
                    if (!mem.put(r, c.src.dev_va + offset, src, bytes, &err) ||
                        !mem.put(r, c.dst.dev_va + offset, bad, bytes, &err)) return fail(r, err);
                    for (uint32_t s = 0; s < 4; ++s)
                        if (!mem.put(r, team[r].rx + (4ull * i + s) * part,
                                     s == r ? src + (a.mesh ? 0 : r * part) : bad, part, &err)) return fail(r, err);
                }
                core::rank_order_sum_bf16(in, want[i]);
            }
            g.workers->all([&](uint32_t r) {
                team[r].ok = prepare_batch(g, team, r, a, bytes, links[r]);
            });
            bool ready = true;
            for (uint32_t r = 0; r < 4; ++r) {
                if (links[r] != links[0] && team[r].ok) {
                    team[r].ok = false;
                    team[r].err = "link count differs across ranks";
                }
                ready = ready && team[r].ok;
            }
            if (ready) g.workers->all([&](uint32_t r) {
                auto& b = team[r];
                start.arrive_and_wait();
                b.begin = Clock::now();
                b.ok = g.cards[r].dev->launch_chain_sync(b.chain, &b.timing, &b.err, a.timeout_ms);
                b.end = Clock::now();
            });
            g.workers->all([&](uint32_t r) {
                g.cards[r].dev->free_prepared_chain(team[r].chain);
            });
            auto first = team[0].begin, last = team[0].end;
            for (uint32_t r = 0; r < 4; ++r) {
                if (!team[r].ok) return fail(r, team[r].err);
                first = std::min(first, team[r].begin);
                last = std::max(last, team[r].end);
                std::vector<uint16_t> got(bytes / 2);
                for (uint32_t i = 0; i < a.depth; ++i) {
                    if (!mem.get(r, g.cards[r].dst.dev_va + uint64_t(i) * bytes,
                                 reinterpret_cast<uint8_t*>(got.data()), bytes, &err)) return fail(r, err);
                    auto diff = std::mismatch(got.begin(), got.end(), want[i].begin());
                    if (diff.first != got.end()) {
                        std::fprintf(stderr, "[XCHG] %u B pass %u generation %u module %u word %zu got %04x want %04x\n",
                                     bytes, pass, i, g.modules[r], size_t(diff.first - got.begin()),
                                     unsigned(*diff.first), unsigned(*diff.second));
                        return 1;
                    }
                }
            }
            if (pass) {
                const auto& tail = *std::max_element(team.begin(), team.end(),
                    [](const Batch& x, const Batch& y) { return x.end < y.end; });
                using Us = std::chrono::duration<double, std::micro>;
                samples.push_back(Us(last - first).count());
                start_skew += Us(tail.begin - first).count();
                outside += Us(last - tail.begin).count() - tail.timing.total_us;
                submit += tail.timing.submit_us;
                completion += tail.timing.total_us - tail.timing.submit_us;
            }
        }
        const auto t = core::summarize_times(samples);
        std::printf("[XCHG] %s %u B %u links N=%u batches=%u EQUAL 0 differing bits, "
                    "batch wall p50 %.3f us, wall/N min %.3f p50 %.3f p90 %.3f us\n",
                    a.mesh ? "mesh" : "SG", bytes, links[0], a.depth, t.calls, t.p50_us,
                    t.min_us / a.depth, t.p50_us / a.depth, t.p90_us / a.depth);
        const double count = double(a.depth) * t.calls;
        std::printf("[XCHG] mean us/exchange on last finisher: start skew %.4f, launch overhead %.4f, "
                    "submit %.4f, completion including device %.4f, total %.4f\n",
                    start_skew / count, outside / count, submit / count, completion / count,
                    (start_skew + outside + submit + completion) / count);
        std::fflush(stdout);
    }
    return 0;
}

int run(Group& g, const Args& a, const std::vector<uint32_t>& sizes) {
    CardMemory        mem(g);
    if (a.depth) return run_sram(g, a, sizes);
    core::ExchangeRun run{&g.coll, &mem, {}, a.iters, a.timeout_ms, g.workers.get()};
    core::apply_env_exchange_wire_overrides(run.wire);
    if (const auto min3 = core::env_exchange_3link_min_bytes(); min3.has_value()) {
        std::printf("[XCHG] BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES override: single_link_below_bytes=%u\n", *min3);
        std::fflush(stdout);
    }
    for (const Card& c : g.cards) run.bufs.push_back({c.src.dev_va, c.dst.dev_va, c.gather.dev_va});
    const uint32_t ways = static_cast<uint32_t>(g.cards.size());
    for (const uint32_t b : sizes) {
        int rc = report("all-reduce one hop", b, ways, core::run_allreduce_case(run, b, Algo::DirectFullMesh));
        if (rc == 0) rc = report("all-reduce scatter-gather", b, ways, core::run_allreduce_case(run, b, Algo::FullMeshScatterGather));
        if (rc == 0) rc = report("all-gather", b, ways, core::run_allgather_case(run, b));
        if (rc != 0) return rc;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args                  a{};
    Group                 g{};
    std::vector<uint32_t> sizes;
    std::string           err;
    if (!parse_args(argc, argv, a) || !core::parse_link_group(a.modules, g.modules, &err) ||
        !core::parse_exchange_sizes(a.sizes, sizes, &err) ||
        (a.depth && (g.modules.size() != 4 ||
         !std::is_permutation(g.modules.begin(), g.modules.end(), std::array<uint32_t, 4>{4, 5, 6, 7}.begin()) ||
         std::any_of(sizes.begin(), sizes.end(), [](uint32_t n) { return n % 1024 != 0; })))) {
        if (a.depth || std::any_of(argv + 1, argv + argc, [](const char* s) { return std::strstr(s, "--inchain"); }))
            std::fprintf(stderr, "BANZ_CORE_ROCE_INCHAIN_SRAM=1 --inchain-sram N or --inchain-mesh N, "
                                 "N=1..16, --modules 4,5,6,7 --reduce-elf core_roce_reduce_sram_bf16.o\n");
        std::fprintf(stderr,
                     "use: banz_core_exchange_probe --modules 0,1,...,7 --reduce-elf FILE [--sizes 4096,65536] "
                     "[--iters 200] [--timeout-ms 2000] %s\n", err.c_str());
        return 3;
    }
    g.workers = std::make_unique<core::RankWorkers>(static_cast<uint32_t>(g.modules.size()));
    g.cards.resize(g.modules.size());
    int rc = 1;
    if (setup(g, a, err)) {
        std::printf("[XCHG] connected %zu cards, %u links a peer, reduce kernel on every card\n", g.cards.size(),
                    g.coll.active_links_per_peer());
        rc = run(g, a, sizes);
    } else {
        std::fprintf(stderr, "[XCHG] setup failed: %s\n", err.c_str());
    }
    close_all(g);
    std::printf("[XCHG] %s (exit %d)\n", rc == 0 ? "ALL EQUAL" : "STOPPED", rc);
    return rc;
}
