// CTest core_step_list: a step handed in as pieces of launch groups with sums between them becomes chains. On 2, 4
// and 8 cards, in both orders:
//   barrier order: every launch once, in order, same parameters; a group waits on every slot signalled before it in
//     its chain (siblings on the group entry), the first group after a sum waits on the done slot, every sum waits on
//     all launches before it;
//   dependency order: a launch waits only on the slots of earlier launches and sums whose memory it conflicts with
//     (read after write, write after read, write after write; an unknown footprint conflicts with all), a sum waits
//     on the launches that touch its buffer, a launch that touches no earlier memory waits on nothing.
// A sum past the ring slot splits into equal parts (each at most one slot, its own buffer offsets); a chain holds at
// most the cap of sums and the rest go to the next chain. Chains compile and their reduce sites scan. Refusals: card
// counts, plan and card mismatch, slot clashes, empty groups, foreign ops, too many sums, a sum that cannot split.
// One card without sums builds without a plan. Model free.
#include "banz/core/chain/step_levels.hpp"
#include "banz/core/chain/step_list.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace sc  = banz::core::chain;
namespace icr = banz::inchain_roce;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint64_t kHbm    = 0x1001000100000000ull;
constexpr uint64_t kSubOut = kHbm + 0x3000000ull;
constexpr uint32_t kNumTpc = 24u;
constexpr uint32_t kElems  = 4u * 2048u;  // 4 rows of a 2048 wide sum: 16 KiB

sc::SumChainPlan make_plan(uint32_t cards, uint32_t elems = kElems) {
    sc::SumChainPlan p{};
    p.world_size       = cards;
    p.sums_per_step    = 512u;
    p.max_rows         = 80u;
    p.ring_banks       = 128u;
    p.max_sum_bytes    = 65536u;
    p.sum_elems        = elems;
    p.num_tpc          = kNumTpc;
    p.sobs             = sc::SumChainSobs{13, 14, 15};
    p.point[0]         = sc::SumChainBuffer{kSubOut, kSubOut};
    p.point[1]         = sc::SumChainBuffer{kSubOut, kSubOut};
    p.reduce.hbm_va    = kHbm;
    p.reduce.code_hash = 0xC0DEu;
    return p;
}

sc::SumChainCard make_card(uint32_t cards, uint32_t rank) {
    sc::SumChainCard c{};
    c.rank                = rank;
    c.world_size          = cards;
    c.provisioned_links   = 3u;
    c.single_link_bytes   = 0u;
    c.small_ring128_ready = true;
    c.has_rwq             = true;
    c.num_endpoints       = std::min<uint32_t>(sc::kSumChainMaxDoorbells, (cards - 1u) * 3u);
    for (uint32_t i = 0u; i < c.num_endpoints; ++i) {
        c.ep_db_fifo_lbw64[i] = icr::kG2Nic0Umr0Doorbell0Base + i * icr::kG2NicUmrPageStride;
        c.ep_db_dw1[i]        = (i << 24u) | (3000u + i);
    }
    for (uint32_t k = 0u; k < sc::kSumChainRingBanks; ++k) c.small_sob_id[k] = static_cast<uint16_t>(2100u + k);
    c.prepare_batch_fn = [](const uint64_t*, const uint64_t*, uint32_t, size_t,
                            std::vector<sc::SumChainSlotPatch>&, std::string*) { return true; };
    return c;
}

ge::ChainSyncConfig sm1_sync() {
    ge::ChainSyncConfig cfg{};
    cfg.num_tpc      = kNumTpc;
    cfg.num_mme      = 2u;
    cfg.sm_index     = 1u;
    cfg.sm_base_addr = icr::kG2Dcore0SmObjsBase + icr::kG2DcoreStride;
    for (uint32_t k = 0u; k < 16u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2544u + k);
    for (uint32_t k = 0u; k < 8u; ++k) cfg.mme_sobs[k] = static_cast<uint16_t>(2536u + k);
    for (uint32_t i = 0u; i < 24u; ++i) cfg.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) cfg.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return cfg;
}

uint64_t buf_va(uint32_t b) { return kHbm + 0x4000000ull + b * 0x100000ull; }

// A launch as a model's registry records it (plain op, no slots) with what it reads and writes.
sc::StepListOp tpc_launch(uint32_t id, std::vector<uint32_t> reads, std::vector<uint32_t> writes) {
    sc::StepListOp s{};
    s.op.engine_group           = ge::kScalGroupTpc;
    s.op.tpc.kernel_text_hbm_va = kHbm + 0x100000ull * (id + 1u);
    s.op.tpc.code_hash          = 0xA000u + id;
    s.op.tpc.grid_size[0]       = 24u + id;
    s.op.tpc.box_size[0]        = 1u + (id % 3u);
    s.op.tpc.srfs               = {id, id * 3u, 0x3F800000u};
    s.op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(buf_va(id), ge::kTpcDtBf16, 2048u, 4u));
    for (uint32_t b : reads) s.reads.push_back({buf_va(b), buf_va(b) + 0x10000ull});
    for (uint32_t b : writes) s.writes.push_back({buf_va(b), buf_va(b) + 0x10000ull});
    s.known = true;
    return s;
}

ge::MmeDescriptorTemplate g_tmpl{};

sc::StepListOp mme_launch(uint32_t id, std::vector<uint32_t> reads, std::vector<uint32_t> writes) {
    sc::StepListOp s{};
    s.op.engine_group = ge::kScalGroupMme;
    s.op.mme_tmpl     = &g_tmpl;
    s.op.mme_addr_a   = kHbm + 0x5000000ull + id * 0x1000ull;
    s.op.mme_addr_b   = kHbm + 0x6000000ull + id * 0x1000ull;
    s.op.mme_addr_c   = buf_va(id);
    for (uint32_t b : reads) s.reads.push_back({buf_va(b), buf_va(b) + 0x10000ull});
    for (uint32_t b : writes) s.writes.push_back({buf_va(b), buf_va(b) + 0x10000ull});
    s.known = true;
    return s;
}

constexpr uint32_t kSub = 0xFFFFu;  // stands for the sum buffer in reads/writes lists

sc::StepListOp with_sub(sc::StepListOp s, bool read, bool write) {
    if (read) s.reads.push_back({kSubOut, kSubOut + kElems * 2ull});
    if (write) s.writes.push_back({kSubOut, kSubOut + kElems * 2ull});
    return s;
}

// Two layers the way a TP writing step stages them: each piece reads the residual, writes its part into the sum
// buffer, sums; the next piece reads the sum buffer. Buffers: 1 residual, 2..9 scratch. Launch 1 of each piece reads
// nothing written before (an independent load), so dependency order lets it run ahead.
std::vector<sc::StepListPiece> two_layers(bool with_mme) {
    std::vector<sc::StepListPiece> pieces;
    uint32_t                       id = 0u;
    for (uint32_t l = 0u; l < 2u; ++l) {
        for (uint32_t point = 0u; point < 2u; ++point) {
            sc::StepListPiece p{};
            p.groups.push_back({with_sub(tpc_launch(id++, {1u}, {1u, 2u}), true, false)});
            if (with_mme) p.groups.push_back({mme_launch(id++, {2u}, {3u}), tpc_launch(id++, {7u}, {8u})});
            p.groups.push_back({tpc_launch(id++, {2u}, {4u}), tpc_launch(id++, {2u}, {5u}), tpc_launch(id++, {9u}, {6u})});
            if (with_mme) p.groups.push_back({mme_launch(id++, {4u, 5u}, {})});
            p.groups.push_back({with_sub(tpc_launch(id++, {4u, 5u, 6u}, {}), false, true)});
            p.sum_after = true;
            p.sum_point = point;
            pieces.push_back(std::move(p));
        }
    }
    sc::StepListPiece tail{};
    tail.groups.push_back({with_sub(tpc_launch(id++, {}, {9u}), true, false)});
    if (with_mme) tail.groups.push_back({mme_launch(id++, {9u}, {})});
    pieces.push_back(std::move(tail));
    return pieces;
}

std::vector<ge::ChainOpSpec> flat_launches(const std::vector<sc::StepListPiece>& pieces) {
    std::vector<ge::ChainOpSpec> out;
    for (const auto& p : pieces)
        for (const auto& g : p.groups)
            for (const auto& s : g) out.push_back(s.op);
    return out;
}

bool is_sum(const ge::ChainOpSpec& op) { return op.kind == ge::ChainOpKind::kRoceInChainAr; }
bool is_reduce(const ge::ChainOpSpec& op) {
    return op.engine_group == ge::kScalGroupTpc && op.kind == ge::ChainOpKind::kNormal &&
           op.tpc.kernel_text_hbm_va == kHbm;
}

uint32_t slot_bit(const ge::ChainOpSpec& op) {
    return op.engine_group == ge::kScalGroupMme ? sc::mme_sob_bit(op.signal_sob_slot)
                                                : sc::tpc_sob_bit(op.signal_sob_slot);
}

std::vector<ge::ChainOpSpec> all_ops(const std::vector<sc::StepListChain>& chains) {
    std::vector<ge::ChainOpSpec> out;
    for (const auto& c : chains) out.insert(out.end(), c.ops.begin(), c.ops.end());
    return out;
}

void check_launches_kept(const std::vector<sc::StepListPiece>& pieces, const std::vector<sc::StepListChain>& chains,
                         const std::string& n) {
    const auto in = flat_launches(pieces);
    std::vector<ge::ChainOpSpec> out;
    uint32_t                     launches = 0u;
    for (const auto& c : chains) launches += c.launches;
    for (const auto& op : all_ops(chains))
        if (!is_sum(op) && !is_reduce(op)) out.push_back(op);
    check(out.size() == in.size() && launches == in.size(), n + ": every launch once");
    bool same = out.size() == in.size();
    for (size_t i = 0u; same && i < in.size(); ++i) same = sc::launch_equal(in[i], out[i]);
    check(same, n + ": launches in order with the same parameters");
    check(!sc::launch_equal(tpc_launch(1u, {}, {}).op, tpc_launch(2u, {}, {}).op) &&
              !sc::launch_equal(mme_launch(1u, {}, {}).op, mme_launch(2u, {}, {}).op),
          n + ": launch_equal tells launches apart");
}

void check_barrier_waits(const sc::StepListChain& ch, const sc::SumChainPlan& plan, const std::string& n) {
    const uint32_t done_bit = plan.sobs.bit(plan.sobs.done);
    bool explicit_all = true, after_sum_ok = true, sums_wait_all = true, masks_ok = true, no_barrier = true;
    bool prev_reduce = false;
    uint32_t signalled = 0u;
    for (size_t i = 0u; i < ch.ops.size(); ++i) {
        const auto& op = ch.ops[i];
        explicit_all &= (op.flags & ge::kChainOpExplicitSobSlots) != 0u;
        no_barrier &= op.wait_before == ge::ChainBarrierMode::kNone;
        if (is_sum(op)) {
            sums_wait_all &= (op.wait_sob_mask & signalled) == signalled && i + 1u < ch.ops.size() &&
                             is_reduce(ch.ops[i + 1u]);
            continue;
        }
        if (is_reduce(op)) { prev_reduce = true; continue; }
        const bool sibling = (op.flags & ge::kChainOpSameGroupAsPrev) != 0u;
        if (prev_reduce && !sibling) after_sum_ok &= op.wait_sob_mask == done_bit;
        if (!prev_reduce && !sibling && i > 0u) masks_ok &= op.wait_sob_mask == signalled && signalled != 0u;
        if (i == 0u) masks_ok &= op.wait_sob_mask == 0u;
        signalled |= slot_bit(op);
        if (!sibling) prev_reduce = false;
    }
    check(explicit_all && no_barrier, n + ": every op in explicit SOB slots, no barrier mode");
    check(masks_ok, n + ": a group waits on every slot signalled before it, the first on nothing");
    check(after_sum_ok, n + ": the first group after a sum waits on the done slot only");
    check(sums_wait_all, n + ": every sum waits on all launches before it, reduce after it");
}

void check_sum_indexes(const std::vector<sc::StepListChain>& chains, uint32_t want_total, const std::string& n) {
    uint32_t total = 0u;
    bool     ok    = true;
    for (const auto& c : chains) {
        uint32_t k = 0u;
        for (const auto& op : c.ops)
            if (is_sum(op)) ok &= op.roce_inchain_ar != nullptr && op.roce_inchain_ar->ar_index == k++;
        ok &= k == c.sums && c.ar_src_vas.size() == k && c.ar_dst_vas.size() == k;
        total += k;
    }
    check(ok, n + ": sums indexed 0.. in each chain, buffers listed");
    check(total == want_total, n + ": " + std::to_string(want_total) + " sums, got " + std::to_string(total));
}

// Dependency order on the two layer list: by launch position (k-th launch of the flat list).
void check_dep_waits(const std::vector<sc::StepListPiece>& pieces, const sc::StepListChain& ch,
                     const sc::SumChainPlan& plan, bool with_mme, const std::string& n) {
    const uint32_t done_bit = plan.sobs.bit(plan.sobs.done);
    std::vector<const ge::ChainOpSpec*> launches;
    std::vector<const ge::ChainOpSpec*> sums;
    for (const auto& op : ch.ops) {
        if (is_sum(op)) sums.push_back(&op);
        else if (!is_reduce(op)) launches.push_back(&op);
    }
    if (launches.size() != flat_launches(pieces).size() || sums.size() != 4u) {
        check(false, n + ": dependency order keeps launches and sums");
        return;
    }
    const uint32_t per = with_mme ? 8u : 5u;  // launches a piece
    bool first_after_sum = true, independent = true, sum_waits = true, reads_wait = true;
    for (uint32_t pc = 1u; pc < 4u; ++pc) {
        first_after_sum &= (launches[pc * per]->wait_sob_mask & done_bit) != 0u;  // reads the sum buffer
        const uint32_t indep = pc * per + (with_mme ? 2u : 3u);                    // reads 7 or 9, written by none
        if (with_mme) independent &= launches[indep]->wait_sob_mask == 0u || (launches[indep]->wait_sob_mask & done_bit) == 0u;
        else independent &= (launches[indep]->wait_sob_mask & done_bit) == 0u;
    }
    for (uint32_t s = 0u; s < 4u; ++s) {
        const auto* writer = launches[s * per + per - 1u];  // writes the sum buffer
        sum_waits &= (sums[s]->wait_sob_mask & slot_bit(*writer)) != 0u;
    }
    const auto* reader = launches[per - 1u];                // reads 4, 5, 6 written by launches 2..4 (or 3..5)
    const uint32_t w0 = with_mme ? 3u : 1u;
    for (uint32_t k = w0; k < w0 + 3u; ++k) reads_wait &= (reader->wait_sob_mask & slot_bit(*launches[k])) != 0u;
    check(launches[0]->wait_sob_mask == 0u, n + ": the first launch waits on nothing");
    check(first_after_sum, n + ": a launch that reads the sum buffer waits on the done slot");
    check(independent, n + ": a launch that reads nothing written before does not wait on the sum");
    check(sum_waits, n + ": a sum waits on the launch that writes its buffer");
    check(reads_wait, n + ": a launch waits on every earlier writer of what it reads");
}

void check_unknown_waits_all(uint32_t cards) {
    auto pieces = two_layers(false);
    pieces[1].groups[1][2].known = false;  // one launch of piece 1 with an unknown footprint
    sc::StepListOptions o{};
    o.order = sc::StepListOrder::kDeps;
    std::vector<sc::StepListChain> chains;
    const bool ok = sc::build_step_list_chains(pieces, make_plan(cards), make_card(cards, 0u), o, chains, nullptr);
    if (!ok || chains.size() != 1u) {
        check(false, "unknown footprint: builds");
        return;
    }
    std::vector<const ge::ChainOpSpec*> launches;
    for (const auto& op : chains[0].ops)
        if (!is_sum(op) && !is_reduce(op)) launches.push_back(&op);
    const auto* unk  = launches[5u + 3u];
    const auto* next = launches[5u + 4u];
    uint32_t    before = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) before |= slot_bit(*launches[k]);
    check((unk->wait_sob_mask & before) == before, "unknown footprint: waits on every earlier launch");
    check((next->wait_sob_mask & slot_bit(*unk)) != 0u, "unknown footprint: every later launch waits on it");
}

void compile_and_scan(const sc::StepListChain& ch, uint32_t cards, const std::string& n) {
    ge::CompiledChainImages img{};
    ge::ChainBuildOptions   opts{};
    opts.in_chain_sob_reset = true;
    std::string err;
    const bool  comp = ge::compile_chain_images(ch.ops, sm1_sync(), opts, img, &err);
    check(comp, n + ": compiles (" + err + ")");
    if (!comp) return;
    check(img.roce_inchain_ar_bindings.size() == ch.sums, n + ": one in chain binding a sum");
    std::vector<sc::SumChainVaSite> sites;
    const bool scanned = sc::scan_sum_chain_sites(img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks, kNumTpc,
                                                  cards, sites, &err);
    size_t reduce_sites = 0u;
    for (const auto& s : sites) reduce_sites += (s.kind == sc::SumChainPatchKind::kArReduce) ? 1u : 0u;
    check(scanned && reduce_sites >= ch.sums * (cards - 1u), n + ": every peer's reduce slot is a site");
}

void check_cards(uint32_t cards) {
    for (const uint32_t rank : {0u, cards - 1u}) {
        const auto plan = make_plan(cards);
        const auto card = make_card(cards, rank);
        for (const bool mme : {false, true}) {
            for (const auto order : {sc::StepListOrder::kBarrier, sc::StepListOrder::kDeps}) {
                const bool        deps = order == sc::StepListOrder::kDeps;
                const std::string n = std::to_string(cards) + " cards rank " + std::to_string(rank) +
                                      (mme ? " mme" : " tpc") + (deps ? " deps" : " barrier");
                const auto        pieces = two_layers(mme);
                sc::StepListOptions o{};
                o.order = order;
                std::vector<sc::StepListChain> chains;
                std::string                    err;
                const bool ok = sc::build_step_list_chains(pieces, plan, card, o, chains, &err);
                check(ok && chains.size() == 1u, n + ": builds one chain (" + err + ")");
                if (!ok || chains.size() != 1u) continue;
                check_launches_kept(pieces, chains, n);
                check_sum_indexes(chains, 4u, n);
                if (deps) check_dep_waits(pieces, chains[0], plan, mme, n);
                else check_barrier_waits(chains[0], plan, n);
                if (!mme) compile_and_scan(chains[0], cards, n);
            }
        }
    }
    check_unknown_waits_all(cards);
}

// 80 rows of 2048: 320 KiB a sum = 5 parts of 64 KiB; four sums = 20 parts; cap 8 a chain = 3 chains.
void check_split(uint32_t cards) {
    const std::string n    = "split " + std::to_string(cards) + " cards";
    const auto        plan = make_plan(cards, 80u * 2048u);
    for (const auto order : {sc::StepListOrder::kBarrier, sc::StepListOrder::kDeps}) {
        const auto          pieces = two_layers(true);
        sc::StepListOptions o{};
        o.order          = order;
        o.sums_per_chain = 8u;
        std::vector<sc::StepListChain> chains;
        std::string                    err;
        const bool ok = sc::build_step_list_chains(pieces, plan, make_card(cards, 0u), o, chains, &err);
        check(ok && chains.size() == 3u, n + ": 20 parts in chains of at most 8 (" + err + ")");
        if (!ok) continue;
        check_launches_kept(pieces, chains, n);
        check_sum_indexes(chains, 20u, n);
        bool parts_ok = true;
        for (const auto& c : chains) {
            parts_ok &= c.sum_elems == 16u * 2048u && c.sums <= 8u;
            for (size_t k = 0u; k < c.ar_src_vas.size(); ++k) {
                const uint64_t off = c.ar_src_vas[k] - kSubOut;
                parts_ok &= off % (16u * 2048u * 2u) == 0u && off < 80u * 2048u * 2u && c.ar_dst_vas[k] == c.ar_src_vas[k];
            }
        }
        check(parts_ok, n + ": parts of 16 rows at their own offsets, at most 8 sums a chain");
        if (order == sc::StepListOrder::kBarrier) {
            const auto tpc_only = two_layers(false);
            std::vector<sc::StepListChain> tc;
            if (sc::build_step_list_chains(tpc_only, plan, make_card(cards, 0u), o, tc, &err))
                for (const auto& c : tc) compile_and_scan(c, cards, n);
        }
    }
    auto odd = make_plan(cards, 17u * 2048u + 64u);  // no part size at 128 values divides it
    std::vector<sc::StepListChain> chains;
    std::string                    err;
    check(!sc::build_step_list_chains(two_layers(false), odd, make_card(cards, 0u), sc::StepListOptions{}, chains, &err) &&
              err.find("split") != std::string::npos,
          n + ": refuses a sum that cannot split into equal parts and says so");
}

// Signal slots are counters: a wait passes when its slot reaches the count compiled before it. In dependency order the
// slots rotate, so a later launch independent of an earlier one on the same slot could finish first and satisfy a
// waiter of the earlier one. Every launch and every sum that signals a slot already signalled in its chain must wait
// for that slot's earlier signals. Case: 20 independent TPC launches (13 slots), an MME launch reading the first
// one's output, then split sums.
void check_slot_reuse(uint32_t cards) {
    const std::string   n    = "slot reuse " + std::to_string(cards) + " cards";
    const auto          plan = make_plan(cards, 80u * 2048u);
    sc::StepListPiece   p{};
    std::vector<sc::StepListOp> g;
    for (uint32_t i = 0u; i < 20u; ++i) g.push_back(tpc_launch(i, {}, {10u + i}));
    p.groups.push_back(std::move(g));
    p.groups.push_back({mme_launch(30u, {10u}, {40u})});
    p.groups.push_back({with_sub(tpc_launch(31u, {}, {}), false, true)});
    p.sum_after = true;
    sc::StepListPiece tail{};
    tail.groups.push_back({with_sub(tpc_launch(32u, {}, {41u}), true, false)});
    sc::StepListOptions o{};
    o.order = sc::StepListOrder::kDeps;
    std::vector<sc::StepListChain> chains;
    std::string                    err;
    const bool ok = sc::build_step_list_chains({p, tail}, plan, make_card(cards, 0u), o, chains, &err);
    check(ok, n + ": builds (" + err + ")");
    if (!ok) return;
    const uint32_t done = plan.sobs.bit(plan.sobs.done);
    bool           launches_ok = true, sums_ok = true, reused = false;
    for (const auto& c : chains) {
        uint32_t seen = 0u, sums = 0u;
        for (const auto& op : c.ops) {
            if (is_sum(op)) {
                sums_ok &= sums == 0u || (op.wait_sob_mask & done) != 0u;
                ++sums;
                continue;
            }
            if (is_reduce(op)) continue;
            const uint32_t bit = slot_bit(op);
            if ((seen & bit) != 0u) {
                reused = true;
                launches_ok &= (op.wait_sob_mask & bit) != 0u;
            }
            seen |= bit;
        }
    }
    check(reused, n + ": the case reuses a slot");
    check(launches_ok, n + ": a launch on a reused slot waits for that slot's earlier signals");
    check(sums_ok, n + ": each later sum part waits for the earlier part's done signal");
}

void check_refusals() {
    const auto          pieces = two_layers(true);
    sc::StepListOptions o{};
    std::vector<sc::StepListChain> ch;
    for (const uint32_t cards : {1u, 3u}) {
        auto plan       = make_plan(4u);
        plan.world_size = cards;
        check(!sc::build_step_list_chains(pieces, plan, make_card(4u, 0u), o, ch, nullptr),
              "refuses sums on " + std::to_string(cards) + " cards");
    }
    check(!sc::build_step_list_chains(pieces, make_plan(4u), make_card(2u, 0u), o, ch, nullptr),
          "refuses a card count other than the plan's");
    for (const int32_t clash : {13, 14, 15, 16, -1}) {
        sc::StepListOptions c{};
        c.slots = sc::StepListSlots{clash, 0};
        check(!sc::build_step_list_chains(pieces, make_plan(4u), make_card(4u, 0u), c, ch, nullptr),
              "refuses TPC slot " + std::to_string(clash));
    }
    sc::StepListOptions m{};
    m.slots = sc::StepListSlots{0, 8};
    check(!sc::build_step_list_chains(pieces, make_plan(4u), make_card(4u, 0u), m, ch, nullptr), "refuses MME slot 8");
    auto empty = pieces;
    empty[1].groups.push_back({});
    check(!sc::build_step_list_chains(empty, make_plan(4u), make_card(4u, 0u), o, ch, nullptr), "refuses an empty group");
    auto foreign = pieces;
    foreign[0].groups[0][0].op.kind = ge::ChainOpKind::kRoceInChainAr;
    check(!sc::build_step_list_chains(foreign, make_plan(4u), make_card(4u, 0u), o, ch, nullptr),
          "refuses a launch that is not a plain TPC or MME op");
    auto plan          = make_plan(4u);
    plan.sums_per_step = 3u;
    check(!sc::build_step_list_chains(pieces, plan, make_card(4u, 0u), o, ch, nullptr), "refuses more sums than the plan");
    auto point         = pieces;
    point[0].sum_point = 2u;
    check(!sc::build_step_list_chains(point, make_plan(4u), make_card(4u, 0u), o, ch, nullptr), "refuses sum point 2");
}

void check_one_card() {
    auto pieces = two_layers(true);
    for (auto& p : pieces) p.sum_after = false;
    for (const auto order : {sc::StepListOrder::kBarrier, sc::StepListOrder::kDeps}) {
        sc::StepListOptions o{};
        o.order = order;
        std::vector<sc::StepListChain> ch;
        std::string                    err;
        const bool ok = sc::build_step_list_chains(pieces, sc::SumChainPlan{}, sc::SumChainCard{}, o, ch, &err);
        check(ok && ch.size() == 1u && ch[0].sums == 0u, "one card, no sums: builds without a plan (" + err + ")");
        if (ok) check_launches_kept(pieces, ch, "one card");
    }
}

}  // namespace

// level_groups: a layer's front as the graph lists it. One launch reads the bytes of `r` and writes those of `w` (letters);
// an empty pair is unknown. The result as one word a level, launches by their place in the list.
std::string levels_of(const std::vector<std::pair<std::string, std::string>>& list) {
    std::vector<std::vector<sc::StepListOp>> groups;
    const auto ranges = [](const std::string& names) {
        std::vector<sc::StepListRange> out;
        for (const char c : names) out.push_back({kHbm + 256u * uint64_t(c), kHbm + 256u * uint64_t(c) + 256u});
        return out;
    };
    for (size_t i = 0u; i < list.size(); ++i) {
        sc::StepListOp op;
        op.op.mme_addr_a = i;
        op.reads = ranges(list[i].first), op.writes = ranges(list[i].second);
        op.known = !op.reads.empty() || !op.writes.empty();
        groups.push_back({op});
    }
    sc::level_groups(groups);
    std::string out;
    for (const auto& g : groups) {
        out += out.empty() ? "" : " ";
        for (const auto& op : g) out += static_cast<char>('0' + op.op.mme_addr_a);
    }
    return out;
}

void check_levels() {
    // quant, two products with their scales, a norm in place, a write of the second one's rows
    check(levels_of({{"x", "a"}, {"a", "p"}, {"p", "q"}, {"a", "r"}, {"r", "k"}, {"q", "q"}, {"k", "K"}}) == "0 13 24 56", "levels: side by side");
    check(levels_of({{"x", "a"}, {"a", "b"}, {"y", "a"}}) == "0 1 2", "levels: a buffer used again waits for its reader");
    check(levels_of({{"x", "a"}, {"y", "a"}}) == "0 1", "levels: two writes keep their order");
    check(levels_of({{"x", "a"}, {"", ""}, {"y", "b"}, {"z", "c"}}) == "0 1 23", "levels: an unknown launch parts the list");
    check(levels_of({{"x", "a"}, {"y", "b"}, {"", ""}, {"", ""}}) == "01 2 3", "levels: unknown launches stay one by one");
}

int main() {
    check_levels();
    for (const uint32_t cards : {2u, 4u, 8u}) {
        check_cards(cards);
        check_split(cards);
        check_slot_reuse(cards);
    }
    check_refusals();
    check_one_card();
    std::printf("core_step_list: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
