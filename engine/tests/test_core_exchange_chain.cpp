// CTest test_core_exchange_chain: the exchange plan of every rank of the six layouts, emitted as chain ops and
// compiled by the launch layer's own compile_chain_images on the CPU. Checks the exact packets (each doorbell's two
// writes, MON_ARM value, FENCE, SOB reset), their order against the fences, the SOB slots between the in-chain ops
// and the reduce, the reduce's rank order, and that one card emits nothing; FP32 on the wire through the rank order
// FP32 sum kernel (banz_fp32_sumw_ordered) at every rank of every layout, and its refusals; an output over the
// input without the own sends' wait and a width other than the plan's refused. No card.
#include "banz/core/exchange_chain.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using banz::core::CardLayout;
using banz::core::ExchangeAlgo;
using banz::core::ExchangeChain;
using banz::core::ExchangeChainBinding;
using banz::core::ExchangeEndpoint;
using banz::core::ExchangeGroup;
using banz::core::ExchangePlan;
using banz::core::ExchangeRequest;
using banz::core::LayoutKey;
using ge::kQmanFence;
using ge::QmanPacketFence;
using ge::QmanPacketMsgLong;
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

constexpr uint64_t kHbm   = 0x1001000100000000ull;
constexpr uint16_t kRxSob = 2097u;  // same 2048 group as the chain's compute SOBs, disjoint from them

ge::ChainSyncConfig sm1_sync() {
    ge::ChainSyncConfig cfg{};
    cfg.num_tpc      = 24u;
    cfg.num_mme      = 2u;
    cfg.sm_index     = 1u;
    cfg.sm_base_addr = icr::kG2Dcore0SmObjsBase + icr::kG2DcoreStride;
    for (uint32_t k = 0u; k < 16u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2536u + 8u + k);
    for (uint32_t k = 0u; k < 8u; ++k) cfg.mme_sobs[k] = static_cast<uint16_t>(2536u + k);
    for (uint32_t i = 0u; i < 24u; ++i) cfg.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) cfg.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return cfg;
}

// Endpoints link by link, then peer by peer (the order the card lists them), each on its own UMR page.
ExchangeChainBinding make_binding(const ExchangePlan& p) {
    ExchangeChainBinding b{};
    for (uint32_t s = 0u; s < banz::core::kExchangeBanks * banz::core::kExchangePhases; ++s) {
        b.rx_sob_by_signal.push_back(static_cast<uint16_t>(kRxSob + s));
    }
    uint32_t idx = 0u;
    for (uint32_t link = 0u; link < banz::kG2LinksPerPeer; ++link) {
        for (uint32_t peer = 0u; peer < p.ways; ++peer) {
            if (peer == p.group_rank) continue;
            const uint64_t db = icr::kG2Nic0Umr0Doorbell0Base + (idx / 15u) * icr::kG2NicMacroCfgStride +
                                (idx % 15u) * icr::kG2NicUmrPageStride;
            b.endpoints.push_back({peer, link, db, (idx << 24u) | (1000u + idx)});
            ++idx;
        }
    }
    b.reduce.text_va   = kHbm;
    b.reduce.code_hash = 0x1234u;
    b.input_va         = kHbm + 0x01000000ull;
    b.output_va        = kHbm + 0x02000000ull;
    for (uint32_t r = 0u; r < p.ways; ++r) b.slot_va.push_back(kHbm + 0x03000000ull + r * 0x00100000ull);
    b.producer_wait_mask = 1u << 15u;
    b.prev               = banz::core::ExchangePrev::kNone;
    return b;
}

QmanPacketMsgLong msg_at(const std::vector<uint8_t>& img, uint32_t off) {
    QmanPacketMsgLong m{};
    std::memcpy(&m, img.data() + off, sizeof(m));
    return m;
}

// Doorbells of `phase` must be the binding's endpoints in order, filtered to used peers and links.
std::vector<ExchangeEndpoint> expected_doorbells(const ExchangePlan& p, const ExchangeChainBinding& b) {
    std::vector<ExchangeEndpoint> out;
    for (const ExchangeEndpoint& ep : b.endpoints) {
        if (ep.link < p.links) out.push_back(ep);
    }
    return out;
}

void check_packets(const ge::CompiledChainImages& img, const ge::CompiledRoceInChainArBinding& cb,
                   const std::vector<ExchangeEndpoint>& want, uint16_t sob, const std::string& tag) {
    check(cb.num_doorbells == want.size() && cb.wait_target == want.size() && cb.initial_rx_sob_id == sob,
          tag + ": doorbell count, wait target, SOB");
    uint32_t last = 0u;
    for (uint32_t i = 0u; i < cb.num_doorbells && i < want.size(); ++i) {
        const QmanPacketMsgLong d0 = msg_at(img.tpc_img, cb.dw0_value_offsets[i]);
        const QmanPacketMsgLong d1 = msg_at(img.tpc_img, cb.dw0_value_offsets[i] + 16u);
        check(d0.addr == want[i].db_fifo_lbw64 && (d0.value >> 16u) == (ge::RoceInChainArOpSpec::kDefaultDw0Sentinel >> 16u),
              tag + ": doorbell dw0 write");
        check(d1.addr == want[i].db_fifo_lbw64 + 4u && d1.value == want[i].dw1, tag + ": doorbell dw1 write");
        check(cb.dw0_value_offsets[i] > last, tag + ": doorbells in ring order");
        last = cb.dw0_value_offsets[i];
    }
    const QmanPacketMsgLong arm = msg_at(img.tpc_img, cb.mon_arm_value_offset);
    QmanPacketFence         fence{};
    std::memcpy(&fence, img.tpc_img.data() + cb.mon_arm_value_offset + 16u, sizeof(fence));
    check(arm.value == ge::make_g2_mon_arm(sob, static_cast<uint16_t>(want.size()), false), tag + ": MON_ARM value");
    check(fence.opcode == kQmanFence && fence.target_val == 1u, tag + ": FENCE after MON_ARM");
    check(last < cb.mon_arm_value_offset && cb.mon_arm_value_offset < cb.sob_reset_addr_offset,
          tag + ": doorbells, then wait, then SOB reset");
    const QmanPacketMsgLong rst = msg_at(img.tpc_img, cb.sob_reset_addr_offset - 8u);
    check(rst.value == 0u, tag + ": SOB reset writes 0");
}

void check_ops(const ExchangePlan& p, const ExchangeChain& c, const ExchangeChainBinding& b, const std::string& tag) {
    const bool sg = p.algo == ExchangeAlgo::kScatterGather;
    check(c.ops.size() == (sg ? 3u : 2u), tag + ": op count");
    if (c.ops.size() < 2u) return;
    check(c.ops[0].kind == ge::ChainOpKind::kRoceInChainAr && c.ops[0].wait_sob_mask == b.producer_wait_mask,
          tag + ": first doorbells of a stream wait for the producer only");
    check(c.ops[1].kind == ge::ChainOpKind::kNormal && c.ops[1].wait_sob_mask == (1u << b.ar_sob_slot),
          tag + ": reduce waits for the landed writes");
    const std::vector<uint32_t>& srfs = c.ops[1].tpc.srfs;
    const bool bf16 = srfs.size() == 3u && srfs[0] == p.ways, fp32 = srfs.size() == 2u && srfs[1] == p.ways;
    check(bf16 || fp32, tag + ": reduce over the group");
    check(c.ops[1].signal_sob_slot == (sg ? b.reduce_sob_slot : b.done_sob_slot), tag + ": reduce signal");
    if (!sg) return;
    check(c.ops[2].wait_sob_mask == (1u << b.reduce_sob_slot) && c.ops[2].signal_sob_slot == b.done_sob_slot,
          tag + ": gather waits for the reduce");
}

constexpr uint64_t kSumwText = kHbm + 0x00800000ull;

uint64_t tensor_va(const ge::BlockTpcTensor& t) {
    return (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low;
}

// The FP32 reduce op: banz_fp32_sumw_ordered over the group (tensors r0..r7 then out, SRFs n and w), each rank's
// part at the same 4 byte element offset (own part from the input, peers from their slot), every rank in order.
void check_fp32_reduce(const ExchangePlan& p, const ge::ChainOpSpec& op, const ExchangeChainBinding& b,
                       const std::string& tag) {
    const ge::TpcLaunchParams& tp = op.tpc;
    check(tp.kernel_text_hbm_va == kSumwText && tp.srfs.size() == 2u && tp.tensors.size() == 9u,
          tag + ": the FP32 sum kernel, two SRFs, nine tensors");
    if (tp.srfs.size() != 2u || tp.tensors.size() != 9u) return;
    check(tp.srfs[1] == p.ways, tag + ": summed over the group");
    const uint64_t off = tensor_va(tp.tensors[8]) - b.output_va;
    check(off % 4u == 0u && tensor_va(tp.tensors[p.group_rank]) == b.input_va + off, tag + ": own part at its offset");
    bool ranks = true;
    for (uint32_t r = 0u; r < p.ways; ++r) {
        const uint64_t want = r == p.group_rank ? b.input_va + off : b.slot_va[r];
        ranks = ranks && tensor_va(tp.tensors[r]) == want && tp.tensors[r].dim_0_size == tp.srfs[0];
    }
    check(ranks && tp.tensors[8].dim_0_size == tp.srfs[0], tag + ": ranks in order, n elements each");
    check(tp.grid_size[0] == (tp.srfs[0] + 63u) / 64u, tag + ": one member a 64 element tile");
}

void check_rank_fp32(LayoutKey key, uint32_t rank, uint64_t numel) {
    const std::string tag = "FP32 " + banz::core::layout_name(key) + " r" + std::to_string(rank) + " " + std::to_string(numel);
    CardLayout        l{};
    banz::core::make_layout(key, rank, l, nullptr);
    ExchangeRequest req{};
    req.numel               = numel;
    req.elem_bytes          = 4u;
    req.group               = key.kind == banz::core::LayoutKind::kExpert ? ExchangeGroup::kExpert : ExchangeGroup::kTensor;
    req.wire.links_per_peer = banz::core::chain_links_per_peer(key.world);
    ExchangePlan p{};
    std::string  err;
    check(banz::core::make_exchange_plan(l, req, p, &err), tag + ": plan (" + err + ")");
    ExchangeChainBinding b = make_binding(p);
    b.reduce_fp32          = {kSumwText, 0x5678u};
    ExchangeChain c;
    const bool    ok = banz::core::emit_exchange_chain(p, 4u, b, c, &err);
    check(ok, tag + ": emit (" + err + ")");
    if (!ok || p.algo == ExchangeAlgo::kNone) return;
    check_ops(p, c, b, tag);
    check_fp32_reduce(p, c.ops[1], b, tag);
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = true;
    ge::CompiledChainImages img{};
    check(ge::compile_chain_images(c.ops, sm1_sync(), opts, img, &err), tag + ": compiles (" + err + ")");
}

// FP32 on the wire needs its own switch (BANZ_CORE_EXCHANGE_FP32=1) and the FP32 sum kernel; other widths refused.
// A plan of `p`'s layout and size with FP32 on the wire.
ExchangePlan fp32_plan_like(uint32_t world) {
    CardLayout l{};
    banz::core::make_layout({banz::core::LayoutKind::kTensor, world}, 1u, l, nullptr);
    ExchangeRequest req{};
    req.numel      = 30720u;
    req.elem_bytes = 4u;
    ExchangePlan p{};
    banz::core::make_exchange_plan(l, req, p, nullptr);
    return p;
}

// Review fixes: a sum written over its own input while the input may still be on the wire is refused unless the
// chain also waits for the own sends (tx_sync); a plan emitted with another element width than it was planned for
// is refused (it would read twice or half of what landed); FP32 only over 2 to 8 cards, named.
void check_safety_refusals(const ExchangePlan& p) {
    ExchangeChain c;
    ::setenv("BANZ_CORE_EXCHANGE_FP32", "1", 1);
    std::string   err;
    for (const uint64_t shift : {0ull, 64ull}) {
        ExchangeChainBinding b = make_binding(p);
        b.output_va            = b.input_va + shift;
        const bool in_place    = banz::core::emit_exchange_chain(p, 2u, b, c, &err);
        check(!in_place && err.find("overlaps the input") != std::string::npos,
              "output over the input without tx_sync refused (shift " + std::to_string(shift) + "): " + err);
        b.tx_sync          = true;
        const bool waited  = banz::core::emit_exchange_chain(p, 2u, b, c, &err);
        check(waited, "output over the input with tx_sync emits (shift " + std::to_string(shift) + "): " + err);
    }
    ExchangeChainBinding b = make_binding(p);
    b.reduce_fp32          = {kSumwText, 0x5678u};
    const bool wider       = banz::core::emit_exchange_chain(p, 4u, b, c, &err);
    check(!wider && err.find("planned for 2 byte") != std::string::npos, "BF16 plan emitted as FP32 refused: " + err);
    ExchangePlan f   = fp32_plan_like(4u);
    const bool narrow = banz::core::emit_exchange_chain(f, 2u, make_binding(f), c, &err);
    check(!narrow && err.find("planned for 4 byte") != std::string::npos, "FP32 plan emitted as BF16 refused: " + err);
    f.ways              = 9u;
    ExchangeChainBinding nine = make_binding(f);
    nine.reduce_fp32          = {kSumwText, 0x5678u};
    const bool big            = banz::core::emit_exchange_chain(f, 4u, nine, c, &err);
    check(!big && err.find("2 to 8 cards") != std::string::npos, "FP32 over 9 cards refused and named: " + err);
}

void check_fp32_refusals(const ExchangePlan& bf16_plan) {
    check_safety_refusals(bf16_plan);
    const ExchangePlan   p = fp32_plan_like(4u);
    ExchangeChainBinding b = make_binding(p);
    ExchangeChain        c;
    std::string          err;
    ::unsetenv("BANZ_CORE_EXCHANGE_FP32");
    b.reduce_fp32 = {kSumwText, 0x5678u};
    const bool off = banz::core::emit_exchange_chain(p, 4u, b, c, &err);
    check(!off && err.find("BANZ_CORE_EXCHANGE_FP32") != std::string::npos, "FP32 with its switch off refused: " + err);
    ::setenv("BANZ_CORE_EXCHANGE_FP32", "1", 1);
    b.reduce_fp32 = {};
    const bool bare = banz::core::emit_exchange_chain(p, 4u, b, c, &err);
    check(!bare && err.find("FP32 sum kernel") != std::string::npos, "FP32 without the FP32 sum kernel refused: " + err);
    const bool odd = banz::core::emit_exchange_chain(p, 3u, make_binding(p), c, &err);
    check(!odd, "3 byte elements refused");
}

// The next exchange in the same chain: its first doorbells wait on exactly the slot that the previous chain's last
// op signals, the done slot, which fires only after the previous reduce.
void check_hold(const ExchangePlan& p, const ExchangeChain& prev, ExchangeChainBinding b, const std::string& tag) {
    b.prev       = banz::core::ExchangePrev::kSameChain;
    b.prev_chain = &prev;
    ExchangeChain c;
    std::string   err;
    check(banz::core::emit_exchange_chain(p, 2u, b, c, &err), tag + ": emit after a previous exchange (" + err + ")");
    const uint32_t want = b.producer_wait_mask | (1u << b.done_sob_slot);
    check(!c.ops.empty() && c.ops[0].wait_sob_mask == want, tag + ": next doorbells wait on the previous done slot");
}

void check_rank(LayoutKey key, uint32_t rank, uint64_t numel) {
    const std::string tag = banz::core::layout_name(key) + " r" + std::to_string(rank) + " " + std::to_string(numel);
    CardLayout        l{};
    banz::core::make_layout(key, rank, l, nullptr);
    ExchangeRequest req{};
    req.numel                = numel;
    req.group                = key.kind == banz::core::LayoutKind::kExpert ? ExchangeGroup::kExpert : ExchangeGroup::kTensor;
    req.wire.links_per_peer  = banz::core::chain_links_per_peer(key.world);
    ExchangePlan p{};
    std::string  err;
    check(banz::core::make_exchange_plan(l, req, p, &err), tag + ": plan (" + err + ")");
    const ExchangeChainBinding b = make_binding(p);
    ExchangeChain              c;
    check(banz::core::emit_exchange_chain(p, 2u, b, c, &err), tag + ": emit (" + err + ")");
    if (p.algo == ExchangeAlgo::kNone) {
        check(c.ops.empty(), tag + ": one card emits nothing");
        return;
    }
    check_ops(p, c, b, tag);
    check_hold(p, c, b, tag);
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = true;
    ge::CompiledChainImages img{};
    check(ge::compile_chain_images(c.ops, sm1_sync(), opts, img, &err), tag + ": compiles (" + err + ")");
    check(img.roce_inchain_ar_bindings.size() == c.ar_specs.size(), tag + ": one in-chain op a phase");
    const std::vector<ExchangeEndpoint> want = expected_doorbells(p, b);
    for (size_t ph = 0u; ph < img.roce_inchain_ar_bindings.size(); ++ph) {
        const uint16_t sob = b.rx_sob_by_signal[banz::core::exchange_signal(p.bank, static_cast<uint32_t>(ph))];
        check_packets(img, img.roce_inchain_ar_bindings[ph], want, sob, tag + " phase " + std::to_string(ph));
    }
    if (img.roce_inchain_ar_bindings.size() == 2u) {
        check(img.roce_inchain_ar_bindings[0].sob_reset_addr_offset < img.roce_inchain_ar_bindings[1].dw0_value_offsets[0],
              tag + ": gather doorbells after the first wait");
    }
}

void check_earlier(const ExchangePlan& p);

// The hold cannot sit on a wrong slot: it is read from the previous chain, which must end behind its reduce.
void check_hold_refusals(const ExchangePlan& p) {
    ExchangeChainBinding b = make_binding(p);
    ExchangeChain        prev;
    ExchangeChain        c;
    std::string          err;
    banz::core::emit_exchange_chain(p, 2u, b, prev, &err);
    b.prev = banz::core::ExchangePrev::kSameChain;
    check(!banz::core::emit_exchange_chain(p, 2u, b, c, &err), "same chain without the previous chain refused");
    b.prev_chain                 = &prev;
    ge::ChainOpSpec stray = prev.ops.front();  // a last op that neither is the reduce nor waits on it
    stray.wait_sob_mask   = 1u << 15u;
    stray.signal_sob_slot = 3u;
    prev.ops.push_back(stray);
    check(!banz::core::emit_exchange_chain(p, 2u, b, c, &err), "previous chain not ending behind its reduce refused");
    prev.ops.pop_back();
    prev.ops.erase(prev.ops.begin() + 1);       // no reduce at all
    check(!banz::core::emit_exchange_chain(p, 2u, b, c, &err), "previous chain without a reduce refused");
    check_earlier(p);
}

// A PreparedChain as prepare would fill it from this compile.
ge::PreparedChain prepared_from(const ge::CompiledChainImages& img) {
    ge::PreparedChain ch{};
    ch.op_count           = img.op_count;
    ch.tpc_op_count       = img.tpc_op_count;
    ch.mme_op_count       = img.mme_op_count;
    ch.in_chain_sob_reset = img.in_chain_sob_reset;
    ch.used_sobs          = img.used_sobs;
    return ch;
}

ge::CompiledChainImages compiled(const ExchangePlan& p, bool reset) {
    ExchangeChain c;
    std::string   err;
    banz::core::emit_exchange_chain(p, 2u, make_binding(p), c, &err);
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = reset;
    ge::CompiledChainImages img{};
    ge::compile_chain_images(c.ops, sm1_sync(), opts, img, &err);
    return img;
}

bool emits_after(const ExchangePlan& p, const banz::core::ExchangeEarlierChain& rec, ExchangeChain& c) {
    ExchangeChainBinding b = make_binding(p);
    b.prev                 = banz::core::ExchangePrev::kEarlierChain;
    b.earlier              = &rec;
    b.done_sob             = sm1_sync().tpc_sobs[b.done_sob_slot];
    std::string err;
    return banz::core::emit_exchange_chain(p, 2u, b, c, &err);
}

// kEarlierChain holds only on a record read from a chain that completed with its tail waiting on the done SOB.
void check_earlier(const ExchangePlan& p) {
    using banz::core::earlier_chain_record;
    ExchangeChain                  c;
    const ge::PreparedChain        good = prepared_from(compiled(p, true));
    const ge::PreparedChain        no_reset = prepared_from(compiled(p, false));
    ge::PreparedChain              empty = good;
    empty.tpc_op_count = 0u;
    empty.mme_op_count = 0u;
    ge::PreparedChain other = good;
    other.used_sobs.clear();
    ExchangeChainBinding b = make_binding(p);
    b.prev                 = banz::core::ExchangePrev::kEarlierChain;
    std::string err;
    check(!banz::core::emit_exchange_chain(p, 2u, b, c, &err), "earlier chain without a record refused");
    check(!emits_after(p, earlier_chain_record(no_reset, true, false), c), "earlier chain built without the reset refused");
    check(!emits_after(p, earlier_chain_record(empty, true, false), c), "earlier chain without TPC or MME ops refused");
    check(!emits_after(p, earlier_chain_record(other, true, false), c), "earlier chain not touching the done SOB refused");
    check(!emits_after(p, earlier_chain_record(good, false, false), c), "earlier chain that failed or timed out refused");
    check(!emits_after(p, earlier_chain_record(good, true, true), c), "earlier chain on a poisoned card refused");
    check(emits_after(p, earlier_chain_record(good, true, false), c) && c.ops[0].wait_sob_mask == (1u << 15u),
          "earlier chain that completed: its tail is the hold");
}

// The proof behind kEarlierChain: with in_chain_sob_reset the compiled chain counts the done slot's SOB among the
// touched SOBs, and the tail waits for every touched SOB before the next chain (hw_direct_scal.cpp:7957).
void check_tail_holds(const ExchangePlan& p) {
    ExchangeChain c;
    std::string   err;
    banz::core::emit_exchange_chain(p, 2u, make_binding(p), c, &err);
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = true;
    ge::CompiledChainImages img{};
    const uint16_t done = sm1_sync().tpc_sobs[make_binding(p).done_sob_slot];
    check(ge::compile_chain_images(c.ops, sm1_sync(), opts, img, &err) &&
              std::find(img.used_sobs.begin(), img.used_sobs.end(), done) != img.used_sobs.end(),
          "the chain tail waits on the done SOB");
}

void check_refusals() {
    CardLayout l{};
    banz::core::make_layout({banz::core::LayoutKind::kTensor, 4u}, 1u, l, nullptr);
    ExchangeRequest req{};
    req.numel = 30720u;
    ExchangePlan p{};
    banz::core::make_exchange_plan(l, req, p, nullptr);
    ExchangeChainBinding b = make_binding(p);
    ExchangeChain        c;
    std::string          err;
    check_fp32_refusals(p);
    b.endpoints.pop_back();
    b.endpoints.erase(b.endpoints.begin());
    check(!banz::core::emit_exchange_chain(p, 2u, b, c, &err) && !err.empty(), "missing endpoint refused");
    b = make_binding(p);
    b.slot_va.resize(2u);
    check(!banz::core::emit_exchange_chain(p, 2u, b, c, &err), "missing slot refused");
    check_tail_holds(p);
    check_hold_refusals(p);
    check(banz::core::chain_links_per_peer(8u) == 1u && banz::core::chain_links_per_peer(4u) == 3u &&
              banz::core::chain_links_per_peer(2u) == 3u,
          "links a peer within the doorbell limit: TP8 1, TP4 3, TP2 3");
}

}  // namespace

int main() {
    check_refusals();
    ::setenv("BANZ_CORE_EXCHANGE_FP32", "1", 1);
    const uint64_t sizes[] = {2048u, 30720u, 245760u, 245760u + 391u, 1048576u};
    for (const LayoutKey key : banz::core::required_layouts()) {
        for (const uint64_t n : sizes) {
            for (uint32_t r = 0u; r < key.world; ++r) check_rank(key, r, n);
            for (uint32_t r = 0u; r < key.world; ++r) check_rank_fp32(key, r, n);
        }
    }
    std::printf("test_core_exchange_chain: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
