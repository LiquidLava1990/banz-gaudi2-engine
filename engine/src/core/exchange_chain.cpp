// Core exchange chain emitter: see banz/core/exchange_chain.hpp.
#include "banz/core/exchange_chain.hpp"

#include "banz/scal_packets.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace banz::core {
namespace {

using ::ge::RoceInChainArOpSpec;

constexpr uint32_t kMaxSumRanks = 8u;  // tensors r0..r7 of the FP32 sum kernel

bool refuse(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "exchange chain: " + why;
    return false;
}

std::vector<bool> peers_of_phase(const ExchangePlan& plan, uint32_t phase) {
    std::vector<bool> on(plan.ways, false);
    for (const ExchangeStep& s : plan.steps) {
        if (s.kind == ExchangeStepKind::kSend && s.phase == phase) on[s.peer] = true;
    }
    return on;
}

// The receive SOB of the phase's wait: the plan names the signal, the binding maps it to a SOB.
bool wait_sob(const ExchangePlan& plan, const ExchangeChainBinding& b, uint32_t phase, uint16_t& sob, std::string* err) {
    const auto it = std::find_if(plan.steps.begin(), plan.steps.end(), [phase](const ExchangeStep& s) {
        return s.kind == ExchangeStepKind::kWait && s.phase == phase;
    });
    if (it == plan.steps.end()) return refuse(err, "plan has no wait for a phase");
    if (it->signal >= b.rx_sob_by_signal.size()) return refuse(err, "no receive SOB for the plan's signal");
    sob = b.rx_sob_by_signal[it->signal];
    return true;
}

// The phase's doorbells in the binding's endpoint order: every endpoint to a peer this phase writes, on a used link.
bool make_ar_spec(const ExchangePlan& plan, const ExchangeChainBinding& b, uint32_t phase, RoceInChainArOpSpec& rs,
                  std::string* err) {
    const std::vector<bool> on   = peers_of_phase(plan, phase);
    const uint32_t          want = (plan.ways - 1u) * plan.links;
    if (want > RoceInChainArOpSpec::kMaxDoorbells) return refuse(err, "too many doorbells a phase; lower the links");
    rs               = RoceInChainArOpSpec{};
    rs.ar_index      = b.ar_index + phase;
    rs.sm_dcore      = b.sm_dcore;
    if (!wait_sob(plan, b, phase, rs.rx_sob_id, err)) return false;
    for (const ExchangeEndpoint& ep : b.endpoints) {
        if (ep.peer >= plan.ways || !on[ep.peer] || ep.link >= plan.links) continue;
        if (rs.num_doorbells == want) return refuse(err, "an endpoint is listed twice");
        rs.db_fifo_lbw64[rs.num_doorbells] = ep.db_fifo_lbw64;
        rs.db_dw1[rs.num_doorbells]        = ep.dw1;
        ++rs.num_doorbells;
    }
    if (rs.num_doorbells != want) return refuse(err, "an endpoint of a used peer and link is missing");
    rs.wait_target = static_cast<uint16_t>(b.tx_sync ? 2u * want : want);
    return true;
}

::ge::ChainOpSpec make_ar_op(const RoceInChainArOpSpec* rs, uint32_t wait_mask, uint8_t signal_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group    = ::ge::kScalGroupTpc;
    op.kind            = ::ge::ChainOpKind::kRoceInChainAr;
    op.wait_before     = ::ge::ChainBarrierMode::kNone;
    op.flags           = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask   = wait_mask;
    op.signal_after    = true;
    op.signal_sob_slot = signal_slot;
    op.roce_inchain_ar = rs;
    return op;
}

// Rank r's part of `step` on this card: own part from the input at the step's offset, peers from their slot.
uint64_t part_va(const ExchangePlan& plan, const ExchangeChainBinding& b, uint32_t r, uint64_t off) {
    return r == plan.group_rank ? b.input_va + off : b.slot_va[r];
}

// banz_fp32_sumw_ordered over the group: tensors r0..r7 (ranks past the group point at the own part and are never
// read), out; SRFs n and w; one member a 64 element tile, the tiles spread over the TPCs.
bool fp32_sum_params(const ExchangePlan& plan, const ExchangeStep& step, const ExchangeChainBinding& b, uint64_t off,
                     ::ge::TpcLaunchParams& tp, std::string* err) {
    constexpr uint64_t kTile = 64u, kMaxN = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - kTile;
    if (step.numel == 0u || step.numel > kMaxN) {
        return refuse(err, "the FP32 sum takes 1 to 2^31 - 65 elements (got " + std::to_string(step.numel) + ")");
    }
    const auto     n     = static_cast<uint32_t>(step.numel);
    const uint32_t tiles = static_cast<uint32_t>((step.numel + kTile - 1u) / kTile);
    const uint32_t tpcs  = std::clamp(b.reduce_fp32.num_tpc, 1u, banz::kG2DefaultTpcCores);
    tp                    = ::ge::TpcLaunchParams{};
    tp.kernel_text_hbm_va = b.reduce_fp32.text_va;
    tp.code_hash          = b.reduce_fp32.code_hash;
    tp.small_vlm          = b.reduce_fp32.small_vlm;
    tp.grid_size[0]       = tiles;
    tp.grid_size[1]       = 1u;
    tp.box_size[0]        = std::max<uint32_t>(1u, (tiles + tpcs - 1u) / tpcs);
    tp.box_size[1]        = 1u;
    for (uint32_t r = 0u; r < kMaxSumRanks; ++r) {
        const uint64_t va = part_va(plan, b, r < plan.ways ? r : plan.group_rank, off);
        tp.tensors.push_back(::ge::make_tpc_tensor_2d(va, ::ge::kTpcDtFp32, n, 1u, /*bypass_l0_cache=*/true));
    }
    tp.tensors.push_back(::ge::make_tpc_tensor_2d(b.output_va + off, ::ge::kTpcDtFp32, n, 1u, false));
    tp.srfs = {n, plan.ways};
    return true;
}

// banz_roce_reduce_bf16 over the group (the BF16 wire, as before the FP32 path).
bool bf16_reduce_params(const ExchangePlan& plan, const ExchangeStep& step, const ExchangeChainBinding& b, uint64_t off,
                        ::ge::TpcLaunchParams& tp, std::string* err) {
    banz::DeterministicReduceDesc desc{};
    desc.world_size = plan.ways;
    desc.local_rank = plan.group_rank;
    desc.numel      = step.numel;
    desc.elem_bytes = sizeof(uint16_t);
    desc.dst_hbm_va = b.output_va + off;
    desc.algorithm  = plan.algo == ExchangeAlgo::kScatterGather ? banz::DeterministicArAlgorithm::FullMeshScatterGather
                                                                : banz::DeterministicArAlgorithm::DirectFullMesh;
    for (uint32_t r = 0u; r < plan.ways; ++r) desc.slot_hbm_vas[r] = part_va(plan, b, r, off);
    if (!banz::build_roce_reduce_tpc_params(banz::RoceReduceKernelKind::BanzRoceReduceBf16, b.reduce.text_va,
                                            b.reduce.code_hash, desc, tp, 0u, b.reduce.num_tpc, err)) {
        return false;
    }
    tp.small_vlm = b.reduce.small_vlm;
    return true;
}

// The reduce of `step`: rank 0, 1, ... in order, in the wire's element width.
bool make_reduce_op(const ExchangePlan& plan, const ExchangeStep& step, const ExchangeChainBinding& b,
                    uint32_t elem_bytes, uint8_t signal_slot, ::ge::ChainOpSpec& op, std::string* err) {
    const uint64_t        off = step.elem_offset * elem_bytes;
    ::ge::TpcLaunchParams tp{};
    const bool fp32 = elem_bytes == sizeof(float);
    if (!(fp32 ? fp32_sum_params(plan, step, b, off, tp, err) : bf16_reduce_params(plan, step, b, off, tp, err))) {
        return false;
    }
    op                 = ::ge::ChainOpSpec{};
    op.engine_group    = ::ge::kScalGroupTpc;
    op.kind            = ::ge::ChainOpKind::kNormal;
    op.wait_before     = ::ge::ChainBarrierMode::kNone;
    op.flags           = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask   = 1u << b.ar_sob_slot;
    op.signal_after    = true;
    op.signal_sob_slot = signal_slot;
    op.tpc             = std::move(tp);
    return true;
}

// The element width the plan was made for: a send of the reduce's own part (phase 0 one hop, phase 1 scatter-gather)
// holds numel x width bytes. 0 when the plan has no such pair.
uint64_t plan_elem_bytes(const ExchangePlan& plan) {
    const uint32_t phase = plan.algo == ExchangeAlgo::kScatterGather ? 1u : 0u;
    const auto     red   = std::find_if(plan.steps.begin(), plan.steps.end(),
                                        [](const ExchangeStep& s) { return s.kind == ExchangeStepKind::kReduce; });
    const auto     send  = std::find_if(plan.steps.begin(), plan.steps.end(), [phase](const ExchangeStep& s) {
        return s.kind == ExchangeStepKind::kSend && s.phase == phase;
    });
    if (red == plan.steps.end() || send == plan.steps.end() || red->numel == 0u || send->bytes % red->numel != 0u) {
        return 0u;
    }
    return send->bytes / red->numel;
}

// Elements of the whole vector: the end of the last shard (scatter-gather) or of the reduce (one hop).
uint64_t plan_numel(const ExchangePlan& plan) {
    uint64_t n = 0u;
    for (const DeterministicArShard& s : plan.shards) n = std::max<uint64_t>(n, s.elem_offset + s.elem_count);
    for (const ExchangeStep& s : plan.steps) {
        if (s.kind == ExchangeStepKind::kReduce) n = std::max<uint64_t>(n, s.elem_offset + s.numel);
    }
    return n;
}

// FP32 needs its switch, its kernel and a group the kernel sums (2 to 8 cards).
bool check_fp32(const ExchangePlan& plan, const ExchangeChainBinding& b, std::string* err) {
    if (!core_exchange_fp32_on()) return refuse(err, "FP32 on the wire needs BANZ_CORE_EXCHANGE_FP32=1");
    if (b.reduce_fp32.text_va == 0u) return refuse(err, "FP32 on the wire needs the FP32 sum kernel (binding.reduce_fp32)");
    if (plan.ways < 2u || plan.ways > kMaxSumRanks || plan.group_rank >= plan.ways) {
        return refuse(err, "the FP32 sum runs over 2 to 8 cards (plan has " + std::to_string(plan.ways) + ", rank " +
                               std::to_string(plan.group_rank) + ")");
    }
    return true;
}

// The wire width matches the plan's, and a sum written over its own input waits for the own sends (tx_sync): the
// reduce waits only for the peers' writes, so without it the sum could overwrite input still being sent.
bool check_wire(const ExchangePlan& plan, uint32_t elem_bytes, const ExchangeChainBinding& b, std::string* err) {
    if (elem_bytes != sizeof(uint16_t) && elem_bytes != sizeof(float)) {
        return refuse(err, "elements of 2 (BF16) or 4 (FP32) bytes only");
    }
    const uint64_t planned = plan_elem_bytes(plan);
    if (planned != elem_bytes) {
        return refuse(err, "plan was planned for " + std::to_string(planned) + " byte elements, emitted with " +
                               std::to_string(elem_bytes));
    }
    if (elem_bytes == sizeof(float) && !check_fp32(plan, b, err)) return false;
    const uint64_t bytes   = plan_numel(plan) * elem_bytes;
    const bool     overlap = b.output_va < b.input_va + bytes && b.input_va < b.output_va + bytes;
    if (overlap && !b.tx_sync) {
        return refuse(err, "output overlaps the input while the input may still be on the wire; set tx_sync");
    }
    return true;
}

bool check_binding(const ExchangePlan& plan, uint32_t elem_bytes, const ExchangeChainBinding& b, std::string* err) {
    if (!check_wire(plan, elem_bytes, b, err)) return false;
    if (b.slot_va.size() < plan.ways || b.input_va == 0u || b.output_va == 0u) {
        return refuse(err, "input, output and one slot a group rank are needed");
    }
    const uint32_t slots[] = {b.ar_sob_slot, b.reduce_sob_slot, b.done_sob_slot};
    for (const uint32_t s : slots) {
        if (s >= 16u) return refuse(err, "SOB slots must be TPC slots 0 to 15");
    }
    return true;
}

// The slot the previous exchange's last op signals; that op must be its reduce or wait on its reduce.
bool prev_done_slot(const ExchangeChain& prev, uint8_t& slot, std::string* err) {
    const auto red = std::find_if(prev.ops.begin(), prev.ops.end(),
                                  [](const ::ge::ChainOpSpec& op) { return op.kind == ::ge::ChainOpKind::kNormal; });
    if (red == prev.ops.end()) return refuse(err, "previous chain has no reduce");
    const ::ge::ChainOpSpec& last   = prev.ops.back();
    const bool               behind = &last == &*red || (last.wait_sob_mask & (1u << red->signal_sob_slot)) != 0u;
    if (!last.signal_after || !behind) return refuse(err, "previous chain does not end behind its reduce");
    slot = last.signal_sob_slot;
    return true;
}

// The earlier chain's tail is a hold only if it was built to wait (reset inside, an engine op), waited on this
// binding's done SOB, and ran to its end (hw_direct_scal.cpp:7957).
bool earlier_holds(const ExchangeChainBinding& b, std::string* err) {
    const ExchangeEarlierChain* e = b.earlier;
    if (e == nullptr) return refuse(err, "an earlier chain needs its record (earlier_chain_record)");
    if (!e->tail_resets || e->engine_ops == 0u) return refuse(err, "the earlier chain's tail does not wait");
    if (std::find(e->used_sobs.begin(), e->used_sobs.end(), b.done_sob) == e->used_sobs.end()) {
        return refuse(err, "the earlier chain's tail does not wait on the done SOB");
    }
    return e->completed || refuse(err, "the earlier chain failed or timed out: its tail never ran");
}

// The plan's closing kFence as a wait of the first doorbells (see ExchangeChainBinding::prev).
bool hold_mask(const ExchangeChainBinding& b, uint32_t& hold, std::string* err) {
    hold = 0u;
    if (b.prev == ExchangePrev::kNone) return true;
    if (b.prev == ExchangePrev::kEarlierChain) {
        return earlier_holds(b, err);
    }
    if (b.prev_chain == nullptr) return refuse(err, "same chain needs the previous exchange's chain");
    uint8_t slot = 0u;
    if (!prev_done_slot(*b.prev_chain, slot, err)) return false;
    hold = 1u << slot;
    return true;
}

const ExchangeStep* find_reduce(const ExchangePlan& plan) {
    const auto it = std::find_if(plan.steps.begin(), plan.steps.end(),
                                 [](const ExchangeStep& s) { return s.kind == ExchangeStepKind::kReduce; });
    return it == plan.steps.end() ? nullptr : &*it;
}

}  // namespace

ExchangeEarlierChain earlier_chain_record(const ::ge::PreparedChain& chain, bool wait_ok, bool card_poisoned) {
    ExchangeEarlierChain e{};
    e.tail_resets = chain.in_chain_sob_reset;
    e.engine_ops  = chain.tpc_op_count + chain.mme_op_count;
    e.used_sobs   = chain.used_sobs;
    e.completed   = wait_ok && !card_poisoned;
    return e;
}

bool core_exchange_fp32_on() noexcept {
    const char* v = std::getenv("BANZ_CORE_EXCHANGE_FP32");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

uint32_t chain_links_per_peer(uint32_t ways) noexcept {
    if (ways <= 1u) return banz::kG2LinksPerPeer;
    return std::clamp<uint32_t>(RoceInChainArOpSpec::kMaxDoorbells / (ways - 1u), 1u, banz::kG2LinksPerPeer);
}

bool emit_exchange_chain(const ExchangePlan& plan, uint32_t elem_bytes, const ExchangeChainBinding& binding,
                         ExchangeChain& out, std::string* err) {
    out = ExchangeChain{};
    if (plan.algo == ExchangeAlgo::kNone) return true;
    if (!check_binding(plan, elem_bytes, binding, err)) return false;
    const bool     sg     = plan.algo == ExchangeAlgo::kScatterGather;
    const uint32_t phases = sg ? 2u : 1u;
    out.ar_specs.resize(phases);
    for (uint32_t ph = 0u; ph < phases; ++ph) {
        if (!make_ar_spec(plan, binding, ph, out.ar_specs[ph], err)) return false;
    }
    const ExchangeStep* red = find_reduce(plan);
    if (red == nullptr) return refuse(err, "plan has no reduce");
    ::ge::ChainOpSpec red_op{};
    const uint8_t     red_signal = sg ? binding.reduce_sob_slot : binding.done_sob_slot;
    if (!make_reduce_op(plan, *red, binding, elem_bytes, red_signal, red_op, err)) return false;
    uint32_t hold = 0u;
    if (!hold_mask(binding, hold, err)) return false;
    out.ops.push_back(make_ar_op(&out.ar_specs[0], binding.producer_wait_mask | hold, binding.ar_sob_slot));
    out.ops.push_back(std::move(red_op));
    if (sg) out.ops.push_back(make_ar_op(&out.ar_specs[1], 1u << binding.reduce_sob_slot, binding.done_sob_slot));
    return true;
}

// Probe-only entry. The ordinary BF16 binder has a different ten-tensor ABI.
bool emit_sram_exchange(const ExchangePlan& plan, const ExchangeChainBinding& b, uint32_t generation,
                        ExchangeChain& out, std::string* err) {
    const char* gate = std::getenv("BANZ_CORE_ROCE_INCHAIN_SRAM");
    if (!gate || std::strcmp(gate, "1") || plan.ways != 4 || plan.group_rank >= 4 ||
        generation >= 16 || plan.bank != generation % kExchangeBanks || !b.tx_sync ||
        !b.reduce.text_va || !check_binding(plan, 2, b, err))
        return refuse(err, "invalid SRAM exchange binding or gate");
    const auto* red = find_reduce(plan);
    if (!red || !red->numel || red->numel > (1u << 20) || red->numel % 128 || b.slot_va[0] % 256)
        return refuse(err, "expected aligned equal BF16 shards");
    const uint32_t n = static_cast<uint32_t>(red->numel);
    for (uint32_t r = 0; r < 4; ++r)
        if (b.slot_va[r] != b.slot_va[0] + 2ull * n * r)
            return refuse(err, "noncontiguous SRAM slots");

    const bool sg = plan.algo == ExchangeAlgo::kScatterGather;
    uint32_t hold = 0;
    if (!hold_mask(b, hold, err)) return false;
    out = ExchangeChain{};
    out.ar_specs.resize(sg ? 2 : 1);
    for (uint32_t ph = 0; ph < out.ar_specs.size(); ++ph) {
        auto& spec = out.ar_specs[ph];
        if (!make_ar_spec(plan, b, ph, spec, err)) return false;
        // Independent (bank,phase) counters, cumulative RX plus local TX ACKs.
        spec.wait_target *= 1 + generation / kExchangeBanks;
    }
    out.ops.push_back(make_ar_op(&out.ar_specs[0], hold | b.producer_wait_mask, b.ar_sob_slot));
    ::ge::ChainOpSpec sum{};
    sum.engine_group = ::ge::kScalGroupTpc;
    sum.kind = ::ge::ChainOpKind::kNormal;
    sum.wait_before = ::ge::ChainBarrierMode::kNone;
    sum.flags = ::ge::kChainOpExplicitSobSlots;
    sum.wait_sob_mask = 1u << b.ar_sob_slot;
    sum.signal_after = true;
    sum.signal_sob_slot = sg ? b.reduce_sob_slot : b.done_sob_slot;
    auto& tp = sum.tpc;
    tp.kernel_text_hbm_va = b.reduce.text_va;
    tp.code_hash = b.reduce.code_hash;
    tp.small_vlm = b.reduce.small_vlm;
    tp.grid_size[0] = n / 128;
    const auto cores = std::clamp(b.reduce.num_tpc, 1u, banz::kG2DefaultTpcCores);
    tp.box_size[0] = (tp.grid_size[0] + cores - 1) / cores;
    tp.tensors.push_back(::ge::make_tpc_tensor_2d(b.slot_va[0], ::ge::kTpcDtBf16, 4 * n, 1, true));
    tp.tensors.push_back(::ge::make_tpc_tensor_2d(b.output_va + 2 * red->elem_offset, ::ge::kTpcDtBf16, n, 1, false));
    tp.srfs = {n, 4u, n};
    out.ops.push_back(std::move(sum));
    if (sg) out.ops.push_back(make_ar_op(&out.ar_specs[1], 1u << b.reduce_sob_slot, b.done_sob_slot));
    return true;
}

}  // namespace banz::core
