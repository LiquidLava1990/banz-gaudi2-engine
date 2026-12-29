// SPDX-License-Identifier: Apache-2.0
// One rank's V4.1 1214 step on the general executor (dsv41_driver.hpp).
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_head_facts.hpp"

#include "banz/bnzw_loader.hpp"
#include "banz/core/chain/dual_microbatch_live.hpp"
#include "banz/core/file_reads.hpp"
#include "banz/dsv41_mtp_graph.hpp"
#include "banz/dsv41_sink_lean.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/load/pack_table.hpp"
#include "banz/load/pack_view.hpp"
#include "banz/load/weight_upload.hpp"
#include "banz/record_passes.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

namespace banz::dsv41 {
namespace {

namespace cd = core::direct;

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

constexpr const char* kKernelModeEnv = "BANZ_DSV41_KERNEL_MODE";
constexpr const char* kTileMibEnv    = "BANZ_DSV41_TILE_MIB";
constexpr const char* kMainProjOp    = "mtp_main_proj";

bool is_mtp_graph(GraphKind g) noexcept { return g == GraphKind::MtpDraft || g == GraphKind::MtpCommit; }

bool is_expert_tile(const OpDispatchRecord& op) {
    return op.layer_idx >= 0 && op.op_name.rfind("dsv4_moe_", 0) == 0u;
}

bool is_dense_down_expand(const OpDispatchRecord& rec) {
    return rec.op_kind == StepOpKind::TPC && rec.op_name.rfind(std::string(kMoeDownOp) + "/x", 0) == 0u;
}

ge::DsparkGraph dspark_of(GraphKind kind) noexcept {
    if (kind == GraphKind::MtpCommit) return ge::DsparkGraph::MtpCommit;
    return kind == GraphKind::MtpDraft ? ge::DsparkGraph::MtpDraft : ge::DsparkGraph::Backbone;
}

cd::KernelModeKind mode_kind_of(KernelMode m) noexcept {
    if (m == KernelMode::Rgemv) return cd::KernelModeKind::Rgemv;
    return m == KernelMode::UnpackSram ? cd::KernelModeKind::UnpackSram : cd::KernelModeKind::Env;
}

GemmSource main_proj_source(const ge::LayerGraph& graph) {
    const int64_t h = graph.spec().hidden_size, k = h * int64_t(mtp::kDefaultMtpTapCount);
    GemmSource    s;
    s.key    = "L" + std::to_string(mtp_backbone_layers(graph)) + "." + kMainProjOp;
    s.expand = Expand::Fp8Block32;
    s.n      = h;
    s.k      = k;
    s.pieces = {BPiece{"mtp.0.main_proj.weight", "mtp.0.main_proj.scale", 0, 0, h, k}};
    return s;
}

bool main_proj_tiles(const ge::LayerGraph& graph, const TileBudget& budget, TiledGemm& out, std::string* err) {
    out.source = main_proj_source(graph);
    out.op     = kMainProjOp;
    out.layer  = static_cast<int32_t>(mtp_backbone_layers(graph));
    out.batch  = 1u;
    std::string why;
    bool        ok = plan_tiles(out.source, budget, 0u, out.plan, &why);
    if (ok && !out.plan.tiles.empty() && out.plan.tiles.back().slot == 0u) {
        ok = plan_tiles(out.source, budget, 1u, out.plan, &why);
    }
    return ok || fail(err, "dsv41 driver: DSpark main_proj tiles: " + why);
}

void add_fp8_source_slots(const GemmSource& g, std::vector<WeightSlot>& out) {
    constexpr int64_t kScaleBlock = 32;
    for (const BPiece& p : g.pieces) {
        out.push_back(WeightSlot{p.weight, p.weight, ge::BnzwDType::F8_E4M3, {p.rows, p.cols}, SlotUse::Source});
        out.push_back(WeightSlot{p.scale, p.scale, ge::BnzwDType::F8_E8M0, {p.rows / kScaleBlock, p.cols / kScaleBlock},
                                 SlotUse::Source});
    }
}

void add_mtp_head_slots(const ge::LayerGraph& graph, std::vector<WeightSlot>& out) {
    const int64_t     h    = graph.spec().hidden_size;
    const std::string last = "mtp." + std::to_string(mtp::kDefaultMtpStages - 1u) + ".";
    if (graph.options().dspark_graph == ge::DsparkGraph::MtpDraft) {
        out.push_back(
            WeightSlot{"mtp_final_norm|weight", last + "norm.weight", ge::BnzwDType::BF16, {h}, SlotUse::Param});
    }
    if (graph.options().dspark_graph != ge::DsparkGraph::MtpCommit) return;
    add_fp8_source_slots(main_proj_source(graph), out);
    const std::string norm = "L" + std::to_string(mtp_backbone_layers(graph)) + ".mtp_main_norm|weight";
    out.push_back(WeightSlot{norm, "mtp.0.main_norm.weight", ge::BnzwDType::BF16, {h}, SlotUse::Param});
}

bool upload_files(weights::CardDma& dma, const CardUpload& up, std::vector<ge::HbmAlloc>& held, ge::BnzwWeightMap& map,
                  std::string* err) {
    std::string                        why;
    std::vector<weights::UploadReport> reports;
    for (const weights::PlanRequest& req : card_requests(up)) {
        weights::UploadReport rep;
        if (!weights::upload_pack(req, dma.ops(), rep, &why)) {
            return fail(err, "dsv41 upload: rank " + std::to_string(req.sharding.rank) + " file: " + why);
        }
        held.push_back(dma.take(rep.region_va));
        reports.push_back(std::move(rep));
    }
    return merge_card_weights(up, reports, map, &why) || fail(err, "dsv41 upload: merge: " + why);
}

std::vector<WeightSlot> slots_of(const ge::LayerGraph& graph, const ge::LayerGraph* compact) {
    std::vector<WeightSlot> slots = weight_slots(graph);
    if (compact != nullptr) {
        const std::vector<WeightSlot> more = weight_slots(*compact);
        slots.insert(slots.end(), more.begin(), more.end());
    }
    return slots;
}

bool check_rank_toc(const ge::BnzwLoader& loader, const mtp::MtpGraphPlan& plan, size_t& matched, std::string* err) {
    const mtp::TensorInventory     inv = mtp::inventory_from_manifest(loader.manifest(), "mtp.");
    const mtp::MtpValidationReport rep = plan.validate_inventory(inv, mtp::SharedExpertInventoryMode::OwnRankOnly);
    matched += rep.matched_count;
    return rep.ok || fail(err, loader.path() + ": " + rep.error);
}

bool mtp_pack_viewed(const std::string& pack, uint32_t world) {
    weights::PackManifest man;
    return weights::pack_view_on() && weights::read_pack_manifest(pack, man, nullptr) &&
           weights::pack_view_applies(man, world);
}

bool validate_mtp_view(const std::string& pack, uint32_t world, size_t& matched, std::string* err) {
    for (uint32_t r = 0; r < world; ++r) {
        mtp::MtpGraphPlan    plan;
        weights::PlanRequest req;
        weights::ViewPlan    view;
        std::string          why;
        req.pack                = pack;
        req.only_prefixes       = {"mtp."};
        req.sharding.world_size = world;
        req.sharding.rank       = r;
        if (!mtp::MtpGraphPlan::build(mtp::kDefaultMtpMaxSlots, plan, &why, world, r) ||
            !weights::view_tensors(req, view, &why)) {
            return fail(err, "rank " + std::to_string(r) + " (pack view): " + why);
        }
        mtp::TensorInventory inv;
        for (const weights::TensorPlacement& t : view.plan.tensors) inv.emplace(t.name, mtp::MtpTensorMeta{t.dtype, t.shape});
        const mtp::MtpValidationReport rep = plan.validate_inventory(inv, mtp::SharedExpertInventoryMode::OwnRankOnly);
        matched += rep.matched_count;
        if (!rep.ok) return fail(err, "rank " + std::to_string(r) + " (pack view): " + rep.error);
    }
    return true;
}

// ---- BANZ_CORE_DUAL_MICROBATCH=1 live segment binding helpers ----

namespace dmb = core::chain::dual_mb;

// The template as the MME cache hands it back by value.
const ge::MmeDescriptorTemplate& template_of(const ge::MmeDescriptorTemplate& t) noexcept { return t; }

std::string hex32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08X", v);
    return buf;
}

int digit_value(char ch, bool hex) noexcept {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (hex && ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (hex && ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

// One field: decimal, or hex after 0x; no sign or blank, at most `max`.
bool parse_field(std::string_view s, uint64_t max, uint64_t& out) noexcept {
    const bool             hex    = s.size() > 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X');
    const std::string_view digits = hex ? s.substr(2u) : s;
    const uint64_t         base   = hex ? 16u : 10u;
    if (digits.empty()) return false;
    uint64_t v = 0u;
    for (const char ch : digits) {
        const int d = digit_value(ch, hex);
        if (d < 0 || uint64_t(d) > max || v > (max - uint64_t(d)) / base) return false;
        v = v * base + uint64_t(d);
    }
    out = v;
    return true;
}

// Exactly four ':' separated fields.
bool split_fields(std::string_view s, std::array<std::string_view, 4>& out) noexcept {
    size_t at = 0u;
    for (size_t i = 0u; i < out.size(); ++i) {
        const size_t colon = s.find(':', at);
        const bool   last  = i + 1u == out.size();
        if (last != (colon == std::string_view::npos)) return false;
        out[i] = s.substr(at, last ? std::string_view::npos : colon - at);
        at     = colon + 1u;
    }
    return true;
}

template <size_t N>
bool holds(const uint16_t (&list)[N], uint32_t v) noexcept {
    return std::any_of(std::begin(list), std::end(list), [v](uint16_t x) { return uint32_t{x} == v; });
}

std::array<uint32_t, 4> quartet_ids(const dmb::Fences& f) noexcept {
    return {f.SOB_A_MME_DONE, f.SOB_A_ROCE_DONE, f.SOB_B_MME_DONE, f.SOB_B_ROCE_DONE};
}

// The quartet's LBU addresses (resolve_quartet_lbu refuses SOB 8184, LBU 0xFC107FE0, and SOBs past 8191), clear of the
// card's PreparedChain SOBs and TPC sink SOB.
bool check_quartet(const DualSliceInputs& in, std::array<uint32_t, 4>& lbu, std::string* err) {
    std::string why;
    if (!dmb::resolve_quartet_lbu(in.sobs, in.sm_dcore, lbu, &why)) return fail(err, "dual_mb binding: " + why);
    for (const uint32_t id : quartet_ids(in.sobs)) {
        if (id == 8184u) {
            return fail(err, "dual_mb binding: quartet holds reserved SCAL long-monitor WA SOB 8184");
        }
    }
    if (std::find(lbu.begin(), lbu.end(), in.chain->tpc_sink_sob_lbw) != lbu.end()) {
        return fail(err, "dual_mb binding: the quartet holds the PreparedChain TPC sink SOB " +
                             hex32(in.chain->tpc_sink_sob_lbw));
    }
    if (in.sm_dcore != in.chain->sm_index) return true;
    for (const uint32_t id : quartet_ids(in.sobs)) {
        if (holds(in.chain->tpc_sobs, id) || holds(in.chain->mme_sobs, id)) {
            return fail(err, "dual_mb binding: SOB " + std::to_string(id) + " of the quartet is a PreparedChain SOB on SM " +
                                 std::to_string(in.sm_dcore));
        }
    }
    return true;
}

// first_mon (compute0) and first_mon + 1 (compute1) on the quartet's Sync Manager, clear of the PreparedChain monitors.
bool check_monitors(const DualSliceInputs& in, std::string* err) {
    const uint32_t mme = in.sync.first_mon, roce = mme + 1u;
    if (roce >= kSmMonitors) {
        return fail(err, "dual_mb binding: monitors " + std::to_string(mme) + " and " + std::to_string(roce) +
                             " pass the Sync Manager's " + std::to_string(kSmMonitors));
    }
    if (in.sm_dcore != in.chain->sm_index) return true;
    for (const uint32_t mon : {mme, roce}) {
        if (holds(in.chain->mon_tpc, mon) || holds(in.chain->mon_mme, mon)) {
            return fail(err, "dual_mb binding: monitor " + std::to_string(mon) + " is a PreparedChain monitor on SM " +
                                 std::to_string(in.sm_dcore));
        }
    }
    return true;
}

void add_chain_sob_lbus(const ge::ChainSyncConfig& c, std::vector<uint32_t>& out) {
    const auto add = [&c, &out](uint16_t id) {
        uint64_t lbw64 = 0u;
        uint32_t lbw27 = 0u, lbu32 = 0u;
        if (banz::inchain_roce::compute_sm_sob_addrs(c.sm_index, id, lbw64, lbw27, lbu32)) out.push_back(lbu32);
    };
    for (const uint16_t id : c.tpc_sobs) add(id);
    for (const uint16_t id : c.mme_sobs) add(id);
}

// Two distinct, 4 B aligned fence counters, neither a SOB a monitor or the scheduler signals (the quartet, the
// PreparedChain map, its TPC sink or the SCAL long-monitor WA SOB), and a bound fence id.
bool check_fences(const DualSliceInputs& in, const std::array<uint32_t, 4>& lbu, std::string* err) {
    const DualSliceSync& s = in.sync;
    if (s.fence_id >= kUnboundFence) {
        return fail(err, "dual_mb binding: fence id " + std::to_string(s.fence_id) + " is unbound");
    }
    std::vector<uint32_t> taken(lbu.begin(), lbu.end());
    taken.push_back(dmb::kForbiddenSobLbu);
    taken.push_back(in.chain->tpc_sink_sob_lbw);
    add_chain_sob_lbus(*in.chain, taken);
    for (const uint32_t f : {s.mme_fence_lbu, s.roce_fence_lbu}) {
        if (f == 0u || (f & 3u) != 0u || (f & 0xF0000000u) != 0xF0000000u) {
            return fail(err, "dual_mb binding: fence address " + hex32(f) + " is 0, not 4 B aligned, or outside LBW space");
        }
        if (std::find(taken.begin(), taken.end(), f) != taken.end()) {
            return fail(err, "dual_mb binding: fence address " + hex32(f) +
                                 " is a SOB (the quartet, the PreparedChain map or the SCAL long-monitor WA SOB)");
        }
    }
    if (s.mme_fence_lbu == s.roce_fence_lbu) {
        return fail(err, "dual_mb binding: compute0 and compute1 name one fence counter");
    }
    return true;
}

bool check_queues(const DualSliceQueues& q, std::string* err) {
    if (q.mme_cg_index > 0xFFu || q.roce_cg_index > 0xFFu) {
        return fail(err, "dual_mb binding: a completion group index is above 255");
    }
    if (q.mme_barrier_target == 0u || q.roce_barrier_target == 0u) {
        return fail(err, "dual_mb binding: a queue's barrier target is 0 (compute0 or compute1 is not open)");
    }
    if (q.cmd_align == 0u || (q.cmd_align & (q.cmd_align - 1u)) != 0u) {
        return fail(err, "dual_mb binding: command alignment " + std::to_string(q.cmd_align) + " is not a power of 2");
    }
    return true;
}

bool check_layer(const std::vector<const ge::PreparedLaunch*>& ops, size_t layer, const char* queue, std::string* err) {
    if (ops.empty()) {
        return fail(err, "dual_mb binding: layer slot " + std::to_string(layer) + " has no " + queue + " segment");
    }
    for (const ge::PreparedLaunch* pl : ops) {
        if (pl == nullptr || !pl->valid()) {
            return fail(err, "dual_mb binding: layer slot " + std::to_string(layer) + " holds an unprepared " + queue +
                                 " launch image");
        }
    }
    return true;
}

bool check_segments(const DualSliceSegments& s, std::string* err) {
    if (s.mme.empty() || s.mme.size() != s.roce_tpc.size()) {
        return fail(err, "dual_mb binding: the compute0 and compute1 segments do not cover the same layers");
    }
    for (size_t l = 0u; l < s.mme.size(); ++l) {
        if (!check_layer(s.mme[l], l, "compute0", err) || !check_layer(s.roce_tpc[l], l, "compute1", err)) return false;
    }
    return true;
}

// Every op's layer slot (see plan_dual_segments).
bool assign_slots(std::span<const DualSegOp> ops, std::span<const int32_t> ids, std::vector<DualSegPick>& out,
                  std::string* err) {
    out.assign(ops.size(), DualSegPick{});
    const auto refuse = [err](size_t i, int32_t layer, const char* what) {
        return fail(err, "dual_mb segments: op " + std::to_string(i) + " (layer " + std::to_string(layer) + ") " + what);
    };
    uint32_t cur = 0u;
    for (size_t i = 0u; i < ops.size(); ++i) {
        if (ops[i].kind == DualSegKind::Other) {
            return refuse(i, ops[i].layer, "is neither an MME nor a TPC launch (a host collective or copy)");
        }
        out[i].slot = cur;
        if (ops[i].layer < 0) continue;
        const auto it = std::find(ids.begin(), ids.end(), ops[i].layer);
        if (it == ids.end()) return refuse(i, ops[i].layer, "is in a layer the plan does not execute");
        const uint32_t slot = static_cast<uint32_t>(it - ids.begin());
        if (slot < cur) return refuse(i, ops[i].layer, "steps back to an earlier layer");
        cur         = slot;
        out[i].slot = slot;
    }
    return true;
}

// Every op's queue: through its layer's last MME on compute0, after it on compute1; each layer needs both parts.
bool split_phases(std::span<const DualSegOp> ops, std::span<const int32_t> ids, std::vector<DualSegPick>& picks,
                  std::string* err) {
    constexpr size_t    kNone = SIZE_MAX;
    std::vector<size_t> last_mme(ids.size(), kNone);
    for (size_t i = 0u; i < ops.size(); ++i) {
        if (ops[i].kind == DualSegKind::Mme) last_mme[picks[i].slot] = i;
    }
    std::vector<uint8_t> parts(ids.size(), 0u);  // bit 0 compute0, bit 1 compute1
    for (size_t i = 0u; i < ops.size(); ++i) {
        const size_t last   = last_mme[picks[i].slot];
        picks[i].mme_queue  = last != kNone && i <= last;
        parts[picks[i].slot] |= picks[i].mme_queue ? 1u : 2u;
    }
    for (size_t s = 0u; s < ids.size(); ++s) {
        if (parts[s] == 3u) continue;
        const std::string layer = "dual_mb segments: layer " + std::to_string(ids[s]);
        if (parts[s] == 0u) return fail(err, layer + " has no op");
        return fail(err, layer + ((parts[s] & 1u) != 0u ? " has no TPC op after its last MME (no compute1 part)"
                                                        : " has no MME op (no compute0 part)"));
    }
    return true;
}

}  // namespace

FastPath fast_path_from_env(HostCopy copy) {
    const cd::FastPathEnvNames env{
        "BANZ_DSV41_DENSE_MOE",
        "BANZ_DSV41_PREPARED",
        "BANZ_DSV41_CHAIN",
        "BANZ_DSV41_TRACE_BATCH_DIFF",
        "BANZ_DSV41_PREFILL_DENSE_MOE",
        "BANZ_DSV41_PREFILL_DENSE_MIN_ROWS",
        kKernelModeEnv,
        "BANZ_DSV41_K3_MOE",
        "BANZ_DSV41_K3_MOE=1: K3 runs under BANZ_DSV41_KERNEL_MODE=rgemv or hybrid; the sparse host skip runs",
    };
    return cd::fast_path_from_env(env, std::move(copy), kPrefillDenseRows);
}

bool prefill_dense(const FastPath& fp, uint32_t rows, bool compact) noexcept {
    return cd::prefill_dense(fp, rows, compact, kPrefillDenseRows);
}

RowDiff row_diff(const uint8_t* a, const uint8_t* b, size_t bytes, ge::TpcTensorDataType dtype) {
    return cd::row_diff(a, b, bytes, dtype);
}

std::string batch_diff_report() {
    return cd::batch_diff_report();
}

bool tile_buffer_bytes(uint64_t sram_bytes, uint64_t& out, std::string* err) {
    return cd::tile_buffer_bytes(sram_bytes, kTileMibEnv, "dsv41 driver", out, err);
}

ExpertMask owned_experts(const std::vector<int32_t>& ids, uint32_t world, uint32_t rank, uint32_t n_local) {
    ExpertMask    mask;
    const int64_t w = std::max(1u, world);
    for (const int32_t e : ids) {
        if (e < 0 || e % w != rank) continue;
        const int64_t l = e / w;
        if (l < n_local && l < static_cast<int64_t>(kMaxLocalExperts)) mask.set(static_cast<size_t>(l));
    }
    return mask;
}

std::string dense_tail_blocker(const ge::LayerGraph& graph) {
    const MoeRankShard shard = moe_rank_shard(graph);
    if (!shard.tp_sharded_moe || !shard.k_tail64()) return {};
    return "dsv41 driver: this pack's routed w2 is " + std::to_string(shard.moe_local_inter) +
           " wide on a rank (a TP-sharded MoE pack) and banz_mxfp4_weight_unpack_sram unpacks whole 256 wide tiles "
           "only, so the dense routed down GEMM would drop its 64 wide tail: these experts run through CompactMoE "
           "FP8 (BANZ_DSV41_COMPACT_MOE_MME=1 with BANZ_DSV41_FP8_MME=1) or Direct Decode, never the dense tiles";
}

SkipPlan skip_plan(const StepExecTrace& trace, const MoeTileIndex& index) {
    return cd::build_skip_plan(trace, [&index](const OpDispatchRecord& op, uint32_t& first, uint32_t& last) {
        if (!is_expert_tile(op)) return false;
        const auto it = index.find(cd::record_key(op));
        if (it == index.end()) return false;
        first = it->second.first;
        last  = it->second.last;
        return true;
    });
}

bool compile_graph(const DriverOptions& opts, ge::LayerGraph& out, std::string* err) {
    auto customize_spec = [&opts](ge::ModelGraphSpec& spec) {
        if (opts.tp_sharded_moe && opts.graph == GraphKind::Backbone) spec.sharding.ep_mode = kTpShardedExperts;
    };
    auto customize_opts = [&opts](ge::CompileOptions& o) {
        o.mode                  = opts.mode;
        o.world_size            = opts.world;
        o.rank                  = opts.rank;
        o.context_len           = opts.context_len;
        o.kv_card_bytes         = opts.kv_card_bytes;
        o.layer_ids             = opts.layers;
        o.dsv41_indexer_on_card = opts.indexer_on_card;
        o.dspark_graph          = dspark_of(opts.graph);
        std::tie(o.sram_base_addr, o.sram_size_bytes) = cd::sram_window(opts.sram_base, opts.sram_bytes);
    };
    return cd::compile_model_graph(opts.spec_path, kKernelModeEnv, mode_kind_of(opts.kernel_mode), "dsv41 driver",
                                   opts.world, opts.rank, customize_spec, customize_opts, out, err);
}

bool RankDriver::compile_graph(std::string* err) {
    return dsv41::compile_graph(opts_, graph_, err);
}

bool RankDriver::resolve_tiles(std::string* err) {
    cd::TileConfig cfg{opts_.budget.buffer_bytes, opts_.tile_overlap};
    if (!cd::resolve_tile_config(opts_.sram_base, opts_.sram_bytes, kTileMibEnv, "dsv41 driver", cfg, err)) return false;
    opts_.budget.buffer_bytes = cfg.buffer_bytes;
    opts_.tile_overlap        = cfg.tile_overlap;
    return true;
}

bool RankDriver::make_executor(std::string* err) {
    if (!cd::init_step_executor(graph_, mme_, reg_, opts_.sram_base, opts_.sram_bytes, opts_.budget.buffer_bytes,
                                opts_.world, opts_.rank, opts_.prepared_launches, "dsv41 driver", kTileMibEnv, sram_,
                                slots_, exec_, err)) {
        return false;
    }
    uint32_t dense_min_rows = kPrefillDenseRows;
    if (const char* mr = std::getenv("BANZ_DSV41_PREFILL_DENSE_MIN_ROWS")) {
        char*               end = nullptr;
        const unsigned long v   = std::strtoul(mr, &end, 10);
        if (end != mr && *end == '\0' && v >= 1ul && v <= 4096ul) dense_min_rows = static_cast<uint32_t>(v);
    }
    const bool mtp_dense    = opts_.graph != GraphKind::Backbone && !compact_ && opts_.rows >= 20u &&
                              cd::env_is("BANZ_DSV41_MTP_DENSE", "1");
    const bool merge_routed = cd::env_is("BANZ_DSV41_MERGE_ROUTED_RUNS", "1") &&
                              ((cd::env_is("BANZ_DSV41_PREFILL_DENSE_MOE", "1") && !compact_ &&
                                opts_.rows >= dense_min_rows) ||
                               mtp_dense);
    const TilePipeOptions    pipe{opts_.tile_overlap == 1, local_experts(), merge_routed};
    std::vector<std::string> dropped = {kInt4KvRecords};
    if (opts_.graph == GraphKind::MtpCommit) dropped.push_back("embedding_lookup");
    exec_->set_record_pass(passes::compose({tile_pass(gemms_, pipe), passes::drop_named(dropped), opts_.window}));
    return true;
}

bool RankDriver::mtp_gemms(std::string* err) {
    const uint32_t base = mtp_backbone_layers(graph_);
    for (TiledGemm& g : gemms_) {
        for (BPiece& p : g.source.pieces) {
            p.weight = mtp_tensor_name(p.weight, base);
            p.scale  = mtp_tensor_name(p.scale, base);
        }
    }
    if (opts_.graph != GraphKind::MtpCommit) return true;
    TiledGemm main;
    if (!main_proj_tiles(graph_, opts_.budget, main, err)) return false;
    gemms_.insert(gemms_.begin(), std::move(main));
    return true;
}

bool RankDriver::compile(const DriverOptions& opts, std::string* err) {
    if (exec_ != nullptr) return fail(err, "dsv41 driver: already compiled");
    opts_        = opts;
    active_rows_ = std::max(1u, opts_.rows);
    std::string why;
    if (!compile_graph(err) || !resolve_tiles(err)) return false;
    compact_ = uses_rgemv(graph_);
    if (!tile_gemms(graph_, opts_.budget, gemms_, &why)) return fail(err, "dsv41 driver: tiles: " + why);
    if (opts_.graph != GraphKind::Backbone && !mtp_gemms(err)) return false;
    const bool strip_backbone_dense = opts_.graph == GraphKind::Backbone &&
                                      (cd::env_is("BANZ_DSV41_CACHE_DENSE_BF16", "1") ||
                                       cd::env_is("BANZ_DSV41_DENSE_FP8", "1"));
    const bool strip_mtp_dense = opts_.graph != GraphKind::Backbone && cd::env_is("BANZ_DSV41_DENSE_FP8", "1") &&
                                 !cd::env_is("BANZ_DSV41_DENSE_FP8_MTP", "0");
    if (strip_backbone_dense || strip_mtp_dense) {
        gemms_.erase(std::remove_if(gemms_.begin(), gemms_.end(), [](const TiledGemm& g) {
            if (g.plan.expand != Expand::Fp8Block32 || g.batch != 1u) return false;
            return g.op == "dsv4_shared_up" || g.op == "dsv4_shared_down" || g.op == "mla_qkv_a_proj" ||
                   g.op == "mla_q_b_proj" || g.op == "attn_o_b_proj" || g.op == "engram_wkv" ||
                   g.op == "idx_wq_b" || g.op == kMainProjOp;
        }), gemms_.end());
    }
    for (TiledGemm& g : gemms_) g.rows = std::max(1u, opts_.rows);
    return make_executor(err);
}

bool RankDriver::share_kernels(const RankDriver& from, std::string* err) {
    if (exec_ == nullptr || from.exec_ == nullptr) return fail(err, "dsv41 driver: kernels shared before compile");
    if (&from != this) reg_ = from.reg_;
    if (is_mtp_graph(opts_.graph)) {
        if (const ge::TpcKernelSlot* bf16 = reg_.find(ge::kAttnDecodeSinkBf16MtpKernel);
            bf16 != nullptr && bf16->loaded && bf16->hbm_va != 0ull) {
            ge::TpcKernelImage img = bf16->image;
            img.name               = ge::kAttnDecodeSinkKernel;
            if (!reg_.register_image(img, bf16->hbm_va, err, nullptr)) return false;
        }
    }
    return true;
}

StepRequest RankDriver::request() const {
    StepRequest req{};
    req.decode_rows        = opts_.rows;
    req.active_context_len = opts_.context_len;
    apply_dual_step_gate(req, active_rows_);
    return req;
}

uint32_t RankDriver::local_experts() const noexcept {
    if (const MoeRankShard shard = moe_rank_shard(graph_); shard.tp_sharded_moe) {
        return static_cast<uint32_t>(shard.moe_local_experts);
    }
    const uint32_t world = std::max(1u, opts_.world);
    return (graph_.spec().ffn.moe.n_routed_experts + world - 1u) / world;
}

void RankDriver::set_dual_slice_binding(DualSliceBinding binding) {
    dual_slice_binding_ = std::make_shared<DualSliceBinding>(std::move(binding));
}

bool RankDriver::has_dual_slice_binding() const noexcept {
    return dual_slice_binding_ != nullptr && dual_slice_binding_->configured;
}

bool RankDriver::encode_dual_slice(const core::chain::dual_mb::QueueCommand& c,
                                   uint64_t half_arena,
                                   const RankDriver& full,
                                   uint64_t full_arena,
                                   int sob_index,
                                   ge::CommandStreamBuilder& cb,
                                   uint32_t& bars,
                                   std::string* err) const {
    if (c.op == dmb::Op::signal) {
        return fail(err, "dsv41 driver: dual_mb signals are emitted by the queue builder");
    }
    if (half_arena == 0ULL || full_arena == 0ULL) {
        return fail(err, "dsv41 driver: dual_mb half or full arena VA is zero");
    }
    if (c.rows == 0u || c.rows != opts_.rows || c.row_offset + c.rows > full.opts_.rows) {
        return fail(err, "dsv41 driver: dual_mb slice rows do not match half/full driver geometry");
    }
    if (!trace_.executed_layer_ids.empty() && c.layer >= trace_.executed_layer_ids.size()) {
        return fail(err, "dsv41 driver: dual_mb layer index out of range");
    }
    if (c.op == dmb::Op::wait && (sob_index < 0 || sob_index >= 4 || c.sob_id > 8191u)) {
        return fail(err, "dsv41 driver: dual_mb wait names an invalid SOB quartet slot");
    }
    if (!dual_slice_binding_) {
        return fail(err, "dsv41 driver: dual_mb live segment binding (monitor/fence/half-bucket ECBs) not configured");
    }
    ge::DualSliceCcbParams p{};
    return dual_slice_ccb_params(*dual_slice_binding_, c, p, err) && ge::encode_dual_slice_ccb(p, cb, bars, err);
}

bool RankDriver::prepare_mme_launch(ge::DirectScalCard& card, const LiveStepBuffers& b, const OpDispatchRecord& op,
                                    ge::PreparedLaunch& out, std::string* err) {
    const std::string key = cd::record_key(op);
    if (op.op_kind != StepOpKind::MME) return fail(err, "dsv41 driver: " + key + " is not an MME op");
    const auto tmpl = mme_.lookup_or_synthesize(op.mme_shape, true);
    if (!tmpl.has_value()) return fail(err, "dsv41 driver: no MME template for " + key + " (" + op.mme_shape_name + ")");
    if (!b.mme_addrs_cb) return fail(err, "dsv41 driver: no plan MME addresses for " + key);
    uint64_t a = 0u, c = 0u;
    if (!b.mme_addrs_cb(op, a, c, err)) return false;
    const auto w = b.op_weight_vas.find(key);
    if (w == b.op_weight_vas.end() || w->second == 0u) {
        return fail(err, "dsv41 driver: " + key + " has no weight VA (a dual_mb segment takes weight GEMMs only)");
    }
    return card.prepare_mme_launch(template_of(*tmpl), a, w->second, c, out, err);
}

bool parse_dual_slice_sync(const char* raw, DualSliceSync& out, std::string& why) {
    out = DualSliceSync{};
    if (raw == nullptr || raw[0] == '\0') return true;
    std::array<std::string_view, 4> f{};
    uint64_t                        mon = 0u, fence = 0u, lbu0 = 0u, lbu1 = 0u;
    const bool ok = split_fields(raw, f) && parse_field(f[0], kSmMonitors - 2u, mon) &&
                    parse_field(f[1], kUnboundFence - 1u, fence) && parse_field(f[2], 0xFFFFFFFFull, lbu0) &&
                    parse_field(f[3], 0xFFFFFFFFull, lbu1) && lbu0 != 0u && lbu1 != 0u && (lbu0 & 3u) == 0u &&
                    (lbu1 & 3u) == 0u && (lbu0 & 0xF0000000u) == 0xF0000000u &&
                    (lbu1 & 0xF0000000u) == 0xF0000000u;
    if (!ok) {
        why = std::string(kDualSyncEnv) + "=" + raw +
              " is not <first_mon>:<fence_id>:<compute0_fence_lbu>:<compute1_fence_lbu> (monitors to 2046, fence 0 to "
              "62, fence addresses non zero and 4 B aligned)";
        return false;
    }
    out = DualSliceSync{static_cast<uint16_t>(mon), static_cast<uint8_t>(fence), static_cast<uint32_t>(lbu0),
                        static_cast<uint32_t>(lbu1), true};
    return true;
}

bool plan_dual_segments(std::span<const DualSegOp> ops, std::span<const int32_t> layer_ids,
                        std::vector<DualSegPick>& out, std::string* err) {
    out.clear();
    if (layer_ids.empty()) return fail(err, "dual_mb segments: the half plan executes no layer");
    std::vector<DualSegPick> picks;
    if (!assign_slots(ops, layer_ids, picks, err) || !split_phases(ops, layer_ids, picks, err)) return false;
    out = std::move(picks);
    return true;
}

bool make_dual_slice_binding(const DualSliceInputs& in, RankDriver::DualSliceBinding& out, std::string* err) {
    out = RankDriver::DualSliceBinding{};
    if (in.chain == nullptr) return fail(err, "dual_mb binding: the card's PreparedChain Sync Manager map is missing");
    if (!in.sync.set) return fail(err, std::string("dual_mb binding: ") + kDualSyncEnv + " names no monitors and fence");
    std::array<uint32_t, 4> lbu{};
    if (!check_quartet(in, lbu, err) || !check_monitors(in, err) || !check_fences(in, lbu, err) ||
        !check_queues(in.queues, err) || !check_segments(in.segments, err)) {
        return false;
    }
    out.sm_dcore            = in.sm_dcore;
    out.mme_mon_id          = in.sync.first_mon;
    out.roce_mon_id         = static_cast<uint16_t>(in.sync.first_mon + 1u);
    out.fence_id            = in.sync.fence_id;
    out.mme_fence_lbu       = in.sync.mme_fence_lbu;
    out.roce_fence_lbu      = in.sync.roce_fence_lbu;
    out.mme_cg_index        = static_cast<uint8_t>(in.queues.mme_cg_index);
    out.roce_cg_index       = static_cast<uint8_t>(in.queues.roce_cg_index);
    out.mme_barrier_target  = in.queues.mme_barrier_target;
    out.roce_barrier_target = in.queues.roce_barrier_target;
    out.cmd_align           = in.queues.cmd_align;
    out.layer_mme_ops       = in.segments.mme;
    out.layer_roce_tpc_ops  = in.segments.roce_tpc;
    out.configured          = true;
    return true;
}

bool bind_dual_slice(RankDriver& half, const DualSliceInputs& in, bool switch_on, std::string* err) {
    if (!switch_on) return true;
    RankDriver::DualSliceBinding b;
    if (!make_dual_slice_binding(in, b, err)) {
        half.clear_dual_slice_binding();
        return false;
    }
    half.set_dual_slice_binding(std::move(b));
    return true;
}

bool dual_slice_ccb_params(const RankDriver::DualSliceBinding& b, const dmb::QueueCommand& c,
                           ge::DualSliceCcbParams& p, std::string* err) {
    if (!b.configured) {
        return fail(err, "dsv41 driver: dual_mb live segment binding (monitor/fence/half-bucket ECBs) not configured");
    }
    if (c.sm_dcore != b.sm_dcore) {
        return fail(err, "dsv41 driver: dual_mb command names SM dcore " + std::to_string(c.sm_dcore) +
                             ", the binding's monitors are on " + std::to_string(b.sm_dcore));
    }
    p                 = ge::DualSliceCcbParams{};
    p.sm_dcore        = c.sm_dcore;
    p.cmd_align       = b.cmd_align;
    p.slot_va         = c.slot_va;
    p.slot_bytes      = c.slot_bytes;
    const bool is_mme = (c.stream == dmb::Stream::mme_unpack);
    p.cg_index        = is_mme ? b.mme_cg_index : b.roce_cg_index;
    p.barrier_target  = is_mme ? b.mme_barrier_target : b.roce_barrier_target;
    if (c.op == dmb::Op::wait) {
        p.op          = ge::DualSliceCcbOp::Wait;
        p.sob_id      = static_cast<uint16_t>(c.sob_id);
        p.target      = static_cast<uint16_t>(c.target);
        p.mon_id      = is_mme ? b.mme_mon_id : b.roce_mon_id;
        p.fence_id    = b.fence_id;
        p.fence_lbu32 = is_mme ? b.mme_fence_lbu : b.roce_fence_lbu;
    } else if (c.op == dmb::Op::work) {
        p.op = ge::DualSliceCcbOp::Work;
        const auto& layers = is_mme ? b.layer_mme_ops : b.layer_roce_tpc_ops;
        if (c.layer >= layers.size() || layers[c.layer].empty()) {
            return fail(err, "dsv41 driver: dual_mb missing precompiled layer segment for layer " +
                                 std::to_string(c.layer));
        }
        p.ops     = layers[c.layer].data();
        p.num_ops = layers[c.layer].size();
    } else if (c.op == dmb::Op::advance_cg) {
        p.op              = ge::DualSliceCcbOp::AdvanceCg;
        p.wait_all_groups = true;
    } else {
        return fail(err, "dsv41 driver: unknown dual_mb queue op");
    }
    return true;
}

bool RankDriver::enable_fast_path(FastPath fp, std::string* err) {
    if (exec_ == nullptr) return fail(err, "dsv41 driver: fast path before compile");
    const bool mtp_dense   = opts_.graph != GraphKind::Backbone && !compact_ && opts_.rows >= 20u &&
                             cd::env_is("BANZ_DSV41_MTP_DENSE", "1");
    const bool dense_chunk = prefill_dense(fp, opts_.rows, compact_) || mtp_dense;
    const bool host_sparse = fp.sparse_moe && !compact_ && !dense_chunk;
    if (dense_chunk && fp.sparse_moe && opts_.rank == 0u) {
        std::fprintf(stderr,
                     "[INFO] dsv41 driver: the %u row plan runs every local expert's tiles, no router read back "
                     "(BANZ_DSV41_PREFILL_DENSE_MOE=1)\n",
                     opts_.rows);
    }
    if (host_sparse && !fp.copy) {
        return fail(err, "dsv41 driver: sparse routed experts need a host copy to read the router picks back");
    }
    std::shared_ptr<MoeTileIndex> index;
    if (host_sparse) {
        index = std::make_shared<MoeTileIndex>();
        std::string why;
        if (local_experts() > kMaxLocalExperts) {
            return fail(err, "dsv41 driver: " + std::to_string(local_experts()) +
                                 " local experts, the sparse expert mask and banz_dsv4_moe_slots_f32 hold " +
                                 std::to_string(kMaxLocalExperts));
        }
        if (!moe_tile_index(gemms_, local_experts(), *index, &why)) return fail(err, "dsv41 driver: " + why);
    }
    exec_->set_prepared_launches(fp.prepared);
    exec_->set_reuse_step_plan(fp.prepared);
    exec_->set_chained_launches(fp.prepared && fp.chained);
    moe_index_  = std::move(index);
    skips_      = moe_index_ != nullptr ? std::make_shared<const SkipPlan>(skip_plan(trace_, *moe_index_)) : nullptr;
    batch_diff_ = fp.trace_batch_diff ? cd::arm_batch_diff(opts_.rank, opts_.rows, tile_overlap(), fp.copy) : nullptr;
    fast_       = std::move(fp);
    fast_on_    = true;
    kept_.reset();
    return true;
}

bool RankDriver::plan(const WeightAddrs& addrs, binders::TensorProvider external, std::string* err) {
    if (exec_ == nullptr) return fail(err, "dsv41 driver: plan before compile");
    addrs_    = addrs;
    external_ = cd::or_none(std::move(external));
    trace_    = exec_->compile_step_plan(request());
    if (!trace_.ok) return fail(err, "dsv41 driver: step plan: " + cd::first_errors(trace_.errors));
    act::mark_returns_before_sent(trace_, graph_.spec().hidden_size, opts_.returns_before_sent);
    std::string            why;
    const bool             is_mtp = opts_.graph != GraphKind::Backbone;
    const bool             commit = opts_.graph == GraphKind::MtpCommit;
    const act::RouteTable& base   = commit ? act::dsv41_mtp_commit_routes() : act::dsv41_routes();
    routes_                       = act::RouteTable{};
    if (!tile_routes(base, gemms_, routes_, &why, is_mtp)) return fail(err, "dsv41 driver: routes: " + why);
    for (const std::string& name : opts_.step_inputs) {
        routes_.step_inputs.push_back(act::ParamRoute{"x", name, act::Role::StepIn});
    }
    act::PlanInput in;
    in.graph            = &graph_;
    in.trace            = &trace_;
    in.routes           = &routes_;
    in.external         = binder_views();
    in.seqs             = opts_.rows;
    in.hidden           = graph_.spec().hidden_size;
    in.require_complete = true;
    plan_               = act::ActivationPlan{};
    plan_gen_ += 1u;
    kept_.reset();
    if (core::plan_facts_on()) facts_.build(trace_.ops, std::span(kHeadFactChains), plan_gen_);
    if (!act::build_activation_plan(in, plan_, &why)) return fail(err, "dsv41 driver: activation plan: " + why);
    if (!pin_tap(&why)) return fail(err, "dsv41 driver: DSpark hidden tap: " + why);
    if (moe_index_ != nullptr) skips_ = std::make_shared<const SkipPlan>(skip_plan(trace_, *moe_index_));
    return true;
}

bool RankDriver::pin_tap(std::string* err) {
    tap_.clear();
    if (opts_.hidden_tap.empty()) return true;
    std::vector<std::string> names;
    if (!hidden_tap_buffers(trace_.executed_layer_ids, opts_.hidden_tap, names, err)) return false;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2
    std::vector<std::string> pin = names;
    if (names.size() == 4u) pin.emplace_back("step.final");
    if (!pin_buffers(plan_, pin, err)) return false;
#else
    if (!pin_buffers(plan_, names, err)) return false;
#endif
    tap_ = std::move(names);
    return true;
}

bool RankDriver::cache_mme(std::string* err) {
    const bool skip_dense_moe = !dense_tail_blocker(graph_).empty();
    for (const OpDispatchRecord& op : trace_.ops) {
        if (op.op_kind != StepOpKind::MME || mme_.lookup_or_synthesize(op.mme_shape, true).has_value()) continue;
        if (skip_dense_moe &&
            (op.op_name.rfind(std::string(kMoeDownOp) + "/", 0) == 0u ||
             op.op_name.rfind(std::string(kMoeUpOp) + "/", 0) == 0u)) {
            continue;
        }
        return fail(err, "dsv41 driver: no MME template for " + cd::record_key(op) + " (" + op.mme_shape_name + ")");
    }
    return true;
}

binders::TensorProvider RankDriver::binder_views() const {
    return tile_views(gemms_, TileVas{addrs_.sources, slots_}, rgemv_views(graph_, addrs_.sources, external_));
}

LiveStepBuffers RankDriver::base_buffers(uint64_t arena_va) const {
    LiveStepBuffers b{};
    b.op_weight_vas = addrs_.op_weight_vas;
    add_tile_b_vas(gemms_, slots_, b.op_weight_vas);
    b.act_in_va  = arena_va;
    b.act_out_va = arena_va;
    auto shared_tpc_cb = std::make_shared<const binders::TpcParamsCallback>(binders::make_tpc_params_cb(
        graph_, act::make_plan_provider(plan_, arena_va, weight_va(addrs_), binder_views())));
    const std::string tail = dense_tail_blocker(graph_);
    if (!tail.empty()) {
        b.tpc_plan_bind_cb = [shared_tpc_cb](const OpDispatchRecord& rec, ::ge::TpcLaunchParams& params,
                                             std::string* e) { return (*shared_tpc_cb)(rec, params, e); };
    }
    const SinkLeanSwitch lean = SinkLeanSwitch::from(reg_, sink_lean_requested(), is_mtp_graph(opts_.graph));
    b.tpc_params_cb = [shared_tpc_cb = std::move(shared_tpc_cb), tail, lean](
                          const OpDispatchRecord& rec, ::ge::TpcLaunchParams& params, std::string* e) {
        if (!tail.empty() && is_dense_down_expand(rec)) return fail(e, tail);
        return (*shared_tpc_cb)(rec, params, e) && lean.apply(rec, params, e);
    };
    b.tpc_params_exact_grid = true;
    const act::ActivationPlan* plan = &plan_;
    b.mme_addrs_cb = [plan, arena_va](const OpDispatchRecord& rec, uint64_t& a, uint64_t& c, std::string* e) {
        act::MmeAddrs m{};
        if (!act::plan_mme_addrs(*plan, arena_va, rec, m, e)) return false;
        a = m.a;
        c = m.c;
        return true;
    };
    b.tpc_bind_key = cd::hash_bind_key(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(this)), plan_gen_, arena_va,
                                       lean.bind_key());
    return b;
}

void RankDriver::add_hooks(LiveStepBuffers& b, uint64_t arena_va) const {
    b.op_hooks = StepOpHooks{};
    if (moe_index_ != nullptr && skips_ != nullptr) {
        const bool     tp_sharded = moe_rank_shard(graph_).tp_sharded_moe;
        const uint32_t world      = tp_sharded ? 1u : std::max(1u, opts_.world);
        const uint32_t rank       = tp_sharded ? 0u : opts_.rank;
        const uint32_t n_local    = local_experts();
        auto           active     = std::make_shared<std::vector<ExpertMask>>(skips_->layers);
        b.op_hooks                = cd::make_sparse_op_hooks(
            skips_, &plan_, arena_va, fast_.copy, kRouterOp,
            [active, world, rank, n_local](size_t layer, const std::vector<int32_t>& ids) {
                (*active)[layer] = owned_experts(ids, world, rank, n_local);
            },
            [active](size_t layer, uint32_t first, uint32_t last) {
                return covers_active(ExpertSpan{static_cast<int32_t>(layer), first, last}, (*active)[layer]);
            });
    } else if (fast_on_ && !fast_.sparse_moe && !compact_) {
        note_fallback("dense_moe", "BANZ_DSV41_DENSE_MOE=1: every local expert's tiles run each step (parity only)");
    }
    if (batch_diff_ != nullptr && trace_rows_.valid && trace_rows_.lo < trace_rows_.hi &&
        trace_rows_.hi < opts_.rows && !cd::batch_diff_done_relaxed()) {
        cd::add_trace_hooks(b.op_hooks, std::make_shared<cd::BatchDiffStep>(
                                            cd::BatchDiffStep{batch_diff_, &plan_, arena_va, fast_.copy, trace_rows_,
                                                              trace_.ops.size()}));
    }
}

LiveStepBuffers RankDriver::buffers(uint64_t arena_va) const {
    LiveStepBuffers b = base_buffers(arena_va);
    add_hooks(b, arena_va);
    return b;
}

LiveStepBuffers& RankDriver::step_buffers(uint64_t arena_va) {
    if (kept_ == nullptr || kept_arena_ != arena_va || kept_gen_ != plan_gen_) {
        kept_       = std::make_unique<LiveStepBuffers>(base_buffers(arena_va));
        kept_arena_ = arena_va;
        kept_gen_   = plan_gen_;
    }
    kept_->collective_cb = nullptr;
    add_hooks(*kept_, arena_va);
    kept_->op_hooks.op_range_begin = step_op_range_begin_;
    kept_->op_hooks.op_range_end   = step_op_range_end_;
    return *kept_;
}

bool add_compact_experts(const ge::LayerGraph& graph, weights::DmaOps& ops, const ge::BnzwWeightMap& map,
                         WeightAddrs& out, uint64_t& owner_va, std::string* err) {
    owner_va = 0u;
    if (!uses_rgemv(graph)) return true;
    WeightAddrs window;
    if (!bind_slots(expert_window_slots(graph), map, window, err)) return false;
    out.sources.insert(window.sources.begin(), window.sources.end());
    if (!cd::upload_i32_buffer(ops, expert_owner_table(graph), owner_va, err)) return false;
    add_owner_vas(graph, owner_va, out.params);
    return true;
}

bool upload_card_weights(ge::DirectScalCard& card, const CardUpload& up, const ge::LayerGraph& graph,
                         WeightAddrs& out, std::vector<ge::HbmAlloc>& held, std::string* err,
                         const ge::LayerGraph* compact, const std::vector<WeightSlot>* extra) {
    if (compact != nullptr && !uses_rgemv(*compact)) {
        return fail(err, "dsv41 upload: the compact graph given runs no compact routed experts (compile it under "
                         "KernelMode::Rgemv)");
    }
    weights::CardDma  dma(card, 64ull << 20u, core::upload_read_slots(2u));
    std::string       why;
    ge::BnzwWeightMap map;
    if (!dma.ready(&why)) return fail(err, "dsv41 upload: staging buffers: " + why);
    if (!upload_files(dma, up, held, map, err)) return false;
    if (mtp_upload_enabled() && !validate_mtp_weights(map, up.world, up.rank, &why)) {
        return fail(err, "dsv41 upload: BANZ_DSV41_NEXTN: DSpark weights: " + why);
    }
    weights::DmaOps       ops = dma.ops();
    std::vector<uint64_t> derived;
    const bool            qk = derive_engram_qk(graph, ops, map, derived, &why);
    for (const uint64_t va : derived) held.push_back(dma.take(va));
    if (!qk) return fail(err, "dsv41 upload: engram qk_w: " + why);
    std::vector<WeightSlot> slots = slots_of(graph, compact);
    if (extra != nullptr) slots.insert(slots.end(), extra->begin(), extra->end());
    if (!bind_slots(slots, map, out, &why)) return fail(err, "dsv41 upload: slots: " + why);
    uint64_t   owner_va = 0u;
    const bool done     = add_compact_experts(compact != nullptr ? *compact : graph, ops, map, out, owner_va, &why);
    if (owner_va != 0u) held.push_back(dma.take(owner_va));
    return done || fail(err, "dsv41 upload: compact experts: " + why);
}

bool load_card_kernels(ge::DirectScalCard& card, const std::string& elf_dir, ge::TpcKernelRegistry& reg,
                       ge::HbmAlloc& arena, std::string* err, bool fp4_kv) {
    constexpr std::array<std::pair<const char*, const char*>, 3> kFp4Builds{{
        {ge::kAttnDecodeSinkKernel, "mla_dsa_attn_decode_sink_fp4"},
        {ge::kDsv41KvWriteKernel, "banz_dsv41_kv_write_fp4"},
        {ge::kDsv41IdxScoreKernel, "banz_dsv41_idx_score_fp4"},
    }};
    auto load_lean = [](const std::string& dir, ge::TpcKernelRegistry& r, bool fp4, std::string* e) {
        return !sink_lean_requested() || load_sink_lean_kernel(dir, r, fp4, e);
    };
    return cd::load_card_kernels_generic(card, elf_dir, reg, arena, fp4_kv, ge::kAttnDecodeSinkKernel,
                                         ge::kAttnDecodeSinkBf16MtpKernel, kFp4Builds, load_lean, "dsv41 kernels", err);
}

bool validate_mtp_weights(const ge::BnzwWeightMap& map, uint32_t world, uint32_t rank, std::string* err) {
    mtp::MtpGraphPlan plan;
    std::string       why;
    if (!mtp::MtpGraphPlan::build(mtp::kDefaultMtpMaxSlots, plan, &why, world, rank)) {
        return fail(err, "plan for TP" + std::to_string(world) + " rank " + std::to_string(rank) + ": " + why);
    }
    const mtp::MtpValidationReport rep = plan.validate_weight_map(map, mtp::SharedExpertInventoryMode::MergedCardMap);
    return rep.ok || fail(err, rep.error);
}

bool validate_mtp_pack(const std::string& pack, uint32_t world, size_t& matched, std::string* err) {
    matched = 0u;
    if (world == 0u) return fail(err, "a TP world of 0 ranks");
    if (mtp_pack_viewed(pack, world)) return validate_mtp_view(pack, world, matched, err);
    for (uint32_t r = 0; r < world; ++r) {
        mtp::MtpGraphPlan plan;
        std::string       why;
        const std::string path = pack + "/rank" + std::to_string(r) + ".bnzw";
        load::PackTable   table;
        if (!mtp::MtpGraphPlan::build(mtp::kDefaultMtpMaxSlots, plan, &why, world, r) ||
            (table = load::pack_table(path, &why)) == nullptr || !check_rank_toc(*table, plan, matched, &why)) {
            return fail(err, "rank " + std::to_string(r) + ": " + why);
        }
    }
    return true;
}

std::string mtp_tensor_name(const std::string& name, uint32_t backbone_layers) {
    return cd::stage_tensor_name(name, backbone_layers);
}

uint32_t mtp_backbone_layers(const ge::LayerGraph& graph) noexcept {
    return cd::stage_backbone_layers(graph, mtp::kDefaultMtpStages);
}

std::vector<WeightSlot> mtp_weight_slots(const ge::LayerGraph& graph) {
    const uint32_t          base = mtp_backbone_layers(graph);
    std::vector<WeightSlot> out  = weight_slots(graph);
    for (WeightSlot& s : out) {
        s.tensor = mtp_tensor_name(s.tensor, base);
        if (s.use == SlotUse::Source) s.key = s.tensor;
    }
    add_mtp_head_slots(graph, out);
    return out;
}

bool mtp_kv_layout(const ge::LayerGraph& draft, uint32_t ring, std::vector<DenseKvVa>& layers, KvPoolLayout& pool,
                   std::string* err) {
    const uint32_t base  = mtp_backbone_layers(draft);
    const uint32_t block = ge::kDsv41KvBlockTokens;
    layers               = sink_layers(draft);
    layers.erase(std::remove_if(layers.begin(), layers.end(),
                                [base](const DenseKvVa& kv) { return kv.layer < static_cast<int32_t>(base); }),
                 layers.end());
    if (layers.empty() || ring < mtp::kDefaultMtpSlidingWindow + mtp::kDefaultMtpBlockSize) {
        return fail(err, "DSpark rings: the graph has no stage attention layer, or a ring of " + std::to_string(ring) +
                             " rows holds no window and draft block");
    }
    const uint32_t blocks = (ring + block - 1u) / block;
    pool                  = KvPoolLayout{};
    pool.rows             = blocks * block * static_cast<uint32_t>(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const uint32_t first = static_cast<uint32_t>(i) * blocks * block;
        pool.ring_row.push_back(first);
        pool.read.emplace_back();
        pool.write.emplace_back();
        for (uint32_t b = 0; b < blocks; ++b) pool.read.back().push_back(static_cast<int32_t>(first / block + b));
        DenseKvVa& kv  = layers[i];
        kv.ring        = ring;
        kv.read_split  = false;
        kv.pool_rows   = pool.rows;
        kv.read_blocks = blocks;
    }
    return true;
}

void MtpRing::taken_back(const mtp::KvRollbackPlan& plan) {
    if (!plan.valid || plan.stages.empty()) return;
    core_.invalidate_rows(plan.stages.front().truncated_ring_rows);
}

bool MtpRing::draft_lists(int32_t p, uint32_t block, uint32_t width, std::vector<int32_t>& meta,
                          std::vector<int32_t>& list, std::string* err) const {
    if (p < 0) return fail(err, "DSpark draft lists: position " + std::to_string(p));
    const mtp::DraftAttnMask m = mtp::build_draft_attn_mask(uint32_t(p), block, core_.window(), core_.ring());
    if (!m.valid) return fail(err, "DSpark draft lists: " + m.error);
    return core_.format_draft_lists(p, block, width, m.active_ring_rows, m.window_len, meta, list, err);
}

std::vector<std::pair<int32_t, uint32_t>> mtp_commit_runs(const MtpRing& ring, const MtpTapLog& log, int32_t end,
                                                          uint32_t max_rows) {
    return cd::stage_commit_runs(ring.stage_ring(), log.tap_log(), end, max_rows);
}

bool load_markov_tables(const std::string& rank_file, MarkovTables& out, std::string* err) {
    return cd::load_pair_head_tables(rank_file, mtp::kDefaultMtpStages, mtp::kDefaultMtpVocab,
                                     mtp::kDefaultMtpMarkovRank, "DSpark Markov head", out, err);
}

}  // namespace banz::dsv41
