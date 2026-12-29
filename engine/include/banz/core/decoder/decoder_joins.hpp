// SPDX-License-Identifier: Apache-2.0
// Launches of a row decoder's step joined or cut by the step's size, where the graph has one form for all sizes. The
// launches read and write the same buffers; nothing of a model is named. All are off by default.
//
// Join (BANZ_CORE_FUSE_LAUNCHES part "act", banz/core/step_fusions.hpp): the scales behind a gate and up matrix, the
// peaks and the codes of its SwiGLU run as one launch of ge::kScaledRowQuantKernel, byte for byte. A row is one core's
// work there, so only steps of kJoinRows rows and more take it; smaller ones keep each row cut over the cores.
//
// Cut (BANZ_CORE_DECODER_MATRIX_CUT=<rows>:<outputs>[:<least bytes>]): in the chains of a step, an FP8 matrix product of at
// most <rows> rows runs as pieces of <outputs> outputs side by side, when a piece reads at least <least bytes> of weights
// (kLeastPieceBytes). The weights stay where they are. The products are those of the whole launch.
//
// Fused quant (BANZ_CORE_FUSED_ROW_QUANT_F8, 1 or on; binders::fused_row_quant_f8_from_env): a plain row quant and the
// launch right before it, whose BF16 rows only the quant reads, as one launch:
//   gate  sigmoid_mul_bf16 (gate_mode 0), quant            -> core_fused_sigmoid_mul_row_quant_f8
//   norm  residual_add_rms_norm_bf16 (dual output), quant  -> core_fused_scale_norm_row_quant_f8
//   post  banz_norm_add_norm_bf16, quant                   -> core_fused_post_norm_row_quant_f8
// Gate and norm skip the BF16 round between launches, so codes may differ in the last place: near, not byte
// for byte. The norm kernel scales `x` by one FP32 a row. A decoder's own scales (ge::kBlockScaleKernel: FP32 rows, one
// scale a 128 outputs) are not that and stay a launch of their own; the caller gives a buffer of ones, a row each.
// DecoderRank runs them at every step size and logs how many (place_fused): the one launch at the first record's place, so
// the stream a norm leaves is there for whoever reads it before the quant. With BANZ_CORE_FUSE_LAUNCHES part "norms" most
// norms are part of ge::kNormAddNormKernel. Post keeps its BF16 rounds, including the quant input, on the core.
// The kernels are optional: load_decoder_kernels names a missing file and its pairs stay two launches.
// A caller holds what the first launch reads until the quant has run (act::PlanInput::holds, {lead, quant}); without that the
// plan may give those bytes to the codes, and the pair is refused.
#pragma once

#include "banz/activation_plan.hpp"
#include "banz/core/decoder/chain_autofuse.hpp"
#include "banz/core/decoder/qkv_rope_kvwrite.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::decoder {

// Simulator, width 19,968: a joined row is 26 thousand cycles on one core, the three launches 58 thousand over all.
inline constexpr uint32_t kJoinRows        = 12u;
inline constexpr uint32_t kLeastPieceBytes = 6u << 20u;  // card bench mb2: 4 MB pieces lost, 6.5 MB pieces won

// The three records of a joined launch, by plan position; the codes' record launches it.
struct ScaledQuant {
    uint32_t scale = 0u, peaks = 0u, codes = 0u;
};

// Every scale record right before the two passes of a cut row quant.
std::vector<ScaledQuant> scaled_quants(const StepExecTrace& trace);

// Those whose buffers and width the plan confirms: the passes read what the scale wrote, the kernel takes the width.
std::vector<ScaledQuant> joinable(const std::vector<ScaledQuant>& found, const act::ActivationPlan& plan);

// The joined launch of two bound ones, the scale's and the codes'.
ge::TpcLaunchParams join_scaled_quant(const ge::TpcLaunchParams& scale, const ge::TpcLaunchParams& codes,
                                      const ge::TpcKernelSlot& kernel);

enum class FusedQuantKind : uint8_t { Gate = 0u, Norm = 1u, PostNorm = 2u };

// The two records of a fused quant, by plan position; the lead's record launches it.
struct FusedQuant {
    FusedQuantKind kind = FusedQuantKind::Gate;
    uint32_t       lead = 0u, quant = 0u;
};

// The kernels' slots as TpcKernelRegistry::find gives them; null, not loaded or without an address: pairs stay as they are.
struct FusedQuantSlots {
    const ge::TpcKernelSlot* gate = nullptr;
    const ge::TpcKernelSlot* norm = nullptr;
    const ge::TpcKernelSlot* post_norm = nullptr;

    const ge::TpcKernelSlot* get(FusedQuantKind kind) const noexcept {
        if (kind == FusedQuantKind::PostNorm) return post_norm;
        return kind == FusedQuantKind::Gate ? gate : norm;
    }
};

const char*    fused_quant_kernel(FusedQuantKind kind) noexcept;
constexpr bool fused_quant_takes(uint32_t width) noexcept { return width >= 128u && width % 128u == 0u; }

// Every gate or dual output norm right before a row quant of its layer, lane and rows. None with the switch off.
std::vector<FusedQuant> fused_quants(const StepExecTrace& trace);

// Those the plan and the slots confirm: whole dense rows of one width and count, the quant reads what the first launch
// wrote and nothing reads it later, no written buffer lies on one the kernel reads (but the residual, kept in place).
std::vector<FusedQuant> joinable(const std::vector<FusedQuant>& found, const act::ActivationPlan& plan,
                                 const FusedQuantSlots& slots);

// The fused launch of two bound ones, by the same rules on their addresses. False (err says why, `out` stays as it was)
// when they do not fit: the caller then launches the two.
bool join_gate_quant(const ge::TpcLaunchParams& gate, const ge::TpcLaunchParams& quant, const ge::TpcKernelSlot* kernel,
                     ge::TpcLaunchParams& out, std::string* err);
// `ones_va`: FP32 1.0 for each row.
bool join_norm_quant(const ge::TpcLaunchParams& norm, const ge::TpcLaunchParams& quant, uint64_t ones_va,
                     const ge::TpcKernelSlot* kernel, ge::TpcLaunchParams& out, std::string* err);

bool join_post_norm_quant(const ge::TpcLaunchParams& norm, const ge::TpcLaunchParams& quant,
                          const ge::TpcKernelSlot* kernel, ge::TpcLaunchParams& out, std::string* err);

// Opt in only for a compensated head step, a private K intermediate and two
// fine writers sharing a unique destination map. Hold all inputs at the lead.
// False preserves out and all three original records.
bool join_qkv_rope_kvwrite(bool enabled, const qkv::Shape& shape, const qkv::Buffers& buffers,
                           const ge::TpcKernelSlot* kernel, ge::TpcLaunchParams& out,
                           std::string* err);

// Live join (BANZ_CORE_FUSED_QKV_ROPE_KV_WRITE, 1 or on; off by default): a layer's query rope, key rope and two ring
// writes as one launch of qkv::name, in steps of at most kQkvJoinMostRows rows. Card 4 gate 2, all 18 cases byte for
// byte: R=1 21.61 to 17.27 us, R=5 25.87 to 22.39 us won; R=64 87.4 to 91.1 us and R=256 288.8 to 314.2 us lost. The
// launch runs at the place of the group's last record and the others run nothing. A group the plan or the binder does
// not confirm, a step above the bound, the switch off or the kernel missing: every record runs as it is.
inline constexpr char     kFusedQkvEnv[]   = "BANZ_CORE_FUSED_QKV_ROPE_KV_WRITE";
inline constexpr uint32_t kQkvJoinMostRows = 16u;

bool           fused_qkv_from_env() noexcept;
constexpr bool qkv_join_takes(uint32_t rows) noexcept { return rows > 0u && rows <= kQkvJoinMostRows; }

// What a step tells the search: its rows, the KV heads of a rank, the plan buffer of the rows' positions (past the
// plan's buffers: none, and no group is found).
struct QkvStep {
    uint32_t rows = 0u, kv_heads = 0u;
    size_t   positions = 0u;
    bool     decoder_norms = false;  // live routes: absorb both in-place RMSNorm records
};

// One layer's group, by plan position and plan buffer. q_rope == k_rope: one rope turns both; k == k_rot: the keys
// turn in place.
struct QkvGroup {
    uint32_t q_rope = 0u, k_rope = 0u, k_write = 0u, v_write = 0u, attention = 0u;
    size_t   q = 0u, k = 0u, v = 0u, q_out = 0u, k_rot = 0u;
    uint32_t q_heads = 0u;
    uint32_t q_norm = 0u, k_norm = 0u;  // populated only for decoder_norms

    uint32_t last() const noexcept { return std::max({q_rope, k_rope, k_write, v_write}); }
    bool     has(uint32_t at) const noexcept { return at == q_rope || at == k_rope || at == k_write || at == v_write; }
};

// Every group the records and the plan confirm: the key write ("attn_k_write") and the value write of a layer, the first
// attention after both reading "q", the ropes (they read "table" and "positions") that wrote that and the key write's
// "src". All of `step.rows` rows, whole BF16 buffers; the group reads only its queries, keys, values and positions and
// writes only the turned rows; nothing else uses those until the last record, and the turned keys never after. None
// above kQkvJoinMostRows rows.
std::vector<QkvGroup> qkv_groups(const StepExecTrace& trace, const act::ActivationPlan& plan, const QkvStep& step);

// Head RMSNorm epsilon for core_fused_qkv_rope_kv_write (verified assumption A3: banz_ring_kv_write_fp4 carries no
// SRFs; the fused kernel SRF is the unweighted Q/K RMSNorm epsilon). Requires both norm payloads present, unweighted
// (no_weight == true), hidden_size == 128, and matching positive normal eps below 1.
bool qkv_epsilon(const ge::OpNormPayload* q_norm, const ge::OpNormPayload* k_norm, float& out,
                 std::string* why = nullptr);

struct MatrixCut {
    uint32_t rows = 0u, outputs = 0u, least_bytes = kLeastPieceBytes;  // 0 rows: off

    bool takes(const ge::MmeShapeKey& key) const noexcept;
    // The shape of the piece from output `first` on.
    ge::MmeShapeKey piece(const ge::MmeShapeKey& key, uint32_t first) const noexcept;
};

// False (err names the text) for anything but the form above; empty or "0" is off.
bool matrix_cut_from(const std::string& text, MatrixCut& out, std::string* err);

}  // namespace banz::core::decoder
