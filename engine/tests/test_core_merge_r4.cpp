// SPDX-License-Identifier: Apache-2.0
// The core four row merge (banz/core/attention/merge_r4.hpp) and its seat in the shared prompt
// dispatch (core/attention/prefill_flash_dispatch.hpp, PrefillFlashConfig::merge_kernel_va). CPU only, no card.
//   1. kernel and ELF name.
//   2. merge_kernel_va 0: every merge launch takes the flash kernel.
//   3. merge_kernel_va set: every merge launch (key tile merges and the empty tile merge) takes the core build and every other
//      launch is unchanged, op by op, over tile counts 1 to 6, first and last tiles, shared and split keys, token and
//      head major output, ml written.
//   4. the resident template key and its hash tell the two merge kernels apart (a template is never replayed with the
//      other kernel baked in).

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz/core/attention/prefill_flash_dispatch.hpp"
#include "banz/core/attention/merge_r4.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
}

namespace bmf = banz_mme_flash;

constexpr uint64_t kFlashVa = 0x6000100000ULL;
constexpr uint64_t kMergeVa = 0x6000300000ULL;
constexpr uint64_t kSramBase = 0x1001000000ULL;
constexpr uint64_t kSramBudget = 44ULL << 20;

void check_names() {
    check(std::strcmp(banz::kCoreMergeR4Kernel, "banz_mme_prefill_flash_sink_r4_bf16") == 0, "kernel name");
    check(std::strcmp(banz::kCoreMergeR4Elf, "banz_mme_prefill_flash_sink_r4_bf16.o") == 0, "ELF file name");
}

struct Case {
    uint32_t n;            // key tiles in this chain
    bool     rst, fin;     // first and last tile of the query block
    bool     shared_kv, head_major, write_ml;
};

struct Emitted {
    std::vector<ge::ChainOpSpec>      ops;
    std::vector<bmf::detail::FlashTpcOpMeta> metas;
};

Emitted emit(const Case& c, uint64_t merge_va) {
    const uint32_t d_head = 256u, h_q = 16u, h_kv = 2u, bq = 64u, bk = 512u;
    const auto sp = bmf::FlashSramPlan::compute(kSramBase, kSramBudget, d_head, bq * (h_q / h_kv), bk, c.shared_kv,
                                                false);
    bmf::PrefillFlashConfig cfg{};
    cfg.d_head = d_head; cfg.h_q = h_q; cfg.h_kv = h_kv;
    cfg.t_q = bq * 3u; cfg.t_kv = bk * 8u; cfg.shared_kv = c.shared_kv;
    cfg.head_major = c.head_major; cfg.write_ml = c.write_ml;
    cfg.kv_format = bmf::PrefillKvFormat::kBf16Linear;
    cfg.bq_tokens = bq; cfg.bk_tokens = bk;
    cfg.merge_kernel_va = merge_va;
    bmf::PrefillFlashBuffers buf{};
    buf.q_bf16_va = 0x200000000ULL; buf.k_va = 0x210000000ULL;
    buf.v_va = 0x220000000ULL; buf.out_bf16_va = 0x230000000ULL; buf.out_ml_fp32_va = 0x240000000ULL;
    const auto d = bmf::detail::FlashResolvedDescriptors::build(cfg, buf, kFlashVa, sp, bq, bk, cfg.t_kv);
    ge::MmeDescriptorTemplate qk_t{}, pv_t{};
    Emitted e;
    uint32_t unm = 0u, sp1 = 0u;
    bmf::detail::emit_flash_kv_loop_ops(e.ops, &e.metas, d, cfg, &qk_t, &pv_t, 1u, bq, 2u * bq - 1u, true, 0u, c.n,
                                        /*include_stage_q=*/true, c.rst, c.fin, ge::ChainBarrierMode::kNone, &unm,
                                        &sp1);
    return e;
}

bool same_tensors(const ge::ChainOpSpec& a, const ge::ChainOpSpec& b) {
    return a.tpc.tensors.size() == b.tpc.tensors.size() &&
           (a.tpc.tensors.empty() ||
            std::memcmp(a.tpc.tensors.data(), b.tpc.tensors.data(),
                        a.tpc.tensors.size() * sizeof(a.tpc.tensors[0])) == 0);
}

// Everything but the TPC kernel address.
bool same_launch(const ge::ChainOpSpec& a, const ge::ChainOpSpec& b) {
    return a.engine_group == b.engine_group && a.wait_before == b.wait_before && a.signal_after == b.signal_after &&
           a.tpc.srfs == b.tpc.srfs && a.tpc.grid_size[0] == b.tpc.grid_size[0] &&
           a.tpc.box_size[0] == b.tpc.box_size[0] && same_tensors(a, b) && a.mme_tmpl == b.mme_tmpl &&
           a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b && a.mme_addr_c == b.mme_addr_c;
}

std::string name_of(const Case& c) {
    char s[96];
    std::snprintf(s, sizeof(s), "n=%u rst=%d fin=%d shared=%d head_major=%d ml=%d", c.n, int(c.rst), int(c.fin),
                  int(c.shared_kv), int(c.head_major), int(c.write_ml));
    return s;
}

// The TPC ops in order, each with its role from the metas (they come one a TPC op).
void check_case(const Case& c) {
    const Emitted off = emit(c, 0ULL), on = emit(c, kMergeVa);
    const std::string nm = name_of(c);
    check(off.ops.size() == on.ops.size() && off.metas.size() == on.metas.size(), nm + ": same op count");
    if (off.ops.size() != on.ops.size()) return;
    size_t tpc = 0u, merges = 0u;
    for (size_t i = 0u; i < off.ops.size(); ++i) {
        const ge::ChainOpSpec& a = off.ops[i];
        const ge::ChainOpSpec& b = on.ops[i];
        check(same_launch(a, b), nm + ": op " + std::to_string(i) + " launch unchanged");
        if (a.engine_group != ge::kScalGroupTpc) continue;
        const bool merge = tpc < off.metas.size() && off.metas[tpc].role == bmf::detail::FlashTpcOpRole::kMerge;
        ++tpc;
        if (!merge) {
            check(a.tpc.kernel_text_hbm_va == b.tpc.kernel_text_hbm_va, nm + ": non merge op keeps its kernel");
            continue;
        }
        ++merges;
        check(a.tpc.kernel_text_hbm_va == kFlashVa, nm + ": off, merge on the flash kernel");
        check(b.tpc.kernel_text_hbm_va == kMergeVa, nm + ": on, merge on the core build");
    }
    check(merges == c.n, nm + ": one merge a key tile (" + std::to_string(merges) + ")");
}

// A query block with no key tile: one softmax of nothing and one merge (reset and finalize) on the same kernel rule.
void check_empty_tile(bool head_major, bool write_ml) {
    const std::string nm = std::string("empty tile head_major=") + (head_major ? "1" : "0") + " ml=" +
                           (write_ml ? "1" : "0");
    std::vector<ge::ChainOpSpec> ops[2];
    std::vector<bmf::detail::FlashTpcOpMeta> metas[2];
    for (int side = 0; side < 2; ++side) {
        const uint32_t bq = 64u, bk = 512u;
        const auto sp = bmf::FlashSramPlan::compute(kSramBase, kSramBudget, 256u, bq * 8u, bk, false, false);
        bmf::PrefillFlashConfig cfg{};
        cfg.d_head = 256u; cfg.h_q = 16u; cfg.h_kv = 2u; cfg.t_q = bq; cfg.t_kv = bk;
        cfg.head_major = head_major; cfg.write_ml = write_ml;
        cfg.kv_format = bmf::PrefillKvFormat::kBf16Linear;
        cfg.merge_kernel_va = side == 0 ? 0ULL : kMergeVa;
        bmf::PrefillFlashBuffers buf{};
        buf.q_bf16_va = 0x200000000ULL; buf.out_bf16_va = 0x230000000ULL; buf.out_ml_fp32_va = 0x240000000ULL;
        const auto d = bmf::detail::FlashResolvedDescriptors::build(cfg, buf, kFlashVa, sp, bq, bk, cfg.t_kv);
        bmf::detail::emit_flash_empty_tile_ops(ops[side], &metas[side], d, cfg, 0u, 0u, ge::ChainBarrierMode::kNone);
    }
    check(ops[0].size() == 2u && ops[1].size() == 2u && metas[0].size() == 2u, nm + ": two ops");
    if (ops[0].size() != 2u || ops[1].size() != 2u || metas[0].size() != 2u) return;
    for (size_t i = 0u; i < 2u; ++i) check(same_launch(ops[0][i], ops[1][i]), nm + ": launch unchanged");
    check(metas[0][1].role == bmf::detail::FlashTpcOpRole::kEmptyMerge, nm + ": second op is the merge");
    check(ops[0][0].tpc.kernel_text_hbm_va == kFlashVa && ops[1][0].tpc.kernel_text_hbm_va == kFlashVa,
          nm + ": softmax stays on the flash kernel");
    check(ops[0][1].tpc.kernel_text_hbm_va == kFlashVa, nm + ": off, merge on the flash kernel");
    check(ops[1][1].tpc.kernel_text_hbm_va == kMergeVa, nm + ": on, merge on the core build");
}

void check_dispatch() {
    for (int bits = 0; bits < 4; ++bits) check_empty_tile((bits & 1) != 0, (bits & 2) != 0);
    for (uint32_t n = 1u; n <= 6u; ++n) {
        for (int bits = 0; bits < 32; ++bits) {
            check_case(Case{n, (bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0, (bits & 8) != 0, (bits & 16) != 0});
        }
    }
}

void check_template_key() {
    bmf::detail::ResidentTemplateKey a{}, b{};
    a.flash_kernel_va = b.flash_kernel_va = kFlashVa;
    b.merge_kernel_va = kMergeVa;
    check(!(a == b), "template keys differ by merge kernel");
    check(bmf::detail::ResidentTemplateKeyHash{}(a) != bmf::detail::ResidentTemplateKeyHash{}(b),
          "template key hashes differ by merge kernel");
    b.merge_kernel_va = 0ULL;
    check(a == b && bmf::detail::ResidentTemplateKeyHash{}(a) == bmf::detail::ResidentTemplateKeyHash{}(b),
          "merge kernel 0: key and hash as before");
}

}  // namespace

int main() {
    check_names();
    check_dispatch();
    check_template_key();
    std::printf("core_merge_r4: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
