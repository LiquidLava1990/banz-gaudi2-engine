// Core step chain synthetic image builder (engine/include/banz/core/chain/synthetic_ecb.hpp), host only:
//   layout:  chunk 0 the dynamic NOP, chunk 1 the static list, the payload after it; counts of ops and barriers.
//   scan:    the core scanner finds every sentinel address and SRF word the ops carry, at the image offsets.
//   op9:     a wave op 9 is an 8 byte record naming its control core when asked, a plain MME block when not.
//   dyn:     a dynamic HBM TPC trigger needs a valid recipe base 1 address and becomes an absolute base 1 entry.
//   types:   both model forwarders build through the core builder.
#include "banz/core/chain/ecb_scan.hpp"
#include "banz/core/chain/synthetic_ecb.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_qwen4_direct_decode.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using banz::core::SyntheticEcbOptions;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    g_fails += ok ? 0 : 1;
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    std::fflush(stdout);
}

struct ToySite {
    uint32_t off_lo = 0u;
    uint64_t value  = 0u;
    bool     is_srf = false;
};

struct ToyCodec {
    using Site = ToySite;
    bool srf(uint32_t word, uint32_t off, Site& out) const noexcept {
        if ((word >> 16u) != 0x5E00u) return false;
        out = Site{off, word, true};
        return true;
    }
    bool va(uint64_t va, uint32_t off_lo, uint32_t, Site& out) const noexcept {
        if ((va >> 32u) != 0xABCDu) return false;
        out = Site{off_lo, va, false};
        return true;
    }
};

::ge::ChainOpSpec tpc_op(uint64_t va, uint32_t srf, uint32_t wait) {
    ::ge::ChainOpSpec op{};
    op.engine_group = ::ge::kScalGroupTpc;
    op.wait_sob_mask = wait;
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(va);
    t.base_addr_high = static_cast<uint32_t>(va >> 32u);
    op.tpc.tensors.push_back(t);
    op.tpc.srfs = {srf};
    return op;
}

::ge::ChainOpSpec mme_op(uint64_t cout) {
    ::ge::ChainOpSpec op{};
    op.engine_group   = ::ge::kScalGroupMme;
    op.mme_addr_cout1 = cout;
    return op;
}

uint32_t u32(const std::vector<uint8_t>& img, uint32_t off) {
    uint32_t v = 0u;
    std::memcpy(&v, img.data() + off, 4u);
    return v;
}

void test_layout_and_scan() {
    const std::vector<::ge::ChainOpSpec> ops = {tpc_op(0x0000ABCD00001000ULL, 0x5E000002u, 1u),
                                                mme_op(0x0000ABCD00002000ULL)};
    ::ge::CompiledChainImages out{};
    std::string               err;
    check(banz::core::build_synthetic_chain_ecb(ops, out, SyntheticEcbOptions{}, &err), "layout: builds");
    check(out.op_count == 2u && out.tpc_op_count == 1u && out.mme_op_count == 1u && out.barrier_count == 1u,
          "layout: op, TPC, MME and barrier counts");
    check(out.tpc_stat_chunks == 1u && (u32(out.tpc_img, 0u) & 0xFu) == ::ge::kEcbListSize &&
              (u32(out.tpc_img, 4u) & 0xFu) == ::ge::kEcbNop && out.tpc_img.size() % ::ge::kEcbChunkBytes == 0u,
          "layout: dynamic list then static list, whole chunks");
    std::vector<ToySite> tpc;
    std::vector<ToySite> mme;
    check(banz::core::scan_ecb_image_for_patches(out.tpc_img, out.tpc_stat_chunks, 0u, 1u, false, ToyCodec{}, tpc) &&
              tpc.size() == 2u && tpc[0].value == 0x0000ABCD00001000ULL && tpc[1].is_srf && tpc[1].value == 0x5E000002u,
          "scan: the TPC tensor address and the SRF word");
    check(banz::core::scan_ecb_image_for_patches(out.mme_img, out.mme_stat_chunks, 0u, 1u, true, ToyCodec{}, mme) &&
              mme.size() == 1u && mme[0].value == 0x0000ABCD00002000ULL,
          "scan: the MME output base address");
}

void test_op9() {
    ::ge::WaveMmeOp9ChainSpec spec{};
    spec.ctrl_core_addr   = 0x40001000u;
    ::ge::ChainOpSpec op  = mme_op(0u);
    op.kind               = ::ge::ChainOpKind::kWaveMmeOp9;
    op.wave_op9           = &spec;
    ::ge::CompiledChainImages on{};
    ::ge::CompiledChainImages off{};
    SyntheticEcbOptions       with{};
    with.wave_op9 = true;
    check(banz::core::build_synthetic_chain_ecb({op}, on, with) && on.wave_op9_count == 1u &&
              u32(on.mme_img, ::ge::kEcbChunkBytes + 4u) == static_cast<uint32_t>(::ge::kEcbCmdBanzMoeExec) &&
              u32(on.mme_img, ::ge::kEcbChunkBytes + 8u) == 0x40001000u,
          "op9: an 8 byte record with the control core address");
    check(banz::core::build_synthetic_chain_ecb({op}, off, SyntheticEcbOptions{}) && off.wave_op9_count == 0u &&
              (u32(off.mme_img, ::ge::kEcbChunkBytes + 4u) & 0xFu) == ::ge::kEcbStaticDescV2,
          "op9: a plain MME block when not asked");
}

void test_dyn() {
    ::ge::ChainOpSpec op = tpc_op(0u, 0u, 0u);
    op.flags             = ::ge::kChainOpDynHbmTpcTrigger;
    op.dyn_tpc_qman_off  = 0x100u;
    op.dyn_tpc_qman_size = 64u;
    ::ge::CompiledChainImages out{};
    std::string               err;
    check(!banz::core::build_synthetic_chain_ecb({op}, out, SyntheticEcbOptions{}, &err) &&
              err == "Synthetic kChainOpDynHbmTpcTrigger requires valid HBM tpc_rw_qman_hbm_va",
          "dyn: refused without a recipe base 1 address");
}

void test_types() {
    const std::vector<::ge::ChainOpSpec> ops = {tpc_op(0x0000ABCD00001000ULL, 0x5E000002u, 0u)};
    ::ge::CompiledChainImages core{};
    ::ge::CompiledChainImages ds{};
    ::ge::CompiledChainImages q4{};
    banz::core::build_synthetic_chain_ecb(ops, core, SyntheticEcbOptions{});
    check(banz::dsv41::detail_ecb::build_synthetic_chain_ecb(ops, ds) && ds.tpc_img == core.tpc_img,
          "types: first model forwarder builds the core image");
    check(banz::qwen4::detail_ecb::build_synthetic_chain_ecb(ops, q4) && q4.tpc_img == core.tpc_img,
          "types: second model forwarder builds the core image");
}

}  // namespace

int main() {
    test_layout_and_scan();
    test_op9();
    test_dyn();
    test_types();
    std::printf("test_core_chain_synth: %d of %d\n", g_checks - g_fails, g_checks);
    return g_fails == 0 ? 0 : 1;
}
