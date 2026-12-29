// CTest core_chain_build: one core build of a direct step chain for every model (banz/core/chain/chain_stage.hpp):
//   options: step_chain_options gives, from a model's choices (cold or warm entry, cache invalidate skips, MME
//            back to back without EB, recipe base 1 of dynamic HBM QMAN stages), the options both step chains built
//            by hand before the move (kept below word for word as the oracle, old_dd_* and old_q4_*), field by field.
//   staging: stage_scanned_chain scans both compiled images with the model's sentinel codec, takes the header and
//            stages the images; the chain each engine ends with (sites, header, images, its own facts) equals the old
//            engine's for chains of both models' sentinels, warm and cold, an arena refusal (same verdict and text)
//            and a dynamic HBM QMAN TPC image (scan skips its recipe base 1 block, sites dropped, image in HBM).
// Host only: images from the core synthetic chain builder, CPU arenas, fake HBM staging.
#include "banz/core/chain/chain_stage.hpp"
#include "banz/core/chain/synthetic_ecb.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_qwen4_direct_decode.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace cc = banz::core::chain;
namespace ds = banz::dsv41;
namespace q4 = banz::qwen4;
using banz::core::HostEcbArena;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    if (g_fails <= 30) std::printf("FAIL %s\n", what.c_str());
}

// ---- oracle: the option blocks of both engines before the move ----

::ge::ChainBuildOptions old_dd_options(bool cold_entry, bool smart_cache_inv, uint64_t mme_rw, uint64_t tpc_rw) {
        ::ge::ChainBuildOptions opts{};
        opts.use_tpc_auto_signal           = true;
        opts.enable_shadow_preload         = true;
        opts.omit_mme_qman_delay           = true;
        opts.in_chain_sob_reset            = true;
        opts.initial_cold_icache           = cold_entry;
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_mme_hw_autosignal      = true;
        opts.enable_qman_compaction        = true;
        opts.enable_qman_delta_compaction  = false; // Keep explicit tensor/MME base packets for O(1) patching
        opts.enable_smart_cache_inv        = smart_cache_inv;
        opts.mme_rw_qman_hbm_va            = mme_rw;
        opts.tpc_rw_qman_hbm_va            = tpc_rw;
        return opts;
}

::ge::ChainBuildOptions old_q4_options(bool mme_b2b_no_eb) {
        ::ge::ChainBuildOptions opts{};
        opts.use_tpc_auto_signal           = true;
        opts.enable_shadow_preload         = true;
        opts.omit_mme_qman_delay           = true;
        opts.in_chain_sob_reset            = true;
        opts.initial_cold_icache           = true;  // First op on each TPC after prefill must invalidate I-cache.
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_mme_hw_autosignal      = true;
        opts.enable_mme_b2b_no_eb          = mme_b2b_no_eb;
        opts.enable_qman_compaction        = true;
        opts.enable_qman_delta_compaction  = false; // Preserve explicit tensor/MME base packets for O(1) patching
        return opts;
}

// ---- oracle: the staging of both engines after their compile (members turned into free functions) ----

bool old_dd_stage(const cc::ChainBackend& backend_, HostEcbArena& host_ecb_, const ::ge::CompiledChainImages& compiled,
                  uint64_t uniform_isa, bool cold_entry, ds::PatchedHostEcbChain& out, std::string* err) {
        ds::PatchedHostEcbChain ch{};
        if (!compiled.tpc_img.empty() &&
            !ds::detail_ecb::scan_ecb_image_for_patches(
                compiled.tpc_img, compiled.tpc_stat_chunks, compiled.tpc_eng_off_chunks,
                backend_.num_tpc, compiled.tpc_single_static, /*is_mme=*/false, ch.patches.tpc_sites, err,
                /*has_dyn_hbm_qman=*/compiled.dyn_hbm_tpc_count > 0u)) {
            return false;
        }
        if (!compiled.mme_img.empty() &&
            !ds::detail_ecb::scan_ecb_image_for_patches(
                compiled.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks,
                backend_.num_mme, compiled.mme_single_static, /*is_mme=*/true, ch.patches.mme_sites, err,
                /*has_dyn_hbm_qman=*/compiled.dyn_hbm_qman_count > 0u)) {
            return false;
        }
        ::banz::core::chain::take_compiled_header(compiled, backend_, ch);
        ch.uniform_isa   = uniform_isa;
        ch.warm_entry    = !cold_entry;
        if (!::banz::core::chain::stage_compiled_images(compiled, backend_, host_ecb_, ch, err)) return false;

        ch.valid = ch.prepared.valid();
        out      = std::move(ch);
        return out.valid;
}

bool old_q4_stage(const cc::ChainBackend& backend_, HostEcbArena& host_ecb_, const ::ge::CompiledChainImages& compiled,
                  q4::PatchedHostEcbChain& out, std::string* err) {
        q4::Qwen4PatchTable pt{};
        if (!compiled.tpc_img.empty()) {
            if (!q4::detail_ecb::scan_ecb_image_for_patches(
                    compiled.tpc_img, compiled.tpc_stat_chunks, compiled.tpc_eng_off_chunks,
                    backend_.num_tpc, compiled.tpc_single_static, /*is_mme=*/false, pt.tpc_sites, err)) {
                return false;
            }
        }
        if (!compiled.mme_img.empty()) {
            if (!q4::detail_ecb::scan_ecb_image_for_patches(
                    compiled.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks,
                    backend_.num_mme, compiled.mme_single_static, /*is_mme=*/true, pt.mme_sites, err)) {
                return false;
            }
        }

        q4::PatchedHostEcbChain ch{};
        ch.patches = std::move(pt);
        ::banz::core::chain::take_compiled_header(compiled, backend_, ch);
        ch.wave_op9_count = compiled.wave_op9_count;
        if (!::banz::core::chain::stage_compiled_images(compiled, backend_, host_ecb_, ch, err)) return false;

        ch.valid = ch.prepared.valid();
        out      = std::move(ch);
        return out.valid;
}

// ---- the core path as each engine calls it after the move ----

bool new_dd_stage(const cc::ChainBackend& b, HostEcbArena& arena, const ::ge::CompiledChainImages& c,
                  uint64_t uniform_isa, bool cold_entry, ds::PatchedHostEcbChain& out, std::string* err) {
    ds::PatchedHostEcbChain ch{};
    ch.uniform_isa = uniform_isa;
    ch.warm_entry  = !cold_entry;
    if (!cc::stage_scanned_chain(c, b, arena, ds::detail_ecb::EcbSentinelCodec{}, ch, err)) return false;
    out = std::move(ch);
    return out.valid;
}

bool new_q4_stage(const cc::ChainBackend& b, HostEcbArena& arena, const ::ge::CompiledChainImages& c,
                  q4::PatchedHostEcbChain& out, std::string* err) {
    q4::PatchedHostEcbChain ch{};
    ch.wave_op9_count = c.wave_op9_count;
    if (!cc::stage_scanned_chain(c, b, arena, q4::detail_ecb::SentinelCodec{}, ch, err)) return false;
    out = std::move(ch);
    return out.valid;
}

// ---- equality ----

bool same_options(const ::ge::ChainBuildOptions& a, const ::ge::ChainBuildOptions& b) {
    return a.use_tpc_auto_signal == b.use_tpc_auto_signal && a.enable_shadow_preload == b.enable_shadow_preload &&
           a.omit_mme_qman_delay == b.omit_mme_qman_delay && a.in_chain_sob_reset == b.in_chain_sob_reset &&
           a.initial_cold_icache == b.initial_cold_icache && a.rotate_single_box_tpc == b.rotate_single_box_tpc &&
           a.enable_tpc_shadow_preload_fix == b.enable_tpc_shadow_preload_fix &&
           a.enable_mme_hw_autosignal == b.enable_mme_hw_autosignal &&
           a.enable_qman_compaction == b.enable_qman_compaction &&
           a.enable_qman_delta_compaction == b.enable_qman_delta_compaction &&
           a.enable_mme_b2b_no_eb == b.enable_mme_b2b_no_eb &&
           a.enable_tpc_icache_prefetch == b.enable_tpc_icache_prefetch &&
           a.enable_smart_cache_inv == b.enable_smart_cache_inv &&
           a.tpc_icache_prefetch_kb == b.tpc_icache_prefetch_kb &&
           a.tpc_icache_prefetch_wait == b.tpc_icache_prefetch_wait && a.tpc_code_load == b.tpc_code_load &&
           a.min_hbm_slab_free_bytes == b.min_hbm_slab_free_bytes && a.mme_rw_qman_hbm_va == b.mme_rw_qman_hbm_va &&
           a.tpc_rw_qman_hbm_va == b.tpc_rw_qman_hbm_va;
}

bool same_site(const ds::EcbPatchSite& a, const ds::EcbPatchSite& b) {
    return a.tag == b.tag && a.offset_lo == b.offset_lo && a.offset_hi == b.offset_hi && a.addend == b.addend &&
           a.is_srf == b.is_srf && a.exp_slot == b.exp_slot && a.exp_kind == b.exp_kind;
}

bool same_site(const q4::Qwen4PatchSite& a, const q4::Qwen4PatchSite& b) {
    return a.tag == b.tag && a.layer_idx == b.layer_idx && a.offset_lo == b.offset_lo && a.offset_hi == b.offset_hi &&
           a.addend == b.addend && a.is_srf == b.is_srf;
}

template <typename Site>
bool same_sites(const std::vector<Site>& a, const std::vector<Site>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (!same_site(a[i], b[i])) return false;
    }
    return true;
}

bool same_bytes(const uint8_t* a, const uint8_t* b, size_t n) {
    if (a == nullptr || b == nullptr) return a == b;
    return std::memcmp(a, b, n) == 0;
}

template <typename Chain>
bool same_chain(const Chain& a, const Chain& b) {
    const ::ge::PreparedChain& p = a.prepared;
    const ::ge::PreparedChain& q = b.prepared;
    const bool head = p.owner_scal == q.owner_scal && p.owner_instance_id == q.owner_instance_id &&
                      p.kernel_epoch == q.kernel_epoch && p.op_count == q.op_count &&
                      p.tpc_op_count == q.tpc_op_count && p.mme_op_count == q.mme_op_count &&
                      p.wave_op9_count == q.wave_op9_count && p.dyn_hbm_qman_count == q.dyn_hbm_qman_count &&
                      p.dyn_hbm_tpc_count == q.dyn_hbm_tpc_count && p.barrier_count == q.barrier_count &&
                      p.in_chain_sob_reset == q.in_chain_sob_reset && p.used_sobs == q.used_sobs &&
                      p.mme_rw_qman_hbm_va == q.mme_rw_qman_hbm_va && p.tpc_rw_qman_hbm_va == q.tpc_rw_qman_hbm_va;
    const bool imgs = p.tpc_exec_dev_va == q.tpc_exec_dev_va && p.tpc_dyn_core_addr == q.tpc_dyn_core_addr &&
                      p.tpc_stat_chunks == q.tpc_stat_chunks && p.tpc_image_bytes == q.tpc_image_bytes &&
                      p.tpc_scal_buf == q.tpc_scal_buf && p.mme_exec_dev_va == q.mme_exec_dev_va &&
                      p.mme_dyn_core_addr == q.mme_dyn_core_addr && p.mme_image_bytes == q.mme_image_bytes &&
                      same_bytes(a.tpc_host_ptr, b.tpc_host_ptr, p.tpc_image_bytes) &&
                      same_bytes(a.mme_host_ptr, b.mme_host_ptr, p.mme_image_bytes);
    const bool rest = a.valid == b.valid && a.op_count == b.op_count && a.barrier_count == b.barrier_count &&
                      same_sites(a.patches.tpc_sites, b.patches.tpc_sites) &&
                      same_sites(a.patches.mme_sites, b.patches.mme_sites);
    return head && imgs && rest;
}

// ---- chains with each model's sentinels ----

::ge::ChainOpSpec tpc_op(uint64_t kernel, std::vector<uint64_t> vas, std::vector<uint32_t> srfs) {
    ::ge::ChainOpSpec op{};
    op.engine_group           = ::ge::kScalGroupTpc;
    op.tpc.kernel_text_hbm_va = kernel;
    for (const uint64_t va : vas) {
        ::ge::BlockTpcTensor t{};
        t.base_addr_low  = static_cast<uint32_t>(va);
        t.base_addr_high = static_cast<uint32_t>(va >> 32u);
        op.tpc.tensors.push_back(t);
    }
    op.tpc.srfs = std::move(srfs);
    return op;
}

::ge::ChainOpSpec mme_op(uint64_t cout) {
    ::ge::ChainOpSpec op{};
    op.engine_group   = ::ge::kScalGroupMme;
    op.mme_addr_cout1 = cout;
    return op;
}

std::vector<::ge::ChainOpSpec> dd_ops(uint32_t n) {
    std::vector<::ge::ChainOpSpec> ops;
    for (uint32_t i = 0u; i < n; ++i) {
        ops.push_back(tpc_op(0x1000ULL, {ds::make_ecb_sentinel_va(ds::EcbPatchTag::kWinKvAddr) + 0x40ULL * i,
                                         0x0000000012340000ULL},
                             {ds::make_ecb_sentinel_srf(ds::EcbPatchTag::kCompKvAddr), 7u}));
        ops.push_back(mme_op(ds::make_ecb_sentinel_va(ds::EcbPatchTag::kCompKvStateAddr) - 0x80ULL));
    }
    return ops;
}

std::vector<::ge::ChainOpSpec> q4_ops(uint32_t n) {
    std::vector<::ge::ChainOpSpec> ops;
    for (uint32_t i = 0u; i < n; ++i) {
        ops.push_back(tpc_op(0x2000ULL, {q4::make_q4_sentinel_va(q4::Qwen4PatchTag::kTokenIdsAddr) + 0x20ULL * i,
                                         q4::make_q4_sentinel_va(q4::Qwen4PatchTag::kSeqLensAddr, uint16_t(i % 40u))},
                             {q4::make_q4_sentinel_srf(q4::Qwen4PatchTag::kPositionsAddr, uint16_t(i % 40u)), 3u}));
        ops.push_back(mme_op(q4::make_q4_sentinel_va(q4::Qwen4PatchTag::kPositionsAddr, 2u) + 0x100ULL));
    }
    return ops;
}

cc::ChainBackend one_engine_backend() {
    cc::ChainBackend b{};
    b.owner_scal        = reinterpret_cast<void*>(uintptr_t{0x5CA1});
    b.owner_instance_id = 0x2E;
    b.kernel_epoch      = 9ULL;
    b.num_tpc           = 1u;  // the synthetic builder writes one engine's static list
    b.num_mme           = 1u;
    return b;
}

void check_options() {
    for (const bool cold : {true, false}) {
        for (const bool smart : {true, false}) {
            for (const uint64_t mme_rw : {0ULL, 0x0000'7F00'0000'0000ULL}) {
                cc::StepChainChoices c{};
                c.cold_entry         = cold;
                c.smart_cache_inv    = smart;
                c.mme_rw_qman_hbm_va = mme_rw;
                c.tpc_rw_qman_hbm_va = 0ULL;
                check(same_options(cc::step_chain_options(c), old_dd_options(cold, smart, mme_rw, 0ULL)),
                      "options: four card step chain cold " + std::to_string(cold) + " smart " +
                          std::to_string(smart) + " mme rw " + std::to_string(mme_rw != 0ULL));
            }
        }
    }
    for (const bool b2b : {true, false}) {
        cc::StepChainChoices c{};
        c.mme_b2b_no_eb = b2b;
        check(same_options(cc::step_chain_options(c), old_q4_options(b2b)),
              "options: other step chain b2b " + std::to_string(b2b));
    }
    check(same_options(cc::step_chain_options(cc::StepChainChoices{}), old_q4_options(false)) &&
              same_options(cc::step_chain_options(cc::StepChainChoices{}), old_dd_options(true, false, 0ULL, 0ULL)),
          "options: default choices are both chains' plain build");
}

void check_dd_staging() {
    for (uint32_t n = 1u; n <= 3u; ++n) {
        for (const bool cold : {true, false}) {
            const std::string tag = "dd n " + std::to_string(n) + " cold " +
                                    std::to_string(cold);
            ::ge::CompiledChainImages c{};
            std::string               e;
            check(ds::detail_ecb::build_synthetic_chain_ecb(dd_ops(n), c, &e), tag + " synthesized " + e);
            const cc::ChainBackend b = one_engine_backend();
            HostEcbArena a_old, a_new;
            check(a_old.init_cpu(1u << 20) && a_new.init_cpu(1u << 20), tag + " arenas");
            ds::PatchedHostEcbChain o{}, w{};
            std::string e_old, e_new;
            const bool r_old = old_dd_stage(b, a_old, c, 0x1000ULL, cold, o, &e_old);
            const bool r_new = new_dd_stage(b, a_new, c, 0x1000ULL, cold, w, &e_new);
            check(r_old && r_new, tag + " staged " + e_old + " | " + e_new);
            check(same_chain(o, w), tag + " same chain");
            check(o.uniform_isa == w.uniform_isa && o.warm_entry == w.warm_entry,
                  tag + " same engine facts");
            check(w.patches.tpc_sites.size() >= 2u * n && w.patches.mme_sites.size() == n,
                  tag + " sentinel sites found (" + std::to_string(w.patches.tpc_sites.size()) + ", " +
                      std::to_string(w.patches.mme_sites.size()) + ")");
        }
    }
}

void check_q4_staging() {
    for (uint32_t n = 1u; n <= 4u; ++n) {
        const std::string tag = "q4 n " + std::to_string(n);
        ::ge::CompiledChainImages c{};
        std::string               e;
        check(q4::detail_ecb::build_synthetic_chain_ecb(q4_ops(n), c, &e), tag + " synthesized " + e);
        const cc::ChainBackend b = one_engine_backend();
        HostEcbArena a_old, a_new;
        check(a_old.init_cpu(1u << 20) && a_new.init_cpu(1u << 20), tag + " arenas");
        q4::PatchedHostEcbChain o{}, w{};
        std::string e_old, e_new;
        const bool r_old = old_q4_stage(b, a_old, c, o, &e_old);
        const bool r_new = new_q4_stage(b, a_new, c, w, &e_new);
        check(r_old && r_new, tag + " staged " + e_old + " | " + e_new);
        check(same_chain(o, w) && o.wave_op9_count == w.wave_op9_count, tag + " same chain");
        check(w.patches.tpc_sites.size() == 3u * n && w.patches.mme_sites.size() == n,
              tag + " sentinel sites found (" + std::to_string(w.patches.tpc_sites.size()) + ", " +
                  std::to_string(w.patches.mme_sites.size()) + ")");
    }
}

void check_refusal() {
    ::ge::CompiledChainImages c{};
    check(ds::detail_ecb::build_synthetic_chain_ecb(dd_ops(2u), c), "refusal synthesized");
    c.tpc_img.resize(9u << 20, 0u);  // past the arena cap, after the scanned blocks
    const cc::ChainBackend b = one_engine_backend();
    HostEcbArena a_old, a_new;
    (void)a_old.init_cpu(1u << 20, 0x0000100080000000ULL, 0x50000000u, 4u << 20);
    (void)a_new.init_cpu(1u << 20, 0x0000100080000000ULL, 0x50000000u, 4u << 20);
    ds::PatchedHostEcbChain o{}, w{};
    std::string e_old, e_new;
    const bool r_old = old_dd_stage(b, a_old, c, 0x1000ULL, true, o, &e_old);
    const bool r_new = new_dd_stage(b, a_new, c, 0x1000ULL, true, w, &e_new);
    check(!r_old && !r_new && e_old == e_new && !e_new.empty(), "refusal: same verdict and text: " + e_new);
}

void check_dyn_hbm_tpc() {
    const uint64_t kRw = 0x0000'7F12'4000'0000ULL;
    ::ge::CompiledChainImages c{};
    check(ds::detail_ecb::build_synthetic_chain_ecb(dd_ops(1u), c), "dyn synthesized");
    c.dyn_hbm_tpc_count  = 1u;
    c.tpc_rw_qman_hbm_va = kRw;
    cc::ChainBackend b   = one_engine_backend();
    b.stage_hbm_tpc_fn   = [](const std::vector<uint8_t>& img, ::ge::PreparedChain& io, std::string*) {
        io.tpc_exec_dev_va = (io.tpc_rw_qman_hbm_va & 0xFFFFFFFF00000000ULL) | 0x02000000ULL;
        io.tpc_image_bytes = static_cast<uint32_t>(img.size());
        io.tpc_scal_buf    = reinterpret_cast<void*>(uintptr_t{0xB0F});
        return true;
    };
    int frees           = 0;
    b.free_hbm_chain_fn = [&frees](::ge::PreparedChain&) { ++frees; };
    HostEcbArena a_old, a_new;
    (void)a_old.init_cpu(1u << 20);
    (void)a_new.init_cpu(1u << 20);
    ds::PatchedHostEcbChain o{}, w{};
    std::string e_old, e_new;
    const bool r_old = old_dd_stage(b, a_old, c, 0x1000ULL, true, o, &e_old);
    const bool r_new = new_dd_stage(b, a_new, c, 0x1000ULL, true, w, &e_new);
    check(r_old == r_new && e_old == e_new, "dyn: same verdict " + e_old + " | " + e_new);
    check(same_chain(o, w), "dyn: same chain (image in HBM, TPC sites dropped)");
    check(w.patches.tpc_sites.empty() && w.tpc_host_ptr == nullptr, "dyn: TPC image not host patched");
}

}  // namespace

int main() {
    check_options();
    check_dd_staging();
    check_q4_staging();
    check_refusal();
    check_dyn_hbm_tpc();
    std::printf("core_chain_build: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
