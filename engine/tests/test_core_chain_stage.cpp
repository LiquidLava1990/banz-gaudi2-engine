// CTest core_chain_stage: the core staging of a compiled chain (banz/core/chain/chain_stage.hpp) gives the chain both
// step chains' own staging gave before the move (kept below word for word as the oracle, renamed old_dd_* for the four
// card step chain and old_q4_* for the other): header and counts, host_shared images through the Host-ECB arena (same
// device addresses, same bytes), the arena refusal, and for the four card chain the hbm_shared path (missing backend
// call, staging refused, address pair refused, staged; images given back and patch sites dropped the same way).
// Host only, CPU arenas, fake HBM staging.
#include "banz/core/chain/chain_stage.hpp"
#include "banz/core/chain/patched_chain.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace cc = banz::core::chain;
using banz::core::HostEcbArena;
using banz::core::HostEcbSlice;

int g_checks   = 0;
int g_failures = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    if (g_failures <= 20) std::printf("FAIL %s\n", what.c_str());
}

struct Table {
    std::vector<uint32_t> tpc_sites;
    std::vector<uint32_t> mme_sites;
};
struct Values {};
struct Chain : banz::core::PatchedHostChain<Table, Values> {
    uint32_t wave_op9_count = 0u;
};

// ---- oracle: the four card step chain (engine members turned into free functions over the arena and backend) ----

void old_dd_release_hbm_chain(const cc::ChainBackend& backend_, Chain& ch) noexcept {
        if (backend_.free_hbm_chain_fn &&
            (ch.prepared.mme_scal_buf != nullptr || ch.prepared.mme_slab_block.valid() ||
             ch.prepared.tpc_scal_buf != nullptr || ch.prepared.tpc_slab_block.valid())) {
            backend_.free_hbm_chain_fn(ch.prepared);
        }
}

bool old_dd_stage_host_ecb(HostEcbArena& host_ecb_, const std::vector<uint8_t>& img, const char* kind,
                           HostEcbSlice& out, std::string* err) {
        out = host_ecb_.alloc(img.size());
        if (out.valid()) {
            std::memcpy(out.host_ptr, img.data(), img.size());
            return true;
        }
        if (err != nullptr) {
            *err = std::string("HostEcbArena exhausted staging ") + kind + " chain image (req=" +
                   std::to_string(img.size()) + " used=" + std::to_string(host_ecb_.used_bytes()) +
                   " cap=" + std::to_string(host_ecb_.capacity_bytes()) +
                   " slabs=" + std::to_string(host_ecb_.slab_count()) + ")" +
                   (host_ecb_.last_refusal().empty() ? std::string() : ": " + host_ecb_.last_refusal());
        }
        return false;
}

bool old_dd_stage_chain_images(const cc::ChainBackend& backend_, HostEcbArena& host_ecb_,
                               const ::ge::CompiledChainImages& compiled, Chain& ch, std::string* err) {
        if (!compiled.tpc_img.empty()) {
            if (compiled.dyn_hbm_tpc_count > 0u || compiled.tpc_rw_qman_hbm_va != 0ULL) {
                if (!backend_.stage_hbm_tpc_fn) {
                    if (err != nullptr) {
                        *err = "DirectDecodeEngine: kChainOpDynHbmTpcTrigger requires stage_hbm_tpc_fn "
                               "(TPC image must reside in hbm_shared, not HostEcbArena)";
                    }
                    return false;
                }
                ch.tpc_host_ptr                = nullptr;
                ch.prepared.tpc_stat_chunks    = compiled.tpc_stat_chunks;
                ch.prepared.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
                ch.prepared.tpc_single_static  = compiled.tpc_single_static;
                ch.prepared.tpc_image_bytes    = static_cast<uint32_t>(compiled.tpc_img.size());
                if (!backend_.stage_hbm_tpc_fn(compiled.tpc_img, ch.prepared, err)) {
                    return false;
                }
                if (!::ge::validate_dyn_hbm_qman_pair(ch.prepared.tpc_exec_dev_va,
                                                      ch.prepared.tpc_rw_qman_hbm_va, err)) {
                    old_dd_release_hbm_chain(backend_, ch);
                    return false;
                }
                ch.patches.tpc_sites.clear(); // HBM-staged TPC ECB is immutable / never host-patched
            } else {
                HostEcbSlice s{};
                if (!old_dd_stage_host_ecb(host_ecb_, compiled.tpc_img, "TPC", s, err)) return false;
                ch.tpc_host_ptr                = s.host_ptr;
                ch.prepared.tpc_exec_dev_va    = s.dev_va;
                ch.prepared.tpc_dyn_core_addr  = s.core_addr;
                ch.prepared.tpc_stat_chunks    = compiled.tpc_stat_chunks;
                ch.prepared.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
                ch.prepared.tpc_single_static  = compiled.tpc_single_static;
                ch.prepared.tpc_image_bytes    = static_cast<uint32_t>(compiled.tpc_img.size());
            }
        }
        if (!compiled.mme_img.empty()) {
            if (compiled.dyn_hbm_qman_count > 0u || compiled.mme_rw_qman_hbm_va != 0ULL) {
                if (!backend_.stage_hbm_mme_fn) {
                    old_dd_release_hbm_chain(backend_, ch);
                    if (err != nullptr) {
                        *err = "DirectDecodeEngine: kDynHbmQmanMme requires stage_hbm_mme_fn "
                               "(MME image must reside in hbm_shared, not HostEcbArena)";
                    }
                    return false;
                }
                ch.mme_host_ptr                = nullptr;
                ch.prepared.mme_stat_chunks    = compiled.mme_stat_chunks;
                ch.prepared.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
                ch.prepared.mme_single_static  = compiled.mme_single_static;
                ch.prepared.mme_image_bytes    = static_cast<uint32_t>(compiled.mme_img.size());
                if (!backend_.stage_hbm_mme_fn(compiled.mme_img, ch.prepared, err)) {
                    old_dd_release_hbm_chain(backend_, ch);
                    return false;
                }
                if (!::ge::validate_dyn_hbm_qman_pair(ch.prepared.mme_exec_dev_va,
                                                      ch.prepared.mme_rw_qman_hbm_va, err)) {
                    old_dd_release_hbm_chain(backend_, ch);
                    return false;
                }
                ch.patches.mme_sites.clear(); // HBM-staged MME ECB is immutable / never host-patched
            } else {
                HostEcbSlice s{};
                if (!old_dd_stage_host_ecb(host_ecb_, compiled.mme_img, "MME", s, err)) {
                    old_dd_release_hbm_chain(backend_, ch);
                    return false;
                }
                ch.mme_host_ptr                = s.host_ptr;
                ch.prepared.mme_exec_dev_va    = s.dev_va;
                ch.prepared.mme_dyn_core_addr  = s.core_addr;
                ch.prepared.mme_stat_chunks    = compiled.mme_stat_chunks;
                ch.prepared.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
                ch.prepared.mme_single_static  = compiled.mme_single_static;
                ch.prepared.mme_image_bytes    = static_cast<uint32_t>(compiled.mme_img.size());
            }
        }
        return true;
}

bool old_dd_stage(const cc::ChainBackend& backend_, HostEcbArena& host_ecb_, const ::ge::CompiledChainImages& compiled,
                  Chain& ch, std::string* err) {
        ch.op_count      = compiled.op_count;
        ch.tpc_op_count  = compiled.tpc_op_count;
        ch.mme_op_count  = compiled.mme_op_count;
        ch.barrier_count = compiled.barrier_count;

        ch.prepared.owner_scal         = backend_.owner_scal;
        ch.prepared.owner_instance_id  = backend_.owner_instance_id;
        ch.prepared.kernel_epoch       = backend_.kernel_epoch;
        ch.prepared.op_count           = compiled.op_count;
        ch.prepared.tpc_op_count       = compiled.tpc_op_count;
        ch.prepared.mme_op_count       = compiled.mme_op_count;
        ch.prepared.barrier_count      = compiled.barrier_count;
        ch.prepared.dyn_hbm_qman_count = compiled.dyn_hbm_qman_count;
        ch.prepared.mme_rw_qman_hbm_va = compiled.mme_rw_qman_hbm_va;
        ch.prepared.dyn_hbm_tpc_count  = compiled.dyn_hbm_tpc_count;
        ch.prepared.tpc_rw_qman_hbm_va = compiled.tpc_rw_qman_hbm_va;
        ch.prepared.in_chain_sob_reset = compiled.in_chain_sob_reset;
        ch.prepared.used_sobs          = compiled.used_sobs;
        return old_dd_stage_chain_images(backend_, host_ecb_, compiled, ch, err);
}

// ---- oracle: the other step chain (its stage_chain after the scan) ----

bool old_q4_stage(const cc::ChainBackend& backend_, HostEcbArena& host_ecb_, const ::ge::CompiledChainImages& compiled,
                  Chain& ch, std::string* err) {
        ch.op_count       = compiled.op_count;
        ch.tpc_op_count   = compiled.tpc_op_count;
        ch.mme_op_count   = compiled.mme_op_count;
        ch.wave_op9_count = compiled.wave_op9_count;
        ch.barrier_count  = compiled.barrier_count;

        ch.prepared.owner_scal         = backend_.owner_scal;
        ch.prepared.owner_instance_id  = backend_.owner_instance_id;
        ch.prepared.kernel_epoch       = backend_.kernel_epoch;
        ch.prepared.op_count           = compiled.op_count;
        ch.prepared.tpc_op_count       = compiled.tpc_op_count;
        ch.prepared.mme_op_count       = compiled.mme_op_count;
        ch.prepared.wave_op9_count     = compiled.wave_op9_count;
        ch.prepared.dyn_hbm_qman_count = compiled.dyn_hbm_qman_count;
        ch.prepared.mme_rw_qman_hbm_va = compiled.mme_rw_qman_hbm_va;
        ch.prepared.barrier_count      = compiled.barrier_count;
        ch.prepared.in_chain_sob_reset = compiled.in_chain_sob_reset;
        ch.prepared.used_sobs          = compiled.used_sobs;

        if (!compiled.tpc_img.empty()) {
            HostEcbSlice s = host_ecb_.alloc(compiled.tpc_img.size());
            if (!s.valid()) {
                if (err != nullptr) {
                    *err = "HostEcbArena exhausted staging Qwen4 TPC chain image (req=" +
                           std::to_string(compiled.tpc_img.size()) + " used=" +
                           std::to_string(host_ecb_.used_bytes()) + " cap=" +
                           std::to_string(host_ecb_.capacity_bytes()) + " slabs=" +
                           std::to_string(host_ecb_.slab_count()) + ")";
                }
                return false;
            }
            std::memcpy(s.host_ptr, compiled.tpc_img.data(), compiled.tpc_img.size());
            ch.tpc_host_ptr                = s.host_ptr;
            ch.prepared.tpc_exec_dev_va    = s.dev_va;
            ch.prepared.tpc_dyn_core_addr  = s.core_addr;
            ch.prepared.tpc_stat_chunks    = compiled.tpc_stat_chunks;
            ch.prepared.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
            ch.prepared.tpc_single_static  = compiled.tpc_single_static;
            ch.prepared.tpc_image_bytes    = static_cast<uint32_t>(compiled.tpc_img.size());
        }
        if (!compiled.mme_img.empty()) {
            HostEcbSlice s = host_ecb_.alloc(compiled.mme_img.size());
            if (!s.valid()) {
                if (err != nullptr) {
                    *err = "HostEcbArena exhausted staging Qwen4 MME chain image (req=" +
                           std::to_string(compiled.mme_img.size()) + " used=" +
                           std::to_string(host_ecb_.used_bytes()) + " cap=" +
                           std::to_string(host_ecb_.capacity_bytes()) + " slabs=" +
                           std::to_string(host_ecb_.slab_count()) + ")";
                }
                return false;
            }
            std::memcpy(s.host_ptr, compiled.mme_img.data(), compiled.mme_img.size());
            ch.mme_host_ptr                = s.host_ptr;
            ch.prepared.mme_exec_dev_va    = s.dev_va;
            ch.prepared.mme_dyn_core_addr  = s.core_addr;
            ch.prepared.mme_stat_chunks    = compiled.mme_stat_chunks;
            ch.prepared.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
            ch.prepared.mme_single_static  = compiled.mme_single_static;
            ch.prepared.mme_image_bytes    = static_cast<uint32_t>(compiled.mme_img.size());
        }
        return true;
}

// ---- the core path as each model engine calls it ----

bool core_stage(const cc::ChainBackend& b, HostEcbArena& arena, const ::ge::CompiledChainImages& c, Chain& ch,
                std::string* err) {
    cc::take_compiled_header(c, b, ch);
    ch.wave_op9_count = c.wave_op9_count;
    return cc::stage_compiled_images(c, b, arena, ch, err);
}

bool same_image(const uint8_t* a, const uint8_t* b, size_t n) {
    if (a == nullptr || b == nullptr) return a == b;
    return std::memcmp(a, b, n) == 0;
}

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
    const bool tpc = p.tpc_exec_dev_va == q.tpc_exec_dev_va && p.tpc_dyn_core_addr == q.tpc_dyn_core_addr &&
                     p.tpc_stat_chunks == q.tpc_stat_chunks && p.tpc_eng_off_chunks == q.tpc_eng_off_chunks &&
                     p.tpc_image_bytes == q.tpc_image_bytes && p.tpc_single_static == q.tpc_single_static &&
                     p.tpc_scal_buf == q.tpc_scal_buf &&
                     same_image(a.tpc_host_ptr, b.tpc_host_ptr, p.tpc_image_bytes);
    const bool mme = p.mme_exec_dev_va == q.mme_exec_dev_va && p.mme_dyn_core_addr == q.mme_dyn_core_addr &&
                     p.mme_stat_chunks == q.mme_stat_chunks && p.mme_eng_off_chunks == q.mme_eng_off_chunks &&
                     p.mme_image_bytes == q.mme_image_bytes && p.mme_single_static == q.mme_single_static &&
                     p.mme_scal_buf == q.mme_scal_buf &&
                     same_image(a.mme_host_ptr, b.mme_host_ptr, p.mme_image_bytes);
    const bool counts = a.op_count == b.op_count && a.tpc_op_count == b.tpc_op_count &&
                        a.mme_op_count == b.mme_op_count && a.barrier_count == b.barrier_count &&
                        a.wave_op9_count == b.wave_op9_count && a.patches.tpc_sites == b.patches.tpc_sites &&
                        a.patches.mme_sites == b.patches.mme_sites;
    return head && tpc && mme && counts;
}

::ge::CompiledChainImages make_compiled(size_t tpc_bytes, size_t mme_bytes, uint32_t seed) {
    ::ge::CompiledChainImages c{};
    c.tpc_img.resize(tpc_bytes);
    c.mme_img.resize(mme_bytes);
    for (size_t i = 0u; i < tpc_bytes; ++i) c.tpc_img[i] = static_cast<uint8_t>(i * 7u + seed);
    for (size_t i = 0u; i < mme_bytes; ++i) c.mme_img[i] = static_cast<uint8_t>(i * 13u + seed);
    c.op_count           = 9u + seed;
    c.tpc_op_count       = 6u;
    c.mme_op_count       = 3u;
    c.wave_op9_count     = seed % 2u;
    c.barrier_count      = 4u;
    c.tpc_stat_chunks    = 2u;
    c.tpc_eng_off_chunks = 1u;
    c.tpc_single_static  = (seed % 3u) == 0u;
    c.mme_stat_chunks    = 3u;
    c.mme_eng_off_chunks = 2u;
    c.mme_single_static  = (seed % 2u) == 0u;
    c.in_chain_sob_reset = (seed % 4u) != 1u;
    c.used_sobs          = {1u, 3u, uint16_t(seed)};
    return c;
}

cc::ChainBackend host_backend() {
    cc::ChainBackend b{};
    b.owner_scal        = reinterpret_cast<void*>(uintptr_t{0x5CA1});
    b.owner_instance_id = 0x1D;
    b.kernel_epoch      = 5ULL;
    return b;
}

Chain seeded_chain() {
    Chain ch{};
    ch.patches.tpc_sites = {1u, 2u};
    ch.patches.mme_sites = {3u};
    return ch;
}

void check_host_path() {
    for (uint32_t seed = 0u; seed < 6u; ++seed) {
        for (const size_t tpc : {size_t{0u}, size_t{64u}, size_t{8192u}}) {
            for (const size_t mme : {size_t{0u}, size_t{128u}, size_t{20000u}}) {
                const std::string tag = "host seed " + std::to_string(seed) + " tpc " + std::to_string(tpc) +
                                        " mme " + std::to_string(mme);
                const ::ge::CompiledChainImages c = make_compiled(tpc, mme, seed);
                const cc::ChainBackend b = host_backend();
                HostEcbArena a_core, a_dd, a_q4;
                expect(a_core.init_cpu(1u << 20) && a_dd.init_cpu(1u << 20) && a_q4.init_cpu(1u << 20),
                       tag + " arenas");
                Chain core = seeded_chain(), dd = seeded_chain(), q4 = seeded_chain();
                std::string e_core, e_dd, e_q4;
                const bool r_core = core_stage(b, a_core, c, core, &e_core);
                const bool r_dd   = old_dd_stage(b, a_dd, c, dd, &e_dd);
                dd.wave_op9_count = c.wave_op9_count;  // the four card engine has no op9 count of its own
                const bool r_q4   = old_q4_stage(b, a_q4, c, q4, &e_q4);
                expect(r_core && r_dd && r_q4, tag + " staged");
                if (c.wave_op9_count == 0u) {
                    expect(same_chain(core, dd), tag + " equal to the four card staging");
                } else {
                    // The four card chain never compiles an op9 wave op (it left the prepared count at 0); the core
                    // records the count like the other chain did. Equal in every other field.
                    expect(core.prepared.wave_op9_count == c.wave_op9_count && dd.prepared.wave_op9_count == 0u,
                           tag + " op9 count recorded by the core only");
                    dd.prepared.wave_op9_count = c.wave_op9_count;
                    expect(same_chain(core, dd), tag + " equal to the four card staging but the op9 count");
                }
                expect(same_chain(core, q4), tag + " equal to the other staging");
            }
        }
    }
}

void check_host_refusal() {
    // A CPU arena grows to its cap; ask for more than the cap so each staging refuses.
    for (const bool tpc_big : {true, false}) {
        const std::string tag = std::string("refusal ") + (tpc_big ? "tpc" : "mme");
        const ::ge::CompiledChainImages c = make_compiled(tpc_big ? (9u << 20) : 64u, tpc_big ? 64u : (9u << 20), 1u);
        const cc::ChainBackend b = host_backend();
        HostEcbArena a_core, a_dd, a_q4;
        (void)a_core.init_cpu(1u << 20, 0x0000100080000000ULL, 0x50000000u, 4u << 20);
        (void)a_dd.init_cpu(1u << 20, 0x0000100080000000ULL, 0x50000000u, 4u << 20);
        (void)a_q4.init_cpu(1u << 20, 0x0000100080000000ULL, 0x50000000u, 4u << 20);
        Chain core = seeded_chain(), dd = seeded_chain(), q4 = seeded_chain();
        std::string e_core, e_dd, e_q4;
        expect(!core_stage(b, a_core, c, core, &e_core) && !old_dd_stage(b, a_dd, c, dd, &e_dd) &&
                   !old_q4_stage(b, a_q4, c, q4, &e_q4),
               tag + " refused");
        expect(e_core == e_dd && !e_core.empty(), tag + " same text as the four card staging: " + e_core);
        expect(e_core.find(tpc_big ? "staging TPC chain image" : "staging MME chain image") != std::string::npos,
               tag + " names the image");
        expect(!e_q4.empty(), tag + " the other staging refused too");
    }
}

// Fake hbm_shared staging: an image lands at the high word of its QMAN base (or elsewhere when `bad_pair`).
struct FakeHbm {
    int  frees     = 0;
    bool fail      = false;
    bool bad_pair  = false;
    int  scal_seen = 0;
};

cc::ChainBackend hbm_backend(FakeHbm& f, bool with_tpc, bool with_mme) {
    cc::ChainBackend b = host_backend();
    auto place = [&f](const std::vector<uint8_t>& img, uint64_t rw, uint64_t& va, uint32_t& bytes, void*& buf) {
        if (f.fail) return false;
        va    = (f.bad_pair ? (rw ^ 0x0000'0100'0000'0000ULL) : rw) & 0xFFFFFFFF00000000ULL;
        va   |= 0x02000000ULL;
        bytes = static_cast<uint32_t>(img.size());
        buf   = reinterpret_cast<void*>(uintptr_t{0xB0F});
        return true;
    };
    if (with_tpc) {
        b.stage_hbm_tpc_fn = [place](const std::vector<uint8_t>& img, ::ge::PreparedChain& io, std::string*) {
            return place(img, io.tpc_rw_qman_hbm_va, io.tpc_exec_dev_va, io.tpc_image_bytes, io.tpc_scal_buf);
        };
    }
    if (with_mme) {
        b.stage_hbm_mme_fn = [place](const std::vector<uint8_t>& img, ::ge::PreparedChain& io, std::string*) {
            return place(img, io.mme_rw_qman_hbm_va, io.mme_exec_dev_va, io.mme_image_bytes, io.mme_scal_buf);
        };
    }
    b.free_hbm_chain_fn = [&f](::ge::PreparedChain&) { ++f.frees; };
    return b;
}

void check_hbm_path() {
    const uint64_t kRw = 0x0000'7F12'4000'0000ULL;
    for (const bool dyn_tpc : {false, true}) {
        for (const bool dyn_mme : {false, true}) {
            for (int mode = 0; mode < 5; ++mode) {  // 0 staged, 1 no TPC call, 2 no MME call, 3 refused, 4 bad pair
                const std::string tag = "hbm tpc " + std::to_string(dyn_tpc) + " mme " + std::to_string(dyn_mme) +
                                        " mode " + std::to_string(mode);
                ::ge::CompiledChainImages c = make_compiled(4096u, 2048u, 2u);
                c.dyn_hbm_tpc_count  = dyn_tpc ? 2u : 0u;
                c.tpc_rw_qman_hbm_va = dyn_tpc ? kRw : 0ULL;
                c.dyn_hbm_qman_count = dyn_mme ? 3u : 0u;
                c.mme_rw_qman_hbm_va = dyn_mme ? kRw + 0x100000ULL : 0ULL;
                FakeHbm f_core, f_dd;
                for (FakeHbm* f : {&f_core, &f_dd}) {
                    f->fail     = mode == 3;
                    f->bad_pair = mode == 4;
                }
                const cc::ChainBackend b_core = hbm_backend(f_core, mode != 1, mode != 2);
                const cc::ChainBackend b_dd   = hbm_backend(f_dd, mode != 1, mode != 2);
                HostEcbArena a_core, a_dd;
                (void)a_core.init_cpu(1u << 20);
                (void)a_dd.init_cpu(1u << 20);
                Chain core = seeded_chain(), dd = seeded_chain();
                std::string e_core, e_dd;
                const bool r_core = core_stage(b_core, a_core, c, core, &e_core);
                const bool r_dd   = old_dd_stage(b_dd, a_dd, c, dd, &e_dd);
                dd.wave_op9_count = c.wave_op9_count;
                expect(r_core == r_dd, tag + " same verdict");
                expect(f_core.frees == f_dd.frees, tag + " same images given back");
                if (r_core && r_dd) expect(same_chain(core, dd), tag + " same chain");
                const bool text_same = e_core == e_dd ||
                                       (e_dd.rfind("DirectDecodeEngine: ", 0) == 0 &&
                                        e_core == "step chain: " + e_dd.substr(std::strlen("DirectDecodeEngine: ")));
                expect(text_same, tag + " same refusal (engine name only): " + e_core + " | " + e_dd);
            }
        }
    }
}

// The card owner part of a chain header (owner, instance, kernel epoch): one core fill for take_compiled_header and the
// header fill copies of the prompt reading and draft engines, from a ChainBackend or any backend with those fields.
struct OwnerOnlyBackend {
    void*    owner_scal        = nullptr;
    uint64_t owner_instance_id = 0ULL;
    uint64_t kernel_epoch      = 0ULL;
};

void check_card_owner() {
    int scal_a = 0, scal_b = 0;
    cc::ChainBackend b{};
    b.owner_scal        = &scal_a;
    b.owner_instance_id = 0x1234ABCDULL;
    b.kernel_epoch      = 77ULL;
    ::ge::PreparedChain p{};
    p.op_count = 9u;
    cc::take_card_owner(b, p);
    expect(p.owner_scal == &scal_a && p.owner_instance_id == 0x1234ABCDULL && p.kernel_epoch == 77ULL,
           "take_card_owner from a ChainBackend");
    expect(p.op_count == 9u && p.in_chain_sob_reset == ::ge::PreparedChain{}.in_chain_sob_reset &&
               p.barrier_count == 0u,
           "take_card_owner touches nothing else");
    OwnerOnlyBackend o{&scal_b, 5ULL, 6ULL};
    cc::take_card_owner(o, p);
    expect(p.owner_scal == &scal_b && p.owner_instance_id == 5ULL && p.kernel_epoch == 6ULL,
           "take_card_owner from another backend form");
    ::ge::CompiledChainImages c{};
    Chain ch{};
    cc::take_compiled_header(c, b, ch);
    expect(ch.prepared.owner_scal == &scal_a && ch.prepared.owner_instance_id == 0x1234ABCDULL &&
               ch.prepared.kernel_epoch == 77ULL,
           "take_compiled_header keeps the owner fill");
}

}  // namespace

namespace {

// One chain a layer: all of them, or none with the images of the layers before the refusal given back.
void check_per_layer() {
    for (int refuse = 0; refuse <= 8; ++refuse) {  // the n-th call (launches, then stage, a layer) refuses; 8: none
        cc::ChainBackend b{};
        uint32_t         freed = 0u;
        b.free_hbm_chain_fn    = [&freed](::ge::PreparedChain&) { ++freed; };
        std::vector<Chain> out(1u);
        out[0].op_count = 77u;
        int  calls      = 0;
        const auto ops_of = [&](uint32_t li, std::vector<::ge::ChainOpSpec>& ops, std::string*) {
            ops.resize(li + 1u);
            return calls++ != refuse;
        };
        const auto stage = [&](const std::vector<::ge::ChainOpSpec>& ops, Chain& ch, std::string*) {
            if (calls++ == refuse) return false;
            ch.op_count              = static_cast<uint32_t>(ops.size());
            ch.prepared.mme_scal_buf = reinterpret_cast<decltype(ch.prepared.mme_scal_buf)>(&freed);
            return true;
        };
        const bool        ok   = cc::stage_per_layer(4u, b, ops_of, stage, out, nullptr);
        const std::string name = "per layer, call " + std::to_string(refuse) + " refuses";
        if (refuse == 8) {
            expect(ok && freed == 0u && out.size() == 4u && out[0].op_count == 1u && out[3].op_count == 4u, name);
        } else {
            expect(!ok && freed == static_cast<uint32_t>(refuse / 2) && out.size() == 1u && out[0].op_count == 77u, name);
        }
    }
}

}  // namespace

int main() {
    check_card_owner();
    check_host_path();
    check_host_refusal();
    check_hbm_path();
    check_per_layer();
    {
        banz::core::HostEcbArena arena;
        expect(arena.init_cpu(4u * 1024u * 1024u, 0x10000000ULL, 0x20000000u, 4u * 1024u * 1024u), "release test init");
        const auto a = arena.alloc(1024u * 1024u);
        const auto b = arena.alloc(1024u * 1024u);
        const auto c = arena.alloc(1024u * 1024u);
        expect(a.valid() && b.valid() && c.valid() && arena.slab_count() == 1u, "release test 3x1M fit");
        arena.release(a);
        arena.release(b);
        const auto d = arena.alloc(2u * 1024u * 1024u);
        expect(d.valid() && d.dev_va == a.dev_va && arena.slab_count() == 1u, "release test coalesced 2M reuse");
    }
    {
        banz::core::HostEcbArena arena;
        expect(arena.init_cpu(4u * 1024u * 1024u, 0x10000000ULL, 0x20000000u, 4u * 1024u * 1024u),
               "partial failure init");
        cc::ChainBackend b{};
        b.stage_hbm_mme_fn = [](const std::vector<uint8_t>&, ::ge::PreparedChain&, std::string* err) {
            if (err != nullptr) *err = "injected mme failure";
            return false;
        };
        ::ge::CompiledChainImages c{};
        c.tpc_img.assign(4096u, 0x11u);
        c.mme_img.assign(4096u, 0x22u);
        c.dyn_hbm_qman_count = 1u;
        Chain ch{};
        std::string err;
        const bool ok = cc::stage_compiled_images(c, b, arena, ch, &err);
        expect(!ok && arena.used_bytes() == 0u && !ch.tpc_host_slice.valid(),
               "partial mme failure releases tpc host slice");
    }
    std::printf("core_chain_stage: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
