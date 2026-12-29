// The bitmask softmax of a prompt attention chain alone on one test card: three kernels on recorded key masks.
//   live   boxes of consecutive rows, mask by scalar reads   (banz_mme_dsa_softmax_quad_bf16)
//   dealt  rows dealt over the cores, mask by scalar reads   (banz_mme_dsa_softmax_deal_bf16)
//   vmask  rows dealt, mask by vector loads and step kinds   (banz_mme_dsa_softmax_deal_vmask_bf16)
// Launches are the prompt chain's: scores, weights and stats in SRAM, masks in card memory, 128 rows x 16 heads.
// A time is (chain of 16 launches - chain of 8) / 8, so entry and wait cancel. The chains of all forms take turns in
// every repeat, in a rotated order. "switch" chains put a small launch of another kernel before every softmax, as the
// prompt chain does (gather, softmax, merge); "alone" chains hold softmax launches only.
// Before timing, each form's weights and stats are read back and must equal live's byte for byte.
//   banz_core_softmax_mask_probe --dry | --stand-in | --stand-in-fault | --module 4..7   --elf DIR --masks DIR [--reps 100]
// Exit: 0 all equal, 1 setup, 2 usage or refusal, 3 stuck launch, 5 bytes differ.
#include "banz/attn_softmax4.hpp"
#include "banz/contracts.hpp"
#include "banz/core/attention/softmax_deal.hpp"
#include "banz/core/attention/softmax_step_kinds.hpp"
#include "banz/core/chain/chain_stage.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ch = banz::core::chain;
using Ops    = std::vector<ge::ChainOpSpec>;

constexpr uint32_t kKeys = 1024u, kQueries = 128u, kHeads = 16u, kRows = kQueries * kHeads, kWords = 32u, kCores = 24u;
constexpr uint32_t kOtherRows = 48u, kOtherKeys = 128u, kFew = 8u, kMany = 16u;
constexpr uint64_t kScoreBytes = uint64_t(kKeys) * kRows * 4u, kWeightBytes = kScoreBytes / 2u, kStatBytes = kRows * 16u;

enum Kernel : size_t { kLive, kDealt, kVmask, kOther, kKernels };
constexpr const char* kFormName[] = {"live", "dealt", "vmask"};
constexpr const char* kFile[]     = {banz::kAttnSoftmaxQuad, "banz_mme_dsa_softmax_deal_bf16",
                                     banz::core::kSoftmaxDealKernel, banz::kAttnSoftmaxLive};

struct Args {
    uint32_t    module = 0u, reps = 100u;
    std::string elf, masks, mode;
};

struct Mask {
    std::string           name;
    std::vector<uint32_t> words, kinds;
};

struct Host {
    std::array<ge::TpcKernelImage, kKernels> kernel;
    std::vector<Mask>                        masks;
    std::vector<float>                       scores;
};

bool load(const Args& a, Host& h) {
    for (size_t i = 0u; i < kKernels; ++i) {
        auto x = ge::load_tpc_elf_text(a.elf + "/" + kFile[i] + ".o");
        if (!x || x->text_bytes.size() > ge::kTpcMaxTextBytes) return std::fprintf(stderr, "kernel %s: missing or too long\n", kFile[i]), false;
        h.kernel[i] = std::move(*x);
    }
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(a.masks)) files.push_back(e.path());
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        Mask m{f.filename().string(), std::vector<uint32_t>(size_t(kWords) * kQueries), {}};
        std::ifstream in(f, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(m.words.data()), std::streamsize(m.words.size() * 4u))) return std::fprintf(stderr, "mask %s: too short\n", m.name.c_str()), false;
        m.kinds = banz::core::softmax_step_kinds(m.words, kWords, kKeys);
        h.masks.push_back(std::move(m));
    }
    std::mt19937                    g(77u);
    std::normal_distribution<float> n(0.0f, 12.0f);
    h.scores.resize(size_t(kKeys) * kRows);
    for (float& s : h.scores) s = n(g);
    return !h.masks.empty();
}

// ---- places and launches ----

struct World {
    uint64_t code[kKernels] = {}, mask = 0u, kinds = 0u, other_mask = 0u;  // card memory
    uint64_t scores = 0u, weights = 0u, stats = 0u, other = 0u;            // SRAM
    uint64_t arena = 0u, arena_bytes = 0u, sram = 0u, sram_bytes = 0u;
};

World make_world(uint64_t arena, uint64_t sram) {
    World      w;
    uint64_t   at   = arena;
    const auto take = [&at](uint64_t bytes) { return std::exchange(at, at + (bytes + 65535u) / 65536u * 65536u); };
    w.arena = arena, w.sram = sram + ge::kSramReservedBottom;
    for (uint64_t& c : w.code) c = take(ge::kTpcMaxTextBytes);
    w.mask = take(uint64_t(kWords) * kQueries * 4u), w.kinds = take(kQueries * 4u), w.other_mask = take(kWords * kQueries * 4u);
    w.arena_bytes = at - arena, at = w.sram;
    w.scores = take(kScoreBytes), w.weights = take(kWeightBytes), w.stats = take(kStatBytes);
    w.other = take(uint64_t(kOtherKeys) * kOtherRows * 6u + kOtherRows * 16u);
    w.sram_bytes = at - w.sram;
    return w;
}

uint32_t scale_bits() { return std::bit_cast<uint32_t>(1.4426950408889634f / std::sqrt(512.0f)); }

ge::ChainOpSpec tpc_op(const World& w, const Host& h, Kernel k, uint32_t grid, uint32_t box) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc, op.wait_before = ge::ChainBarrierMode::kWaitTpc, op.signal_after = true;
    op.tpc.kernel_text_hbm_va = w.code[k], op.tpc.small_vlm = h.kernel[k].small_vlm;
    op.tpc.grid_size[0] = grid, op.tpc.grid_size[1] = 1u, op.tpc.box_size[0] = box, op.tpc.box_size[1] = 1u;
    return op;
}

ge::ChainOpSpec softmax_op(const World& w, const Host& h, Kernel k) {
    const uint32_t members = k == kLive ? 0u : banz::core::softmax_deal_members(kRows, kHeads, kCores);
    auto           op      = members == 0u ? tpc_op(w, h, k, kRows, (kRows + kCores - 1u) / kCores) : tpc_op(w, h, k, members, 1u);
    op.tpc.tensors = {ch::tpc_tensor_2d(w.scores, ge::kTpcDtFp32, kKeys, kRows), ch::tpc_tensor_2d(w.mask, ge::kTpcDtInt32, kWords, kQueries),
                      ch::tpc_tensor_2d(w.weights, ge::kTpcDtBf16, kKeys, kRows), ch::tpc_tensor_2d(w.stats, ge::kTpcDtFp32, 4u, kRows)};
    if (k == kVmask) op.tpc.tensors.push_back(ch::tpc_tensor_1d(w.kinds, ge::kTpcDtInt32, kQueries));
    op.tpc.srfs = {kKeys, 0u, 0u, kQueries, kKeys, 0u, kHeads, members << banz::core::kSoftmaxDealShift, scale_bits()};
    return op;
}

// The small launch of another kernel: 48 rows of 128 keys, two rows a core, all keys picked, buffers of its own.
ge::ChainOpSpec other_op(const World& w, const Host& h) {
    auto           op = tpc_op(w, h, kOther, kOtherRows, kOtherRows / kCores);
    const uint64_t p = w.other + uint64_t(kOtherKeys) * kOtherRows * 4u, ml = p + uint64_t(kOtherKeys) * kOtherRows * 2u;
    op.tpc.tensors = {ch::tpc_tensor_2d(w.other, ge::kTpcDtFp32, kOtherKeys, kOtherRows), ch::tpc_tensor_2d(w.other_mask, ge::kTpcDtInt32, kWords, kOtherRows / kHeads),
                      ch::tpc_tensor_2d(p, ge::kTpcDtBf16, kOtherKeys, kOtherRows), ch::tpc_tensor_2d(ml, ge::kTpcDtFp32, 4u, kOtherRows)};
    op.tpc.srfs = {kOtherKeys, 0u, 0u, kOtherRows / kHeads, kOtherKeys, 0u, kHeads, 0u, scale_bits()};
    return op;
}

Ops chain_of(const World& w, const Host& h, Kernel form, bool with_other, uint32_t launches) {
    Ops ops;
    for (uint32_t i = 0u; i < launches; ++i) {
        if (with_other) ops.push_back(other_op(w, h));
        ops.push_back(softmax_op(w, h, form));
    }
    ops[0].wait_before = ge::ChainBarrierMode::kNone;
    return ops;
}

ge::ChainBuildOptions options() { return ch::step_chain_options(ch::StepChainChoices{}); }

struct Arm {
    Kernel form;
    bool   with_other;
};

std::vector<Arm> arms() {
    std::vector<Arm> a;
    for (const bool other : {false, true})
        for (const Kernel k : {kLive, kDealt, kVmask}) a.push_back({k, other});
    return a;
}

// ---- dry ----

std::string bad_range(const World& w, const Ops& ops) {
    for (const auto& op : ops)
        for (size_t n = 0u; n < op.tpc.tensors.size(); ++n) {
            const auto&    t  = op.tpc.tensors[n];
            const uint64_t eb = (t.tensor_config & 0xFu) == ge::kTpcDtBf16 ? 2u : 4u, lo = ch::tpc_tensor_va(t), hi = lo + eb * t.dim_0_size * t.dim_1_size;
            const bool     in = (lo >= w.arena && hi <= w.arena + w.arena_bytes) || (lo >= w.sram && hi <= w.sram + w.sram_bytes);
            if (!in) return "tensor " + std::to_string(n) + " outside its memory";
        }
    return {};
}

int dry_run(const Host& h) {
    const World w   = make_world(0x1001000000000000ull, ge::kGaudi2SramBaseAddr);
    int         bad = w.sram_bytes + ge::kSramReservedBottom <= ge::kSramTotalBytes ? 0 : 1;
    for (const Arm& a : arms())
        for (const uint32_t n : {kFew, kMany}) {
            const Ops               ops = chain_of(w, h, a.form, a.with_other, n);
            std::string             err = bad_range(w, ops);
            ge::CompiledChainImages img;
            const bool              ok = err.empty() && ge::compile_chain_images(ops, ge::ChainSyncConfig{}, options(), img, &err);
            bad += ok ? 0 : 1;
            std::printf("DRY %-5s %-6s %2u launches: %s %s\n", kFormName[a.form], a.with_other ? "switch" : "alone", n, ok ? "ok" : "BAD", err.c_str());
        }
    World small = w;
    small.sram_bytes = kScoreBytes;
    const bool found = !bad_range(small, chain_of(w, h, kLive, false, 1u)).empty();
    std::printf("DRY planted short SRAM %s, %zu masks\n%s\n", found ? "found" : "MISSED", h.masks.size(), bad == 0 && found ? "DRY PASS" : "DRY FAIL");
    return bad == 0 && found ? 0 : 1;
}

// ---- the card, or host memory in its place ----

// Runs the card path without a card: copies are real, a softmax launch writes bytes made from its mask, nothing is timed.
struct StandIn {
    std::vector<uint8_t>                          scratch = std::vector<uint8_t>(1u << 20u);
    World                                         w;
    std::vector<uint8_t>                          arena, sram;
    bool                                          fault = false;
    std::map<const ge::PreparedChain*, Ops>       chains;
    uint8_t* at(uint64_t va) { return va >= w.arena && va < w.arena + arena.size() ? &arena[va - w.arena] : &sram.at(va - w.sram); }
    uint64_t scratch_bytes() const { return scratch.size(); }
    void*    scratch_host_ptr() { return scratch.data(); }
    uint64_t scratch_dev_va() const { return 0u; }
    void     invalidate_tpc_icache() {}
    bool     memcpy_h2d(uint64_t dst, uint64_t, uint64_t n, double*, std::string*) { return std::memcpy(at(dst), scratch.data(), n), at(dst + n - 1u) != nullptr; }
    bool     memcpy_d2h(uint64_t, uint64_t src, uint64_t n, double*, std::string*) { return std::memcpy(scratch.data(), at(src), n), at(src + n - 1u) != nullptr; }
    bool     prepare_chain(const Ops& ops, ge::PreparedChain& c, const ge::ChainBuildOptions& o, std::string* err) {
        ge::CompiledChainImages img;
        return chains[&c] = ops, ge::compile_chain_images(ops, ge::ChainSyncConfig{}, o, img, err);
    }
    void free_prepared_chain(ge::PreparedChain& c) { chains.erase(&c); }
    bool launch_chain_sync(const ge::PreparedChain& c, double*, std::string*, double) {
        const auto& op = chains.at(&c).back();
        const bool  off = fault && op.tpc.tensors.size() == 5u;
        for (const size_t n : {2u, 3u}) {
            uint8_t* out = at(ch::tpc_tensor_va(op.tpc.tensors[n]));
            for (uint64_t i = 0u; i < (n == 2u ? kWeightBytes : kStatBytes); ++i) out[i] = uint8_t(*at(w.mask + i % 16384u) + i + (off && i == 5u ? 1u : 0u));
        }
        return true;
    }
};

template <typename Card>
struct Bench {
    Card&       card;
    const World w;
    const Host& h;
    uint32_t    reps;
    std::string err;

    bool upload(uint64_t va, const void* src, uint64_t n) {
        for (uint64_t o = 0u; o < n; o += card.scratch_bytes()) {
            const uint64_t k = std::min<uint64_t>(card.scratch_bytes(), n - o);
            std::memcpy(card.scratch_host_ptr(), static_cast<const uint8_t*>(src) + o, k);
            if (!card.memcpy_h2d(va + o, card.scratch_dev_va(), k, nullptr, &err)) return false;
        }
        return true;
    }
    bool download(uint64_t va, uint8_t* dst, uint64_t n) {
        for (uint64_t o = 0u; o < n; o += card.scratch_bytes()) {
            const uint64_t k = std::min<uint64_t>(card.scratch_bytes(), n - o);
            if (!card.memcpy_d2h(card.scratch_dev_va(), va + o, k, nullptr, &err)) return false;
            std::memcpy(dst + o, card.scratch_host_ptr(), k);
        }
        return true;
    }
    bool upload_fixed() {
        const std::vector<uint32_t> all(size_t(kWords) * kQueries, 0xFFFFFFFFu);
        bool ok = upload(w.scores, h.scores.data(), kScoreBytes) && upload(w.other, h.scores.data(), uint64_t(kOtherKeys) * kOtherRows * 4u) &&
                  upload(w.other_mask, all.data(), all.size() * 4u);
        for (size_t i = 0u; ok && i < kKernels; ++i) ok = upload(w.code[i], h.kernel[i].text_bytes.data(), h.kernel[i].text_bytes.size());
        card.invalidate_tpc_icache();
        return ok;
    }

    struct Prepared {
        Bench&                                          b;
        std::vector<std::unique_ptr<ge::PreparedChain>> chains;  // arm by arm: the short chain, then the long one
        explicit Prepared(Bench& bench) : b(bench) {}
        ~Prepared() { for (auto& c : chains) b.card.free_prepared_chain(*c); }
        bool all() {
            for (const Arm& a : arms())
                for (const uint32_t n : {kFew, kMany}) {
                    chains.push_back(std::make_unique<ge::PreparedChain>());
                    if (!b.card.prepare_chain(chain_of(b.w, b.h, a.form, a.with_other, n), *chains.back(), options(), &b.err)) return false;
                }
            return true;
        }
    };

    // Wall time of one chain in us, below 0 when it got stuck.
    double launch(const ge::PreparedChain& c) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!card.launch_chain_sync(c, nullptr, &err, 2000.0)) return -1.0;
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }

    // Every arm's weights and stats against the first arm's (live alone): 0 equal, else the exit code.
    int exact(const Prepared& p, const Mask& m) {
        const std::vector<uint8_t> fill(kWeightBytes + kStatBytes, 0x5Au);
        std::vector<uint8_t>       want, got(fill.size());
        int                        rc = 0;
        for (size_t i = 0u; i < arms().size(); ++i) {
            if (!upload(w.weights, fill.data(), kWeightBytes) || !upload(w.stats, fill.data(), kStatBytes)) return 1;
            if (launch(*p.chains[2u * i]) < 0.0) return 3;
            if (!download(w.weights, got.data(), kWeightBytes) || !download(w.stats, got.data() + kWeightBytes, kStatBytes)) return 1;
            if (i == 0u) want = got;
            size_t differ = 0u, kept = 0u;
            for (size_t b = 0u; b < got.size(); ++b) differ += got[b] != want[b] ? 1u : 0u, kept += got[b] == 0x5Au ? 1u : 0u;
            const bool ok = differ == 0u && kept < got.size() / 16u;
            if (!ok) std::printf("DIFF %s %s arm %zu: %zu bytes differ from live's, %zu still the fill\n", m.name.c_str(), kFormName[arms()[i].form], i, differ, kept), rc = 5;
        }
        return rc;
    }

    // The median time a launch (us) of every arm; empty when a launch got stuck.
    std::vector<double> times(const Prepared& p) {
        const size_t                     n = p.chains.size();
        std::vector<std::vector<double>> us(n);
        for (uint32_t r = 0u; r < reps + 3u; ++r)
            for (size_t i = 0u; i < n; ++i) {
                const size_t c = (i + 5u * r) % n;  // 5 has no common factor with the 12 chains: every start comes up
                const double t = launch(*p.chains[c]);
                if (t < 0.0) return {};
                if (r >= 3u) us[c].push_back(t);
            }
        std::vector<double> out;
        for (auto& v : us) std::sort(v.begin(), v.end());
        for (size_t a = 0u; a < n; a += 2u) out.push_back((us[a + 1u][reps / 2u] - us[a][reps / 2u]) / (kMany - kFew));
        return out;
    }

    int run_mask(const Mask& m) {
        Prepared p(*this);
        if (!upload(w.mask, m.words.data(), m.words.size() * 4u) || !upload(w.kinds, m.kinds.data(), m.kinds.size() * 4u) || !p.all()) return 1;
        const int rc = exact(p, m);
        if (rc == 1 || rc == 3) return rc;
        const auto us = times(p);
        if (us.empty()) return 3;
        for (size_t a = 0u; a < us.size(); ++a)
            std::printf("{\"mask\":\"%s\",\"form\":\"%s\",\"chain\":\"%s\",\"us\":%.3f,\"equal\":%s}\n", m.name.c_str(), kFormName[arms()[a].form],
                        arms()[a].with_other ? "switch" : "alone", us[a], rc == 0 ? "true" : "false");
        std::fflush(stdout);
        return rc;
    }

    int run() {
        std::printf("PHASE upload\n"), std::fflush(stdout);
        int rc = upload_fixed() ? 0 : 1;
        for (const Mask& m : h.masks) {
            if (rc == 1 || rc == 3) break;
            std::printf("PHASE %s\n", m.name.c_str()), std::fflush(stdout);
            const int r = run_mask(m);
            rc = r != 0 ? r : rc;
        }
        if (rc == 1 || rc == 3) std::fprintf(stderr, "%s: %s\n", rc == 3 ? "ENGINE_STUCK" : "setup", err.c_str());
        std::printf("{\"verdict\":\"%s\",\"masks\":%zu,\"reps\":%u}\n", rc == 0 ? "all equal" : rc == 5 ? "bytes differ" : "stopped", h.masks.size(), reps);
        return rc;
    }
};

int stand_in_run(const Host& h, bool fault) {
    StandIn s;
    s.w = make_world(0x1001000000000000ull, ge::kGaudi2SramBaseAddr), s.fault = fault;
    s.arena.resize(s.w.arena_bytes), s.sram.resize(s.w.sram_bytes);
    return Bench<StandIn>{s, s.w, h, 3u, {}}.run();
}

int card_run(const Args& a, const Host& h) {
    ge::DirectScalCard card;
    std::string        err;
    std::printf("PHASE open\n"), std::fflush(stdout);
    if (!card.open(a.module, &err) || !card.init_chain_sync(&err)) return std::fprintf(stderr, "open: %s\n", err.c_str()), 1;
    const uint64_t bytes = make_world(0u, 0u).arena_bytes;
    ge::HbmAlloc   arena = card.alloc_hbm(bytes + 65536u, &err);
    if (!arena.valid()) return std::fprintf(stderr, "card memory: %s\n", err.c_str()), 1;
    const World w = make_world((arena.dev_va + 65535u) / 65536u * 65536u, card.sram_base_addr());
    if (w.sram_bytes + ge::kSramReservedBottom > card.sram_size_bytes()) return std::fprintf(stderr, "SRAM too small\n"), 1;
    const int rc = Bench<ge::DirectScalCard>{card, w, h, a.reps, {}}.run();
    if (rc == 1 || rc == 3) return rc;
    card.free_hbm(arena);
    card.close();
    return rc;
}

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--dry" || k == "--stand-in" || k == "--stand-in-fault") { a.mode = k; continue; }
        if (++i >= argc) return false;
        if (k == "--elf") a.elf = argv[i];
        else if (k == "--masks") a.masks = argv[i];
        else if (k == "--module") a.module = uint32_t(std::atoi(argv[i]));
        else if (k == "--reps") a.reps = uint32_t(std::atoi(argv[i]));
        else return false;
    }
    return !a.elf.empty() && !a.masks.empty() && a.reps >= 10u && a.reps <= 1000u;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) return std::fprintf(stderr, "usage: --dry | --stand-in | --stand-in-fault | --module 4..7, --elf DIR --masks DIR [--reps R]\n"), 2;
    if (a.mode.empty() && (a.module < 4u || a.module > 7u)) return std::fprintf(stderr, "refuse: module %u: test modules 4 to 7 only (0 to 3 are live)\n", a.module), 2;
    Host h;
    if (!load(a, h)) return 1;
    if (a.mode == "--dry") return dry_run(h);
    return a.mode.empty() ? card_run(a, h) : stand_in_run(h, a.mode == "--stand-in-fault");
}
