// CPU-only test of the one TPC text upload (banz/tpc_code_upload.hpp, ds8u lane, speed4 12-23) on a fake card. The
// TPC registry, Qwen4's reload_tpc_elfs (at boot and at its reload_elfs command) and the late load of one kernel place
// their texts through it. Main run (variables unset, the setting passed in): with the switch on the Qwen4 loader's
// kernels are listed except the pack, each alone at the start of a zero padded 64 KB region, and DeepSeek's late loads
// leave out the pack and its three one core kernels, with BANZ_TPC_CODE_LOAD_SKIP or without (the never-load table of
// banz/tpc_code_filter.hpp); with it off every loader's arena is byte for byte what it wrote before; a failed copy, or
// a card whose notes the region table refuses, fails loudly with the arena freed. Env runs (`env`, CTest sets
// BANZ_TPC_CODE_LOAD=32wait with and without the pack skip, the card arms' settings): a loader that places its texts
// without noting them (Qwen4's own loader up to 12-23) makes a chain that follows the switch refuse loudly, and after
// the common upload one chain over both models' kernels loads every text but the table's.
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_code_filter.hpp"
#include "banz/tpc_code_load.hpp"
#include "banz/tpc_code_upload.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

constexpr const char* kPack   = "banz_moe_dedup_pack_f8_bf16";
constexpr uint64_t    kStep   = 256u;
constexpr uint64_t    kRegion = 64u * 1024u;
constexpr uint8_t     kUnwritten = 0xEEu;  // fake HBM before any write

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

// Kernels of the Qwen4 loader (tools/banz_qwen4_runner.cpp reload_tpc_elfs) with their q5a .text sizes in bytes.
struct Kernel {
    const char* name;
    uint32_t    bytes;
};
constexpr Kernel kQwen4[] = {
    {"embedding_lookup_bf16", 7360u},     {"rms_norm_bf16", 56192u},
    {"causal_conv1d_bf16", 13632u},       {"gdn_recurrent", 53056u},
    {"sigmoid_mul_bf16", 12896u},         {"mla_dsa_attn_decode_bf16", 63456u},
    {"moe_router_topk_bf16", 45952u},     {"per_route_moe_fp8_bf16", 37344u},
    {"swiglu_bf16", 28992u},              {"banz_int4_kv_quant_bf16", 25056u},
    {"batched_sampler_penalty_bf16", 62176u}, {"qwen4_hc_ops_bf16", 54656u},
    {"qwen4_ple_gate_bf16", 16896u},      {"rope_neox_head_bf16", 8768u},
    {kPack, 31872u},                      {"banz_prmoe_f8mac_fast", 53728u},
    {"banz_swiglu_f8quant_bf16", 63200u}, {"banz_moe_mme_ops_bf16", 34912u},
};
constexpr size_t kKernels = std::size(kQwen4);

// A card on the host: allocations 256 B past a 64 KB boundary (so the switch's slack and base matter), HBM bytes kept
// a allocation (kUnwritten until written), a 24 KB stage (a region takes three copies), and copies refused on request.
class FakeCard final : public ge::TpcCodeCard {
public:
    const void* owner() const noexcept override { return null_owner_ ? nullptr : this; }
    ge::HbmAlloc alloc(uint64_t bytes, std::string*) override {
        ge::HbmAlloc a{};
        a.dev_va = next_va_;
        a.bytes  = bytes;
        next_va_ += align_up(bytes, kRegion) + kRegion;
        hbm_[a.dev_va] = std::vector<uint8_t>(bytes, kUnwritten);
        last_alloc_    = bytes;
        return a;
    }
    void release(ge::HbmAlloc& a) noexcept override {  // as DirectScalCard::free_hbm
        ge::tpc_code_regions_drop(this, a.dev_va, a.dev_va + a.bytes);
        hbm_.erase(a.dev_va);
        ++released_;
        a = ge::HbmAlloc{};
    }
    std::span<uint8_t> stage() noexcept override { return stage_; }
    bool send(uint64_t dst_va, uint64_t bytes, std::string* err) override {
        if (sends_left_ == 0u) {
            if (err != nullptr) *err = "fake copy refused";
            return false;
        }
        --sends_left_;
        std::memcpy(at(dst_va, bytes), stage_.data(), bytes);
        return true;
    }

    // The bytes [va, va + n) of one allocation.
    std::vector<uint8_t> bytes_at(uint64_t va, uint64_t n) {
        const uint8_t* p = at(va, n);
        return std::vector<uint8_t>(p, p + n);
    }
    uint64_t last_alloc() const { return last_alloc_; }
    size_t   live() const { return hbm_.size(); }
    size_t   released() const { return released_; }
    void     allow_sends(size_t n) { sends_left_ = n; }
    void     drop_owner() { null_owner_ = true; }

private:
    uint8_t* at(uint64_t va, uint64_t n) {
        auto it = hbm_.upper_bound(va);
        REQUIRE(it != hbm_.begin());
        --it;
        REQUIRE(va + n <= it->first + it->second.size());  // inside one allocation
        return it->second.data() + (va - it->first);
    }

    std::map<uint64_t, std::vector<uint8_t>> hbm_;
    std::vector<uint8_t>                     stage_      = std::vector<uint8_t>(24u * 1024u);
    uint64_t                                 next_va_    = 0x0000100000400100ULL;
    uint64_t                                 last_alloc_ = 0u;
    size_t                                   released_   = 0u;
    size_t                                   sends_left_ = ~size_t{0};
    bool                                     null_owner_ = false;
};

// A loader's texts as the Qwen4 loader hands them over: names and bytes (never 0, so zero padding shows).
struct Loader {
    std::vector<std::vector<uint8_t>> bytes;
    std::vector<ge::TpcCodeText>      texts;
};

Loader qwen4_loader(uint32_t salt) {
    Loader l;
    for (size_t i = 0; i < kKernels; ++i) {
        std::vector<uint8_t> t(kQwen4[i].bytes);
        for (size_t b = 0; b < t.size(); ++b) t[b] = static_cast<uint8_t>(1u + (b * 7u + i + salt) % 251u);
        l.bytes.push_back(std::move(t));
    }
    for (size_t i = 0; i < kKernels; ++i) l.texts.push_back(ge::TpcCodeText{kQwen4[i].name, l.bytes[i]});
    return l;
}

ge::TpcCodeKernelFilter filter(const char* skip, const char* only) {
    ge::TpcCodeKernelFilter f;
    std::string             why;
    REQUIRE(ge::parse_tpc_code_kernel_filter(skip, only, f, &why));
    return f;
}

// `text` at `va`, then zeros up to `slot` bytes.
bool holds(FakeCard& card, uint64_t va, const std::vector<uint8_t>& text, uint64_t slot) {
    const std::vector<uint8_t> got = card.bytes_at(va, slot);
    return std::equal(text.begin(), text.end(), got.begin()) &&
           std::all_of(got.begin() + static_cast<std::ptrdiff_t>(text.size()), got.end(),
                       [](uint8_t b) { return b == 0u; });
}

bool is_pack(size_t i) { return std::strcmp(kQwen4[i].name, kPack) == 0; }

// The line a loader prints for a kernel of the never-load table it holds, built from the table itself.
std::string never_line(std::string_view loader, std::string_view name) {
    const auto at = std::find_if(std::begin(ge::kTpcCodeNeverLoad), std::end(ge::kTpcCodeNeverLoad),
                                 [name](const ge::TpcCodeNeverLoad& k) { return k.name == name; });
    REQUIRE(at != std::end(ge::kTpcCodeNeverLoad));
    return "[TPC-CODE-FILTER] " + std::string(loader) + ": " + std::string(name) + " left out (never bulk loaded: " +
           std::string(at->reason) + "; web " + std::string(at->web_row) + ")";
}

// The Qwen4 loader's lines with the pack left out, by its skip or by the table alone.
std::string qwen4_pack_lines() {
    return "[TPC-CODE-FILTER] reload_tpc_elfs: kernel filter skip: loads=17 left_out=1 (banz_moe_dedup_pack_f8_bf16) "
           "missing=0\n" + never_line("reload_tpc_elfs", kPack);
}

// Every Qwen4 text alone at the start of its own zero padded 64 KB region, listed for the bound card but the pack's.
void check_qwen4_regions(FakeCard& card, const Loader& l, const ge::TpcCodeArena& a) {
    const ge::TpcCodeRegions snap = ge::tpc_code_regions_snapshot();
    for (size_t i = 0; i < kKernels; ++i) {
        REQUIRE(a.text_va[i] % kRegion == 0u && a.text_va[i] == a.text_va[0] + i * kRegion);
        REQUIRE(ge::tpc_code_region_text_bytes(snap, a.text_va[i]) == (is_pack(i) ? 0u : kQwen4[i].bytes));
        REQUIRE(holds(card, a.text_va[i], l.bytes[i], kRegion));
    }
}

// Switch on, the pack skipped and with no variable at all (the never-load table): every Qwen4 text is listed but the
// pack's (noted as left out); the loader's lines name the pack and why; freeing the arena forgets them all.
void qwen4_list_on_leaves_the_pack_out() {
    const ge::TpcCodeKernelFilter skip = filter(kPack, nullptr);
    for (const ge::TpcCodeKernelFilter* f : {&skip, static_cast<const ge::TpcCodeKernelFilter*>(nullptr)}) {
        FakeCard         card;
        const Loader     l = qwen4_loader(0u);
        ge::TpcCodeArena a;
        std::string      err;
        REQUIRE(ge::upload_tpc_code_arena(card, {"reload_tpc_elfs", l.texts, true}, {ge::TpcCodeLoad::kAuto, f}, a,
                                          &err));
        REQUIRE(a.text_va.size() == kKernels && a.listed == kKernels - 1u && a.span_bytes == kKernels * kRegion);
        REQUIRE(card.last_alloc() == (kKernels + 1u) * kRegion);  // one region of slack for the 64 KB start
        REQUIRE(a.filter_line == qwen4_pack_lines());
        const ge::TpcCodeOwnerScope bound(&card);
        check_qwen4_regions(card, l, a);
        REQUIRE(ge::tpc_code_loader_noted());
        card.release(a.alloc);
        REQUIRE(!ge::tpc_code_loader_noted() && ge::tpc_code_regions_snapshot()->empty());
    }
    std::printf("[CASE] qwen4_list_on_leaves_the_pack_out: %zu of %zu listed, skip set or not\n", kKernels - 1u,
                kKernels);
}

// DeepSeek's late loads (.text sizes of the ds3b2 release): one ordinary kernel, then the pack and the three one core
// kernels of the never-load table.
struct LateKernel {
    const char* name;
    uint32_t    bytes;
};
constexpr LateKernel kDsLate[] = {
    {"banz_dsv4_dec_hc_fused_fp8", 22368u},      {kPack, 31872u},
    {"banz_dsv4_dd_kv_keylist", 11520u},         {"banz_dsv4_dec_dq_pcie_send_bf16", 23104u},
    {"banz_dsv4_dec_route_rmw_i32", 24736u},
};

bool late_load(FakeCard& card, const LateKernel& k, const ge::TpcCodeUploadSetting& s, ge::TpcCodeArena& a) {
    const std::vector<uint8_t> bytes(k.bytes, 0x3Cu);
    const ge::TpcCodeText      t{k.name, bytes};
    std::string                err;
    return ge::upload_tpc_code_arena(card, {"late load", {&t, 1u}, false, 4096u, ge::TpcCodeReport::kEach}, s, a, &err);
}

// Switch on, no variable: DeepSeek's late loads leave the pack and the three one core kernels out, each with its own
// line and reason, and list the ordinary kernel.
void ds_late_loads_leave_the_table_out() {
    FakeCard                      card;
    std::vector<ge::TpcCodeArena> arenas(std::size(kDsLate));
    for (size_t i = 0; i < std::size(kDsLate); ++i) {
        REQUIRE(late_load(card, kDsLate[i], {ge::TpcCodeLoad::kAuto, nullptr}, arenas[i]));
        REQUIRE(arenas[i].listed == (i == 0u ? 1u : 0u) && arenas[i].text_va[0] % kRegion == 0u);
        REQUIRE(arenas[i].filter_line == (i == 0u ? std::string() : never_line("late load", kDsLate[i].name)));
    }
    const ge::TpcCodeOwnerScope bound(&card);
    const ge::TpcCodeRegions    snap = ge::tpc_code_regions_snapshot();
    REQUIRE(snap->size() == 1u && ge::tpc_code_region_text_bytes(snap, arenas[0].text_va[0]) == kDsLate[0].bytes);
    for (ge::TpcCodeArena& a : arenas) card.release(a.alloc);
    REQUIRE(!ge::tpc_code_loader_noted());
    std::printf("[CASE] ds_late_loads_leave_the_table_out: 1 of %zu late loads listed\n", std::size(kDsLate));
}

// What reload_tpc_elfs wrote before the common upload: one host image, each text at the next 256 B step, zeros
// between, uploaded at the allocation's start.
std::vector<uint8_t> old_qwen4_image(const Loader& l) {
    uint64_t total = 0u;
    for (const auto& b : l.bytes) total += align_up(b.size(), kStep);
    std::vector<uint8_t> image(total, 0u);
    uint64_t             off = 0u;
    for (const auto& b : l.bytes) {
        std::memcpy(image.data() + off, b.data(), b.size());
        off += align_up(b.size(), kStep);
    }
    return image;
}

// Switch off: the Qwen4 arena is the old one byte for byte (size, every text's VA, every byte), nothing is noted and
// the loader prints nothing.
void qwen4_list_off_is_the_old_image() {
    FakeCard                   card;
    const Loader               l   = qwen4_loader(1u);
    const std::vector<uint8_t> old = old_qwen4_image(l);
    ge::TpcCodeArena           a;
    std::string                err;
    REQUIRE(ge::upload_tpc_code_arena(card, {"reload_tpc_elfs", l.texts, true}, {}, a, &err));
    REQUIRE(card.last_alloc() == old.size() && a.span_bytes == old.size());
    uint64_t off = 0u;
    for (size_t i = 0; i < kKernels; ++i) {
        REQUIRE(a.text_va[i] == a.alloc.dev_va + off);
        off += align_up(kQwen4[i].bytes, kStep);
    }
    REQUIRE(card.bytes_at(a.alloc.dev_va, old.size()) == old);
    REQUIRE(a.listed == 0u && a.filter_line.empty() && !ge::tpc_code_loader_noted());
    card.release(a.alloc);
    std::printf("[CASE] qwen4_list_off_is_the_old_image: %zu B\n", old.size());
}

// Switch off, the registry's layout: each text alone at the next 256 B step, the bytes between never written.
void registry_off_writes_texts_alone() {
    FakeCard         card;
    const Loader     l = qwen4_loader(2u);
    ge::TpcCodeArena a;
    std::string      err;
    REQUIRE(ge::upload_tpc_code_arena(card, {"registry", l.texts}, {}, a, &err));
    REQUIRE(card.last_alloc() == old_qwen4_image(l).size() && a.text_va[0] == a.alloc.dev_va);
    for (size_t i = 0; i < kKernels; ++i) {
        const uint64_t             step = align_up(kQwen4[i].bytes, kStep);
        const std::vector<uint8_t> got  = card.bytes_at(a.text_va[i], step);
        REQUIRE(std::equal(l.bytes[i].begin(), l.bytes[i].end(), got.begin()));
        REQUIRE(std::all_of(got.begin() + kQwen4[i].bytes, got.end(), [](uint8_t b) { return b == kUnwritten; }));
    }
    card.release(a.alloc);
    std::printf("[CASE] registry_off_writes_texts_alone\n");
}

// A late load of one kernel: off, its text alone in at least 4 KB at the allocation's start (as before); on, alone in
// its own zero padded region and listed. Its filter line stays the one it printed before the common upload: none
// while the filter lets it load (the pack skipped is not "missing" from a one kernel load), "<name> left out" else.
void late_load_floor_and_region() {
    FakeCard                       card;
    const std::vector<uint8_t>     text(1000u, 0x5Au);
    const ge::TpcCodeText          t{"banz_fp32_sum4_ordered", text};
    const ge::TpcCodeUploadRequest late{"late load", {&t, 1u}, false, 4096u, ge::TpcCodeReport::kEach};
    const ge::TpcCodeKernelFilter  skip_pack = filter(kPack, nullptr), skip_it = filter("banz_fp32_sum4_ordered", nullptr);
    ge::TpcCodeArena               a;
    std::string                    err;
    REQUIRE(ge::upload_tpc_code_arena(card, late, {}, a, &err));
    REQUIRE(card.last_alloc() == 4096u && a.text_va[0] == a.alloc.dev_va && a.span_bytes == 1024u);
    REQUIRE(card.bytes_at(a.text_va[0], 1000u) == text && card.bytes_at(a.text_va[0] + 1000u, 24u)[0] == kUnwritten);
    card.release(a.alloc);
    REQUIRE(ge::upload_tpc_code_arena(card, late, {ge::TpcCodeLoad::kAuto, &skip_pack}, a, &err));
    REQUIRE(card.last_alloc() == 2u * kRegion && a.text_va[0] % kRegion == 0u && a.listed == 1u);
    REQUIRE(holds(card, a.text_va[0], text, kRegion) && a.filter_line.empty());
    card.release(a.alloc);
    REQUIRE(ge::upload_tpc_code_arena(card, late, {ge::TpcCodeLoad::kAuto, &skip_it}, a, &err));
    REQUIRE(a.listed == 0u && a.filter_line == "[TPC-CODE-FILTER] late load: banz_fp32_sum4_ordered left out");
    REQUIRE(ge::tpc_code_loader_noted());
    card.release(a.alloc);
    std::printf("[CASE] late_load_floor_and_region\n");
}

// The reload_elfs command: a second arena is placed while the first still runs, then the first is freed; only the
// second arena's texts stay listed.
void reload_lists_the_new_arena_only() {
    FakeCard                      card;
    const ge::TpcCodeKernelFilter skip = filter(kPack, nullptr);
    const ge::TpcCodeUploadSetting on{ge::TpcCodeLoad::kAuto, &skip};
    const Loader                  l1 = qwen4_loader(3u), l2 = qwen4_loader(4u);
    ge::TpcCodeArena              a1, a2;
    std::string                   err;
    REQUIRE(ge::upload_tpc_code_arena(card, {"reload_tpc_elfs", l1.texts, true}, on, a1, &err));
    REQUIRE(ge::upload_tpc_code_arena(card, {"reload_tpc_elfs", l2.texts, true}, on, a2, &err));
    card.release(a1.alloc);
    const ge::TpcCodeOwnerScope bound(&card);
    const ge::TpcCodeRegions    snap = ge::tpc_code_regions_snapshot();
    REQUIRE(snap->size() == kKernels - 1u);
    for (size_t i = 0; i < kKernels; ++i) {
        REQUIRE(ge::tpc_code_region_text_bytes(snap, a1.text_va[i]) == 0u);
        REQUIRE(ge::tpc_code_region_text_bytes(snap, a2.text_va[i]) == (is_pack(i) ? 0u : kQwen4[i].bytes));
    }
    card.release(a2.alloc);
    std::printf("[CASE] reload_lists_the_new_arena_only\n");
}

// Refusals are loud and leave nothing behind: a failed copy, a card whose notes the region table refuses (the loader
// would note nothing), an empty text; no texts is no work.
void refusals_free_the_arena() {
    const Loader                   l = qwen4_loader(5u);
    const ge::TpcCodeUploadSetting on{ge::TpcCodeLoad::kAuto, nullptr};
    ge::TpcCodeArena               a;
    std::string                    err;
    FakeCard                       copy_fails;
    copy_fails.allow_sends(5u);  // the second text's copies fail
    REQUIRE(!ge::upload_tpc_code_arena(copy_fails, {"reload_tpc_elfs", l.texts, true}, on, a, &err));
    REQUIRE(err.find("reload_tpc_elfs: copying rms_norm_bf16 failed: fake copy refused") != std::string::npos);
    REQUIRE(copy_fails.live() == 0u && copy_fails.released() == 1u && !a.alloc.valid() && a.text_va.empty());
    FakeCard unnoted;
    unnoted.drop_owner();
    REQUIRE(!ge::upload_tpc_code_arena(unnoted, {"reload_tpc_elfs", l.texts, true}, on, a, &err));
    REQUIRE(err.find("only 0 of the 17 texts its kernel filter lets load got listed") != std::string::npos);
    REQUIRE(unnoted.live() == 0u && !ge::tpc_code_loader_noted());
    const ge::TpcCodeText empty{"empty_text", {}};
    REQUIRE(!ge::upload_tpc_code_arena(unnoted, {"late load", {&empty, 1u}}, on, a, &err));
    REQUIRE(err == "late load: text empty_text is empty" && unnoted.live() == 0u);
    REQUIRE(ge::upload_tpc_code_arena(unnoted, {"late load", {}}, on, a, &err) && !a.alloc.valid());
    std::printf("[CASE] refusals_free_the_arena\n");
}

// BANZ_TPC_CODE_LOAD_ONLY naming a kernel this loader lacks: nothing listed, the line names it missing (the pack keeps
// its own line, as in every set holding it), and the texts still count as noted (a filter's choice, not a silent
// loader).
void only_a_missing_kernel_lists_nothing() {
    FakeCard                      card;
    const Loader                  l    = qwen4_loader(6u);
    const ge::TpcCodeKernelFilter only = filter(nullptr, "banz_not_in_this_loader");
    ge::TpcCodeArena              a;
    std::string                   err;
    REQUIRE(ge::upload_tpc_code_arena(card, {"reload_tpc_elfs", l.texts, true}, {ge::TpcCodeLoad::kAuto, &only}, a,
                                      &err));
    REQUIRE(a.listed == 0u && a.filter_line == "[TPC-CODE-FILTER] reload_tpc_elfs: kernel filter only: loads=0 () "
                                               "left_out=18 missing=1 (banz_not_in_this_loader)\n" +
                                                   never_line("reload_tpc_elfs", kPack));
    const ge::TpcCodeOwnerScope bound(&card);
    REQUIRE(ge::tpc_code_loader_noted() && ge::tpc_code_regions_snapshot()->empty());
    card.release(a.alloc);
    REQUIRE(!ge::tpc_code_loader_noted());
    std::printf("[CASE] only_a_missing_kernel_lists_nothing\n");
}

// ---- env run: the chain compiler and the variables ----

constexpr uint64_t kData  = 0x0000100020000000ULL;
constexpr uint32_t kCores = 24u;  // ChainSyncConfig default num_tpc; every op runs on every core
constexpr uint32_t kOpWreg32 = 0x1u;
constexpr uint16_t kRegCmd = 0xBD94u, kRegIcLo = 0xBDA0u;

ge::ChainOpSpec tpc_op(uint64_t text, bool first) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc;
    op.wait_before  = first ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitTpc;
    op.signal_after = true;
    op.tpc.kernel_text_hbm_va = text;
    op.tpc.tensors = {ge::make_tpc_tensor_2d(kData, ge::kTpcDtFp32, 64u, kCores)};
    op.tpc.srfs = {2304u, 0u};
    op.tpc.grid_size[0] = kCores;
    return op;
}

// One TPC op a text, every switch cold; the options follow the variables (the runners' default).
bool compile(const std::vector<uint64_t>& texts, ge::CompiledChainImages& img, std::string* err) {
    std::vector<ge::ChainOpSpec> ops;
    for (size_t i = 0; i < texts.size(); ++i) ops.push_back(tpc_op(texts[i], i == 0u));
    ge::ChainBuildOptions o{};
    o.in_chain_sob_reset = true;
    o.initial_cold_icache = true;
    o.enable_qman_compaction = true;
    o.enable_qman_delta_compaction = true;
    return ge::compile_chain_images(ops, ge::ChainSyncConfig{}, o, img, err);
}

uint32_t word_at(const std::vector<uint8_t>& img, size_t off) {
    uint32_t w = 0u;
    std::memcpy(&w, img.data() + off, 4u);
    return w;
}

bool is_wreg(const std::vector<uint8_t>& img, size_t off, uint16_t reg) {
    const uint32_t hi = word_at(img, off + 4u);
    return ((hi >> 24) & 0x1Fu) == kOpWreg32 && ((hi >> 8) & 0xFFFFu) == reg;
}

// Every load of the image (an ICACHE base low write, 4 B steps): the text's low VA word and the TPC_CMD load bit.
std::multiset<std::pair<uint32_t, uint32_t>> loads_of(const std::vector<uint8_t>& img) {
    std::multiset<std::pair<uint32_t, uint32_t>> out;
    for (size_t off = 0; off + 24u <= img.size(); off += 4u) {
        if (!is_wreg(img, off, kRegIcLo)) continue;
        REQUIRE(is_wreg(img, off + 16u, kRegCmd));
        out.insert({word_at(img, off), word_at(img, off + 16u) & (ge::kTpcCmdIcachePref32Kb | ge::kTpcCmdIcachePref64Kb)});
    }
    return out;
}

// The old Qwen4 loader's placing: its own arena of 256 B steps, no note (its copies do not matter to a compile).
std::vector<uint64_t> place_without_notes(FakeCard& card, const Loader& l, ge::HbmAlloc& arena) {
    const std::vector<uint8_t> image = old_qwen4_image(l);
    arena = card.alloc(image.size(), nullptr);
    std::vector<uint64_t> vas;
    uint64_t              off = 0u;
    for (size_t i = 0; i < kKernels; ++i) {
        vas.push_back(arena.dev_va + off);
        off += align_up(kQwen4[i].bytes, kStep);
    }
    return vas;
}

// The loads a chain over `vas` must carry: each listed text on every core, 32 KB up to 32 KB of text, 64 KB above.
std::multiset<std::pair<uint32_t, uint32_t>> want_loads(const std::vector<uint64_t>& vas,
                                                        const std::vector<uint32_t>& listed_bytes) {
    std::multiset<std::pair<uint32_t, uint32_t>> want;
    for (size_t i = 0; i < vas.size(); ++i) {
        if (listed_bytes[i] == 0u) continue;
        const uint32_t bit = listed_bytes[i] <= 32768u ? ge::kTpcCmdIcachePref32Kb : ge::kTpcCmdIcachePref64Kb;
        for (uint32_t c = 0; c < kCores; ++c) want.insert({uint32_t(vas[i] & 0xFFFFFFFFULL), bit});
    }
    return want;
}

// The card arms' setting from the variables, with the pack skipped or not: the old loader's chain is refused loudly;
// through the common upload one chain over the Qwen4 list and DeepSeek's late loads loads every text but the pack's
// and the three one core kernels'.
int env_route() {
    const ge::TpcCodeUploadSetting s = ge::tpc_code_upload_setting_from_env();
    REQUIRE(s.mode == ge::TpcCodeLoad::kAuto && s.filter != nullptr);
    REQUIRE(s.filter->kind == ge::TpcCodeFilterKind::kAll || s.filter->names == std::vector<std::string>{kPack});
    FakeCard                card;
    const Loader            l = qwen4_loader(7u);
    ge::HbmAlloc            old;
    ge::CompiledChainImages img{};
    std::string             err;
    REQUIRE(!compile(place_without_notes(card, l, old), img, &err));
    REQUIRE(err.find("no loader noted a TPC text for this card") != std::string::npos);
    card.release(old);
    ge::TpcCodeArena a;
    REQUIRE(ge::upload_tpc_code_arena(card, {"reload_tpc_elfs", l.texts, true}, s, a, &err));
    std::vector<ge::TpcCodeArena> late(std::size(kDsLate));
    std::vector<uint64_t>         vas = a.text_va;
    std::vector<uint32_t>         listed;
    for (size_t i = 0; i < kKernels; ++i) listed.push_back(is_pack(i) ? 0u : kQwen4[i].bytes);
    for (size_t i = 0; i < std::size(kDsLate); ++i) {
        REQUIRE(late_load(card, kDsLate[i], s, late[i]));
        vas.push_back(late[i].text_va[0]);
        listed.push_back(i == 0u ? kDsLate[i].bytes : 0u);
    }
    REQUIRE(compile(vas, img, &err));
    REQUIRE(loads_of(img.tpc_img) == want_loads(vas, listed));
    card.release(a.alloc);
    for (ge::TpcCodeArena& x : late) card.release(x.alloc);
    const auto loading = std::count_if(listed.begin(), listed.end(), [](uint32_t b) { return b != 0u; });
    std::printf("[PASS] env (%s): the unnoted loader refused; %td of %zu texts load on %u cores, not the pack nor the "
                "three one core kernels\n", s.filter->kind == ge::TpcCodeFilterKind::kAll ? "no skip" : "pack skipped",
                loading, vas.size(), kCores);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "env") == 0) return env_route();
    REQUIRE(argc == 1);
    qwen4_list_on_leaves_the_pack_out();
    ds_late_loads_leave_the_table_out();
    qwen4_list_off_is_the_old_image();
    registry_off_writes_texts_alone();
    late_load_floor_and_region();
    reload_lists_the_new_arena_only();
    refusals_free_the_arena();
    only_a_missing_kernel_lists_nothing();
    std::printf("[PASS] tpc_code_upload: 8 of 8\n");
    return 0;
}
