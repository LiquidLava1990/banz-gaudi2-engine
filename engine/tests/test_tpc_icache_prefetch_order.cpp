// CPU-only test of the TPC I-cache bulk load in the chain builder (ds8u lane, speed4 12-22). ICACHE_BASE_ADDERESS
// (0xBDA0 and 0xBDA4, banz/scal_packets.hpp:98) is not a shadow register: written while the kernel before still ran,
// the 64 KB load stalled the QMAN on 12-13 (web GW_MYTH_TPC_ICACHE_PREF). Intel's gaudi_run_tpc_kernel
// (habanalabs-1.24.2 drivers/accel/habanalabs/gaudi/gaudi.c:8755) loads with the core idle: kernel and ICACHE base,
// then TPC_CMD with the invalidate and the prefetch bit (gaudi2 dcore0_tpc0_cfg_masks.h:350 to 361), then a wait,
// then TPC_EXECUTE. In a QMAN stream: the low ICACHE base write carries the engine barrier, the high one follows,
// TPC_CMD carries no barrier of its own, and in wait mode an engine-barrier NOP sits before TPC_EXECUTE.
// BANZ_TPC_CODE_LOAD (banz/tpc_code_load.hpp) turns the load on for every cold switch to a text its loader placed
// alone at the start of a 64 KB region, at 32 or 64 KB by the text's size, with no per-op flag, and always in wait
// mode; only its control values 32nowait and 64nowait drop the NOP (run as `env <value> wait|nowait`, one process
// a value, since the variable is read once a process).
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_code_load.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

constexpr uint64_t kTextA = 0x0000100000400000ULL;  // two texts, each at the start of its own 64 KB region
constexpr uint64_t kTextB = 0x0000100000410000ULL;
constexpr uint64_t kTextC = 0x0000100000420100ULL;  // a packed text (256 B step), in no region
constexpr uint64_t kTextD = 0x0000100000430000ULL;
constexpr uint64_t kData = 0x0000100020000000ULL;
const int kOwnerA = 0, kOwnerB = 0, kOwnerC = 0;  // three cards (region owners)
constexpr uint32_t kOpWreg32 = 0x1u, kOpNop = 0xAu;
constexpr uint16_t kRegCmd = 0xBD94u, kRegExecute = 0xBD98u, kRegIcLo = 0xBDA0u, kRegIcHi = 0xBDA4u;
constexpr uint32_t kCold = 0x0Fu;  // I, D, L and T cache invalidate (hw_direct_scal.cpp compute_chain_tpc_cmd_val)
constexpr uint32_t kCores = 24u;   // ChainSyncConfig default num_tpc; one box a core below

struct Pkt {
    uint32_t value = 0u;
    uint16_t reg = 0u;
    uint32_t opcode = 0u;
    bool eb = false;
    bool mb = false;
};

// One 8 B QMAN packet (hw_direct_scal.cpp write_qman_wreg32_ctrl_at: register 8..23, opcode 24..28, eb 29, mb 31).
Pkt packet_at(const std::vector<uint8_t>& img, size_t off) {
    uint32_t lo = 0u, hi = 0u;
    std::memcpy(&lo, img.data() + off, 4u);
    std::memcpy(&hi, img.data() + off + 4u, 4u);
    return {lo, uint16_t((hi >> 8) & 0xFFFFu), (hi >> 24) & 0x1Fu, ((hi >> 29) & 1u) != 0u, ((hi >> 31) & 1u) != 0u};
}

bool is_wreg(const Pkt& p, uint16_t reg) { return p.opcode == kOpWreg32 && p.reg == reg; }

ge::ChainOpSpec tpc_op(uint64_t text, bool first, bool flagged) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc;
    op.wait_before = first ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitTpc;
    op.signal_after = true;
    op.flags = flagged ? ge::kChainOpIcachePrefetch : uint8_t{0u};
    op.tpc.kernel_text_hbm_va = text;
    op.tpc.tensors = {ge::make_tpc_tensor_2d(kData, ge::kTpcDtFp32, 64u, kCores)};
    op.tpc.srfs = {2304u, 0u};
    op.tpc.grid_size[0] = kCores;
    return op;
}

// A, B, A, B: every op after the first switches the text; `flag_b` marks the B ops for the bulk load.
std::vector<ge::ChainOpSpec> alternating(bool flag_b) {
    return {tpc_op(kTextA, true, false), tpc_op(kTextB, false, flag_b), tpc_op(kTextA, false, false),
            tpc_op(kTextB, false, flag_b)};
}

// The bench chains (no shadow preload) or the live CompactMoE ones (shadow preload with its fix); delta compaction
// and the plain path reach the two emission sites compile_chain_images can build without a card.
ge::ChainBuildOptions chain_opts(bool preload, bool delta) {
    ge::ChainBuildOptions o{};
    o.in_chain_sob_reset = true;
    o.initial_cold_icache = true;
    o.enable_shadow_preload = preload;
    o.enable_tpc_shadow_preload_fix = preload;
    o.enable_qman_delta_compaction = delta;
    o.enable_qman_compaction = true;
    return o;
}

std::vector<uint8_t> compile(const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& o) {
    ge::CompiledChainImages img{};
    std::string err;
    const bool ok = ge::compile_chain_images(ops, ge::ChainSyncConfig{}, o, img, &err);
    if (!ok) std::fprintf(stderr, "compile_chain_images: %s\n", err.c_str());
    REQUIRE(ok);
    return img.tpc_img;
}

struct Expect {
    uint64_t text = 0u;  // the text every load must name; 0: A or B (each op loads its own)
    uint32_t cmd = 0u;   // TPC_CMD value with the load
    bool wait = false;   // engine-barrier NOP between TPC_CMD and TPC_EXECUTE
};

bool names_text(const Pkt& lo, const Pkt& hi, uint64_t text) {
    return lo.value == uint32_t(text & 0xFFFFFFFFULL) && hi.value == uint32_t(text >> 32);
}

// One load at `off`: low base (barrier), high base, TPC_CMD (no barrier), the wait NOP when asked, then TPC_EXECUTE.
void check_load(const std::vector<uint8_t>& img, size_t off, const Expect& e) {
    REQUIRE(off + 40u <= img.size());
    const Pkt lo = packet_at(img, off), hi = packet_at(img, off + 8u), cmd = packet_at(img, off + 16u);
    REQUIRE(is_wreg(lo, kRegIcLo) && lo.eb && lo.mb);
    REQUIRE(is_wreg(hi, kRegIcHi) && !hi.eb);
    REQUIRE(e.text != 0u ? names_text(lo, hi, e.text) : (names_text(lo, hi, kTextA) || names_text(lo, hi, kTextB)));
    REQUIRE(is_wreg(cmd, kRegCmd) && !cmd.eb && cmd.mb && cmd.value == e.cmd);
    size_t next = off + 24u;
    if (e.wait) {
        const Pkt nop = packet_at(img, next);
        REQUIRE(nop.opcode == kOpNop && nop.eb && nop.mb);
        next += 8u;
    }
    REQUIRE(is_wreg(packet_at(img, next), kRegExecute));
}

// Every ICACHE base low write in the image (4 B steps: the scan needs no knowledge of the image layout).
std::vector<size_t> load_offsets(const std::vector<uint8_t>& img) {
    std::vector<size_t> at;
    for (size_t off = 0; off + 8u <= img.size(); off += 4u) {
        if (is_wreg(packet_at(img, off), kRegIcLo)) at.push_back(off);
    }
    return at;
}

void check_loads(const char* name, const std::vector<uint8_t>& img, size_t loads, const Expect& e) {
    const std::vector<size_t> at = load_offsets(img);
    std::printf("[CASE] %s loads=%zu want=%zu img=%zu B\n", name, at.size(), loads, img.size());
    REQUIRE(at.size() == loads);
    for (const size_t off : at) check_load(img, off, e);
}

// The switch every existing caller has (Qwen4 levers, DSv4 mme_attn): every cold op, 64 KB, now barrier first.
void legacy_switch_barrier_first() {
    for (const bool delta : {true, false}) {
        ge::ChainBuildOptions o = chain_opts(true, delta);
        o.enable_tpc_icache_prefetch = true;
        const std::vector<uint8_t> img = compile(alternating(false), o);
        check_loads(delta ? "legacy_delta_preload" : "legacy_plain_preload", img, 4u * kCores,
                    Expect{0u, kCold | ge::kTpcCmdIcachePref64Kb, false});
    }
}

// Only the flagged ops load, with their own text, at the asked size, in the bench's and the live chain options.
void flagged_ops_load(uint8_t kb, bool wait) {
    const uint32_t bit = kb == 32u ? ge::kTpcCmdIcachePref32Kb : ge::kTpcCmdIcachePref64Kb;
    for (const bool preload : {false, true}) {
        for (const bool delta : {true, false}) {
            ge::ChainBuildOptions o = chain_opts(preload, delta);
            o.tpc_icache_prefetch_kb = kb;
            o.tpc_icache_prefetch_wait = wait;
            const std::string name = "flagged_kb" + std::to_string(kb) + (wait ? "_wait" : "_nowait") +
                                     (preload ? "_preload" : "_nopreload") + (delta ? "_delta" : "_plain");
            check_loads(name.c_str(), compile(alternating(true), o), 2u * kCores, Expect{kTextB, kCold | bit, wait});
        }
    }
}

// Off by default: the flag without a size, or a size with no flagged op, leaves the image byte for byte as before.
void default_off_is_byte_identical() {
    for (const bool delta : {true, false}) {
        const std::vector<uint8_t> plain = compile(alternating(false), chain_opts(false, delta));
        REQUIRE(compile(alternating(true), chain_opts(false, delta)) == plain);
        ge::ChainBuildOptions o = chain_opts(false, delta);
        o.tpc_icache_prefetch_kb = 64u;
        o.tpc_icache_prefetch_wait = true;
        REQUIRE(compile(alternating(false), o) == plain);
        REQUIRE(load_offsets(plain).empty());
    }
    std::printf("[CASE] default_off_is_byte_identical\n");
}

// A warm op (the same text again on the core) never loads, flagged or not.
void warm_op_never_loads() {
    ge::ChainBuildOptions o = chain_opts(false, true);
    o.initial_cold_icache = false;
    o.tpc_icache_prefetch_kb = 32u;
    const std::vector<ge::ChainOpSpec> ops = {tpc_op(kTextB, true, true), tpc_op(kTextB, false, true)};
    check_loads("warm_op_never_loads", compile(ops, o), 0u, Expect{});
}

// A size other than 0, 32 or 64 is refused with a message naming the option.
void bad_size_refused() {
    for (const bool code_load : {false, true}) {
        ge::ChainBuildOptions o = chain_opts(false, true);
        (code_load ? o.tpc_code_load : o.tpc_icache_prefetch_kb) = 16u;
        ge::CompiledChainImages img{};
        std::string err;
        REQUIRE(!ge::compile_chain_images(alternating(true), ge::ChainSyncConfig{}, o, img, &err));
        REQUIRE(err.find(code_load ? "tpc_code_load" : "tpc_icache_prefetch_kb") != std::string::npos);
        std::printf("[CASE] bad_size_refused err=\"%s\"\n", err.c_str());
    }
}

bool parses_to(const char* text, ge::TpcCodeLoad mode, ge::TpcCodeLoadOrder order) {
    ge::TpcCodeLoadSetting s{ge::TpcCodeLoad::kAll64, ge::TpcCodeLoadOrder::kNoWait};
    std::string err;
    return ge::parse_tpc_code_load(text, s, &err) && s.mode == mode && s.order == order;
}

// BANZ_TPC_CODE_LOAD values: 0, 32 or 64 (the load waits; 32wait and 64wait say the same, and a runner from before
// the wait form refuses them, so an arm naming them never runs the first form), 32nowait or 64nowait (the control
// without the NOP); unset or empty is off; anything else is refused, naming the variable, and leaves the setting off.
void code_load_parse() {
    using ge::TpcCodeLoad;
    constexpr ge::TpcCodeLoadOrder kWait = ge::TpcCodeLoadOrder::kWait, kNoWait = ge::TpcCodeLoadOrder::kNoWait;
    REQUIRE(parses_to(nullptr, TpcCodeLoad::kOff, kWait) && parses_to("", TpcCodeLoad::kOff, kWait));
    REQUIRE(parses_to("0", TpcCodeLoad::kOff, kWait));
    REQUIRE(parses_to("32", TpcCodeLoad::kAuto, kWait) && parses_to("64", TpcCodeLoad::kAll64, kWait));
    REQUIRE(parses_to("32wait", TpcCodeLoad::kAuto, kWait) && parses_to("64wait", TpcCodeLoad::kAll64, kWait));
    REQUIRE(parses_to("32nowait", TpcCodeLoad::kAuto, kNoWait) && parses_to("64nowait", TpcCodeLoad::kAll64, kNoWait));
    for (const char* bad : {"16", "320", "on", "32 ", "nowait", "0nowait", "0wait", "32NOWAIT", "32nowait "}) {
        ge::TpcCodeLoadSetting s{ge::TpcCodeLoad::kAll64, kNoWait};
        std::string err;
        REQUIRE(!ge::parse_tpc_code_load(bad, s, &err) && s.mode == TpcCodeLoad::kOff && s.order == kWait);
        REQUIRE(err.find("BANZ_TPC_CODE_LOAD") != std::string::npos && err.find("nowait") != std::string::npos);
    }
    REQUIRE(!ge::tpc_code_load_waits(0u) && ge::tpc_code_load_waits(32u) && ge::tpc_code_load_waits(64u));
    static_assert(ge::ChainBuildOptions{}.tpc_code_load == ge::kTpcCodeLoadFollowEnv,
                  "chain options follow BANZ_TPC_CODE_LOAD and stay a literal type");
    REQUIRE(ge::resolve_tpc_code_load(ge::kTpcCodeLoadFollowEnv) == 0u);  // the test runs with the variable unset
    REQUIRE(ge::resolve_tpc_code_load(0u) == 0u && ge::resolve_tpc_code_load(32u) == 32u);
    std::printf("[CASE] code_load_parse\n");
}

// Code arena layout: off keeps today's 256 B steps; on gives every text its own 64 KB aligned regions.
void code_load_layout() {
    using ge::TpcCodeLoad;
    REQUIRE(ge::tpc_code_slot_bytes(8000u, TpcCodeLoad::kOff) == 8192u);
    REQUIRE(ge::tpc_code_slot_bytes(256u, TpcCodeLoad::kOff) == 256u);
    REQUIRE(ge::tpc_code_arena_slack(TpcCodeLoad::kOff) == 0u);
    REQUIRE(ge::tpc_code_arena_base(0x1000100u, TpcCodeLoad::kOff) == 0x1000100u);
    for (const TpcCodeLoad m : {TpcCodeLoad::kAuto, TpcCodeLoad::kAll64}) {
        REQUIRE(ge::tpc_code_slot_bytes(256u, m) == 65536u);
        REQUIRE(ge::tpc_code_slot_bytes(65536u, m) == 65536u);
        REQUIRE(ge::tpc_code_slot_bytes(65537u, m) == 131072u);
        REQUIRE(ge::tpc_code_arena_slack(m) == 65536u);
        REQUIRE(ge::tpc_code_arena_base(0x1000100u, m) == 0x1010000u);
        REQUIRE(ge::tpc_code_arena_base(0x1010000u, m) == 0x1010000u);
    }
    std::printf("[CASE] code_load_layout\n");
}

// Load size by text: none under 4 KB; 32 loads 32 KB up to 32 KB of text and 64 KB above; 64 loads 64 KB.
void code_load_sizes() {
    using ge::TpcCodeLoad;
    REQUIRE(ge::tpc_code_load_kb(TpcCodeLoad::kOff, 20000u) == 0u);
    REQUIRE(ge::tpc_code_load_kb(TpcCodeLoad::kAuto, 4095u) == 0u);
    REQUIRE(ge::tpc_code_load_kb(TpcCodeLoad::kAuto, 4096u) == 32u);
    REQUIRE(ge::tpc_code_load_kb(TpcCodeLoad::kAuto, 32768u) == 32u);
    REQUIRE(ge::tpc_code_load_kb(TpcCodeLoad::kAuto, 32769u) == 64u);
    REQUIRE(ge::tpc_code_load_kb(TpcCodeLoad::kAuto, 100000u) == 64u);
    REQUIRE(ge::tpc_code_load_kb(TpcCodeLoad::kAll64, 4095u) == 0u);
    REQUIRE(ge::tpc_code_load_kb(TpcCodeLoad::kAll64, 8192u) == 64u);
    std::printf("[CASE] code_load_sizes\n");
}

uint64_t region_bytes(uint64_t va) { return ge::tpc_code_region_text_bytes(ge::tpc_code_regions_snapshot(), va); }

// The region table: only texts on a 64 KB boundary with an owner enter; a lookup is exact; dropping an arena's range
// removes its texts; a compile's snapshot does not change under it.
void code_load_regions() {
    std::string err;
    REQUIRE(!ge::tpc_code_regions_add(&kOwnerA, kTextC, 8192u, &err) && err.find("64 KB") != std::string::npos);
    REQUIRE(!ge::tpc_code_regions_add(nullptr, kTextA, 8192u, &err));
    REQUIRE(ge::tpc_code_regions_add(&kOwnerA, kTextA, 8192u, &err));
    REQUIRE(ge::tpc_code_regions_add(&kOwnerA, kTextB, 40000u, &err));
    const ge::TpcCodeRegions snap = ge::tpc_code_regions_snapshot();
    REQUIRE(ge::tpc_code_region_text_bytes(snap, kTextA) == 8192u);
    REQUIRE(ge::tpc_code_region_text_bytes(snap, kTextB) == 40000u);
    REQUIRE(ge::tpc_code_region_text_bytes(snap, kTextC) == 0u);
    ge::tpc_code_regions_drop(&kOwnerA, kTextA, kTextA + ge::kTpcCodeRegionBytes);
    REQUIRE(region_bytes(kTextA) == 0u && region_bytes(kTextB) == 40000u);
    REQUIRE(ge::tpc_code_region_text_bytes(snap, kTextA) == 8192u);
    ge::tpc_code_regions_drop(&kOwnerA, 0u, ~0ull);
    std::printf("[CASE] code_load_regions\n");
}

// A loader's note lists a text only with the switch on, and a refusal leaves the text out.
void code_load_note() {
    ge::tpc_code_regions_note(&kOwnerA, ge::TpcCodeLoad::kOff, kTextA, 8192u);
    REQUIRE(region_bytes(kTextA) == 0u);
    ge::tpc_code_regions_note(&kOwnerA, ge::TpcCodeLoad::kAuto, kTextA, 8192u);
    REQUIRE(region_bytes(kTextA) == 8192u);
    ge::tpc_code_regions_note(&kOwnerA, ge::TpcCodeLoad::kAuto, kTextC, 8192u);
    REQUIRE(region_bytes(kTextC) == 0u);
    ge::tpc_code_regions_drop(&kOwnerA, 0u, ~0ull);
    std::printf("[CASE] code_load_note\n");
}

// A loader writes the text alone when off and its whole region when on, zeros past the text's end, in any chunking.
void code_load_upload_fill() {
    REQUIRE(ge::tpc_code_upload_bytes(5000u, ge::TpcCodeLoad::kOff) == 5000u);
    REQUIRE(ge::tpc_code_upload_bytes(5000u, ge::TpcCodeLoad::kAuto) == ge::kTpcCodeRegionBytes);
    std::vector<uint8_t> text(5000u);
    for (size_t i = 0; i < text.size(); ++i) text[i] = static_cast<uint8_t>(1u + i % 251u);
    const uint64_t total = ge::tpc_code_upload_bytes(text.size(), ge::TpcCodeLoad::kAll64);
    for (const uint64_t step : {uint64_t{4096u}, uint64_t{3000u}, total}) {
        std::vector<uint8_t> out(total, 0xEEu);
        for (uint64_t off = 0u; off < total; off += step) {
            const uint64_t chunk = std::min<uint64_t>(step, total - off);
            ge::tpc_code_fill_chunk(out.data() + off, text.data(), text.size(), off, chunk);
        }
        REQUIRE(std::memcmp(out.data(), text.data(), text.size()) == 0);
        for (size_t i = text.size(); i < out.size(); ++i) REQUIRE(out[i] == 0u);
    }
    std::printf("[CASE] code_load_upload_fill\n");
}

// Two cards in one process share VA numbers and a chain does not name its card: a text loads only where every card
// holding texts placed one alike; when a card goes, the other card's texts load again.
void code_load_owners() {
    std::string err;
    REQUIRE(ge::tpc_code_regions_add(&kOwnerA, kTextA, 8192u, &err));
    REQUIRE(ge::tpc_code_regions_add(&kOwnerA, kTextB, 40000u, &err));
    REQUIRE(ge::tpc_code_regions_add(&kOwnerB, kTextA, 8192u, &err));
    REQUIRE(ge::tpc_code_regions_add(&kOwnerB, kTextD, 40000u, &err));
    REQUIRE(region_bytes(kTextA) == 8192u);
    REQUIRE(region_bytes(kTextB) == 0u && region_bytes(kTextD) == 0u);
    REQUIRE(ge::tpc_code_regions_add(&kOwnerB, kTextB, 12000u, &err));  // same VA, other length: no load
    REQUIRE(region_bytes(kTextB) == 0u);
    ge::tpc_code_regions_drop(&kOwnerB, 0u, ~0ull);
    REQUIRE(region_bytes(kTextA) == 8192u && region_bytes(kTextB) == 40000u);
    ge::tpc_code_regions_drop(&kOwnerA, 0u, ~0ull);
    std::printf("[CASE] code_load_owners\n");
}

// A thread bound to its card looks up that card's texts alone, so the load works where cards placed their arenas
// at different addresses (DeepSeek rank 0 does); unbound threads keep the agreement rule; scopes nest.
void code_load_owner_scope() {
    std::string err;
    REQUIRE(ge::tpc_code_regions_add(&kOwnerA, kTextB, 40000u, &err));
    REQUIRE(ge::tpc_code_regions_add(&kOwnerB, kTextD, 40000u, &err));
    REQUIRE(region_bytes(kTextB) == 0u && region_bytes(kTextD) == 0u);
    {
        const ge::TpcCodeOwnerScope bound_a(&kOwnerA);
        REQUIRE(region_bytes(kTextB) == 40000u && region_bytes(kTextD) == 0u);
        {
            const ge::TpcCodeOwnerScope bound_b(&kOwnerB);
            REQUIRE(region_bytes(kTextB) == 0u && region_bytes(kTextD) == 40000u);
        }
        REQUIRE(region_bytes(kTextB) == 40000u);
        const ge::TpcCodeOwnerScope bound_c(&kOwnerC);  // a card that listed nothing loads nothing
        REQUIRE(region_bytes(kTextB) == 0u && region_bytes(kTextD) == 0u);
    }
    REQUIRE(region_bytes(kTextB) == 0u);
    ge::tpc_code_regions_drop(&kOwnerA, 0u, ~0ull);
    ge::tpc_code_regions_drop(&kOwnerB, 0u, ~0ull);
    std::printf("[CASE] code_load_owner_scope\n");
}

// A card's free_hbm forgets the texts of the freed allocation and close() all of the card's (a card never opened
// frees nothing on the device).
void card_free_drops_regions() {
    std::string err;
    ge::DirectScalCard card;
    REQUIRE(ge::tpc_code_regions_add(&card, kTextA, 8192u, &err));
    REQUIRE(ge::tpc_code_regions_add(&card, kTextB, 8192u, &err));
    ge::HbmAlloc freed{};
    freed.dev_va = kTextA;
    freed.bytes = ge::kTpcCodeRegionBytes;
    card.free_hbm(freed);
    REQUIRE(region_bytes(kTextA) == 0u && region_bytes(kTextB) == 8192u);
    card.close();
    REQUIRE(region_bytes(kTextB) == 0u);
    std::printf("[CASE] card_free_drops_regions\n");
}

// Every load in `img` names A or B and carries the size the switch gives that text (A 8 KB, B 40 KB), with the NOP
// before TPC_EXECUTE when `wait`.
void check_code_loads(const char* name, const std::vector<uint8_t>& img, size_t loads, uint32_t bit_a,
                      uint32_t bit_b, bool wait) {
    const std::vector<size_t> at = load_offsets(img);
    std::printf("[CASE] %s loads=%zu want=%zu img=%zu B\n", name, at.size(), loads, img.size());
    REQUIRE(at.size() == loads);
    for (const size_t off : at) {
        const bool is_a = names_text(packet_at(img, off), packet_at(img, off + 8u), kTextA);
        check_load(img, off, Expect{is_a ? kTextA : kTextB, kCold | (is_a ? bit_a : bit_b), wait});
    }
}

// The switch in a chain: every cold switch to a text in its own region loads (no flag) and waits for the load (the
// variable is unset here, so the wait form), A at 32 KB and B at 64 KB with 32, both at 64 KB with 64; a packed text
// keeps the demand fetch; the regions with the switch off leave the image byte for byte as before.
void code_load_in_chain() {
    std::string err;
    REQUIRE(ge::tpc_code_regions_add(&kOwnerA, kTextA, 8192u, &err));
    REQUIRE(ge::tpc_code_regions_add(&kOwnerA, kTextB, 40000u, &err));
    for (const bool preload : {false, true}) {
        for (const bool delta : {true, false}) {
            ge::ChainBuildOptions o = chain_opts(preload, delta);
            const std::vector<uint8_t> plain = compile(alternating(false), o);
            REQUIRE(load_offsets(plain).empty());
            o.tpc_code_load = 32u;
            check_code_loads("code_load32", compile(alternating(false), o), 4u * kCores,
                             ge::kTpcCmdIcachePref32Kb, ge::kTpcCmdIcachePref64Kb, true);
            o.tpc_code_load = 64u;
            check_code_loads("code_load64", compile(alternating(false), o), 4u * kCores,
                             ge::kTpcCmdIcachePref64Kb, ge::kTpcCmdIcachePref64Kb, true);
            const std::vector<ge::ChainOpSpec> packed = {tpc_op(kTextC, true, false), tpc_op(kTextA, false, false)};
            check_code_loads("code_load_packed", compile(packed, o), kCores, ge::kTpcCmdIcachePref64Kb, 0u, true);
        }
    }
    ge::ChainBuildOptions warm = chain_opts(false, true);
    warm.initial_cold_icache = false;
    warm.tpc_code_load = 32u;
    check_code_loads("code_load_warm", compile({tpc_op(kTextB, true, false), tpc_op(kTextB, false, false)}, warm), 0u,
                     0u, 0u, true);
    ge::tpc_code_regions_drop(&kOwnerA, 0u, ~0ull);
}

// One process a value (the variable is read once): BANZ_TPC_CODE_LOAD=<value> with the chain options following it.
// Every cold switch to A or B loads (A 32 KB, B 64 KB); `want` "wait" asks the NOP before every TPC_EXECUTE behind a
// load, "nowait" its absence (the control: TPC_EXECUTE right behind TPC_CMD, the form before the wait).
int env_route(const char* value, const char* want) {
    const bool wait = std::strcmp(want, "wait") == 0;
    REQUIRE(wait || std::strcmp(want, "nowait") == 0);
    REQUIRE(setenv("BANZ_TPC_CODE_LOAD", value, 1) == 0);
    REQUIRE(ge::tpc_code_load_from_env() == ge::TpcCodeLoad::kAuto);
    REQUIRE(ge::tpc_code_load_setting_from_env().order ==
            (wait ? ge::TpcCodeLoadOrder::kWait : ge::TpcCodeLoadOrder::kNoWait));
    REQUIRE(ge::tpc_code_load_waits(32u) == wait && !ge::tpc_code_load_waits(0u));
    std::string err;
    REQUIRE(ge::tpc_code_regions_add(&kOwnerA, kTextA, 8192u, &err));
    REQUIRE(ge::tpc_code_regions_add(&kOwnerA, kTextB, 40000u, &err));
    for (const bool preload : {false, true}) {
        for (const bool delta : {true, false}) {
            const std::string name = std::string("env_") + value + (preload ? "_preload" : "_nopreload") +
                                     (delta ? "_delta" : "_plain");
            check_code_loads(name.c_str(), compile(alternating(false), chain_opts(preload, delta)), 4u * kCores,
                             ge::kTpcCmdIcachePref32Kb, ge::kTpcCmdIcachePref64Kb, wait);
        }
    }
    ge::tpc_code_regions_drop(&kOwnerA, 0u, ~0ull);
    std::printf("[PASS] BANZ_TPC_CODE_LOAD=%s: every load %s\n", value,
                wait ? "waits (engine-barrier NOP before TPC_EXECUTE)" : "runs without the NOP (control)");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "env") == 0) return env_route(argv[2], argv[3]);
    REQUIRE(argc == 1);
    legacy_switch_barrier_first();
    flagged_ops_load(32u, true);
    flagged_ops_load(64u, false);
    default_off_is_byte_identical();
    warm_op_never_loads();
    bad_size_refused();
    code_load_parse();
    code_load_layout();
    code_load_sizes();
    code_load_regions();
    code_load_note();
    code_load_upload_fill();
    code_load_owners();
    code_load_owner_scope();
    card_free_drops_regions();
    code_load_in_chain();
    std::printf("[PASS] TPC I-cache bulk load: barrier first, flagged ops or BANZ_TPC_CODE_LOAD regions, off by "
                "default\n");
    return 0;
}
