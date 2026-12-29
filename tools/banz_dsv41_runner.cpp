// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_runner: DeepSeek V4.1 Flash 1214 behind banz-f1-server's --serve-stdio bridge.
// Flags: --tp N --modules LIST --pack-dir DIR --model-spec FILE --tpc-dir DIR --kv-tokens N --max-seqs N
// [--max-positions N] [--prefill-budget-tokens N] [--indexer-on-card 0|1] [--vision-dir DIR]
// [--engram-tables FILE --engram-table FILE] --serve-stdio.
// Supports protocol v1 (one request at a time when --max-seqs 1) and protocol v2 (continuous batching
// when --max-seqs > 1 or BANZ_DSV41_PROTO_V2=1). stdout carries JSONL frames only; all logs go to stderr.
// BANZ_DSV41_NEXTN (unset or 0: off, every step as before) drafts greedy requests with the on-card DSpark stages
// (CardDrafter) and verifies them on the backbone (SpecDecoder); [STATS] mtp lines report accepted and drafted.
// BANZ_CORE_DUAL_MICROBATCH (unset or 0: off, every launch as before; 1: 32 and 48 row launches split in two halves on
// compute0 + compute1 once every rank votes yes) says each rank's state on [INFO] dual_mb lines and [DRYRUN] dual_mb.
// BANZ_CORE_DSPINE2 (compiled in only with -DBANZ_CORE_DSPINE2=1; at run time only the literal 1 turns it on, anything
// else leaves every step as before) replaces DSpark with the TP4 block draft sidecar of BANZ_CORE_DSPINE2_DIR: every rank
// pack is checked whole before any DMA, whole greedy blocks of eight verify through verify_sidecar_batch, and every
// request ends with one [DSPINE2] counters line.

#include "banz/core/switch_text.hpp"
#include "banz/core/serve/kv_mirror.hpp"
#include "banz/core/serve/stand_in.hpp"
#include "banz/core/page_reserve.hpp"
#include "banz/core/session/block_drafts.hpp"
#include "banz/core/session/chat_crew.hpp"
#include "banz/core/setup_watch.hpp"
#include "banz/core/stdio/line_io.hpp"
#include "banz/decode_trace.hpp"
#include "banz/load/pack_table.hpp"
#include "banz_dsv41_kv_oracle.hpp"
#include "banz_dsv41_serve.hpp"
#include "banz_dsv41_entry.hpp"
#include "banz_dsv41_session.hpp"
#include "banz_dsv41_vision.hpp"

// BANZ_CORE_DSPINE2=1 builds take the whole sidecar package through its one entry header (tools/: port, port_core,
// backend, target, compile); a build without it stops here, naming what is missing.
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#define BANZ_DSV41_DSPINE2 1
#if !__has_include("banz_dsv41_dspine2_port.hpp")
#error "-DBANZ_CORE_DSPINE2=1 needs tools/banz_dsv41_dspine2_port.hpp and the W47 package beside it (RESULT_DS_OPUS1.md)"
#endif
#include "banz_dsv41_dspine2_port.hpp"
#include "banz_dsv41_dspine2_linear.hpp"

#else
#define BANZ_DSV41_DSPINE2 0
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace dw = banz::dsv41;
namespace dc = banz::dsv41::draft_chain;
namespace db = banz::dsv41::draft_behind;
namespace sc = banz::dsv41::sched;
namespace ss = banz::dsv41::session;
namespace sv = banz::dsv41::serve;
namespace ps = banz::dsv41::prefix_stops;
namespace cst = banz::dsv41::core_start;
namespace kvm = banz::core::serve::kv_mirror;
namespace cs = banz::core::sched;
namespace p3 = ::banz::core::stdio;

struct Flags {
    uint32_t    tp = 0u, kv_tokens = 0u, max_seqs = 1u, max_positions = 0u, prefill_budget = 0u;
    uint32_t    indexer          = 0u;
    bool        indexer_explicit = false;
    std::string modules, pack, spec, elfs, vision, tables, table;
    bool        serve_stdio = false;
    bool        dry_run     = false;  // --dry-run: settings and each rank's launch plan on stdout, no card
    std::string stand_in;             // --stand-in FILE: written replies for the cards (core/serve/stand_in.hpp)
};

// One value flag into `f`; false with the reason for an unknown flag or a bad number.
bool take_flag(Flags& f, const std::string& name, const std::string& v, std::string& err) {
    uint32_t* n = name == "--tp" ? &f.tp : name == "--kv-tokens" ? &f.kv_tokens : name == "--max-seqs" ? &f.max_seqs
                : name == "--max-positions" ? &f.max_positions
                : name == "--prefill-budget-tokens" ? &f.prefill_budget
                : name == "--indexer-on-card" ? &f.indexer : nullptr;
    if (n != nullptr) {
        char*               end = nullptr;
        const unsigned long x   = std::strtoul(v.c_str(), &end, 10);
        if (v.empty() || *end != '\0' || x > 0xFFFFFFFFul) return (err = name + " takes a number, not " + v, false);
        *n = uint32_t(x);
        if (name == "--indexer-on-card") f.indexer_explicit = true;
        return true;
    }
    std::string* s = name == "--modules" ? &f.modules : name == "--pack-dir" ? &f.pack : name == "--model-spec" ? &f.spec
                   : name == "--tpc-dir" ? &f.elfs : name == "--vision-dir" ? &f.vision
                   : name == "--engram-tables" ? &f.tables : name == "--engram-table" ? &f.table
                   : name == "--stand-in" ? &f.stand_in : nullptr;
    if (s == nullptr) return (err = "unknown flag " + name, false);
    *s = v;
    return true;
}

// The module list against the TP and BANZ_ALLOWED_MODULES (set from it when the environment has none).
bool check_modules(const Flags& f, std::string& err) {
    const size_t count = f.modules.empty() ? 0u : size_t(std::count(f.modules.begin(), f.modules.end(), ',')) + 1u;
    if (count != f.tp) {
        return (err = "--modules " + f.modules + " names " + std::to_string(count) + " modules for --tp " +
                      std::to_string(f.tp),
                false);
    }
    const char* env = std::getenv("BANZ_ALLOWED_MODULES");
    if (env != nullptr && f.modules != env) {
        return (err = "--modules " + f.modules + " differs from BANZ_ALLOWED_MODULES " + env, false);
    }
    return env != nullptr || ::setenv("BANZ_ALLOWED_MODULES", f.modules.c_str(), 1) == 0 ||
           (err = "cannot set BANZ_ALLOWED_MODULES", false);
}

bool parse_flags(int argc, char** argv, Flags& f, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve-stdio" || a == "--dry-run") {
            (a == "--dry-run" ? f.dry_run : f.serve_stdio) = true;
            continue;
        }
        if (i + 1 >= argc) return (err = a + " needs a value", false);
        if (!take_flag(f, a, argv[++i], err)) return false;
    }
    if (!f.serve_stdio && !f.dry_run) return (err = "the 1214 runner serves --serve-stdio only", false);
    if (f.tp == 0u || f.tp > 8u) return (err = "--tp 1 to 8", false);
    if (f.pack.empty() || f.spec.empty() || f.elfs.empty()) {
        return (err = "--pack-dir, --model-spec and --tpc-dir are required", false);
    }
    if (f.tables.empty()) f.tables = f.pack + "/engram_hash_tables.bin";
    if (f.table.empty()) f.table = f.pack + "/engram_host_table.bin";
    return check_modules(f, err);
}

// Returns true when all three sparse-indexer TPC ELFs are present inside `elf_dir`.
bool has_indexer_elfs(const std::string& elf_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path  dir(elf_dir);
    if (!fs::is_directory(dir, ec)) return false;
    constexpr std::array<const char*, 3u> kNames = {
        "banz_dsv41_idx_score_bf16",
        "banz_dsv41_idx_select_bf16",
        "banz_dsv41_idx_emit_i32",
    };
    for (const char* name : kNames) {
        const bool ok = fs::is_regular_file(dir / (std::string(name) + ".o"), ec) ||
                        fs::is_regular_file(dir / (std::string(name) + ".elf"), ec);
        if (!ok) return false;
    }
    return true;
}

static_assert(sv::kTailTokens == dw::kEngramMaxNgram - 1u, "a fed tail holds the n-gram look back");

bool device_probe_enabled() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_DSV41_DEVICE_PROBE");
    return on;
}

// What the core's crew (banz/core/session/chat_crew.hpp) asks of this model: its rank, and the calls a rank makes of its own.
struct CrewModel {
    using Rank   = ss::Rank;
    using Config = ss::Config;
    using Driver = dw::RankDriver;
    using Taps   = dw::MtpTapLog;
    using Ring   = dw::MtpRing;

    static constexpr const char* kTileEnv         = "BANZ_DSV41_TILE_MIB";
    static constexpr const char* kEarlyCommitName = "BANZ_DSV41_DRAFT_CHAIN bit 1";
    static constexpr const char* kBatchSpan       = "dsv41_step_batch";
    static constexpr const char* kStepSpan        = "dsv41_step";
    static constexpr double      kReadRowsPerMs   = ps::kRowsPerMs;
    static constexpr uint32_t    kWindow          = ss::kWindow;
    static constexpr auto&       kBehind          = db::kBehind;

    static uint32_t spin_us() { return dw::fanout_spin_us(); }
    static bool     early_commit() { return (dc::bits() & dc::kEarlyCommit) != 0u; }
    static bool     probe_on() { return device_probe_enabled(); }
    static bool     open_card(Rank& r, std::string& err) { return ss::open_card(r, err); }
    static bool     setup(Rank& r, std::string& err) {
        return ss::setup(r, err) &&
               r.driver.enable_fast_path(dw::fast_path_from_env(banz::dsv41::cardtool::host_copy(r.card)), &err);
    }
    static bool check_pages(Rank& r, std::string& err) { return ss::kv_quant_oracle(r, err); }
    static bool reset_slot(Rank& r, uint32_t slot, std::string& err) { return ss::reset_slot(r, slot, err); }
    static bool rollback_slot(Rank& r, uint32_t slot, std::span<const int32_t> tail, uint64_t kept, std::string& err) {
        return ss::rollback_slot(r, slot, tail, kept, err);
    }
    static ss::ChunkLimits chunk_limits(const Rank& r) { return ss::chunk_limits(r.views, r.piece, r.max_bucket); }
    static bool read_taps(Rank& r, const Driver& d, uint64_t arena, uint32_t first, uint32_t n, std::vector<uint16_t>& rows,
                          std::string& err) {
        namespace tr = banz::core::pipe::trace;
        const tr::Span d2h(banz::core::session::host_trace_of(r), tr::kD2h);
        return ss::read_hidden_tap_card(r.card, d, arena, first, n, rows, err, &r.tap_wb);
    }
};

using Crew = banz::core::session::ChatCrew<CrewModel>;

int refuse(sv::Wire& wire, const std::string& err) {
    std::fprintf(stderr, "[FAIL] %s\n", err.c_str());
    wire.put(p3::format_error_jsonl(0u, err));
    return 2;
}

banz::dsv41::vision_cpu::Dsv41VisionTower g_vision_tower;

#if BANZ_DSV41_DSPINE2
// ---- BANZ_CORE_DSPINE2=1 (compiled out otherwise; at run time only the literal 1 turns it on) ----

namespace sd  = ::banz::core::drafts::sidecar;
namespace dsp = ::banz::dsv41::dspine2;

constexpr uint32_t kDspine2Ranks = 4u;   // the sidecar group is TP4 (session::SidecarGroup)
constexpr uint32_t kDspine2Chats = 16u;  // chats of one sidecar step at most

bool proto_v2_of(const Flags& f);  // below: protocol v2, whose batch loop is the sidecar's only route

// `name`.o appended to `missing` (comma separated) when `elf_dir` lacks it.
void note_missing_elf(const std::string& elf_dir, const std::string& name, std::string& missing) {
    std::error_code             ec;
    const std::filesystem::path p = std::filesystem::path(elf_dir) / (name + ".o");
    if (!std::filesystem::is_regular_file(p, ec)) missing += (missing.empty() ? "" : ", ") + p.string();
}

// The TPC objects the sidecar loads from `elf_dir` (the stage runner's kernels, then the lowering's) that are missing,
// comma separated; empty when all are there. One source each: the port and the lowering load the same names.
std::string missing_dspine2_elfs(const std::string& elf_dir) {
    std::string missing;
    for (const auto& k : ::banz::core::drafts::spine::kernels) note_missing_elf(elf_dir, std::string(k.symbol), missing);
    for (const char* name : dsp::kLoweringElfs) note_missing_elf(elf_dir, name, missing);
    return missing;
}

size_t dspine2_elf_count() {
    return std::size(::banz::core::drafts::spine::kernels) + std::size(dsp::kLoweringElfs);
}

using Dspine2Gate = ::banz::core::serve::DSpine2Linear;


// This run's sidecar: the port binding the group to the crew's cards, and the gate the loop drafts through.
struct Dspine2Run {
    std::unique_ptr<dsp::Port>   port;
    std::unique_ptr<Dspine2Gate> gate;
    uint32_t                     chats = 0u;

    ::banz::core::drafts::spine::Session* session() noexcept { return port != nullptr ? port->session() : nullptr; }
};

Dspine2Run g_dspine2;

// Why this start cannot run the sidecar, else empty: TP4, protocol v2, no early commit or draft behind launches (both
// act on DSpark rows), and every TPC object the port and the lowering load in --tpc-dir.
std::string dspine2_refusal(const Flags& f) {
    const std::string on = std::string(sd::kSwitch) + "=1: ";
    if (!ss::batch_step_on()) return on + "linear verify needs BANZ_DSV41_BATCH_STEP=1";
    if (f.tp != kDspine2Ranks) return on + "the sidecar group is TP4, not --tp " + std::to_string(f.tp);
    if (!proto_v2_of(f)) return on + "the sidecar verifies in the batch loop only (--max-seqs 2 or more, or BANZ_DSV41_PROTO_V2=1)";
    if ((dc::bits() & dc::kEarlyCommit) != 0u) return on + "clear BANZ_DSV41_DRAFT_CHAIN bit 1 (early commit of DSpark rows)";
    if (db::any_on()) return on + "turn the draft behind switches off (they launch DSpark rows)";
    if (const std::string miss = missing_dspine2_elfs(f.elfs); !miss.empty()) return on + "--tpc-dir lacks " + miss;
    return "";
}

// Before any card opens: every rank pack checked whole by sidecar::load_sidecar (manifest, size, TOC CRC-32, SHA-256,
// dtypes, card budget, freed HBM) before any DMA; the states stay in ss::dspine2_host::packs() for setup_mtp and the
// port. Off: nothing read, nothing set. Any failure stops the start naming the rank and its file.
bool prepare_dspine2(const Flags& f, ss::Config& cfg, std::string& err) {
    ss::dspine2_host::Packs& packs = ss::dspine2_host::packs();
    packs                          = ss::dspine2_host::Packs{};
    packs.config                   = sd::DSpine2Config::from_env();
    if (!packs.config.enabled) return true;
    if (!dsp::producer::bf16_only(dw::kv_quant_on(),err)) return false;
    if (const std::string why = dspine2_refusal(f); !why.empty()) return (err = why, false);
    packs.ranks.resize(f.tp);
    for (uint32_t r = 0u; r < f.tp; ++r) {
        std::string why;
        if (!sd::load_sidecar(packs.config, sd::SidecarAsk{r, f.tp, true}, packs.ranks[r], &why)) {
            return (err = std::string(sd::kSwitch) + "=1: rank " + std::to_string(r) + " pack " +
                          sd::rank_file(packs.config, r) + ": " + why,
                    false);
        }
    }
    cfg.mtp         = true;  // the target keeps its tap rows for the sidecar; setup_mtp skips DSpark's weights, plans, rings
    g_dspine2.chats = std::min(cfg.max_slots, kDspine2Chats);
    std::fprintf(stderr, "[DSPINE2] on: %u rank packs in %s checked whole (SHA-256) before any DMA, %zu TPC objects in %s\n",
                 f.tp, packs.config.dir.c_str(), dspine2_elf_count(), f.elfs.c_str());
    return true;
}

// After the warm, before the drafter: the port puts the four checked payloads on the crew's cards (from data_offset),
// one arena a rank, the lowering and the TPC objects, and binds the group's runner and target views. Off: nothing.
bool bind_dspine2(Crew& crew, const Flags& f, size_t vocab, std::string& err) {
    const ss::dspine2_host::Packs& packs = ss::dspine2_host::packs();
    if (!packs.config.enabled) return true;
    if (!crew.batch_step_enabled()) return (err = "DSpine2 refuses the serial stepper", false);
    auto& stepper = static_cast<sv::BatchStepper&>(crew);
    const uint32_t max_depth = stepper.max_verify_depth();
    if (crew.ranks().size() != 4 || !crew.ranks().front() || !crew.ranks().front()->cfg ||
        vocab <= dsp::Dsv41DSpine2Backend::kMaskToken || vocab > UINT32_MAX/10240u || vocab%4)
        return (err = "invalid TP4 target geometry",false);
    const dsp::PortAsk ask{packs.ranks, f.elfs, g_dspine2.chats, static_cast<int32_t>(vocab),
                           static_cast<int32_t>(sv::kEosId)};
    uint32_t capacity = 0;
    if (!dsp::port_chats(ask.capacity,std::getenv(dsp::kMaxChatsSwitch),capacity,err)) return false;
    const auto slots = ss::slots_of(*crew.ranks().front());
    auto owner = std::make_shared<dsp::target::Group>(
        dsp::target_settings<dsp::Dsv41DSpine2Backend>(ask,capacity),slots);
    uint32_t row_limit = UINT32_MAX;
    unsigned member = 0;
    for (const auto& rank : crew.ranks()) {
        if (!rank || !rank->cfg || rank->rank != member++ || ss::slots_of(*rank) != slots)
            return (err = "inconsistent TP4 rank or slot geometry", false);
        rank->dspine2_owner = owner;
        rank->dspine2_target.group = owner.get();
        if (!dsp::linear_verify_room(*rank, max_depth, err)) return false;
        if (!ss::dspine2_prepare_store(*rank, vocab, err)) return false;
        if (rank->dspine2_target.group != crew.ranks().front()->dspine2_target.group)
            return (err = "DSpine2 ranks do not share one committed target", false);
        row_limit = std::min(row_limit, rank->max_bucket);
    }
    uint32_t bucket = 0;
    for (uint32_t n : ss::row_buckets())
        if (n <= row_limit) bucket = std::max(bucket, n);
    if (bucket < 9u) return (err = "DSpine2 needs a nine-row verify bucket", false);
    g_dspine2.port = dsp::bind_dsv41_dspine2_port(crew, ask, err);
    if (g_dspine2.session() == nullptr) {
        g_dspine2.port.reset();
        return (err = std::string(sd::kSwitch) + "=1: port bind: " + (err.empty() ? "no bound session" : err), false);
    }
    g_dspine2.gate = std::make_unique<Dspine2Gate>(g_dspine2.session()->runner,
                                                  g_dspine2.port->capacity(), bucket, owner);
    std::fprintf(stderr, "[DSPINE2] linear TP4: 9 rows per chat, capacity %u, bucket limit %u\n",
                 g_dspine2.port->capacity(), bucket);
    return true;
}


// One [DSPINE2] counters line beside [STATS] (the [DRAFT_BEHIND] and [CARD_ATTN] form); nothing when off. fallbacks
// counts the port's target-only steps and the writer steps the gate kept on the target.
void print_dspine2_counters() {
    if (g_dspine2.port == nullptr) return;
    auto c = g_dspine2.port->counters();
    if (g_dspine2.gate) {
        c.checks = g_dspine2.gate->checks();
        c.drafts = 8u * c.checks;
        c.accepted = g_dspine2.gate->accepted();
    }

    const auto     u         = [](uint64_t x) { return static_cast<unsigned long long>(x); };
    const uint64_t fallbacks = uint64_t(c.fallbacks) + (g_dspine2.gate != nullptr ? g_dspine2.gate->target_only() : 0u);
    const double   mean      = c.checks > 0u ? double(c.accepted) / double(c.checks) : 0.0;
    std::fprintf(stderr,
                 "[DSPINE2] counters checks=%llu drafts=%llu accepted=%llu mean_accept=%.3f card_ms=%.3f fallbacks=%llu\n",
                 u(c.checks), u(c.drafts), u(c.accepted), mean, double(c.card_ms), u(fallbacks));
}
#endif

// BANZ_CORE_STEER, before any card opens: the settings, the paths that run rows without the step chain, and the start
// log's one line when on (banz/core/steer/steer_session.hpp).
bool read_steer(const ge::ModelGraphSpec& spec, ss::Config& cfg, std::string& err) {
    namespace st = banz::core::steer;
    const char*     family = std::getenv("BANZ_STEP_FAMILY_TIMING");
    st::SessionForm form;
    form.paths = {{!ss::chain_wanted(), "a start without chains", "BANZ_DSV41_CHAIN=1"},
                  {family != nullptr && std::strcmp(family, "1") == 0, "family timing", "BANZ_STEP_FAMILY_TIMING=0"}};
    const st::ModelShape shape{spec.hidden_size, spec.num_hidden_layers, std::max(1u, spec.residual.hc_mult),
                               banz::kPaddedRowBuckets.back()};
    st::Start   start;
    std::string line;
    if (!st::read_start(st::settings_path_from_env(), shape, {cfg.world, 0u}, form, start, line, err)) return false;
    if (start.plan != nullptr) std::fprintf(stderr, "%s\n", line.c_str());
    if (start.plan != nullptr) cfg.steer_chats = std::make_shared<st::Chats>(std::max(1u, cfg.max_slots), start.plan->key());
    cfg.steer = std::move(start.plan);
    return true;
}

// The config from the spec and the flags, before any engram file or card opens (no engram yet).
bool base_config(const Flags& f, ss::Config& cfg, size_t& vocab, std::string& err) {
    ge::ModelGraphSpec spec{};
    if (!ge::ModelGraphSpec::load_file(f.spec, spec, &err)) return false;
    vocab                 = spec.vocab_size;
    const bool indexer_on = f.indexer != 0u || (!f.indexer_explicit && has_indexer_elfs(f.elfs));
    const uint32_t pos    = dw::resolve_max_positions(f.kv_tokens, indexer_on, f.max_positions);
    if (pos < 2u) return (err = "--kv-tokens " + std::to_string(f.kv_tokens) + " leaves no room", false);
    cfg = ss::Config{f.spec, f.pack, f.elfs, f.tp, spec.num_hidden_layers, 0u, pos, true, nullptr, indexer_on,
                     sc::clamp_slots(f.max_seqs)};
    if (!read_steer(spec, cfg, err)) return false;
    banz::core::drafts::WalkWidth walk{};
    if (!banz::core::drafts::walk_width_from_env(spec.decode_loop.speculation.draft_walk_width, spec.vocab_size,
                                                 walk, &err)) {
        return false;
    }
    cfg.draft_walk_width = walk.width;
    cfg.final_softcap    = banz::core::logit_softcap_from(spec.final_logit_softcap).cap;
    cfg.logit_multiplier = static_cast<float>(spec.logit_multiplier);
    if (walk.width != banz::core::drafts::kWalkWidthDefault || walk.from_lever) {
        std::fprintf(stderr, "[INFO] %s\n", banz::core::drafts::walk_width_line(walk).c_str());
    }
    bool full_walk = false;  // read again by CardDrafter; a wrong text stops the start here
    return banz::core::drafts::full_walk_from_env(full_walk, &err) && banz::core::drafts::walk_chats_ok(&err);
}

// BANZ_ENGRAM_RESIDENCY=mlock: the warmed table is pinned too, while BANZ_ENGRAM_RESERVE_GIB (32) of memory stay free.
void pin_engram(const dw::EngramHost& engram) {
    const char* mode = std::getenv("BANZ_ENGRAM_RESIDENCY");
    bool        lock = false;
    if (!banz::core::ngram::hold_mode(mode, lock)) {
        std::fprintf(stderr, "[WARN] BANZ_ENGRAM_RESIDENCY='%s' is no mode: the table is warmed, not pinned\n", mode);
    }
    if (!lock) return;
    const uint64_t reserve = uint64_t(banz::core::sw::in_range("BANZ_ENGRAM_RESERVE_GIB", 0u, 1u << 20u, 32u)) << 30u;
    const uint64_t pinned  = engram.lock(reserve);
    std::fprintf(stderr, "[INFO] engram pinned: %.2f of %.2f GiB\n", double(pinned) / 1073741824.0,
                 double(engram.table_bytes()) / 1073741824.0);
}

bool prepare(const Flags& f, dw::EngramHost& engram, ss::Config& cfg, size_t& vocab, std::string& err) {
    if (!base_config(f, cfg, vocab, err)) return false;
    if (!engram.open(f.tables, &err, f.table)) return (err = "engram host table: " + err, false);

    std::fprintf(stderr, "[INFO] engram warm start (%s)\n", f.table.c_str());
    if (!engram.warm(8u, &err)) return (err = "engram warm: " + err, false);
    std::fprintf(stderr, "[INFO] engram warm done\n");
    pin_engram(engram);
    if (!f.vision.empty()) {
        namespace vc = banz::dsv41::vision_cpu;
        if (vc::enabled()) {
            if (!g_vision_tower.init(f.vision, &err)) return (err = "vision: " + err, false);
            std::fprintf(stderr, "[INFO] dsv41 vision_cpu: ready (%s, 0 MiB HBM)\n", f.vision.c_str());
        } else {
            std::fprintf(stderr, "[INFO] --vision-dir %s read; set BANZ_DSV41_VISION=1 to enable CPU vision tower\n",
                         f.vision.c_str());
        }
    }
    cfg.engram = &engram;
    return true;
}

void print_stats(const char* when, const sv::SpecDecoder* spec = nullptr) {
    std::fprintf(stderr, "[STATS] %s fallback_count=%llu\n", when,
                 static_cast<unsigned long long>(banz::fallback_count()));
    if (spec != nullptr) std::fprintf(stderr, "%s\n", sv::format_mtp_stats(spec->stats()).c_str());
    if (banz::dsv41::idx_paths::on()) banz::dsv41::idx_paths::say_totals();
    const std::string slow = banz::core::key_search::cand_dense::no_room().line();
    if (!slow.empty()) std::fprintf(stderr, "%s\n", slow.c_str());
#if BANZ_DSV41_DSPINE2
    print_dspine2_counters();
#endif
}

// BANZ_DSV41_NEXTN: off (unset, empty, 0 or off) leaves the config as it was; on (1 to 5 or auto) checks every rank
// file's DSpark tensors against mtp::MtpGraphPlan before any card opens and sets Config::mtp. Anything else is refused.
bool parse_nextn(const Flags& f, ss::Config& cfg, sv::mtp::MtpConfig& out, std::string& err) {
    const std::string old_tree = sv::mtp::old_tree_refusal(std::getenv(sv::mtp::kEnvMtpTree.data()),
                                                           std::getenv(sv::mtp::kEnvMtpTreeMaxRows.data()));
    if (!old_tree.empty()) return (err = old_tree, false);
#if BANZ_DSV41_DSPINE2
    if (!prepare_dspine2(f, cfg, err)) return false;
#endif
    bool ok = true;
    out     = sv::mtp::parse_mtp_config_from_env(&ok);
    if (!ok) {
        const char* raw = std::getenv(sv::mtp::kEnvNextN.data());
        return (err = std::string("BANZ_DSV41_NEXTN=") + (raw == nullptr ? "" : raw) +
                      " is neither 0, off, auto nor a draft depth of 1 to 5",
                false);
    }
    if (out.mode == sv::mtp::MtpMode::Off) return true;
#if BANZ_DSV41_DSPINE2
    if (ss::dspine2_host::replaces_mtp()) return true;  // the sidecar replaces DSpark: its pack is never checked or loaded
#endif
    size_t matched = 0u;
    if (!dw::validate_mtp_pack(f.pack, f.tp, matched, &err)) return (err = "BANZ_DSV41_NEXTN: " + err, false);
    std::fprintf(stderr,
                 "[INFO] BANZ_DSV41_NEXTN: DSpark plan of 3 stages matches %zu tensors over %u rank files"
                 " (tree=%d split_p=%.2f tree_max_rows=%u conf_gate=%d conf_min_p=%.2f)\n",
                 matched, f.tp, out.tree_enabled ? 1 : 0, out.tree_split_p, out.tree_max_rows,
                 out.conf_gate ? 1 : 0, out.conf_min_p);
    cfg.mtp = true;
    return true;
}

// The DSpark Markov head (BANZ_DSV41_NEXTN above 0), read on the host from rank 0's file before any card opens; a
// missing or misshaped head fails closed here. Off: nothing is read.
bool load_drafter(const Flags& f, const ss::Config& cfg, dw::MarkovTables& out, std::string& err) {
    out = dw::MarkovTables{};
    if (!cfg.mtp) return true;
#if BANZ_DSV41_DSPINE2
    if (ss::dspine2_host::replaces_mtp()) return true;  // the sidecar replaces the Markov head: nothing read
#endif
    if (!dw::load_markov_tables(f.pack + "/rank0.bnzw", out, &err)) return (err = "BANZ_DSV41_NEXTN: " + err, false);
    std::fprintf(stderr, "[INFO] BANZ_DSV41_NEXTN: DSpark Markov head on the host, two FP32 tables of %u x %u\n",
                 out.vocab, out.rank);
    return true;
}

// The on-card DSpark drafter: its three stages run as the commit and draft graphs on every rank, the host's side is the
// core's (core/session/block_drafts.hpp) over the Crew's launches and each slot's books (MtpSlot).
using CardDrafter = banz::core::session::BlockDrafts<Crew, dw::MarkovTables>;

// Chats a draft launch at most: BANZ_DSV41_MTP_DRAFT_MAX_SLOTS, else what the largest draft plan holds.
size_t draft_launch_chats() {
    constexpr unsigned long most = std::max(1u, ss::kMtpDraftBatchRows.back() / ss::kMtpDraftRows);
    return std::min(most, banz::core::sw::in_range("BANZ_DSV41_MTP_DRAFT_MAX_SLOTS", 1ul, ~0ul, most,
                                                   banz::core::sw::Num::Digit));
}

banz::core::session::BlockDraftFacts drafter_facts(const ss::Config& cfg) {
    banz::core::session::BlockDraftFacts f{ss::Rank::kDraft};
    f.commit_rows  = ss::kMtpCommitRows.back();
    f.draft_rows   = ss::kMtpDraftBatchRows.back();
    f.chats        = draft_launch_chats();
    f.positions    = cfg.positions;
    f.walk_width   = cfg.draft_walk_width;
    f.end_token    = sv::kEosId;
    f.early_commit = (dc::bits() & dc::kEarlyCommit) != 0u;
    f.prof         = banz::core::sw::is_one("BANZ_DSV41_PROF_MTP");
#if BANZ_DSV41_DSPINE2
    f.sidecar = g_dspine2.session();  // null while off: the built-in path as before
#endif
    return f;
}

void print_timing(const sv::RequestTiming& t) {
    std::fprintf(stderr, "[TIMING] id=%llu prefill_ms=%.3f decode_ms=%.3f step_ms=%.3f fallback_count=%llu\n",
                 static_cast<unsigned long long>(t.id), t.prefill_ms, t.decode_ms, t.step_ms,
                 static_cast<unsigned long long>(banz::fallback_count()));
}

bool env_eq(const char* name, const char* expected) {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, expected) == 0;
}

// BANZ_CORE_KV_POOL=1 (L4 step 4 hook 1): the pool size from core data, the owner's floor of the layout first
// (core_kv in tools/banz_dsv41_serve.hpp); the HBM estimate counts the pool's card bytes (cfg.kv_card_bytes).
bool core_pool_tokens(ss::Config& cfg, uint64_t& tokens, std::string& err) {
    dw::core_kv::PoolPlan plan{};
    if (!dw::core_kv::plan_pool(std::getenv(banz::kvpool::kEnvUnifiedKvPool), dw::core_kv::kPoolTokensEnv,
                                std::getenv(dw::core_kv::kPoolTokensEnv), cfg.world, cfg.max_slots, cfg.positions,
                                dw::core_kv::serve_shape(), plan, err)) {
        return false;
    }
    tokens            = plan.tokens;
    cfg.kv_card_bytes = plan.card_bytes;
    std::fprintf(stderr,
                 "[INFO] dsv41 core kv pool: %llu tokens (floor %llu, %llu MiB a card), %llu MiB a card with the "
                 "rings of %u slots\n",
                 static_cast<unsigned long long>(plan.tokens), static_cast<unsigned long long>(plan.floor),
                 static_cast<unsigned long long>(plan.floor_card_bytes >> 20u),
                 static_cast<unsigned long long>(plan.card_bytes >> 20u), cfg.max_slots);
    return true;
}

// BANZ_UNIFIED_KV_POOL=1 (or BANZ_CORE_KV_POOL=1, which includes it): every chat slot draws 128 token pages from one
// pool of BANZ_DSV41_KV_POOL_TOKENS tokens (unset: every slot's whole room; with the core switch the owner's floor).
// Refuses the settings whose launches address a slot's slice directly, and the tail lender, which would hand out
// frames of a pool that is full of live chats.
bool prepare_kv_pages(dw::KvPages& pages, ss::Config& cfg, std::string& err) {
    const auto env = banz::kvpool::UnifiedKvPoolEnvConfig::from_env();
    if (!env.valid) return (err = env.error, false);
    const bool core   = dw::core_kv::on(std::getenv(dw::core_kv::kEnvSwitch));
    uint64_t   tokens = uint64_t(cfg.max_slots) * cfg.positions;
    if (!env.enabled && !core) return true;
    if (core && !core_pool_tokens(cfg, tokens, err)) return false;
    if (!cfg.split || !cfg.indexer || cfg.max_slots < 2u || !env_eq("BANZ_DSV41_BATCH_STEP", "1") ||
        env.tail_borrow_enabled) {
        return (err = "BANZ_UNIFIED_KV_POOL=1 needs --indexer-on-card 1, --max-seqs above 1 and BANZ_DSV41_BATCH_STEP=1, "
                      "with BANZ_UNIFIED_KV_TAIL_BORROW off",
                false);
    }
    if (const char* raw = std::getenv("BANZ_DSV41_KV_POOL_TOKENS"); !core && raw != nullptr && raw[0] != '\0') {
        char* end = nullptr;
        tokens    = std::strtoull(raw, &end, 10);
        if (*end != '\0') return (err = std::string("BANZ_DSV41_KV_POOL_TOKENS=") + raw + " is not a count", false);
    }
    if (!pages.init(cfg.max_slots, cfg.positions, tokens, &err)) return false;
    cfg.kv_pages = &pages;
    std::fprintf(stderr, "[INFO] dsv41 kv pages: %u pages of 128 tokens shared by %u slots of up to %u tokens\n",
                 pages.free_pages(), cfg.max_slots, cfg.positions);
    return true;
}

// The tokens of the serve's KV pool: the shared pages when there are, else every slot's whole room.
uint64_t serve_pool_tokens(const ss::Config& cfg) {
    if (cfg.kv_pages == nullptr) return uint64_t(cfg.max_slots) * cfg.positions;
    return uint64_t(cfg.kv_pages->slice_pages()) * cfg.max_slots * dw::KvPages::kPageTokens;
}

// Bytes the host can still give out (MemAvailable), 0 when it does not say.
uint64_t host_free_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string   name, unit;
    for (uint64_t kib = 0u; f >> name >> kib;) {
        if (name == "MemAvailable:") return kib << 10u;
        std::getline(f, unit);
    }
    return 0u;
}

// BANZ_DSV41_HOST_KV_RESTORE_MIB: restore bytes in flight a rank and order, 2 to 1024; unset is 64.
bool parse_host_kv_restore(ss::Config& cfg, std::string& err) {
    const char* raw = std::getenv("BANZ_DSV41_HOST_KV_RESTORE_MIB");
    if (raw == nullptr || raw[0] == '\0') return true;
    char*               end = nullptr;
    const unsigned long mib = std::strtoul(raw, &end, 10);
    if (*end != '\0' || mib < 2ul || mib > 1024ul) {
        return (err = std::string("BANZ_DSV41_HOST_KV_RESTORE_MIB=") + raw + " is not 2 to 1024", false);
    }
    cfg.host_kv_restore_bytes = uint64_t(mib) << 20u;
    return true;
}

// BANZ_DSV41_HOST_KV_GIB: pinned host RAM for KV pages, split evenly over the ranks; unset or 0 is off, 64 the most. It
// must leave the host 32 GiB. Full size pages (live) and FP4 pages (BANZ_DSV41_KV_QUANT=1) both go out and back as
// their bytes are (ss::host_page_regions).
bool prepare_host_kv(ss::Config& cfg, std::string& err) {
    const char* raw = std::getenv("BANZ_DSV41_HOST_KV_GIB");
    if (raw == nullptr || raw[0] == '\0') return true;
    char*               end = nullptr;
    const unsigned long gib = std::strtoul(raw, &end, 10);
    if (*end != '\0' || gib > 64ul || (gib > 0ul && gib < cfg.world)) {
        return (err = std::string("BANZ_DSV41_HOST_KV_GIB=") + raw + " is not 0 or " + std::to_string(cfg.world) + " to 64",
                false);
    }
    if (gib == 0ul) return true;
    if (cfg.kv_pages == nullptr || !env_eq("BANZ_DSV41_PREFIX_REUSE", "1")) {
        return (err = "BANZ_DSV41_HOST_KV_GIB needs BANZ_UNIFIED_KV_POOL=1 and BANZ_DSV41_PREFIX_REUSE=1", false);
    }
    if (!parse_host_kv_restore(cfg, err)) return false;
    cfg.host_kv_bytes = uint64_t(gib) << 30u;
    if (host_free_bytes() < cfg.host_kv_bytes + (32ull << 30u)) {
        return (err = "BANZ_DSV41_HOST_KV_GIB=" + std::to_string(gib) + " would leave the host under 32 GiB of " +
                      std::to_string(host_free_bytes() >> 30u) + " GiB available",
                false);
    }
    return true;
}

// BANZ_DSV41_KV_QUANT=1 (FP4 KV pages) refuses every path whose kernels read stored KV rows as BF16.
bool check_kv_quant(const ss::Config& cfg, std::string& err) {
    if (!dw::kv_quant_on()) return true;
    const bool bf16_reader = dw::mme_idx_on() ||
                             dw::mme_attn_fp8_on() || dw::cascade_prefix_attn_on();
    if (cfg.split && cfg.indexer && !bf16_reader) return true;
    return (err = "BANZ_DSV41_KV_QUANT=1 needs --indexer-on-card 1, with BANZ_DSV41_MME_IDX, "
                  "BANZ_DSV41_MME_ATTN_FP8 and "
                  "BANZ_DSV41_CASCADE_PREFIX_ATTN off",
            false);
}

namespace pw = banz::dsv41::prewarm;

// BANZ_CORE_SOLO_PIECE's rows, 0 when off or refused (the ranks' setup refuses a bad value: ss::solo_piece_shape).
uint32_t solo_piece_rows() {
    uint32_t    rows = 0u;
    std::string why;
    namespace sp = banz::core::serve::solo_piece;
    return sp::rows_of(std::getenv(sp::kEnvSwitch), rows, why) ? rows : 0u;
}

// The largest batch bucket of the boot's kernels and BANZ_DSV41_MAX_BATCH_BUCKET; 0 with `why` when the env is refused.
uint32_t env_max_batch_bucket(std::string& why) {
    ss::Kernels kmode = ss::Kernels::UnpackSram;
    uint32_t    max_b = 0u;
    if (!ss::kernels_from_env(kmode, why) || !ss::max_batch_bucket(kmode, max_b, why)) return 0u;
    return max_b;
}

// The boot's limits for warming: top bucket, positions, prefill chunk (also into `pchunk`) and slots.
pw::Limits prewarm_limits(const ss::Config& cfg, uint32_t max_b, uint32_t& pchunk) {
    std::string cfg_err;
    pchunk = ss::kPrefillChunk;
    if (!ss::prefill_chunk(pchunk, cfg_err) || pchunk == 0u) pchunk = ss::kPrefillChunk;
    pchunk       = std::min(std::max(pchunk, solo_piece_rows()), max_b);  // a solo piece warms as one slot's rows
    uint32_t top = ss::top_bucket(cfg.max_slots, pchunk, max_b);
    for (const uint32_t ab : ss::allowed_buckets()) {
        if (ab <= max_b && ab > top) top = ab;
    }
    return pw::Limits{top, cfg.positions, pchunk, cfg.max_slots};
}

// The prewarm marker file (banz/core/prewarm.hpp marks_path).
std::string prewarm_marks() {
    return pw::marks_path(std::getenv("BANZ_DSV41_PREWARM_MARKS"), std::getenv("XDG_STATE_HOME"), std::getenv("HOME"));
}

// The runner build in the marker key: the hash of this binary and of the libbanz_f1 it mapped (once a process).
const std::string& runner_build() {
    static const std::string build = [] {
        std::ifstream maps("/proc/self/maps");
        std::string   line, lib;
        while (lib.empty() && std::getline(maps, line)) {
            const size_t at = line.find('/');
            if (at != std::string::npos && line.find("libbanz_f1", at) != std::string::npos) lib = line.substr(at);
        }
        return pw::file_hash("/proc/self/exe") + "-" + (lib.empty() ? std::string("nolib") : pw::file_hash(lib));
    }();
    return build;
}

// The markers' key for this boot: runner build, cards, slots, positions and prefill chunk.
std::string prewarm_key(uint32_t cards, const ss::Config& cfg, uint32_t pchunk) {
    return pw::mark_key(pw::Layout{runner_build(), cards, cfg.max_slots, cfg.positions, pchunk});
}

// The parsed BANZ_DSV41_PREWARM_BUCKETS; with BANZ_CORE_TIGHT_STEP_BUCKETS=1 a list that is not empty gets every finer
// bucket the plans hold (ss::tight_buckets, already cut to its row edges and its most extra), so none of them builds a
// chain in a chat's step. A finer bucket the list names already is warmed once.
pw::Parsed with_finer(pw::Parsed list, uint32_t max_bucket) {
    if (!banz::core::tight::on() || list.buckets.empty()) return list;
    const auto today = banz::core::session::row_buckets(ss::allowed_buckets());
    for (const uint32_t b : ss::tight_buckets()) {
        const bool fine   = !std::binary_search(today.begin(), today.end(), b);
        const bool listed = std::find(list.buckets.begin(), list.buckets.end(), b) != list.buckets.end();
        if (b <= max_bucket && fine && !listed) list.buckets.push_back(b);
    }
    std::sort(list.buckets.begin(), list.buckets.end());
    return list;
}

// The buckets of BANZ_DSV41_PREWARM_BUCKETS this boot warms; every entry it cannot warm is printed with its reason.
std::vector<uint32_t> prewarm_buckets(Crew& crew, const ss::Config& cfg, uint32_t& pchunk) {
    std::string      why;
    const uint32_t   max_b = env_max_batch_bucket(why);
    const pw::Parsed list  = with_finer(pw::parse_buckets(std::getenv("BANZ_DSV41_PREWARM_BUCKETS"), max_b, why), max_b);
    for (const std::string& r : list.refused) {
        std::fprintf(stderr, "%s\n", pw::refused_line("BANZ_DSV41_PREWARM_BUCKETS entry", r).c_str());
    }
    if (list.buckets.empty()) return {};
    if (!crew.batch_step_enabled() || cfg.max_slots <= 1u) {
        const std::string what = std::to_string(list.buckets.size()) + " buckets";
        std::fprintf(stderr, "%s\n", pw::refused_line(what, "batch steps off or one slot").c_str());
        return {};
    }
    const pw::Limits      lim = prewarm_limits(cfg, max_b, pchunk);
    std::vector<uint32_t> active;
    for (const uint32_t b : list.buckets) {
        const std::string no = pw::refusal(b, lim, ss::bucket_for(b, b, max_b) == b);
        if (no.empty()) {
            active.push_back(b);
        } else {
            std::fprintf(stderr, "%s\n", pw::refused_line("bucket=" + std::to_string(b), no).c_str());
        }
    }
    return active;
}

// One warm step of `b` rows: one slot's first rows up to the prefill chunk, else one row in each of `b` slots.
bool warm_bucket(Crew& crew, uint32_t b, uint32_t pchunk, std::string& err) {
    std::vector<sv::BatchRow> rows(b);
    const bool                single_slot = (b <= pchunk);
    for (uint32_t k = 0u; k < b; ++k) {
        sv::BatchRow& r = rows[k];
        r.slot_id       = single_slot ? 0u : k;
        r.position      = single_slot ? static_cast<int32_t>(k) : 0;
        r.token         = 0;
        r.want_logits   = false;
        r.want_greedy   = true;
        r.want_topk     = false;
        r.want_tap      = false;
    }
    std::vector<std::vector<float>> logits;
    std::vector<int32_t>            greedy;
    std::vector<sv::TopkRow>        topk;
    return crew.step_batch_reduced(rows, b, /*zero_overhead_sync=*/true, logits, greedy, topk, err);
}

// Warms `buckets`, then resets the KV. A failed step ends the start (pw::warm_list: a rank failure leaves the crew
// refusing every order, so nothing more is sent); above 128 rows each attempt is noted in `book` first.
bool warm_buckets(Crew& crew, const std::vector<uint32_t>& buckets, uint32_t pchunk, pw::MarkBook& book, pw::Start& s,
                  std::string& err) {
    const auto t0     = std::chrono::steady_clock::now();
    size_t     warmed = 0u;
    const auto warm = [&](uint32_t b, std::string& e) {
        const auto tb = std::chrono::steady_clock::now();
        if (!warm_bucket(crew, b, pchunk, e)) return false;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
        std::fprintf(stderr, "[INFO] prewarm: bucket=%u warmed in %.1f ms\n", b, ms);
        ++warmed;
        return true;
    };
    pw::warm_list(buckets, warm, book, s, err);
    for (const std::string& line : s.said) std::fprintf(stderr, "%s\n", line.c_str());
    if (!s.ok || !crew.reset(err)) return false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[INFO] prewarm: bucket=%u..%u (%zu buckets) warmed in %.1f ms, KV reset\n", buckets.front(),
                 buckets.back(), warmed, ms);
    return true;
}

bool prewarm(Crew& crew, const ss::Config& cfg, size_t vocab, uint32_t cards, pw::Start& s, std::string& err) {
    if (env_eq("BANZ_DSV41_PREWARM", "0")) return true;
    if (vocab == 0u) return (err = "the spec has no vocab to warm with", false);
    const auto         t0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    if (!crew.step(0, 0, true, logits, err) || !crew.reset(err)) return false;
    const auto bad = std::count_if(logits.begin(), logits.end(), [](float x) { return !std::isfinite(x); });
    if (bad > 0) return (err = std::to_string(bad) + " warm logits are not finite", false);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[INFO] prewarm: the one row bucket warmed in %.1f ms, KV reset\n", ms);

    uint32_t                    pchunk = ss::kPrefillChunk;
    const std::vector<uint32_t> listed = prewarm_buckets(crew, cfg, pchunk);
    pw::MarkBook                book   = pw::MarkBook::load(prewarm_marks(), prewarm_key(cards, cfg, pchunk));
    const std::vector<uint32_t> active = pw::drop_marked(listed, book, s);
    if (active.empty()) {
        for (const std::string& line : s.said) std::fprintf(stderr, "%s\n", line.c_str());
        return true;
    }
    return warm_buckets(crew, active, pchunk, book, s, err);
}

bool serve_v1(Crew& crew, sv::Wire& wire, sv::Inbox& inbox, uint32_t positions, size_t vocab, sv::SpecDecoder* spec) {
    const bool           timing = env_eq("BANZ_RUNNER_TIMING", "1");
    sv::Loop             loop(crew, wire, inbox, vocab, positions);
    p3::StdioGenerateReq req;
    loop.set_speculation(spec);
    while (inbox.next(req)) {
        const bool ok = loop.serve(req);
        if (timing && loop.has_timing()) print_timing(loop.last_timing());
        print_stats("request", spec);
        if (!ok) return false;
    }
    return true;
}

// BANZ_CORE_KV_POOL=1 (L4 step 4 hook 3): the core KV pool's bookkeeping copy follows the loop's row events and logs
// each kind of difference once (banz/core/serve/kv_mirror.hpp). nullptr with `err` empty: off.
std::unique_ptr<kvm::ExtentMirror> attach_core_kv(sv::BatchLoop& loop, const sv::BatchStepper& stepper,
                                                          const sc::SchedConfig& scfg, std::string& err) {
    auto copy = kvm::make_mirror(std::getenv(dw::core_kv::kEnvSwitch), dw::core_kv::shape(), scfg.max_slots, scfg.max_positions,
                                 stepper.max_prefix_truncate_room(), kvm::OnFault::kLog, err);
    loop.set_kv_events(copy.get());
    if (copy != nullptr) std::fprintf(stderr, "[INFO] dsv41 core kv: the serve's rows are compared with the core pool\n");
    return copy;
}

// The scheduler settings of the v2 loop from the flags, the config and the environment.
sc::SchedConfig sched_config(const Flags& f, const ss::Config& cfg) {
    sc::SchedConfig scfg{};
    scfg.max_slots      = sc::clamp_slots(f.max_seqs);
    scfg.max_positions  = cfg.positions;
    if (f.prefill_budget > 0u) {
        scfg.solo_prefill_budget       = f.prefill_budget;
        scfg.concurrent_prefill_budget = std::min<uint32_t>(f.prefill_budget, 512u);
    }
    if (const char* cb = std::getenv("BANZ_DSV41_CONC_PREFILL_BUDGET"); cb != nullptr && cb[0] != '\0') {
        char*               end = nullptr;
        const unsigned long val = std::strtoul(cb, &end, 10);
        if (end != cb && *end == '\0' && val <= 0xFFFFFFFFul) {
            scfg.concurrent_prefill_budget =
                (val == 0ul) ? scfg.solo_prefill_budget : static_cast<uint32_t>(val);
        }
    }
    scfg.shortest_remaining_prefill_first = !env_eq("BANZ_DSV41_SRPF", "0");
    scfg.solo_piece_rows                  = solo_piece_rows();  // the core scheduler turns rows <= the budget off
    uint32_t    pc = 0u;
    std::string pc_err;
    if (ss::prefill_chunk(pc, pc_err) && pc > 0u) {
        if (scfg.solo_prefill_budget > pc || scfg.concurrent_prefill_budget > pc) {
            scfg.max_slot_prefill_chunk = pc;
        }
    }
    if (banz::core::tight::on()) scfg.beside_sizes.assign(ss::row_buckets().begin(), ss::row_buckets().end());
    return scfg;
}

// The batch row cap of the v2 loop under BANZ_DSV41_BATCH_STEP=1; 0 leaves the loop's own.
uint32_t batch_rows_cap() {
    uint32_t    max_b = 0u;
    std::string mb_err;
    if (!ss::max_batch_bucket(ss::Kernels::UnpackSram, max_b, mb_err) || max_b == 0u) return 0u;
    return max_b;
}

// The row cap serve_v2 gives the loop: the batch cap under BANZ_DSV41_BATCH_STEP=1, else none.
uint32_t loop_rows_cap() { return env_eq("BANZ_DSV41_BATCH_STEP", "1") ? batch_rows_cap() : 0u; }

// BANZ_CORE_SCHED: the core refuses settings under which a reader could starve; such a start stops here, before
// the cards load (serve_v2 makes the switch it runs with from the same settings).
// Protocol v2 (the batch serve loop): more than one slot or BANZ_DSV41_PROTO_V2=1; otherwise the v1 loop.
bool proto_v2_of(const Flags& f) { return sc::clamp_slots(f.max_seqs) > 1u || env_eq("BANZ_DSV41_PROTO_V2", "1"); }

// BANZ_CORE_SCHED for this start: refused where the core cannot take part (the v1 loop has no core switch).
bool read_core_mode(const Flags& f, cs::Mode& mode, std::string& err) {
    return cs::read_start_mode("banz_dsv41_runner",
                               proto_v2_of(f) ? nullptr
                                              : "one slot runs protocol v1, which has no core switch (--max-seqs 2 "
                                                "or more, or BANZ_DSV41_PROTO_V2=1)",
                               mode, err);
}

bool check_core_switch(cs::Mode mode, const Flags& f, const ss::Config& cfg, std::string& err) {
    if (mode == cs::Mode::kOff) return true;
    return cst::CoreSwitch::create(mode, sched_config(f, cfg), cst::loop_settings(loop_rows_cap()),
                                                         err) != nullptr;
}

// BANZ_CORE_RW_ORDER for this start: a misspelt value, or the order beside BANZ_CORE_SCHED, stops it here.
bool check_rw_order(cs::Mode mode, std::string& err) {
    return banz::dsv41::rw_hook::make_hook(mode != cs::Mode::kOff, err) != nullptr || err.empty();
}

// BANZ_CORE_GUIDED=1: the guide of the chats with an answer format; false with `err` when it cannot be made.
bool make_guide(size_t vocab, std::shared_ptr<banz::core::guided::Guide>& guide, std::string& err) {
    guide = banz::core::guided::from_env(vocab, {sv::kEosId}, err);
    return err.empty();
}

// BANZ_DSV41_PREFIX_STOPS=1: the stops of the loop; nullptr when off or when the settings keep them off (one line says
// why), so every step runs exactly as before.
std::unique_ptr<ps::Stops> make_prefix_stops(const Crew& crew, const ss::Config& cfg, const sc::SchedConfig& scfg) {
    if (!ps::on()) return nullptr;
    const ps::Setup   s   = crew.prefix_stop_setup(scfg);
    const std::string why = ps::setup_refusal(s, {cfg.kv_pages != nullptr, dw::kv_quant_on(), crew.batch_step_enabled()});
    if (!why.empty()) {
        std::fprintf(stderr, "[PREFIX-STOPS] off: %s\n", why.c_str());
        return nullptr;
    }
    std::fprintf(stderr, "[PREFIX-STOPS] on: a stop every %u rows, %u row rings, at most %zu stops on the host, "
                 "%s line of %u row pieces\n", s.piece, s.ring, ps::kMaxStops,
                 s.shortest_first ? "shortest first" : "turn taking", s.line_piece);
    return std::make_unique<ps::Stops>(s);
}

using MakeStops = std::function<std::unique_ptr<ps::Stops>(const sc::SchedConfig&)>;

// The v2 loop over `adapter`, the cards or their stand-in; `batched`: it takes several rows a step.
bool serve_loop(sv::BatchStepper& adapter, bool batched, const MakeStops& make_stops, sv::Wire& wire, sv::Inbox& inbox,
                const Flags& f, const ss::Config& cfg, size_t vocab, sv::SpecDecoder* spec, cs::Mode core_mode,
                std::shared_ptr<banz::core::guided::Guide> guide) {
    const sc::SchedConfig  scfg = sched_config(f, cfg);
    sv::BatchLoop          loop(adapter, wire, inbox, vocab, scfg);
    if (batched) {
        if (const uint32_t cap = batch_rows_cap(); cap > 0u) loop.set_max_batch_rows(cap);
    }
    if (env_eq("BANZ_RUNNER_TIMING", "1")) {
        loop.set_on_timing([](const sv::RequestTiming& t) { print_timing(t); });
    }
    loop.set_speculation(spec);

    std::string given_err;
    if (auto given = banz::core::serve::GivenTexts::from_env(given_err); given != nullptr) {
        std::fprintf(stderr, "[GIVEN_TEXT] on: %zu texts, a measuring run, not for serving\n", given->size());
        loop.set_given_texts(std::move(given));
    } else if (!given_err.empty()) {
        refuse(wire, given_err);
        return false;
    }
    if (guide != nullptr) loop.set_guide(std::move(guide));
    loop.set_final_softcap(cfg.final_softcap, cfg.logit_multiplier);
    std::string kv_err;
    const auto  kv_copy = attach_core_kv(loop, adapter, scfg, kv_err);
    if (!kv_err.empty()) {
        refuse(wire, kv_err);
        return false;
    }
    loop.set_vision(g_vision_tower.ready() ? &g_vision_tower : nullptr);
    const std::unique_ptr<ps::Stops> stops = make_stops(scfg);
    loop.set_prefix_stops(stops.get());
    cst::TraceCount trace;
    std::string     err;
    const auto      core = cst::make_switch(core_mode, scfg, cst::loop_settings(loop.max_batch_rows(), spec), trace, err);
    if (!err.empty()) {
        std::fprintf(stderr, "[ERROR] %s\n", err.c_str());
        return false;
    }
    std::string pool_err;  // the line names it; the switch runs on without the copy
    if (core != nullptr) cst::attach_pool(*core, cfg.world, serve_pool_tokens(cfg), pool_err);
    loop.set_sched_hooks(core.get());
    const std::unique_ptr<banz::dsv41::rw_hook::Hook> rw =
        banz::dsv41::rw_hook::make_hook(core_mode != cs::Mode::kOff, err);
    if (!err.empty()) {
        std::fprintf(stderr, "[ERROR] %s\n", err.c_str());
        return false;
    }
    if (rw != nullptr) std::fprintf(stderr, "%s\n", banz::core::rw::start_line(rw->order().rule()).c_str());
    loop.set_rw_order(rw.get());
    loop.set_on_complete([spec, &loop, &trace, k = core.get(), o = rw.get()] {
        print_stats("request", spec);
        if (k != nullptr) std::fprintf(stderr, "%s\n", cst::request_line(loop.steps(), trace.plans(), *k).c_str());
        if (o != nullptr) std::fprintf(stderr, "%s\n", o->steps_line().c_str());
    });
    return loop.run();
}

bool serve_v2(Crew& crew, sv::Wire& wire, sv::Inbox& inbox, const Flags& f, const ss::Config& cfg, size_t vocab,
              sv::SpecDecoder* spec, cs::Mode core_mode, std::shared_ptr<banz::core::guided::Guide> guide) {
    // Crew handles multi-row batches directly when BANZ_DSV41_BATCH_STEP=1 (and rows.size() > 1).
    sv::SerialBatchStepper serial_adapter(crew);
    sv::BatchStepper&      adapter = crew.batch_step_enabled()
                                         ? static_cast<sv::BatchStepper&>(crew)
                                         : static_cast<sv::BatchStepper&>(serial_adapter);
    const MakeStops stops = [&](const sc::SchedConfig& scfg) { return make_prefix_stops(crew, cfg, scfg); };
    return serve_loop(adapter, crew.batch_step_enabled(), stops, wire, inbox, f, cfg, vocab, spec, core_mode, std::move(guide));
}

// The ready frame: protocol v2 with more than one slot or BANZ_DSV41_PROTO_V2=1.
std::string ready_frame(const Flags& f, bool& proto_v2) {
    proto_v2               = proto_v2_of(f);
    std::string ready_line = sv::ready_frame(f.tp, f.max_seqs, proto_v2, ps::on());
    std::string err;  // a misspelt switch was refused before
    return banz::core::guided::say_ready(std::move(ready_line), proto_v2 && banz::core::guided::switched_on(err));
}

void print_device_probe() {
    if (!device_probe_enabled()) return;
    if (std::getenv("BANZ_DEVICE_PROBE") == nullptr) {
        ::setenv("BANZ_DEVICE_PROBE", "all", 0);
    }
#if defined(BANZ_DECODE_TRACE) && defined(BANZ_DEVICE_TIMELINE)
    std::fprintf(stderr, "[INFO] BANZ_DSV41_DEVICE_PROBE=1: 50 MHz DEVICE_TICK probe active (BANZ_DEVICE_PROBE=%s)\n",
                 std::getenv("BANZ_DEVICE_PROBE") ? std::getenv("BANZ_DEVICE_PROBE") : "unset");
#else
    std::fprintf(stderr,
                 "[WARN] BANZ_DSV41_DEVICE_PROBE=1 set, but binary built without -DBANZ_DECODE_TRACE -DBANZ_DEVICE_TIMELINE\n");
#endif
}

// ---- --dry-run: the settings and each rank's launch plan, on stdout, without a card or engram file ----

// FNV-1a over each launch's name, kind, kernel, MME shape, layer, grid, rows and split: equal hashes are the same
// launches in the same order (addresses left out: they follow the card's SRAM window).
uint64_t launch_hash(const banz::StepExecTrace& plan) {
    uint64_t   h   = 1469598103934665603ull;
    const auto mix = [&h](std::string_view s) {
        for (const char c : s) h = (h ^ uint8_t(c)) * 1099511628211ull;
        h = (h ^ 0xFFu) * 1099511628211ull;
    };
    for (const auto& op : plan.ops) {
        mix(op.op_name);
        mix(op.tpc_kernel_name);
        mix(op.mme_shape_name);
        mix(std::to_string(int(op.op_kind)) + "/" + std::to_string(op.layer_idx) + "/" +
            std::to_string(op.tpc_grid_x) + "/" + std::to_string(op.rows) + "/" + std::to_string(op.split_k));
    }
    return h;
}

// The launch rows the dry run plans: 1, then every prewarm bucket a launch can take.
std::vector<uint32_t> dry_rows(uint32_t max_bucket) {
    std::vector<uint32_t> rows = {1u};
    const pw::Parsed      list = with_finer(pw::parse_buckets(std::getenv("BANZ_DSV41_PREWARM_BUCKETS"), max_bucket), max_bucket);
    for (const uint32_t b : list.buckets) {
        rows.push_back(b);
    }
    return rows;
}

std::string join_u32(const std::vector<uint32_t>& v) {
    std::string out;
    for (const uint32_t x : v) out += (out.empty() ? "" : ",") + std::to_string(x);
    return out.empty() ? "none" : out;
}

// ---- BANZ_CORE_DUAL_MICROBATCH=1 (off by default): nothing below prints or compiles while it is unset or 0 ----

namespace dmb   = ::banz::core::chain::dual_mb;
namespace dwire = ::banz::dsv41::session::dual_wire;

// The switch's settings line: the SOB quartet as a start reads it and the SRAM tail rule.
void print_dry_dual_mb() {
    if (!dmb::enabled()) return;
    dwire::SobSpan    sobs;
    std::string       why;
    const bool        ok      = dwire::parse_sobs(std::getenv(dwire::kSobsEnv), sobs, why);
    const bool        tail_ok = !::banz::core::sw::is_one("BANZ_CORE_ROCE_INCHAIN_SRAM");
    const std::string quartet = !ok ? "refused: " + why
                              : sobs.set ? std::to_string(sobs.sm_dcore) + ":" + std::to_string(sobs.first)
                                         : std::string("unset (every rank votes single)");
    std::printf("[DRYRUN] dual_mb on sobs=%s sram_tail=%s rs_ag_min=%llu B split_min_rows=%u sram_rows<=%u\n",
                quartet.c_str(), tail_ok ? "free" : "held by BANZ_CORE_ROCE_INCHAIN_SRAM=1",
                static_cast<unsigned long long>(dmb::kRsAgMinBytes), dmb::kSplitMinRows, dmb::last_sram_rows);
}

// One dry run row count under the switch: whole with the reason, or split with its half plan compiled as a start
// compiles it (CPU SRAM window) and that plan's launches.
bool print_dual_halves(const ss::Rank& r, uint32_t rows, uint32_t hidden, std::string& err) {
    if (!dmb::enabled()) return true;
    const dwire::Admit a = dwire::admit_rows(rows, dwire::row_bytes_bf16(hidden), true);
    if (!a) {
        std::printf("[DRYRUN] dual_mb rank=%u rows=%u whole (%s)\n", r.rank, rows, dmb::split_reason_name(a.reason));
        return true;
    }
    dw::RankDriver d;
    if (!d.compile(ss::options(r, ge::SramWindow{}, a.half), &err)) {
        return (err = "rank " + std::to_string(r.rank) + " dual_mb half rows " + std::to_string(a.half) + ": " + err, false);
    }
    const banz::StepExecTrace plan = d.executor().compile_step_plan(d.request());
    std::printf("[DRYRUN] dual_mb rank=%u rows=%u split=%u+%u half_bytes=%llu (< %llu) half_ops=%zu half_hash=%016llx\n",
                r.rank, rows, a.half, a.half, static_cast<unsigned long long>(a.half_bytes),
                static_cast<unsigned long long>(dmb::kRsAgMinBytes), plan.ops.size(),
                static_cast<unsigned long long>(launch_hash(plan)));
    return true;
}

// The ready line: how many ranks may split, else the first reason a rank votes single.
void print_dual_mb_ready(Crew& crew) {
    if (!dmb::enabled()) return;
    size_t      ready = 0u;
    std::string why;
    for (const auto& r : crew.ranks()) {
        const bool can = r->dual_mb != nullptr && r->dual_mb->why_single.empty();
        ready += can ? 1u : 0u;
        if (!can && why.empty()) why = r->dual_mb != nullptr ? r->dual_mb->why_single : "no dual_mb state";
    }
    std::fprintf(stderr, "[INFO] dual_mb: on, %zu of %zu ranks ready to split%s%s\n", ready, crew.ranks().size(),
                 why.empty() ? "" : "; launches stay whole: ", why.c_str());
}

void print_dry_settings(const Flags& f, const ss::Config& cfg, size_t vocab) {
    const sc::SchedConfig s        = sched_config(f, cfg);
    bool                  proto_v2 = false;
    const std::string     ready    = ready_frame(f, proto_v2);
    std::printf("[DRYRUN] settings tp=%u modules=%s layers=%u vocab=%zu positions=%u indexer=%d max_slots=%u mtp=%d "
                "kv_pages=%d host_kv_bytes=%llu batch_step=%d proto=v%u\n",
                f.tp, f.modules.c_str(), cfg.layers, vocab, cfg.positions, cfg.indexer ? 1 : 0, cfg.max_slots,
                cfg.mtp ? 1 : 0, cfg.kv_pages != nullptr ? 1 : 0, static_cast<unsigned long long>(cfg.host_kv_bytes),
                env_eq("BANZ_DSV41_BATCH_STEP", "1") ? 1 : 0, proto_v2 ? 2u : 1u);
    std::printf("[DRYRUN] sched solo_prefill_budget=%u concurrent_prefill_budget=%u max_slot_prefill_chunk=%u srpf=%d "
                "batch_rows_cap=%u\n",
                s.solo_prefill_budget, s.concurrent_prefill_budget, s.max_slot_prefill_chunk,
                s.shortest_remaining_prefill_first ? 1 : 0, batch_rows_cap());
    if (s.solo_piece_rows > 0u) std::printf("[DRYRUN] sched solo_piece_rows=%u\n", s.solo_piece_rows);
    std::string                 max_why;
    const uint32_t              max_b   = std::max(env_max_batch_bucket(max_why), 1u);
    const std::vector<uint32_t> buckets =
        with_finer(pw::parse_buckets(std::getenv("BANZ_DSV41_PREWARM_BUCKETS"), max_b), max_b).buckets;
    uint32_t                    pchunk  = ss::kPrefillChunk;
    (void)prewarm_limits(cfg, max_b, pchunk);
    pw::Start marked;
    (void)pw::drop_marked(buckets, pw::MarkBook::load(prewarm_marks(), prewarm_key(f.tp, cfg, pchunk)), marked);
    std::printf("[DRYRUN] prewarm %s buckets=%s%s\n", env_eq("BANZ_DSV41_PREWARM", "0") ? "off" : "on",
                join_u32(buckets).c_str(), pw::dry_skips(marked.skipped).c_str());
    std::printf("[DRYRUN] ready %s\n", ready.c_str());
    print_dry_dual_mb();
}

// BANZ_CORE_HOLDER_LIST set: the rank's list check as a start runs it, then its second expert copies and the card memory
// they take behind the layers' own records, read with the weights, and the scratch the hot set leaves free after them.
// Unset: nothing printed.
bool print_dry_holder_room(const ss::Rank& r, const dw::RankDriver& d, std::string& err) {
    namespace ex = ::banz::core::experts;
    namespace hb = ex::hot_budget;
    if (!ex::holder_switch_set()) return true;
    if (!ss::holder_list_check(d, r.rank, err)) return false;
    const ex::EplbGeometry g     = ex::EplbGeometry::from_driver(d);
    ex::HolderState        state = ex::HolderState::kOff;
    std::string            why;
    const auto t = ex::shared_holder_table(g.num_layers, g.num_experts, g.world, state, why);
    const bool on = t != nullptr && ex::eplb_applies(r.moe_layout.tp_sharded_moe, g.world);
    const uint64_t n = on ? t->copies_on(r.rank) : 0u, bytes = n * g.expert_replica_bytes();
    uint64_t       scratch = 0u;
    if (!hb::scratch_from_env(scratch, err)) return false;
    std::printf("[DRYRUN] holder room rank=%u copies=%llu, %llu B (%s) behind the layers' own records; the hot set then "
                "leaves the fixed scratch %s and the chat owed to the floor\n",
                r.rank, static_cast<unsigned long long>(n), static_cast<unsigned long long>(bytes),
                hb::gib(bytes).c_str(), hb::gib(scratch).c_str());
    return true;
}

// One rank's launch shape, pack layout and the step plan of every dry run row count (CPU SRAM window).
bool print_rank_launches(const ss::Config& cfg, uint32_t rank, std::string& err) {
    ss::Rank r;
    r.cfg  = &cfg;
    r.rank = rank;
    if (!ss::launch_shape(r, err) || !ss::detect_moe_layout(r, err)) return false;
    bool room_said = false;
    for (const uint32_t rows : dry_rows(r.max_bucket)) {
        dw::RankDriver d;
        if (!d.compile(ss::options(r, ge::SramWindow{}, rows), &err)) {
            return (err = "rank " + std::to_string(rank) + " rows " + std::to_string(rows) + ": " + err, false);
        }
        if (!room_said && !print_dry_holder_room(r, d, err)) return false;
        room_said = true;
        const banz::StepExecTrace plan = d.executor().compile_step_plan(d.request());
        size_t tpc = 0u, mme = 0u;
        for (const auto& op : plan.ops) {
            tpc += op.op_kind == banz::StepOpKind::TPC ? 1u : 0u;
            mme += op.op_kind == banz::StepOpKind::MME ? 1u : 0u;
        }
        std::printf("[DRYRUN] launches rank=%u rows=%u moe=%s ops=%zu tpc=%zu mme=%zu other=%zu hash=%016llx\n", rank,
                    rows, r.moe_layout.tp_sharded_moe ? "tp_sharded" : "ep", plan.ops.size(), tpc, mme,
                    plan.ops.size() - tpc - mme, static_cast<unsigned long long>(launch_hash(plan)));
        if (!print_dual_halves(r, rows, d.graph().spec().hidden_size, err)) return false;
    }
    return true;
}

// The same flag and config checks as a serving start, then the settings and every rank's launches.
int dry_run_main(int argc, char** argv) {
    Flags              f;
    std::string        err;
    ss::Config         cfg;
    size_t             vocab = 0u;
    dw::KvPages        kv_pages;
    sv::mtp::MtpConfig nextn;
    dw::MarkovTables   markov;
    cs::Mode           core_mode = cs::Mode::kOff;
    std::shared_ptr<banz::core::guided::Guide> guide;
    const banz::load::PackTableHold tables;  // one parse a rank file for every check below
    bool ok = parse_flags(argc, argv, f, err) && read_core_mode(f, core_mode, err) &&
              base_config(f, cfg, vocab, err) && prepare_kv_pages(kv_pages, cfg, err) && check_kv_quant(cfg, err) &&
              prepare_host_kv(cfg, err) && parse_nextn(f, cfg, nextn, err) && load_drafter(f, cfg, markov, err) &&
              check_core_switch(core_mode, f, cfg, err) && check_rw_order(core_mode, err) && make_guide(vocab, guide, err);
    if (ok) print_dry_settings(f, cfg, vocab);
    if (ok) std::printf("[DRYRUN] core_sched %s\n", cs::mode_name(core_mode));
    for (uint32_t r = 0u; ok && r < f.tp; ++r) ok = print_rank_launches(cfg, r, err);
    if (!ok) {
        std::printf("[DRYRUN] refused: %s\n", err.c_str());
        return 2;
    }
    std::printf("[DRYRUN] done\n");
    return 0;
}

bool has_arg(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], name) == 0) return true;
    }
    return false;
}

// BANZ_CORE_PAIR_BOUND_EARLY=1: the wide walk's pair bound built on its own thread while the cards load (core
// pair_max_early.hpp); the drafter joins it at its start. Off: the drafter builds it there, as before.
void start_pair_bound_early(const ss::Config& cfg, const dw::MarkovTables& markov,
                            banz::core::drafts::PairMaxEarly& early) {
    if (!cfg.mtp || cfg.draft_walk_width <= banz::core::drafts::kWalkWidthDefault) return;
#if BANZ_DSV41_DSPINE2
    if (ss::dspine2_host::replaces_mtp()) return;  // no walk under the sidecar, no Markov tables to bound
#endif
    if (!banz::core::drafts::pair_bound_early_on()) return;
    if (early.start(markov.pairs(), 0u)) {
        std::fprintf(stderr, "[INFO] draft pair bound early: built beside the card load (BANZ_CORE_PAIR_BOUND_EARLY=1)\n");
    }
}

// --stand-in: the checks of a start are done; no engram table, card or drafter, the replies are written in a file.
int serve_stand_in(sv::Wire& wire, const Flags& f, const ss::Config& cfg, size_t vocab, cs::Mode core_mode) {
    banz::core::serve::stand_in::Replies replies;
    if (const std::string why = replies.load(f.stand_in, uint32_t(vocab)); !why.empty()) return refuse(wire, "setup: " + why);
    std::error_code none;
    const uintmax_t pack = std::filesystem::file_size(f.pack + "/rank0.bnzw", none);
    if (none) return refuse(wire, "setup: stand-in: no " + f.pack + "/rank0.bnzw");
    bool              proto_v2 = false;
    const std::string ready    = ready_frame(f, proto_v2);
    if (!proto_v2) return refuse(wire, "setup: stand-in: only the batched loop (protocol v2) takes one");
    std::fprintf(stderr, "[WARN] stand-in: no card, the replies are written in a file\n");
    banz::core::serve::stand_in::Stepper cards(std::move(replies), uint32_t(vocab), pack);
    wire.put(p3::format_loading_jsonl());
    wire.put(ready);
    sv::Inbox inbox(wire, proto_v2);
    const auto reader = sv::read_stdin(inbox);
    const MakeStops no_stops = [](const sc::SchedConfig&) { return std::unique_ptr<ps::Stops>(); };
    const bool      batched  = env_eq("BANZ_DSV41_BATCH_STEP", "1");
    return serve_loop(cards, batched, no_stops, wire, inbox, f, cfg, vocab, nullptr, core_mode, nullptr) ? 0 : 1;
}

// Ends the process without destructors, once every frame and log line behind the loop is written.
[[noreturn]] void leave(sv::Wire& wire, std::FILE* proto, int code) {
    wire.settle();
    banz::core::pipe::drain_log();
    std::fflush(proto);
    std::_Exit(code);
}

// The runner's whole serving start (or --dry-run). It stays in this file's namespace: inside banz::dsv41 the name
// prewarm would find the namespace banz::dsv41::prewarm instead of this file's function.
int runner_start(int argc, char** argv) {
    if (has_arg(argc, argv, "--dry-run")) return dry_run_main(argc, argv);
    std::FILE* proto = p3::take_stdout(true);  // frames on the old stdout, prints on line buffered stderr
    if (proto == nullptr) return 2;
    sv::Wire wire([proto](const std::string& line) { p3::write_line(proto, line); });
    if (banz::core::pipe::on()) wire.tokens_behind();
    Flags                   f;
    std::string             err;
    cs::Mode                core_mode = cs::Mode::kOff;
    dw::EngramHost          engram;
    dw::KvPages             kv_pages;
    ss::Config              cfg;
    size_t                  vocab = 0u;
    sv::mtp::MtpConfig      nextn;
    dw::MarkovTables        markov;
    std::shared_ptr<banz::core::guided::Guide> guide;
    std::optional<banz::load::PackTableHold> tables(std::in_place);  // one parse a rank file until the cards are loaded
    if (!parse_flags(argc, argv, f, err) || !read_core_mode(f, core_mode, err) ||
        !(f.stand_in.empty() ? prepare(f, engram, cfg, vocab, err) : base_config(f, cfg, vocab, err)) ||
        !prepare_kv_pages(kv_pages, cfg, err) || !check_kv_quant(cfg, err) || !prepare_host_kv(cfg, err) ||
        !parse_nextn(f, cfg, nextn, err) || !load_drafter(f, cfg, markov, err) ||
        !check_core_switch(core_mode, f, cfg, err) || !check_rw_order(core_mode, err) || !make_guide(vocab, guide, err)) {
        return refuse(wire, err);
    }
    if (!f.stand_in.empty()) {
        const int code = serve_stand_in(wire, f, cfg, vocab, core_mode);
        leave(wire, proto, code);
    }
    banz::core::drafts::PairMaxEarly pair_early;  // after markov, before the drafter: joined before the tables go
    start_pair_bound_early(cfg, markov, pair_early);
    print_device_probe();
    wire.put(p3::format_loading_jsonl());
    const bool batch_step = env_eq("BANZ_DSV41_BATCH_STEP", "1");
    Crew       crew(cfg, vocab, batch_step);
    if (!crew.start(err)) return refuse(wire, "setup: " + err);
    tables.reset();
    pw::Start warm_start;
    const auto slots_kept = [&err](const auto& r) { return ss::hot_slots_kept(*r, err); };
    if (!crew.warm_kv_pages(true, err) || !prewarm(crew, cfg, vocab, f.tp, warm_start, err) ||
        !std::all_of(crew.ranks().begin(), crew.ranks().end(), slots_kept) ||
        !crew.warm_kv_pages(false, err)) {
        return refuse(wire, "prewarm: " + err);
    }
    crew.mark_warm();
    banz::core::setup_ready();
    banz::core::end_page_reserve();
#if BANZ_DSV41_DSPINE2
    if (!bind_dspine2(crew, f, vocab, err)) return refuse(wire, "setup: " + err);
#endif
    std::unique_ptr<CardDrafter> drafter;

#if BANZ_DSV41_DSPINE2
    if (cfg.mtp && !g_dspine2.gate) {
#else
    if (cfg.mtp) {
#endif
        drafter = std::make_unique<CardDrafter>(crew, drafter_facts(cfg), nextn, std::move(markov), pair_early);
    }
    std::optional<sv::SpecDecoder> spec;
#if BANZ_DSV41_DSPINE2
    if (g_dspine2.gate) {
        spec.emplace(crew, *g_dspine2.gate, nextn, sv::spec_switches());
        spec->publish_rows = [&crew](uint32_t slot, uint64_t id, uint32_t first,
                                     std::span<const int32_t> ids, std::string& why) {
            auto* group = crew.ranks().front()->dspine2_target.group;
            if (!group) return (why = "lost committed target", false);
            dsp::target::Group::Guard lock(*group);
            return group->epochs.advance(slot,id,first,ids.size(),[&](uint64_t epoch) {
                const bool ok = crew.dspine2_cards([&](unsigned i, std::string& error) {
                    auto& rank = *crew.ranks()[i];
                    return rank.dspine2_target.group == group &&
                           ss::dspine2_commit_rows(rank,slot,epoch,first,ids,error);
                },why);
                if (!ok)
                    for (const auto& member : crew.ranks()) member->committed->reset(slot);
                return ok;
            },why);
        };
    }
    else if (drafter != nullptr) spec.emplace(crew, *drafter, nextn, sv::spec_switches());

#else
    if (drafter != nullptr) spec.emplace(crew, *drafter, nextn, sv::spec_switches());
#endif
    sv::SpecDecoder* spec_on = spec.has_value() ? &*spec : nullptr;
    print_stats("ready");
    bool proto_v2 = false;
    wire.put(pw::ready_with_skips(ready_frame(f, proto_v2), warm_start.skipped));
    std::fprintf(stderr, "[INFO] ready: %u ranks, %u positions, protocol v%u, max_slots=%u, indexer=%s\n",
                 f.tp, cfg.positions, proto_v2 ? 2u : 1u, sc::clamp_slots(f.max_seqs), cfg.indexer ? "on" : "off");
    std::fprintf(stderr, "[INFO] %s\n", banz::core::setup_line().c_str());
    print_dual_mb_ready(crew);
    if (proto_v2 && batch_step) {
        std::fprintf(stderr, "[INFO] batch_step: enabled (BANZ_DSV41_BATCH_STEP=1)\n");
    }
    sv::Inbox inbox(wire, proto_v2);
    const auto reader = sv::read_stdin(inbox);
    const bool ok = proto_v2 ? serve_v2(crew, wire, inbox, f, cfg, vocab, spec_on, core_mode, std::move(guide))
                             : serve_v1(crew, wire, inbox, cfg.positions, vocab, spec_on);
    for (const auto& r : crew.ranks()) ss::say_host_breakdown(*r);  // BANZ_CORE_STEP_HOST_TRACE=1; no step runs now
    crew.stop();
    leave(wire, proto, ok ? 0 : 1);
}

} // namespace

// banz_engine reaches the runner here through its backend registry (banz_dsv41_entry.hpp).
int banz::dsv41::runner_main(int argc, char** argv) { return runner_start(argc, argv); }

#ifndef BANZ_DSV41_NO_MAIN
int main(int argc, char** argv) { return banz::dsv41::runner_main(argc, argv); }
#endif
