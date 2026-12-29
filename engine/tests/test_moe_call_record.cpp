// CTest moe_call_record: a whole Qwen4 grouped MoE call (GroupedMoeContext::try_run_layer) on a recording card
// (recording_card.hpp), from its first submit until it returns, against the hashes of core round 14d (cc32d3a), the
// source of the live release q6c. On-chip weight windows off; without a scratch region, inside the prompt scratch
// region, and inside one that is too small, so the piece runs as halves. Hashed in order: every submit with its command
// bytes and all host memory the card reads, every wait, every vector launch of the caller's callbacks.
//
// One difference is on purpose: when a piece is split, cc32d3a waited for the shared expert after both halves, now it is
// waited for before them, right after its own launch. That one wait is taken out of the order, its place is checked on
// its own, and all the rest is compared.
//
// moe_call_record --print lists the table for the tree it is built in; the reference was printed in cc32d3a.
#include "banz_qwen4_p3_helpers.hpp"
#include "recording_card.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>

namespace {

using banz::core::ScratchRegion;
using banz_moe_mme::BlockScaleMode;
using banz_qwen4_p3::GroupedMoeContext;
using recording_card::Card;

constexpr uint32_t    kH = 2048u, kI = 512u, kE = 256u, kK = 8u;
constexpr uint64_t    kText = 0x1001000020000000ULL, kDummy = 0x1001000010000000ULL, kX = 0x1001010000000000ULL,
                      kIds = 0x1001011000000000ULL, kW = 0x1001012000000000ULL, kWeights = 0x1001013000000000ULL,
                      kOut = 0x1001014000000000ULL;
constexpr const char* kSharedWait = "shared expert waited for";
constexpr int32_t     kOwnEvents  = 5; // of the shared expert: its note, its image's copy and wait, its launch, the routes' read

enum class Path { kPrompt, kStep, kSplitK }; // weights widened on chip (live prompt), FP8 (live step), FP8 in 128 wide parts
enum class Scratch { kOwn, kRegion, kSmall };

struct Reference {
    Path     path;
    uint32_t rows;
    Scratch  scratch;
    bool     ran;
    uint32_t events;      // without the shared expert's wait
    uint64_t hash;        // of them, in order
    int32_t  shared_wait; // events before it in cc32d3a, -1 for none
};

#include "moe_call_record_reference.inc"

int g_failed = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

struct Record {
    bool     ran = false;
    uint32_t events = 0u, splits = 0u, submits = 0u;
    uint64_t hash = recording_card::kFnvOffset, need = 0ULL;
    int32_t  shared_wait = -1;
};

// The caller's side of one call, as the runner has it.
class Call {
public:
    Call(Path path, uint32_t rows, uint64_t region_bytes)
        : path_(path), rows_(rows), routes_(GroupedMoeContext::typical_routes_(rows, kK, kE)) {
        recording_card::open(card_);
        std::string err;
        if (!ctx_.init(card_, "", &err)) throw std::runtime_error("grouped MoE pools: " + err);
        add_matrix_shapes();
        ctx_.fast_swsc_va = kText + (1ULL << 20);
        ctx_.gat_fast_va  = kText + (2ULL << 20);
        if (region_bytes != 0ULL) reserve(region_bytes);
        Card::get().events().clear();
    }
    ~Call() { ctx_.destroy(card_); }

    Record run() {
        Record r;
        r.ran = ctx_.try_run_layer(
            card_, cache_, kText, 1u, kText, 2u, kDummy, rows_, kH, kI, kE, kK, kX, kIds, kW, kWeights,
            kWeights + (1ULL << 32), kWeights + (2ULL << 32), kWeights + (3ULL << 32), kOut, options(),
            [this](const void* src, uint64_t dst, size_t n) { return h2d(src, dst, n); },
            [this](void* dst, uint64_t src, size_t n) { return d2h(dst, src, n); },
            [this](const ge::TpcLaunchParams& t, const char* tag) { return launch(t, tag); },
            [this](const ge::TpcLaunchParams& t, uint64_t& target, ge::PreparedLaunch& pl) { return start(t, target, pl); },
            [this](uint64_t target, ge::PreparedLaunch& pl) { return finish(target, pl); }, shared_start(), shared_wait());
        r.splits = static_cast<uint32_t>(region_.splits());
        r.need   = region_.largest_need();
        for (const auto& e : Card::get().events()) {
            if (e.what == kSharedWait) r.shared_wait = static_cast<int32_t>(r.events);
            if (e.what == kSharedWait) continue;
            r.submits += e.what.rfind("submit", 0u) == 0u ? 1u : 0u;
            r.hash = recording_card::mix(recording_card::mix(r.hash, e.what), &e.hash, 8u);
            ++r.events;
        }
        return r;
    }

private:
    void add_matrix_shapes() {
        const std::pair<uint32_t, uint32_t> sides[] = {{kH, 2u * kI}, {kI, kH}, {128u, 2u * kI}, {128u, kH}};
        for (uint32_t m = 1u; m <= 256u; m *= 2u) {
            for (const auto& [k, n] : sides) {
                for (const auto type : {ge::MmeDType::BF16, ge::MmeDType::FP8_143}) {
                    const auto t = cache_.lookup_or_synthesize({m, k, n, type, 0u, 0u, ge::MmeDType::BF16, 1u});
                    if (t.has_value()) cache_.insert(*t);
                }
            }
        }
    }
    void reserve(uint64_t bytes) {
        ScratchRegion::Port port;
        port.alloc = [this](uint64_t n, ScratchRegion::Block& out, std::string* e) {
            const ge::HbmAlloc a = card_.alloc_hbm(n, e);
            out                  = {a.dev_va, n};
            return a.valid();
        };
        port.free = [](const ScratchRegion::Block&) {};
        std::string err;
        if (!region_.reserve(port, bytes, &err)) throw std::runtime_error("scratch region: " + err);
        ctx_.region = &region_;
    }
    banz_qwen4_p3::GroupedMoeRunOpts options() const {
        banz_qwen4_p3::GroupedMoeRunOpts o;
        o.scale_mode            = path_ == Path::kPrompt ? BlockScaleMode::kSramBf16Dequant
                                  : path_ == Path::kStep ? BlockScaleMode::kPerNBlock128Fp8
                                                         : BlockScaleMode::kSplitK128Fp8;
        o.lossy_oracle_verified = path_ == Path::kStep;
        o.is_decode             = path_ == Path::kStep;
        o.force_for_oracle      = true; // also below the row count from which the runner takes this path
        return o;
    }
    bool h2d(const void* src, uint64_t dst, size_t n) {
        if (n > card_.scratch_bytes()) return false;
        std::memcpy(card_.scratch_host_ptr(), src, n);
        return card_.memcpy_h2d(dst, card_.scratch_dev_va(), n);
    }
    bool d2h(void* dst, uint64_t src, size_t n) {
        Card::get().note("read " + std::to_string(src) + " " + std::to_string(n));
        const bool ids = src >= kIds && src < kW;
        if (ids) std::memcpy(dst, reinterpret_cast<const char*>(routes_.data()) + (src - kIds), n);
        else std::fill_n(static_cast<float*>(dst), n / 4u, 1.0f / float(kK));
        return true;
    }
    bool launch(const ge::TpcLaunchParams& t, const char* tag) {
        Card::get().note(tag);
        return card_.launch_tpc_sync(t);
    }
    bool start(const ge::TpcLaunchParams& t, uint64_t& target, ge::PreparedLaunch& pl) {
        ge::CommandStreamBuilder ccb;
        return card_.prepare_tpc_launch(t, pl) &&
               card_.build_sync_launch_ccb(pl.engine_group, pl.exec_dev_va, pl.dyn_core_addr, pl.static_chunks,
                                           pl.single_static, pl.single_dynamic, pl.eng_offset_chunks, ccb) &&
               card_.submit_compute_ccb(ccb.bytes(), &target);
    }
    bool finish(uint64_t target, ge::PreparedLaunch& pl) {
        const bool ok = card_.wait_compute_cg(target, 1000.0);
        card_.free_prepared_launch(pl);
        return ok;
    }
    // One launch stands for the shared expert: what counts is its place among the others.
    std::function<bool()> shared_start() {
        if (path_ != Path::kPrompt) return {};
        return [this] {
            ge::TpcLaunchParams t;
            t.kernel_text_hbm_va = kText;
            t.tensors            = {ge::make_tpc_tensor_2d(kX, ge::kTpcDtBf16, kH, rows_)};
            Card::get().note("shared expert");
            return start(t, shared_target_, shared_);
        };
    }
    std::function<bool()> shared_wait() {
        if (path_ != Path::kPrompt) return {};
        return [this] {
            auto&        events = Card::get().events();
            const size_t before = events.size();
            const bool   ok     = finish(shared_target_, shared_);
            events.resize(before);
            Card::get().note(kSharedWait);
            return ok;
        };
    }

    Path                   path_;
    uint32_t               rows_;
    std::vector<int32_t>   routes_;
    ge::DirectScalCard     card_;
    ge::MmeDescriptorCache cache_;
    ScratchRegion          region_{"test scratch", stderr};
    GroupedMoeContext      ctx_;
    uint64_t               shared_target_ = 0ULL;
    ge::PreparedLaunch     shared_{};
};

Record record(Path path, uint32_t rows, Scratch scratch) {
    if (scratch == Scratch::kOwn) return Call(path, rows, 0ULL).run();
    const Record whole = Call(path, rows, 8ULL << 30).run(); // room for any piece: says what this one needs
    return scratch == Scratch::kRegion ? whole : Call(path, rows, whole.need - 4096ULL).run();
}

const char* name(Path p) { return p == Path::kPrompt ? "Path::kPrompt" : p == Path::kStep ? "Path::kStep" : "Path::kSplitK"; }
const char* name(Scratch s) {
    return s == Scratch::kOwn ? "Scratch::kOwn" : s == Scratch::kRegion ? "Scratch::kRegion" : "Scratch::kSmall";
}

template <class Each>
void each_case(Each each) {
    const std::pair<Path, std::vector<uint32_t>> paths[] = {{Path::kPrompt, {1u, 16u, 48u, 512u, 2048u, 4096u}},
                                                            {Path::kStep, {1u, 16u, 48u}},
                                                            {Path::kSplitK, {512u}}};
    for (const auto& [path, rows] : paths)
        for (const uint32_t n : rows)
            for (const Scratch s : {Scratch::kOwn, Scratch::kRegion, Scratch::kSmall}) each(path, n, s);
}

void print_table() {
    std::printf("constexpr Reference kReference[] = {\n");
    each_case([](Path p, uint32_t n, Scratch s) {
        const Record r = record(p, n, s);
        std::printf("    {%s, %uu, %s, %s, %uu, 0x%016" PRIx64 "ULL, %d}, // %u submits, %u splits\n", name(p), n, name(s),
                    r.ran ? "true" : "false", r.events, r.hash, r.shared_wait, r.submits, r.splits);
    });
    std::printf("};\n");
}

void compare(const Reference& want, Path path, uint32_t rows, Scratch scratch) {
    const Record r    = record(path, rows, scratch);
    const auto   what = std::string(name(path)) + " " + std::to_string(rows) + " rows " + name(scratch) + ": ";
    check(want.path == path && want.rows == rows && want.scratch == scratch, what + "the table's case");
    check(r.ran == want.ran && r.events == want.events && r.hash == want.hash,
          what + std::to_string(r.events) + " events, " + std::to_string(r.submits) + " submits, " +
              std::to_string(r.splits) + " splits, " + (r.ran ? "ran" : "gave up") + ", the same bytes in the same order");
    if (r.splits == 0u) {
        check(r.shared_wait == want.shared_wait, what + "the shared expert is waited for in the same place");
        return;
    }
    if (want.shared_wait < 0) return check(r.shared_wait < 0, what + "split, no shared expert to wait for");
    check(r.shared_wait == kOwnEvents && want.shared_wait == int32_t(want.events),
          what + "split: the shared expert is waited for after " + std::to_string(r.shared_wait) +
              " events, before the halves; in cc32d3a after " + std::to_string(want.shared_wait) + ", the last");
}

} // namespace

int main(int argc, char** argv) {
    // The live settings of the expert part (deploy/qwen4_nodea_runner_wrap.sh).
    for (const char* on : {"BANZ_MOE_DEDUP_DEQ", "BANZ_MOE_DUAL_PIPE", "BANZ_MOE_ECB_EARLY", "BANZ_MOE_ECB_HOST", "BANZ_MOE_ECB_SORT",
                           "BANZ_MOE_ECB_WORKER", "BANZ_MOE_ECB_ZC", "BANZ_MOE_FASTPIPE_SLIM", "BANZ_MOE_PLAN_FLAT", "BANZ_PF_SH_ASYNC_PRE"})
        setenv(on, "1", 1);
    setenv("BANZ_MOE_MAX_BUCKET_M", "256", 1);
    setenv("BANZ_TEMP_ECB_MIB", "4", 1); // less memory to compare at each submit
    if (argc > 1 && std::string(argv[1]) == "--print") return print_table(), 0;
    size_t i = 0u;
    each_case([&](Path p, uint32_t n, Scratch s) {
        if (i < std::size(kReference)) compare(kReference[i], p, n, s);
        ++i;
    });
    check(i == std::size(kReference), "every case has its reference: " + std::to_string(i));
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
