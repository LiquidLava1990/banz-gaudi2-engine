#pragma once
// Chain recorder (BANZ_CHAIN_RECORD_DIR=<dir>, off when unset): every chain the card compiles (temp sync, temp async
// and kept, one hook at the top of compile_chain_stage1) goes to <dir>/chains_p<pid>_t<tid>.jsonl as one JSON line:
// each op's engine, wait mode or explicit SOB mask, signal slot, same group flag, kernel text address, and the address
// ranges it may touch (TPC: each tensor's box, direction left to the checker's kernel table; MME: A and B read, C and
// cout1 written: the planner's stamped footprint, else the descriptor footprint (banz/core/chain/mme_footprint.hpp), both exact;
// only an op whose descriptor the footprint refuses falls back to shape key spans marked inexact). Ops whose ranges the
// host does not hold (in-chain all-reduce NIC buffers, device built MME stages, op9 waves) say so in "unknown". Each
// chain names its card ("module", set by the card's compile and launch calls through Scope), and every kernel upload
// writes "<module>\t<text address>\t<name>" to <dir>/kernels_p<pid>.tsv, so the checker names kernels per card.
// A launch from a kept image can name its way in "via" and "hit" (record).
// BANZ_CHAIN_RECORD_SKIP chains are skipped first, then one in BANZ_CHAIN_RECORD_EVERY (default 1) until
// BANZ_CHAIN_RECORD_MAX (default 4000) are written, a thread each. Off: one static bool. The checker is tools/chain_hazard_check.py.
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/core/chain/mme_footprint.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace ge::chain_record {

struct Settings {
    std::string dir;
    uint64_t    skip = 0u;
    uint64_t    max  = 4000u;
    uint64_t    every = 1u;  // BANZ_CHAIN_RECORD_EVERY: one chain in `every` after the skip, so max spans a long run
};

inline uint64_t count_or(const char* raw, uint64_t fallback) {
    if (raw == nullptr || raw[0] == '\0') return fallback;
    char*          end = nullptr;
    const uint64_t v   = std::strtoull(raw, &end, 10);
    return (end != nullptr && *end == '\0') ? v : fallback;
}

inline Settings settings_from(const char* dir, const char* skip, const char* max, const char* every = nullptr) {
    Settings s;
    s.dir  = dir != nullptr ? dir : "";
    s.skip = count_or(skip, 0u);
    s.max  = count_or(max, 4000u);
    s.every = count_or(every, 1u) == 0u ? 1u : count_or(every, 1u);
    return s;
}

inline const Settings& settings() {
    static const Settings s = settings_from(std::getenv("BANZ_CHAIN_RECORD_DIR"), std::getenv("BANZ_CHAIN_RECORD_SKIP"),
                                            std::getenv("BANZ_CHAIN_RECORD_MAX"), std::getenv("BANZ_CHAIN_RECORD_EVERY"));
    return s;
}

inline bool on() {
    static const bool v = !settings().dir.empty();
    return v;
}

// The card whose chains this thread compiles (-1: none named), and whether they are muted.
struct ThreadCard {
    int  module = -1;
    bool mute   = false;
};

inline ThreadCard& thread_card() {
    thread_local ThreadCard c;
    return c;
}

inline int  current_module() { return thread_card().module; }
inline bool muted() { return thread_card().mute; }

// Names the card (and with `mute`, silences the chains compiled) until the scope ends.
class Scope {
public:
    explicit Scope(int module, bool mute = false) : saved_(thread_card()) { thread_card() = {module, saved_.mute || mute}; }
    ~Scope() { thread_card() = saved_; }
    Scope(const Scope&)            = delete;
    Scope& operator=(const Scope&) = delete;

private:
    ThreadCard saved_;
};

inline std::string kernel_line(int module, uint64_t va, std::string_view name) {
    char head[48];
    std::snprintf(head, sizeof(head), "%d\t0x%llx\t", module, static_cast<unsigned long long>(va));
    return std::string(head) + std::string(name);
}

// One line a kernel upload: the checker's map from a card's text address to the kernel's name.
inline void note_kernel(int module, uint64_t va, std::string_view name) {
    if (!on()) return;
    static std::mutex mu;
    const std::lock_guard<std::mutex> lock(mu);
    const std::string path = settings().dir + "/kernels_p" + std::to_string(::getpid()) + ".tsv";
    if (FILE* f = std::fopen(path.c_str(), "a")) {
        std::fprintf(f, "%s\n", kernel_line(module, va, name).c_str());
        std::fclose(f);
    }
}

inline uint32_t tpc_elem_bytes(uint32_t tensor_config) {
    switch (tensor_config & 0xFu) {
        case kTpcDtInt8: case kTpcDtUint8: case kTpcDtFp8_152: case kTpcDtFp8_143: return 1u;
        case kTpcDtInt16: case kTpcDtUint16: case kTpcDtBf16: case kTpcDtFp16: return 2u;
        case kTpcDtInt32: case kTpcDtUint32: case kTpcDtFp32: return 4u;
        default: return 0u;
    }
}

inline uint32_t mme_elem_bytes(MmeDType d) {
    return d == MmeDType::FP32 ? 4u : (d == MmeDType::FP8_143 || d == MmeDType::FP8_152) ? 1u : 2u;
}

// One range; with `pitch` (bytes) and `row` < pitch it holds only the first `row` bytes of every `pitch` from lo on.
inline std::string range_json(uint64_t lo, uint64_t hi, const char* use, bool exact, int arg, uint64_t pitch = 0u,
                              uint64_t row = 0u) {
    char buf[224];
    const int n = std::snprintf(buf, sizeof(buf), "{\"lo\":%llu,\"hi\":%llu,\"use\":\"%s\",\"exact\":%s,\"arg\":%d",
                                static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi), use,
                                exact ? "true" : "false", arg);
    if (pitch != 0u && row != 0u && row < pitch && n > 0 && size_t(n) < sizeof(buf)) {
        std::snprintf(buf + n, sizeof(buf) - size_t(n), ",\"pitch\":%llu,\"row\":%llu",
                      static_cast<unsigned long long>(pitch), static_cast<unsigned long long>(row));
    }
    return std::string(buf) + "}";
}

// The rows of a 2D TPC tensor (dim 0 dense, dims 2 to 4 of size 1) whose rows sit further apart than they are long.
inline void tpc_rows(const BlockTpcTensor& t, uint64_t& pitch, uint64_t& row) {
    const uint64_t elem = tpc_elem_bytes(t.tensor_config);
    pitch = row = 0u;
    if (t.dim_0_stride != 1u || t.dim_1_size < 2u || t.dim_2_size != 1u || t.dim_3_size != 1u || t.dim_4_size != 1u) return;
    if (uint64_t(t.dim_1_stride) > t.dim_0_size) {
        pitch = uint64_t(t.dim_1_stride) * elem;
        row   = uint64_t(t.dim_0_size) * elem;
    }
}

// The box a TPC tensor descriptor spans (strides in elements); false when its type or high stride bits are unknown.
inline bool tpc_tensor_span(const BlockTpcTensor& t, uint64_t& lo, uint64_t& hi) {
    const uint32_t elem = tpc_elem_bytes(t.tensor_config);
    if (elem == 0u || t.dim_0_size_stride_high != 0u) return false;
    const uint32_t sizes[5]   = {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
    const uint32_t strides[5] = {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride};
    uint64_t       last       = 0u;
    for (int d = 0; d < 5; ++d) {
        if (sizes[d] == 0u) return false;
        last += uint64_t(sizes[d] - 1u) * strides[d];
    }
    lo = (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low;
    hi = lo + (last + 1u) * elem;
    return true;
}

inline std::string tpc_ranges(const ChainOpSpec& op, std::string& unknown) {
    std::string out;
    for (size_t i = 0u; i < op.tpc.tensors.size(); ++i) {
        uint64_t lo = 0u, hi = 0u;
        if (!tpc_tensor_span(op.tpc.tensors[i], lo, hi)) {
            unknown += "tensor " + std::to_string(i) + " span unknown; ";
            continue;
        }
        uint64_t pitch = 0u, row = 0u;
        tpc_rows(op.tpc.tensors[i], pitch, row);
        out += (out.empty() ? "" : ",") + range_json(lo, hi, "?", true, static_cast<int>(i), pitch, row);
    }
    return out;
}

inline std::string footprint_json(const mme_footprint::Footprint& fp) {
    std::string out;
    for (const auto& r : fp.reads) {
        out += (out.empty() ? "" : ",") + range_json(r.lo, r.hi, "r", r.exact, -1, r.pitch, r.row);
    }
    for (const auto& w : fp.writes) {
        out += (out.empty() ? "" : ",") + range_json(w.lo, w.hi, "w", w.exact, -1, w.pitch, w.row);
    }
    return out;
}

// A, B read and C, cout1 written: the planner's footprint when stamped, else the descriptor footprint (a sound bound,
// exact where it equals the shape key's layout, inexact where it is wider), else (refused descriptor) shape key spans,
// inexact.
inline std::string mme_ranges(const ChainOpSpec& op, std::string& unknown) {
    std::string out;
    if (op.mme_b2b_footprint_valid) {
        for (uint8_t i = 0u; i < op.mme_b2b_read_count && i < 4u; ++i) {
            out += (out.empty() ? "" : ",") + range_json(op.mme_b2b_reads[i].lo, op.mme_b2b_reads[i].hi, "r", true, -1);
        }
        for (uint8_t i = 0u; i < op.mme_b2b_write_count && i < 4u; ++i) {
            out += (out.empty() ? "" : ",") + range_json(op.mme_b2b_writes[i].lo, op.mme_b2b_writes[i].hi, "w", true, -1);
        }
        return out;
    }
    if (op.mme_tmpl == nullptr) return (unknown += "no MME template or footprint; ", out);
    const mme_footprint::Footprint fp =
        mme_footprint::footprint(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, op.mme_addr_cout1);
    if (fp.unknown.empty()) return footprint_json(fp);
    const MmeShapeKey& k     = op.mme_tmpl->key;
    const uint64_t     batch = k.batch == 0u ? 1u : k.batch;
    const uint64_t     pitch = k.c_row_stride != 0u ? k.c_row_stride : k.n;
    const uint64_t     a     = uint64_t(k.m) * k.k * batch * mme_elem_bytes(k.dtype);
    const uint64_t     b     = uint64_t(k.k) * k.n * batch * mme_elem_bytes(k.dtype);
    const uint64_t     c     = ((uint64_t(k.m) * batch - 1u) * pitch + k.n) * mme_elem_bytes(k.out_dtype);
    out = range_json(op.mme_addr_a, op.mme_addr_a + a, "r", false, -1) + "," +
          range_json(op.mme_addr_b, op.mme_addr_b + b, "r", false, -1) + "," +
          range_json(op.mme_addr_c, op.mme_addr_c + c, "w", false, -1);
    if (op.mme_addr_cout1 != 0ULL) out += "," + range_json(op.mme_addr_cout1, op.mme_addr_cout1 + c, "w", false, -1);
    return out;
}

inline const char* engine_name(const ChainOpSpec& op) {
    if (op.kind == ChainOpKind::kRoceInChainAr) return "roce";
    if (op.kind == ChainOpKind::kWaveMmeOp9) return "wave";
    if (op.kind == ChainOpKind::kDynHbmQmanMme) return "dynmme";
    return op.engine_group == kScalGroupMme ? "mme" : "tpc";
}

inline const char* wait_name(ChainBarrierMode m) {
    return m == ChainBarrierMode::kNone ? "none" : m == ChainBarrierMode::kWaitTpc ? "tpc"
                                                : m == ChainBarrierMode::kWaitMme ? "mme" : "all";
}

inline std::string op_json(const ChainOpSpec& op, size_t i) {
    std::string unknown, ranges;
    const std::string eng = engine_name(op);
    if (eng == "tpc") ranges = tpc_ranges(op, unknown);
    if (eng == "mme") ranges = mme_ranges(op, unknown);
    if (eng == "roce") unknown = "in-chain all-reduce: the NIC buffers are not in the op";
    if (eng == "wave" || eng == "dynmme") unknown = "MME stage built on the card: its addresses are not on the host";
    char head[320];
    std::snprintf(head, sizeof(head),
                  "{\"i\":%zu,\"eng\":\"%s\",\"wait\":\"%s\",\"signal\":%s,\"explicit\":%s,\"slot\":%u,\"mask\":%u,"
                  "\"same_group\":%s,\"kernel\":\"0x%llx\",",
                  i, eng.c_str(), wait_name(op.wait_before), op.signal_after ? "true" : "false",
                  (op.flags & kChainOpExplicitSobSlots) != 0u ? "true" : "false", unsigned(op.signal_sob_slot),
                  unsigned(op.wait_sob_mask), (op.flags & kChainOpSameGroupAsPrev) != 0u ? "true" : "false",
                  static_cast<unsigned long long>(eng == "tpc" ? op.tpc.kernel_text_hbm_va : 0ULL));
    std::string out = std::string(head) + "\"ranges\":[" + ranges + "]";
    if (eng == "tpc" && !op.tpc.srfs.empty()) {
        out += ",\"srfs\":[";
        for (size_t s = 0u; s < op.tpc.srfs.size() && s < 16u; ++s) {
            out += (s == 0u ? "" : ",") + std::to_string(op.tpc.srfs[s]);
        }
        out += "]";
    }
    if (!unknown.empty()) out += ",\"unknown\":\"" + unknown + "\"";
    return out + "}";
}

inline std::string chain_json(const std::vector<ChainOpSpec>& ops, uint64_t n, bool sob_reset, const char* via = nullptr,
                              bool hit = false) {
    std::string out = "{\"chain\":" + std::to_string(n) + ",\"module\":" + std::to_string(current_module()) +
                      ",\"sob_reset\":" + (sob_reset ? "true" : "false") + ",\"ops\":[";
    for (size_t i = 0u; i < ops.size(); ++i) out += (i == 0u ? "" : ",") + op_json(ops[i], i);
    out += "]";
    if (via != nullptr) out += std::string(",\"via\":\"") + via + "\",\"hit\":" + (hit ? "true" : "false");
    return out + "}";
}

// Chain n of a thread is written: after the skip, one in `every`, `max` of them.
inline bool in_window(uint64_t n, const Settings& s) {
    return n >= s.skip && (n - s.skip) % s.every == 0u && (n - s.skip) / s.every < s.max;
}

// The hook: one line a chain for this thread's file while the window lasts. `via` names a launch path that compiles
// no chain of its own each time (an ARC wave): it is recorded even inside a muted scope.
inline void record(const std::vector<ChainOpSpec>& ops, bool sob_reset, const char* via = nullptr, bool hit = false) {
    if (!on() || (muted() && via == nullptr)) return;
    thread_local uint64_t seen = 0u;
    thread_local FILE*    file = nullptr;
    const Settings&       s    = settings();
    const uint64_t        n    = seen++;
    if (!in_window(n, s)) return;
    if (file == nullptr) {
        const std::string path = s.dir + "/chains_p" + std::to_string(::getpid()) + "_t" +
                                 std::to_string(static_cast<long>(::syscall(SYS_gettid))) + ".jsonl";
        file = std::fopen(path.c_str(), "a");
        if (file == nullptr) return;
    }
    const std::string line = chain_json(ops, n, sob_reset, via, hit);
    std::fprintf(file, "%s\n", line.c_str());
    std::fflush(file);
}

}  // namespace ge::chain_record
