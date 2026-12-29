#pragma once
// Qwen4's PLE host table (engram_host_table.bin, layer 1) on the core n-gram table (banz/core/ngram_table.hpp): the
// map, warm, hash and row walk are the core's; this file holds Qwen4's numbers (3 ids, 8 heads per size, EOS ends a
// look-back and is hashed in its place, the shard layout) and its row decode (one FP8 code a value through a 256
// entry BF16 table scaled by the tensor scale). One copy for banz_qwen4_runner.cpp and banz_qwen4_tp_runner.cpp.
#include "banz/core/ngram_table.hpp"

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace banz_qwen4_ple {

namespace ng = banz::core::ngram;

inline constexpr int64_t  kEos          = 248044LL;
inline constexpr uint32_t kHeads        = 16u;
inline constexpr uint32_t kHeadDim      = 128u;
inline constexpr uint64_t kRowsPerShard = 1250028ULL;
inline constexpr uint64_t kShardBase    = 4096ULL;
inline constexpr uint64_t kShardStride  = 160006144ULL;
inline constexpr uint64_t kOffMult      = 0ULL;
inline constexpr uint64_t kOffScale     = 20480790528ULL;
inline constexpr uint64_t kOffOffsets   = 20480794624ULL;
inline constexpr uint64_t kOffVocs      = 20480798720ULL;
inline constexpr uint32_t kOutStride    = kHeads * kHeadDim;  // BF16 values a position (the hidden size)
inline constexpr uint32_t kMaxBatch     = 32u;
inline constexpr uint32_t kSeqThreads   = 4u;    // prompt lookups of kSeqThreadMin positions or more split 4 ways
inline constexpr size_t   kSeqThreadMin = 512u;
inline constexpr uint32_t kWarmThreads  = 1u;
inline constexpr size_t   kStackPositions = 64u;  // lookups this short use no heap
static_assert(kShardStride >= kRowsPerShard * kHeadDim, "a shard holds its rows");

inline constexpr ng::NgramRule kRule{3u, 8u, kEos, kEos, false};
inline constexpr ng::RowLayout kLayout{kShardBase, kHeadDim, kRowsPerShard, kShardStride};
static_assert(kRule.cols() == kHeads, "two n-gram sizes of 8 heads");

enum class PrefaultMode : uint8_t { kOff = 0, kAsync = 1, kSync = 2 };

// BANZ_ENGRAM_PREFAULT: unset async (warm in the background when RAM fits), 0/off/false/no off, sync/blocking/2 sync.
inline PrefaultMode parse_prefault_mode(const char* raw_override = nullptr) noexcept {
    const char* raw = raw_override ? raw_override : std::getenv("BANZ_ENGRAM_PREFAULT");
    if (!raw || !raw[0]) return PrefaultMode::kAsync;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "0" || s == "off" || s == "false" || s == "no") return PrefaultMode::kOff;
    if (s == "sync" || s == "blocking" || s == "2") return PrefaultMode::kSync;
    return PrefaultMode::kAsync;
}

// The warm fits when MemAvailable holds the file plus 4 GiB, or the host has twice the file and 8 GiB available.
inline bool ram_allows_prefault(uint64_t file_bytes, uint64_t* out_avail = nullptr,
                                uint64_t* out_total = nullptr) noexcept {
    uint64_t avail_kb = 0u, total_kb = 0u, val_kb = 0u;
    std::ifstream ifs("/proc/meminfo");
    std::string   key, unit;
    while (ifs >> key >> val_kb >> unit && (avail_kb == 0u || total_kb == 0u)) {
        if (key == "MemAvailable:") avail_kb = val_kb;
        if (key == "MemTotal:") total_kb = val_kb;
    }
    const uint64_t avail = avail_kb * 1024u, total = total_kb * 1024u;
    if (out_avail) *out_avail = avail;
    if (out_total) *out_total = total;
    constexpr uint64_t kHeadroom = 4ULL << 30u;
    return avail >= file_bytes + kHeadroom || (total >= file_bytes * 2u && avail >= 2u * kHeadroom);
}

// The runner's FP8 code to BF16 table times the tensor scale (kept in the runner: its own E4M3 and rounding).
using ScaleLut = std::array<uint16_t, 256> (*)(uint16_t scale_bf16);

struct PleHostTable {
    ng::HostTableMap          mmap_tbl;
    int64_t                   mult[3] = {0, 0, 0};
    int64_t                   offsets[kHeads]{};
    int64_t                   vocab_sizes[kHeads]{};
    uint16_t                  weight_scale_bf16 = 0;
    std::array<uint16_t, 256> scaled_bf16_lut{};

    bool open(const std::string& path, std::string* err, ScaleLut make_lut) {
        mmap_tbl.close();
        const ng::MapFault f = mmap_tbl.open(path, 1u);
        if (f != ng::MapFault::none) {
            return fail(err, f == ng::MapFault::short_file ? "fstat(" + path + ") failed or empty"
                                                             : "open(" + path + ") failed: " + std::strerror(errno));
        }
        if (!read_header() || make_lut == nullptr) {
            mmap_tbl.close();
            return fail(err, "engram_host_table.bin truncated");
        }
        if (!validate_header(mmap_tbl.size(), err)) {
            mmap_tbl.close();
            return false;
        }
        scaled_bf16_lut = make_lut(weight_scale_bf16);
        start_prefault();
        return true;
    }

    // Every head's last row inside the file (offsets >= 0, vocab sizes > 0, no 64 bit overflow).
    bool validate_header(uint64_t file_size, std::string* err) const {
        for (uint32_t h = 0u; h < kHeads; ++h) {
            const std::string head = "engram head " + std::to_string(h);
            if (vocab_sizes[h] <= 0) return fail(err, head + " has non-positive vocab_size");
            if (offsets[h] < 0) return fail(err, head + " has negative offset");
            const uint64_t off = uint64_t(offsets[h]), last = uint64_t(vocab_sizes[h]) - 1u;
            uint64_t       end = 0u;
            if (off > std::numeric_limits<uint64_t>::max() - last) return fail(err, head + " row index overflow");
            if (!ng::row_end(kLayout, off + last, end)) return fail(err, head + " row byte end overflow");
            if (end > file_size) {
                return fail(err, head + " exceeds file size (" + std::to_string(end) + " > " +
                                     std::to_string(file_size) + ")");
            }
        }
        return true;
    }

    // Rows of the n-gram ending at each of `T` tokens after the two ids in prev_ctx (prev_ctx[1] the latest), the
    // BF16 rows [T][kOutStride] into out_bf16 (zeros for a row outside the file); prev_ctx moves to the last two ids.
    void lookup_seq(const int32_t* input_ids, size_t T, int64_t prev_ctx[2], uint16_t* out_bf16,
                    std::vector<std::array<uint64_t, kHeads>>* out_rows = nullptr) const {
        if (T == 0u) return;
        int64_t              hist_stack[kStackPositions + 2u];
        std::vector<int64_t> hist_heap(T > kStackPositions ? T + 2u : 0u);
        int64_t*             hist = T > kStackPositions ? hist_heap.data() : hist_stack;
        hist[0] = prev_ctx[0];
        hist[1] = prev_ctx[1];
        for (size_t t = 0u; t < T; ++t) hist[2u + t] = int64_t(input_ids[t]);
        if (out_rows) out_rows->resize(T);
        ng::for_chunks(T, kSeqThreads, [&](size_t b, size_t e) {
            int64_t              rows_stack[kStackPositions * kHeads];
            std::vector<int64_t> rows_heap(e - b > kStackPositions ? (e - b) * kHeads : 0u);
            int64_t*             rows = e - b > kStackPositions ? rows_heap.data() : rows_stack;
            for (size_t t = b; t < e; ++t) {
                const int64_t window[3] = {hist[t + 2u], hist[t + 1u], hist[t]};
                hash(window, rows + (t - b) * kHeads);
                if (out_rows) copy_rows(rows + (t - b) * kHeads, (*out_rows)[t]);
            }
            walk(rows, e - b, out_bf16 + b * kOutStride);
        }, kSeqThreadMin);
        prev_ctx[0] = hist[T];
        prev_ctx[1] = hist[T + 1u];
    }

    // One decode token per sequence b (slot slot_ids[b], else b; a dummy slot hashes id 0 after two EOS and keeps
    // its context), rows [B][kOutStride]; all B x 16 rows are hashed before the walk prefetches and decodes them.
    void lookup_decode_batch(const int32_t* in_toks, uint32_t B, std::array<int64_t, 2>* prev_ctx_table,
                             const uint32_t* slot_ids, uint64_t dummy_slot_mask, uint16_t* out_bf16) const noexcept {
        if (B == 0u || B > kMaxBatch) return;
        int64_t rows[kMaxBatch * kHeads];
        for (uint32_t b = 0u; b < B; ++b) {
            const bool     dummy = b < 64u && (dummy_slot_mask & (1ULL << b)) != 0ULL;
            const uint32_t sl    = slot_ids ? slot_ids[b] : b;
            const int64_t  c0 = dummy ? kEos : prev_ctx_table[sl][0], c1 = dummy ? kEos : prev_ctx_table[sl][1];
            const int64_t  window[3] = {dummy ? int64_t(0) : int64_t(in_toks[b]), c1, c0};
            hash(window, rows + size_t(b) * kHeads);
            if (!dummy) prev_ctx_table[sl] = {c1, window[0]};
        }
        walk(rows, B, out_bf16);
    }

private:
    static bool fail(std::string* err, const std::string& msg) {
        if (err) *err = msg;
        return false;
    }

    bool read_header() {
        const uint8_t* p_mult = mmap_tbl.slice(kOffMult, sizeof(mult));
        const uint8_t* p_sc   = mmap_tbl.slice(kOffScale, sizeof(uint16_t));
        const uint8_t* p_off  = mmap_tbl.slice(kOffOffsets, sizeof(offsets));
        const uint8_t* p_voc  = mmap_tbl.slice(kOffVocs, sizeof(vocab_sizes));
        if (!p_mult || !p_sc || !p_off || !p_voc) return false;
        std::memcpy(mult, p_mult, sizeof(mult));
        std::memcpy(&weight_scale_bf16, p_sc, sizeof(uint16_t));
        std::memcpy(offsets, p_off, sizeof(offsets));
        std::memcpy(vocab_sizes, p_voc, sizeof(vocab_sizes));
        return true;
    }

    // BANZ_ENGRAM_PREFAULT and the RAM check decide; the warm itself is the core's.
    void start_prefault() {
        const PrefaultMode mode = parse_prefault_mode();
        uint64_t           avail = 0u, total = 0u;
        const bool         ram_ok = mode != PrefaultMode::kOff && ram_allows_prefault(mmap_tbl.size(), &avail, &total);
        if (!ram_ok) {
            if (mode != PrefaultMode::kOff) {
                std::fprintf(stderr, "[ENGRAM] Skipping prefault (file=%.2f GiB, MemAvail=%.2f GiB, MemTotal=%.2f GiB)\n",
                             double(mmap_tbl.size()) / 1073741824.0, double(avail) / 1073741824.0,
                             double(total) / 1073741824.0);
            }
            return;
        }
        mmap_tbl.hint_huge();
        if (mode == PrefaultMode::kSync) {
            mmap_tbl.warm(kWarmThreads);
        } else {
            mmap_tbl.start_warm(kWarmThreads);
        }
    }

    void hash(const int64_t window[3], int64_t* rows) const noexcept {
        uint64_t tok[3];
        ng::ngram_ids(kRule, window, 2u, tok);
        ng::ngram_rows(kRule, ng::NgramLayer{mult, vocab_sizes, offsets}, tok, rows);
    }

    static void copy_rows(const int64_t* rows, std::array<uint64_t, kHeads>& out) noexcept {
        for (uint32_t h = 0u; h < kHeads; ++h) out[h] = uint64_t(rows[h]);
    }

    void walk(const int64_t* rows, size_t count, uint16_t* out) const noexcept {
        ng::walk_rows(mmap_tbl, kLayout, rows, kHeads, kHeads, count, [&](const uint8_t* src, size_t pos, uint32_t h) {
            uint16_t* dst = out + pos * kOutStride + size_t(h) * kHeadDim;
            if (src == nullptr) {
                std::memset(dst, 0, size_t(kHeadDim) * sizeof(uint16_t));
                return;
            }
            for (uint32_t d = 0u; d < kHeadDim; ++d) dst[d] = scaled_bf16_lut[src[d]];
        });
    }
};

}  // namespace banz_qwen4_ple
