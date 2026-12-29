// test_core_ngram_table SCRATCH: the core n-gram host table (banz/core/ngram_table.hpp) and the two model forms on it
// (banz::dsv41 engram, tools/banz_qwen4_ple_table.hpp) against both old forms frozen as they were at 85ee644
// (addons/dsv41/src/dsv41_engram.cpp, tools/banz_qwen4_p3_helpers.hpp MappedEngramMmap and tools/banz_qwen4_runner.cpp
// PleHostTable): map, warm, hash and lookup over hits, misses, the end of the table, and a table that is missing or cut
// short. The tables are synthetic: the DeepSeek pair small, the Qwen4 file sparse (its header sits at 20 GB).
#include "banz/core/ngram_table.hpp"
#include "banz/dsv41_engram.hpp"
#include "banz_qwen4_ple_table.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_fails <= 40) std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    }
}

namespace dw = banz::dsv41;

// ------------------------------------------------------------------------------------------------------------------
// Frozen: the DeepSeek form at 85ee644 (addons/dsv41/src/dsv41_engram.cpp hash, open, warm, gather).
namespace frozen_ds {

constexpr uint32_t kBlock = 32u;
constexpr size_t   kParallelMinPositions = 64u, kPositionsPerThread = 16u, kWarmChunk = 1ull << 30u;
constexpr int      kMadvPopulateRead = 22;

bool fail(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
}
int64_t compressed_id(const dw::EngramTables& t, int64_t token, bool keep) noexcept {
    if (token < 0 || uint64_t(token) >= t.token_map.size()) return std::numeric_limits<int64_t>::min();
    return keep ? int64_t(t.token_map[size_t(token)]) : dw::kEngramDead;
}
void push_recent(dw::NgramState& s, int64_t c, uint32_t max_ngram) noexcept {
    for (uint32_t k = max_ngram - 2u; k > 0u; --k) s.recent[k] = s.recent[k - 1u];
    s.recent[0] = c;
    ++s.seen;
}
void bucket_ids(const dw::EngramTables& t, uint32_t l, uint32_t size_idx, uint64_t rolling, int64_t* out_layer) noexcept {
    for (uint32_t h = 0; h < t.heads; ++h) {
        const uint32_t j = size_idx * t.heads + h;
        const int64_t  p = t.primes[l * t.cols() + j];
        int64_t        m = int64_t(rolling % uint64_t(p));
        out_layer[j]     = m + t.offsets[l * t.cols() + j];
    }
}
void hash_one(const dw::EngramTables& t, const dw::NgramState& s, int64_t c, int64_t* out) noexcept {
    std::array<uint64_t, dw::kEngramMaxNgram> tok{};
    bool                                      blocked = false;
    for (uint32_t shift = 0; shift < t.max_ngram; ++shift) {
        const int64_t src = shift == 0u ? c : s.recent[shift - 1u];
        blocked           = blocked || s.seen < shift || src == dw::kEngramDead;
        tok[shift]        = static_cast<uint64_t>(blocked ? t.pad : src);
    }
    for (uint32_t l = 0; l < t.layers(); ++l) {
        const int64_t* mult    = t.multipliers.data() + size_t(l) * t.max_ngram;
        uint64_t       rolling = tok[0] * uint64_t(mult[0]);
        for (uint32_t i = 1; i < t.max_ngram; ++i) {
            rolling ^= tok[i] * uint64_t(mult[i]);
            bucket_ids(t, l, i - 1u, rolling, out + size_t(l) * t.cols());
        }
    }
}
bool map_tokens(const dw::EngramTables& t, const int64_t* tokens, const uint8_t* keep, size_t n,
                std::vector<int64_t>& out, std::string* err) {
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = compressed_id(t, tokens[i], keep == nullptr || keep[i] != 0u);
        if (out[i] == std::numeric_limits<int64_t>::min()) {
            return fail(err, "engram hash: token " + std::to_string(tokens[i]) + " at " + std::to_string(i) +
                                 " is outside the tokenizer's " + std::to_string(t.token_map.size()) + " ids");
        }
    }
    return true;
}
bool engram_hash(const dw::EngramTables& t, dw::NgramState& state, const int64_t* tokens, const uint8_t* keep,
                 size_t n, int64_t* out, std::string* err) {
    if (n == 1u) {
        const int64_t cid = compressed_id(t, tokens[0], keep == nullptr || keep[0] != 0u);
        if (cid == std::numeric_limits<int64_t>::min()) {
            return fail(err, "engram hash: token " + std::to_string(tokens[0]) + " at 0 is outside the tokenizer's " +
                                 std::to_string(t.token_map.size()) + " ids");
        }
        hash_one(t, state, cid, out);
        push_recent(state, cid, t.max_ngram);
        return true;
    }
    std::vector<int64_t> ids;
    if (!map_tokens(t, tokens, keep, n, ids, err)) return false;
    const size_t per_pos = size_t(t.layers()) * t.cols();
    for (size_t i = 0; i < n; ++i) {
        hash_one(t, state, ids[i], out + i * per_pos);
        push_recent(state, ids[i], t.max_ngram);
    }
    return true;
}
bool engram_state_at(const dw::EngramTables& t, const int64_t* tokens, const uint8_t* keep, size_t n,
                     dw::NgramState& out, std::string* err) {
    const size_t         back  = std::min<size_t>(n, t.max_ngram - 1u);
    const size_t         first = n - back;
    std::vector<int64_t> ids;
    if (!map_tokens(t, tokens + first, keep == nullptr ? nullptr : keep + first, back, ids, err)) return false;
    out = dw::NgramState{};
    for (int64_t c : ids) push_recent(out, c, t.max_ngram);
    out.seen = n;
    return true;
}
template <typename Fn>
void for_chunks(size_t n, uint32_t threads, Fn fn, size_t min_items = kParallelMinPositions) {
    const size_t workers = (threads > 1u && n >= min_items)
                               ? std::min<size_t>(threads, (n + kPositionsPerThread - 1u) / kPositionsPerThread)
                               : 1u;
    if (workers == 1u) return fn(size_t(0), n);
    std::vector<std::thread> pool;
    const size_t             step = (n + workers - 1u) / workers;
    for (size_t b = 0; b < n; b += step) pool.emplace_back(fn, b, std::min(n, b + step));
    for (auto& th : pool) th.join();
}
void warm_span(const uint8_t* p, size_t bytes, size_t page) noexcept {
    void* a = const_cast<uint8_t*>(p);
    madvise(a, bytes, MADV_SEQUENTIAL);
    if (madvise(a, bytes, kMadvPopulateRead) != 0) {
        volatile uint8_t sink = 0;
        for (size_t off = 0; off < bytes; off += page) sink = sink + p[off];
    }
    madvise(a, bytes, MADV_RANDOM);
}
struct GatherJob {
    const dw::EngramTables* t = nullptr;
    const uint8_t* table = nullptr;
    const int64_t* ids = nullptr;
    uint32_t li = 0u;
    bool plus_zero = false;
    uint16_t* out = nullptr;
    int64_t id(size_t pos, uint32_t col) const noexcept {
        return ids[pos * size_t(t->layers()) * t->cols() + size_t(li) * t->cols() + col];
    }
};
bool rows_inside(const GatherJob& g, size_t n, std::string* err) {
    const uint64_t rows = g.t->tables[g.li].rows;
    for (size_t pos = 0; pos < n; ++pos) {
        for (uint32_t col = 0; col < g.t->cols(); ++col) {
            const int64_t id = g.id(pos, col);
            if (id < 0 || uint64_t(id) >= rows) {
                return fail(err, "engram gather: row " + std::to_string(id) + " of layer " +
                                     std::to_string(g.t->layer_ids[g.li]) + " is outside its " + std::to_string(rows) +
                                     " rows");
            }
        }
    }
    return true;
}
void gather_range(const GatherJob& g, size_t b, size_t e) noexcept {
    const dw::EngramTables& t = *g.t;
    for (size_t pos = b; pos < e; ++pos) {
        for (uint32_t col = 0; col < t.cols(); ++col) {
            const uint8_t* row = g.table + uint64_t(g.id(pos, col)) * t.row_bytes;
            uint16_t*      dst = g.out + pos * t.width() + size_t(col) * t.head_dim;
            for (uint32_t k = 0; k < t.head_dim / kBlock; ++k) {
                dw::engram_block(row + k * kBlock, row[t.head_dim + k], g.plus_zero, dst + k * kBlock);
            }
        }
    }
}

class Host {
public:
    ~Host() {
        if (base_ != nullptr) munmap(const_cast<uint8_t*>(base_), bytes_);
    }
    bool open(const std::string& tables_path, std::string* err, const std::string& table_path = {}) {
        if (base_ != nullptr) return fail(err, "engram host: already open");
        if (!dw::load_engram_tables(tables_path, t_, err)) return false;
        const size_t      slash = tables_path.rfind('/');
        const std::string dir   = slash == std::string::npos ? std::string(".") : tables_path.substr(0, slash);
        const std::string path  = table_path.empty() ? dir + "/" + t_.table_file : table_path;
        uint64_t need = 0u;
        for (const auto& lt : t_.tables) need = std::max(need, lt.offset + lt.rows * t_.row_bytes);
        const int   fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0 || uint64_t(st.st_size) < need) {
            if (fd >= 0) ::close(fd);
            return fail(err, "engram host: " + path + " is missing or shorter than the layout's " +
                                 std::to_string(need) + " bytes");
        }
        void* p = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return fail(err, "engram host: mmap of " + path + " failed");
        madvise(p, size_t(st.st_size), MADV_RANDOM);
        base_  = static_cast<const uint8_t*>(p);
        bytes_ = size_t(st.st_size);
        return true;
    }
    bool warm(uint32_t threads, std::string* err) const {
        if (base_ == nullptr) return fail(err, "engram warm: the host is not open");
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        const size_t n    = (bytes_ + kWarmChunk - 1u) / kWarmChunk;
        for_chunks(n, std::max(1u, threads), [&](size_t b, size_t e) {
            for (size_t c = b; c < e; ++c) warm_span(base_ + c * kWarmChunk, std::min(kWarmChunk, bytes_ - c * kWarmChunk), page);
        }, 1u);
        return true;
    }
    bool gather(uint32_t li, const int64_t* ids, size_t n, uint32_t world, uint32_t threads, uint16_t* out,
                std::string* err) const {
        if (base_ == nullptr || li >= t_.layers() || world == 0u) {
            return fail(err, "engram gather: the host is not open, the layer index is past the tables, or world is 0");
        }
        const GatherJob job{&t_, base_ + t_.tables[li].offset, ids, li, world > 1u, out};
        if (!rows_inside(job, n, err)) return false;
        for_chunks(n, threads, [&job](size_t b, size_t e) { gather_range(job, b, e); });
        return true;
    }
    const dw::EngramTables& tables() const noexcept { return t_; }

private:
    dw::EngramTables t_;
    const uint8_t*   base_  = nullptr;
    size_t           bytes_ = 0u;
};

}  // namespace frozen_ds

// ------------------------------------------------------------------------------------------------------------------
// Frozen: the Qwen4 form at 85ee644 (banz_qwen4_p3_helpers.hpp section 14, banz_qwen4_runner.cpp PleHostTable).
namespace frozen_q4 {

using banz_qwen4_ple::kEos;
constexpr uint32_t kPleHeads = 16u, kPleHeadDim = 128u, kHidden = 2048u, kMaxBatchHard = 32u;
constexpr uint64_t kPleRowsPerSh = 1250028ULL, kPleShardBase = 4096ULL, kPleShardStrd = 160006144ULL;
constexpr uint64_t kPleOffMult = 0ULL, kPleOffScale = 20480790528ULL, kPleOffOffsets = 20480794624ULL,
                   kPleOffVocs = 20480798720ULL;

bool validate_engram_header(uint64_t file_size, uint64_t shard_base, uint64_t shard_stride, uint64_t rows_per_shard,
                            uint64_t head_dim, uint32_t num_heads, const int64_t* offsets, const int64_t* vocab_sizes,
                            std::string* err = nullptr) {
    auto fail_h = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!offsets || !vocab_sizes || num_heads == 0u) return fail_h("engram header pointers null");
    if (rows_per_shard == 0ULL || head_dim == 0ULL) return fail_h("engram shard geometry zero");
    if (rows_per_shard > std::numeric_limits<uint64_t>::max() / head_dim) return fail_h("engram shard byte-size overflow");
    if (shard_stride < rows_per_shard * head_dim) return fail_h("engram shard_stride smaller than rows_per_shard*head_dim");
    if (file_size < shard_base) return fail_h("engram file truncated before shard base");
    for (uint32_t h = 0u; h < num_heads; ++h) {
        if (vocab_sizes[h] <= 0) return fail_h("engram head " + std::to_string(h) + " has non-positive vocab_size");
        if (offsets[h] < 0) return fail_h("engram head " + std::to_string(h) + " has negative offset");
        const uint64_t off_u = static_cast<uint64_t>(offsets[h]);
        const uint64_t voc_u = static_cast<uint64_t>(vocab_sizes[h]);
        if (off_u > std::numeric_limits<uint64_t>::max() - (voc_u - 1ULL)) {
            return fail_h("engram head " + std::to_string(h) + " row index overflow");
        }
        const uint64_t max_row = off_u + (voc_u - 1ULL);
        const uint64_t shard = max_row / rows_per_shard;
        const uint64_t r_in_sh = max_row % rows_per_shard;
        if (shard > (std::numeric_limits<uint64_t>::max() - shard_base) / shard_stride) {
            return fail_h("engram head " + std::to_string(h) + " shard byte offset overflow");
        }
        const uint64_t sh_off = shard_base + shard * shard_stride;
        const uint64_t r_off = r_in_sh * head_dim;
        if (sh_off > std::numeric_limits<uint64_t>::max() - r_off ||
            sh_off + r_off > std::numeric_limits<uint64_t>::max() - head_dim) {
            return fail_h("engram head " + std::to_string(h) + " row byte end overflow");
        }
        const uint64_t end_off = sh_off + r_off + head_dim;
        if (end_off > file_size) {
            return fail_h("engram head " + std::to_string(h) + " exceeds file size (" + std::to_string(end_off) +
                          " > " + std::to_string(file_size) + ")");
        }
    }
    return true;
}
void compute_engram_ngram_mix(int64_t s0, int64_t s1, int64_t s2, int64_t m0, int64_t m1, int64_t m2,
                              int64_t& out_mix2, int64_t& out_mix3) noexcept {
    const uint64_t p0 = static_cast<uint64_t>(s0) * static_cast<uint64_t>(m0);
    const uint64_t p1 = static_cast<uint64_t>(s1) * static_cast<uint64_t>(m1);
    const uint64_t p2 = static_cast<uint64_t>(s2) * static_cast<uint64_t>(m2);
    out_mix2 = static_cast<int64_t>(p0 ^ p1);
    out_mix3 = static_cast<int64_t>(p0 ^ p1 ^ p2);
}
uint64_t safe_floor_mod_u64(int64_t a, int64_t m) noexcept {
    if (m <= 0) return 0ULL;
    const uint64_t mu = static_cast<uint64_t>(m);
    if (a >= 0) return static_cast<uint64_t>(a) % mu;
    const uint64_t mag = 0ULL - static_cast<uint64_t>(a);
    const uint64_t rem = mag % mu;
    return (rem == 0ULL) ? 0ULL : (mu - rem);
}

// MappedEngramMmap with BANZ_ENGRAM_PREFAULT=0 (the test sets it; the prefault paths are timing only).
class MappedEngramMmap {
public:
    ~MappedEngramMmap() { close(); }
    bool open(const std::string& path, std::string* err = nullptr) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            if (err) *err = "open(" + path + ") failed: " + std::strerror(errno);
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            if (err) *err = "fstat(" + path + ") failed or empty";
            close();
            return false;
        }
        size_ = static_cast<uint64_t>(st.st_size);
        void* mapped = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_SHARED, fd_, 0);
        if (mapped == MAP_FAILED) mapped = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped == MAP_FAILED) {
            if (err) *err = "mmap(" + path + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        base_ = static_cast<const uint8_t*>(mapped);
        (void)::madvise(mapped, static_cast<size_t>(size_), MADV_RANDOM);
        return true;
    }
    void close() noexcept {
        if (base_ && size_ > 0ULL) ::munmap(const_cast<uint8_t*>(base_), static_cast<size_t>(size_));
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        base_ = nullptr;
        size_ = 0ULL;
    }
    const uint8_t* data() const noexcept { return base_; }
    uint64_t size() const noexcept { return size_; }
    const uint8_t* slice(uint64_t off, uint64_t len) const noexcept {
        if (!base_ || off > size_ || len > size_ - off) return nullptr;
        return base_ + off;
    }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0ULL;
};

struct PleHostTable {
    MappedEngramMmap mmap_tbl;
    int64_t mult[3] = {0, 0, 0};
    int64_t offsets[kPleHeads]{};
    int64_t vocab_sizes[kPleHeads]{};
    uint16_t weight_scale_bf16 = 0;
    std::array<uint16_t, 256> scaled_bf16_lut{};

    bool open(const std::string& path, std::string* err, banz_qwen4_ple::ScaleLut make_lut) {
        if (!mmap_tbl.open(path, err)) return false;
        const uint8_t* p_mult = mmap_tbl.slice(kPleOffMult, sizeof(mult));
        const uint8_t* p_sc   = mmap_tbl.slice(kPleOffScale, sizeof(uint16_t));
        const uint8_t* p_off  = mmap_tbl.slice(kPleOffOffsets, sizeof(offsets));
        const uint8_t* p_voc  = mmap_tbl.slice(kPleOffVocs, sizeof(vocab_sizes));
        if (!p_mult || !p_sc || !p_off || !p_voc) {
            mmap_tbl.close();
            if (err) *err = "engram_host_table.bin truncated";
            return false;
        }
        std::memcpy(mult, p_mult, sizeof(mult));
        std::memcpy(&weight_scale_bf16, p_sc, sizeof(uint16_t));
        std::memcpy(offsets, p_off, sizeof(offsets));
        std::memcpy(vocab_sizes, p_voc, sizeof(vocab_sizes));
        if (!validate_engram_header(mmap_tbl.size(), kPleShardBase, kPleShardStrd, kPleRowsPerSh, kPleHeadDim,
                                    kPleHeads, offsets, vocab_sizes, err)) {
            mmap_tbl.close();
            return false;
        }
        scaled_bf16_lut = make_lut(weight_scale_bf16);
        return true;
    }
    static void prefetch_ple_row(const uint8_t* ptr) noexcept {
        __builtin_prefetch(ptr, 0, 3);
        __builtin_prefetch(ptr + 64u, 0, 3);
    }
    void decode_rows(const uint8_t* const* row_ptrs, uint16_t* dst_tok) const noexcept {
        for (uint32_t h = 0u; h < kPleHeads; ++h) {
            uint16_t* dst = dst_tok + size_t(h) * size_t(kPleHeadDim);
            if (row_ptrs[h] != nullptr) {
                for (uint32_t d = 0u; d < kPleHeadDim; ++d) dst[d] = scaled_bf16_lut[row_ptrs[h][d]];
            } else {
                std::memset(dst, 0, size_t(kPleHeadDim) * sizeof(uint16_t));
            }
        }
    }
    const uint8_t* row_of(int64_t mix, uint32_t h) const noexcept {
        const uint64_t row = safe_floor_mod_u64(mix, vocab_sizes[h]) + static_cast<uint64_t>(offsets[h]);
        const uint64_t byte_off = kPleShardBase + (row / kPleRowsPerSh) * kPleShardStrd + (row % kPleRowsPerSh) * kPleHeadDim;
        if (byte_off <= mmap_tbl.size() && uint64_t(kPleHeadDim) <= mmap_tbl.size() - byte_off) {
            return mmap_tbl.data() + byte_off;
        }
        return nullptr;
    }
    void lookup_seq(const int32_t* input_ids, size_t T, int64_t prev_ctx[2], uint16_t* out_bf16,
                    std::vector<std::array<uint64_t, kPleHeads>>* out_rows = nullptr) const {
        if (T == 0u) return;
        const size_t L = 2u + T;
        std::vector<int64_t> hist(L);
        std::vector<size_t>  seg_start(L, 0u);
        hist[0] = prev_ctx[0];
        hist[1] = prev_ctx[1];
        for (size_t t = 0u; t < T; ++t) hist[2u + t] = static_cast<int64_t>(input_ids[t]);
        size_t cur_seg = 0u;
        for (size_t i = 0u; i < L; ++i) {
            seg_start[i] = cur_seg;
            if (hist[i] == kEos) cur_seg = i + 1u;
        }
        if (out_rows) out_rows->resize(T);
        auto run_range = [&](size_t t0, size_t t1) {
            const uint8_t* row_ptrs[kPleHeads];
            for (size_t t = t0; t < t1; ++t) {
                const size_t i = 2u + t;
                const int64_t s0 = hist[i];
                const int64_t s1 = (i >= 1u && (i - seg_start[i]) >= 1u) ? hist[i - 1u] : kEos;
                const int64_t s2 = (i >= 2u && (i - seg_start[i]) >= 2u) ? hist[i - 2u] : kEos;
                int64_t mix2 = 0, mix3 = 0;
                compute_engram_ngram_mix(s0, s1, s2, mult[0], mult[1], mult[2], mix2, mix3);
                for (uint32_t h = 0u; h < kPleHeads; ++h) {
                    const int64_t mix = (h < 8u) ? mix2 : mix3;
                    if (out_rows) (*out_rows)[t][h] = safe_floor_mod_u64(mix, vocab_sizes[h]) + uint64_t(offsets[h]);
                    row_ptrs[h] = row_of(mix, h);
                    if (row_ptrs[h] != nullptr) prefetch_ple_row(row_ptrs[h]);
                }
                decode_rows(row_ptrs, out_bf16 + t * size_t(kHidden));
            }
        };
        if (T >= 512u) {
            constexpr size_t kWorkers = 4u;
            std::thread th[kWorkers - 1u];
            for (size_t w = 1u; w < kWorkers; ++w) th[w - 1u] = std::thread(run_range, (T * w) / kWorkers, (T * (w + 1u)) / kWorkers);
            run_range(0u, T / kWorkers);
            for (auto& x : th) x.join();
        } else {
            run_range(0u, T);
        }
        prev_ctx[0] = hist[L - 2u];
        prev_ctx[1] = hist[L - 1u];
    }
    void lookup_decode_batch(const int32_t* in_toks, uint32_t B, std::array<int64_t, 2>* prev_ctx_table,
                             const uint32_t* slot_ids, uint64_t dummy_slot_mask, uint16_t* out_bf16) const noexcept {
        if (B == 0u || B > kMaxBatchHard) return;
        const uint8_t* ptrs[kMaxBatchHard * kPleHeads];
        for (uint32_t b = 0u; b < B; ++b) {
            const bool is_dum = (b < 64u) && ((dummy_slot_mask & (1ULL << b)) != 0ULL);
            const uint32_t sl = slot_ids ? slot_ids[b] : b;
            const int64_t c0  = is_dum ? kEos : prev_ctx_table[sl][0];
            const int64_t c1  = is_dum ? kEos : prev_ctx_table[sl][1];
            const int64_t s0  = is_dum ? int64_t(0) : int64_t(in_toks[b]);
            const int64_t s1  = (c1 == kEos) ? kEos : c1;
            const int64_t s2  = (c1 == kEos || c0 == kEos) ? kEos : c0;
            int64_t mix2 = 0, mix3 = 0;
            compute_engram_ngram_mix(s0, s1, s2, mult[0], mult[1], mult[2], mix2, mix3);
            for (uint32_t h = 0u; h < kPleHeads; ++h) {
                ptrs[size_t(b) * kPleHeads + h] = row_of((h < 8u) ? mix2 : mix3, h);
                if (ptrs[size_t(b) * kPleHeads + h] != nullptr) prefetch_ple_row(ptrs[size_t(b) * kPleHeads + h]);
            }
            if (!is_dum) {
                prev_ctx_table[sl][0] = c1;
                prev_ctx_table[sl][1] = s0;
            }
        }
        for (uint32_t b = 0u; b < B; ++b) decode_rows(ptrs + size_t(b) * kPleHeads, out_bf16 + size_t(b) * kHidden);
    }
};

}  // namespace frozen_q4

// ------------------------------------------------------------------------------------------------------------------
// Synthetic tables.

uint32_t crc32(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1u) : c >> 1u;
    }
    return c ^ 0xFFFFFFFFu;
}
template <typename T>
void put(std::vector<uint8_t>& b, const T* v, size_t n) {
    const auto* p = reinterpret_cast<const uint8_t*>(v);
    b.insert(b.end(), p, p + n * sizeof(T));
}
bool is_prime(int64_t n) {
    if (n < 2) return false;
    for (int64_t f = 2; f * f <= n; ++f) {
        if (n % f == 0) return false;
    }
    return true;
}
bool write_file(const std::string& path, const std::vector<uint8_t>& b) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    return bool(f);
}

struct DsFiles {
    std::string tables, table, short_table;
};

// Two engram layers (ids 1 and 14), 3 ids, 4 heads, a 1000 id tokenizer onto 900 compressed ids, 264 B rows, a gap
// between the layers' tables; multipliers near the int64 limit so the products use every bit.
DsFiles write_ds(const std::string& dir, std::mt19937_64& rng) {
    const uint32_t layers = 2u, max_ngram = 3u, heads = 4u, vocab = 1000u, cvocab = 900u, cols = 8u;
    const uint32_t head_dim = 256u, row_bytes = 264u;
    const int64_t  pad = 7;
    std::vector<uint8_t> b;
    const char magic[8] = {'B', 'Z', 'E', 'G', '0', '0', '0', '1'};
    const uint32_t h[6] = {1u, layers, max_ngram, heads, vocab, cvocab};
    put(b, magic, 8);
    put(b, h, 6);
    put(b, &pad, 1);
    const uint32_t ids[2] = {1u, 14u};
    put(b, ids, 2);
    std::vector<uint32_t> map(vocab);
    for (auto& m : map) m = uint32_t(rng() % cvocab);
    put(b, map.data(), map.size());
    const int64_t limit = std::numeric_limits<int64_t>::max() / int64_t(cvocab);
    std::vector<int64_t> mult(layers * max_ngram), primes, offsets;
    for (auto& m : mult) m = int64_t(rng() % uint64_t(limit / 2)) * 2 + 1;
    put(b, mult.data(), mult.size());
    int64_t p = 50 + int64_t(rng() % 200);
    std::vector<uint64_t> rows(layers, 0u);
    for (uint32_t l = 0; l < layers; ++l) {
        int64_t sum = 0;
        for (uint32_t j = 0; j < cols; ++j) {
            do ++p; while (!is_prime(p));
            primes.push_back(p);
            offsets.push_back(sum);
            sum += p;
        }
        rows[l] = uint64_t(sum);
    }
    put(b, primes.data(), primes.size());
    put(b, offsets.data(), offsets.size());
    const std::string name = "ds_table.bin";
    const uint32_t lay[3] = {row_bytes, head_dim, uint32_t(name.size())};
    put(b, lay, 3);
    put(b, name.data(), name.size());
    const uint64_t off1 = rows[0] * row_bytes + 1000u;
    const uint64_t lt[4] = {0u, rows[0], off1, rows[1]};
    put(b, lt, 4);
    const uint32_t c = crc32(b.data(), b.size());
    put(b, &c, 1);
    DsFiles f{dir + "/ds_tables.bin", dir + "/" + name, dir + "/ds_table_short.bin"};
    std::vector<uint8_t> table(off1 + rows[1] * row_bytes);
    for (auto& x : table) x = uint8_t(rng());
    write_file(f.tables, b);
    write_file(f.table, table);
    table.pop_back();
    write_file(f.short_table, table);
    return f;
}

// ------------------------------------------------------------------------------------------------------------------
// DeepSeek: hash, state, open, warm and gather against the frozen form.

bool same_state(const dw::NgramState& a, const dw::NgramState& b, uint32_t max_ngram) {
    if (a.seen != b.seen) return false;
    for (uint32_t k = 0; k + 1u < max_ngram; ++k) {
        if (a.recent[k] != b.recent[k]) return false;
    }
    return true;
}

void ds_hash(const dw::EngramTables& t, std::mt19937_64& rng) {
    const size_t per = size_t(t.layers()) * t.cols();
    int refused = 0;
    for (int c = 0; c < 400; ++c) {
        const size_t n = 1u + rng() % 40u;
        std::vector<int64_t> tok(n);
        std::vector<uint8_t> keep(n);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t r = rng() % 100u;
            tok[i]  = r == 0u ? int64_t(1000) : r == 1u ? int64_t(-3) : int64_t(rng() % 1000u);
            keep[i] = rng() % 8u == 0u ? 0u : 1u;
        }
        const uint8_t* kp = c % 3 == 0 ? nullptr : keep.data();
        dw::NgramState sa, sb;
        std::string ea, eb;
        const size_t pre = rng() % 6u;
        const bool pa = frozen_ds::engram_state_at(t, tok.data(), kp, std::min(pre, n), sa, &ea);
        const bool pb = dw::engram_state_at(t, tok.data(), kp, std::min(pre, n), sb, &eb);
        check(pa == pb && ea == eb && same_state(sa, sb, t.max_ngram), "ds state_at case " + std::to_string(c));
        std::vector<int64_t> oa(n * per, -9), ob(n * per, -9);
        const bool step = c % 2 == 0;  // decode form: one position a call
        bool ra = true, rb = true;
        for (size_t i = 0; i < (step ? n : 1u); ++i) {
            const size_t at = step ? i : 0u, cnt = step ? 1u : n;
            ra = frozen_ds::engram_hash(t, sa, tok.data() + at, kp ? kp + at : nullptr, cnt, oa.data() + at * per, &ea);
            rb = dw::engram_hash(t, sb, tok.data() + at, kp ? kp + at : nullptr, cnt, ob.data() + at * per, &eb);
            check(ra == rb && ea == eb && same_state(sa, sb, t.max_ngram), "ds hash case " + std::to_string(c));
            if (!ra) break;
        }
        refused += ra ? 0 : 1;
        check(oa == ob, "ds hash ids case " + std::to_string(c));
    }
    check(refused > 0 && refused < 400, "ds hash: some cases refused, most not");
    std::printf("[info] ds hash: 400 cases, %d refused (token outside the map)\n", refused);
}

void ds_host(const DsFiles& f, std::mt19937_64& rng) {
    std::string ea, eb;
    {   // a missing table, a table cut short by one byte, a second open
        frozen_ds::Host a;
        dw::EngramHost  b;
        const std::string gone = f.table + ".gone";
        check(!a.open(f.tables, &ea, gone) && !b.open(f.tables, &eb, gone) && ea == eb, "ds missing table: " + eb);
        frozen_ds::Host a2;
        dw::EngramHost  b2;
        check(!a2.open(f.tables, &ea, f.short_table) && !b2.open(f.tables, &eb, f.short_table) && ea == eb,
              "ds short table: " + eb);
        check(!a2.warm(4u, &ea) && !b2.warm(4u, &eb) && ea == eb, "ds warm unopened: " + eb);
    }
    frozen_ds::Host a;
    dw::EngramHost  b;
    check(a.open(f.tables, &ea) && b.open(f.tables, &eb), "ds open: " + ea + " / " + eb);
    check(!b.open(f.tables, &eb) && eb == "engram host: already open", "ds second open refused");
    check(a.warm(4u, &ea) && b.warm(4u, &eb) && b.warm(1u, &eb), "ds warm");
    const dw::EngramTables& t = b.tables();
    const size_t cols = t.cols(), per = size_t(t.layers()) * cols;
    const size_t ns[] = {1u, 3u, 24u, 25u, 63u, 64u, 65u, 200u};
    int cases = 0;
    for (size_t n : ns) {
        for (uint32_t li = 0; li < t.layers(); ++li) {
            std::vector<int64_t> ids(n * per);
            for (size_t i = 0; i < ids.size(); ++i) {
                const uint64_t rows = t.tables[(i / cols) % t.layers()].rows, r = rng() % 10u;
                ids[i] = int64_t(r == 0u ? rows - 1u : r == 1u ? 0u : rng() % rows);  // the end of the table
            }
            for (uint32_t world : {1u, 4u}) {
                for (uint32_t threads : {1u, 8u}) {
                    std::vector<uint16_t> oa(n * t.width(), 1u), ob(n * t.width(), 2u);
                    const bool ga = a.gather(li, ids.data(), n, world, threads, oa.data(), &ea);
                    const bool gb = b.gather(li, ids.data(), n, world, threads, ob.data(), &eb);
                    check(ga && gb && oa == ob, "ds gather n " + std::to_string(n) + " li " + std::to_string(li));
                    ++cases;
                }
            }
            for (int64_t bad : {int64_t(t.tables[li].rows), int64_t(-1)}) {  // a miss past the end, a negative row
                std::vector<int64_t> wrong = ids;
                wrong[(n - 1u) * per + li * cols + cols - 1u] = bad;
                std::vector<uint16_t> o(n * t.width());
                const bool ga = a.gather(li, wrong.data(), n, 1u, 8u, o.data(), &ea);
                const bool gb = b.gather(li, wrong.data(), n, 1u, 8u, o.data(), &eb);
                check(!ga && !gb && ea == eb, "ds gather refusal: " + eb);
            }
        }
    }
    std::vector<uint16_t> o(t.width());
    check(!a.gather(9u, nullptr, 1u, 1u, 1u, o.data(), &ea) && !b.gather(9u, nullptr, 1u, 1u, 1u, o.data(), &eb) &&
              ea == eb, "ds gather bad layer: " + eb);
    std::printf("[info] ds gather: %d cases equal, refusals equal\n", cases);
}

// ------------------------------------------------------------------------------------------------------------------
// Qwen4: a sparse file in the real layout (header at 20 GB), rows written only where the heads read.

std::array<uint16_t, 256> test_lut(uint16_t scale) {
    std::array<uint16_t, 256> l{};
    for (uint32_t i = 0; i < 256u; ++i) l[i] = uint16_t(i * 2654435761u ^ scale);
    return l;
}

struct Q4Head {
    int64_t mult[3];
    uint16_t scale;
    int64_t offsets[16];
    int64_t vocs[16];
};

bool write_q4(const std::string& path, const Q4Head& h, uint64_t size, std::mt19937_64& rng, bool rows) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    bool ok = ftruncate(fd, off_t(size)) == 0;
    auto at = [&](uint64_t off, const void* p, size_t n) {
        if (off + n <= size) ok = ok && pwrite(fd, p, n, off_t(off)) == ssize_t(n);
    };
    at(banz_qwen4_ple::kOffMult, h.mult, sizeof(h.mult));
    at(banz_qwen4_ple::kOffScale, &h.scale, 2u);
    at(banz_qwen4_ple::kOffOffsets, h.offsets, sizeof(h.offsets));
    at(banz_qwen4_ple::kOffVocs, h.vocs, sizeof(h.vocs));
    uint8_t row[128];
    for (uint32_t k = 0; rows && k < 16u; ++k) {
        for (int64_t r = h.offsets[k]; r < h.offsets[k] + h.vocs[k]; ++r) {
            for (auto& x : row) x = uint8_t(rng());
            const uint64_t ur = uint64_t(r);
            at(4096u + (ur / 1250028u) * 160006144u + (ur % 1250028u) * 128u, row, 128u);
        }
    }
    ::close(fd);
    return ok;
}

Q4Head q4_head(std::mt19937_64& rng) {
    Q4Head h{};
    for (auto& m : h.mult) m = int64_t(rng());  // any sign: the mixes go negative, floor modulo
    h.scale = uint16_t(rng());
    int64_t p = 300 + int64_t(rng() % 500);
    for (uint32_t k = 0; k < 16u; ++k) {
        do ++p; while (!is_prime(p));
        h.vocs[k]    = p;
        h.offsets[k] = int64_t(k) * 5000;
    }
    h.offsets[5]  = 1250028 - 100;                // a head across the shard 0 / 1 boundary
    h.offsets[15] = 128 * 1250028 - h.vocs[15];   // the last rows of the last shard: the end of the table
    return h;
}

const uint64_t kQ4Size = banz_qwen4_ple::kOffVocs + 4096u;

void q4_open(const std::string& dir, const Q4Head& good, std::mt19937_64& rng) {
    struct Case {
        const char* name;
        uint64_t size;
        int which;  // 0 as is, 1 vocab 0, 2 negative offset, 3 a head past the file, 4 empty
    };
    const Case cases[] = {{"missing", 0u, -1}, {"cut short", banz_qwen4_ple::kOffVocs + 64u, 0},
                          {"empty", 0u, 4},    {"vocab 0", kQ4Size, 1},
                          {"negative offset", kQ4Size, 2}, {"row past the file", kQ4Size, 3}};
    for (const Case& c : cases) {
        const std::string path = dir + "/q4_bad.bin";
        Q4Head h = good;
        if (c.which == 1) h.vocs[3] = 0;
        if (c.which == 2) h.offsets[2] = -5;
        if (c.which == 3) h.offsets[9] = 200 * 1250028;
        ::unlink(path.c_str());
        if (c.which >= 0) write_q4(path, h, c.size, rng, false);
        frozen_q4::PleHostTable a;
        banz_qwen4_ple::PleHostTable b;
        std::string ea, eb;
        const bool oa = a.open(path, &ea, test_lut), ob = b.open(path, &eb, test_lut);
        check(!oa && !ob && ea == eb, std::string("q4 refuses ") + c.name + ": " + ea + " / " + eb);
        ::unlink(path.c_str());
    }
}

void q4_lookups(const std::string& path, std::mt19937_64& rng) {
    frozen_q4::PleHostTable a;
    banz_qwen4_ple::PleHostTable b;
    std::string ea, eb;
    check(a.open(path, &ea, test_lut) && b.open(path, &eb, test_lut), "q4 open: " + ea + " / " + eb);
    check(a.scaled_bf16_lut == b.scaled_bf16_lut && std::memcmp(a.mult, b.mult, sizeof(a.mult)) == 0, "q4 header");
    auto token = [&] { return rng() % 20u == 0u ? int32_t(banz_qwen4_ple::kEos) : int32_t(rng() % 250000u); };
    auto ctx   = [&] { return rng() % 5u == 0u ? banz_qwen4_ple::kEos : int64_t(rng() % 250000u); };
    const size_t Ts[] = {1u, 2u, 3u, 5u, 17u, 64u, 65u, 511u, 512u, 700u, 2000u};
    int seq = 0;
    for (size_t T : Ts) {
        for (int rep = 0; rep < 6; ++rep) {
            std::vector<int32_t> ids(T);
            for (auto& x : ids) x = token();
            int64_t ca[2] = {ctx(), ctx()}, cb[2] = {ca[0], ca[1]};
            std::vector<uint16_t> oa(T * 2048u, 1u), ob(T * 2048u, 2u);
            std::vector<std::array<uint64_t, 16>> ra, rb;
            const bool rows = rep % 2 == 0;
            a.lookup_seq(ids.data(), T, ca, oa.data(), rows ? &ra : nullptr);
            b.lookup_seq(ids.data(), T, cb, ob.data(), rows ? &rb : nullptr);
            check(oa == ob && ca[0] == cb[0] && ca[1] == cb[1] && ra == rb, "q4 lookup_seq T " + std::to_string(T));
            ++seq;
        }
    }
    int batch = 0;
    for (uint32_t B : {0u, 1u, 2u, 7u, 16u, 32u, 33u}) {
        for (int rep = 0; rep < 8; ++rep) {
            std::array<int64_t, 2> ta[32], tb[32];
            for (uint32_t s = 0; s < 32u; ++s) tb[s] = ta[s] = {ctx(), ctx()};
            std::vector<uint32_t> slots(32);
            for (uint32_t s = 0; s < 32u; ++s) slots[s] = s;
            std::shuffle(slots.begin(), slots.end(), rng);
            std::vector<int32_t> toks(std::max(B, 1u));
            for (auto& x : toks) x = token();
            const uint64_t dummy = rep % 2 == 0 ? 0u : rng();
            std::vector<uint16_t> oa(33u * 2048u, 1u), ob(33u * 2048u, 1u);
            const uint32_t* sp = rep % 3 == 0 ? nullptr : slots.data();
            a.lookup_decode_batch(toks.data(), B, ta, sp, dummy, oa.data());
            b.lookup_decode_batch(toks.data(), B, tb, sp, dummy, ob.data());
            bool same = oa == ob;
            for (uint32_t s = 0; s < 32u; ++s) same = same && ta[s] == tb[s];
            check(same, "q4 lookup_decode_batch B " + std::to_string(B));
            ++batch;
        }
    }
    std::printf("[info] q4 lookups: %d prompt and %d decode batch cases equal\n", seq, batch);
}

// The runner self test's form: a table that never opened writes zeros, both forms.
void q4_unopened() {
    frozen_q4::PleHostTable a;
    banz_qwen4_ple::PleHostTable b;
    for (int h = 0; h < 16; ++h) a.vocab_sizes[h] = b.vocab_sizes[h] = 19 + 4 * h, a.offsets[h] = b.offsets[h] = h * 11;
    a.mult[0] = b.mult[0] = 31;
    int32_t toks[4] = {101, 202, 303, 404};
    int64_t ca[2] = {1, 2}, cb[2] = {1, 2};
    std::vector<uint16_t> oa(4u * 2048u, 7u), ob(4u * 2048u, 9u);
    a.lookup_seq(toks, 4u, ca, oa.data());
    b.lookup_seq(toks, 4u, cb, ob.data());
    check(oa == ob && ca[0] == cb[0] && ca[1] == cb[1] && oa[5] == 0u, "q4 unopened table writes zeros");
}

// ------------------------------------------------------------------------------------------------------------------
// The core alone: edges the model forms do not reach.

// Bytes this process holds locked (VmLck).
uint64_t locked_now() {
    std::ifstream in("/proc/self/status");
    std::string   key;
    uint64_t      kib = 0u;
    while (in >> key) {
        if (key == "VmLck:") return in >> kib ? kib * 1024u : 0u;
    }
    return 0u;
}

// HostTableMap::lock: 2 MiB at a time while the free memory minus the reserve holds the next piece; close unlocks.
void table_lock(const std::string& dir) {
    namespace ng = banz::core::ngram;
    constexpr uint64_t kMiB = 1ull << 20u;
    const std::string  path = dir + "/lock_table.bin";
    std::ofstream(path, std::ios::binary) << std::string(size_t(5u * kMiB), 'x');
    rlimit lim{};
    (void)getrlimit(RLIMIT_MEMLOCK, &lim);
    const auto run = [&](uint64_t reserve, std::vector<uint64_t> free, uint64_t want, const char* what) {
        ng::HostTableMap m;
        check(m.lock(reserve, [] { return ~0ull; }) == 0u, "lock: nothing while not open");
        check(m.open(path, 1u) == ng::MapFault::none, "lock: open");
        size_t         i    = 0u;
        const uint64_t was  = locked_now();
        const uint64_t got  = m.lock(reserve, [&] { return free[std::min(i++, free.size() - 1u)]; });
        const uint64_t held = locked_now() - was;
        check(held == got, std::string("lock: the bytes told are the bytes held, ") + what);
        if (lim.rlim_cur >= was + want) check(got == want, std::string("lock: ") + what);
        m.close();
        check(locked_now() == was, "lock: close lets go");
    };
    run(10u * kMiB, {11u * kMiB}, 0u, "no room above the reserve");
    run(10u * kMiB, {9u * kMiB}, 0u, "less free than the reserve");
    run(10u * kMiB, {14u * kMiB, 11u * kMiB}, 2u * kMiB, "stops when the room ends");
    run(0u, {64u * kMiB}, 5u * kMiB, "the whole table");
    ::unlink(path.c_str());
    const uint64_t free = ng::free_memory_bytes();
    check(free > kMiB && free < (1ull << 50u), "free_memory_bytes reads the host");
    bool lock = false;
    for (const char* v : {"mlock", "lock"}) check(ng::hold_mode(v, lock) && lock, "hold_mode locks");
    for (const char* v : {"", "0", "off", "false", "none", "warm", "prewarm", "keeper", "attach"}) {
        check(ng::hold_mode(v, lock) && !lock, std::string("hold_mode warms only: ") + v);
    }
    check(ng::hold_mode(nullptr, lock) && !lock && !ng::hold_mode("lokc", lock) && !lock, "hold_mode: unset, unknown");
}

void core_edges(const DsFiles& f) {
    namespace ng = banz::core::ngram;
    uint64_t end = 0u;
    check(!ng::row_end(ng::RowLayout{0u, 0u, 0u, 0u}, 1u, end), "row_end: no row bytes");
    check(!ng::row_end(ng::RowLayout{~0ull - 10u, 64u, 0u, 0u}, 1u, end), "row_end: overflow past the base");
    check(!ng::row_end(ng::RowLayout{0u, 64u, 2u, ~0ull / 2u}, 8u, end), "row_end: shard offset overflow");
    check(ng::row_end(ng::RowLayout{10u, 8u, 4u, 100u}, 5u, end) && end == 10u + 100u + 16u, "row_end: shard 1 row 1");
    check(ng::floor_mod(std::numeric_limits<int64_t>::min(), 7) == 6u && ng::floor_mod(-7, 7) == 0u &&
              ng::floor_mod(5, 0) == 0u, "floor_mod edges");
    const ng::NgramRule self{3u, 1u, -1, 5, true}, other{3u, 1u, -1, 5, false};
    const int64_t w[3] = {-1, 8, 9};
    uint64_t tok[3];
    ng::ngram_ids(self, w, 2u, tok);
    check(tok[0] == 5u && tok[1] == 5u && tok[2] == 5u, "ngram_ids: own stop fills all");
    ng::ngram_ids(other, w, 1u, tok);
    check(tok[0] == uint64_t(-1) && tok[1] == 8u && tok[2] == 5u, "ngram_ids: missing id fills");
    std::vector<std::atomic<int>> seen(1000);
    ng::for_chunks(1000u, 7u, [&](size_t b, size_t e) { for (size_t i = b; i < e; ++i) seen[i]++; }, 64u);
    check(std::all_of(seen.begin(), seen.end(), [](const std::atomic<int>& s) { return s.load() == 1; }),
          "for_chunks: each item once");
    ng::HostTableMap m;
    check(m.open(f.table + ".gone", 1u) == ng::MapFault::missing, "map: missing file");
    check(m.open(f.short_table, ~0ull) == ng::MapFault::short_file, "map: file shorter than asked");
    check(!m.warm(2u), "map: warm refused before open");
    check(m.open(f.table, 1u) == ng::MapFault::none && m.open(f.table, 1u) == ng::MapFault::already_open, "map: open");
    m.start_warm(2u);
    m.wait_warm();
    check(m.warm_done(), "map: background warm done");
    const ng::RowLayout l{0u, 264u, 0u, 0u};
    const uint64_t last = m.size() / 264u - 1u;
    check(ng::row_ptr(m, l, last) == m.data() + last * 264u && ng::row_ptr(m, l, last + 1u) == nullptr,
          "row_ptr: last row in, one past out");
    m.close();
    check(!m.is_open() && ng::row_ptr(m, l, 0u) == nullptr && !m.warm_done(), "map: closed");
}

// ------------------------------------------------------------------------------------------------------------------
// Host time, informational (a small table that sits in cache: compute and walk, not DRAM misses).

template <typename Fn>
double best_us(int reps, Fn fn) {
    double best = 1e30;
    for (int r = 0; r < 5; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) fn();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        best = std::min(best, us / reps);
    }
    return best;
}

void bench(const DsFiles& f, const std::string& q4) {
    frozen_q4::PleHostTable qa;
    banz_qwen4_ple::PleHostTable qb;
    std::string e;
    if (!qa.open(q4, &e, test_lut) || !qb.open(q4, &e, test_lut)) return;
    int32_t toks[16];
    for (int i = 0; i < 16; ++i) toks[i] = 1000 + 37 * i;
    std::array<int64_t, 2> ctx[32]{};
    std::vector<uint16_t> out(4096u * 2048u);
    const double da = best_us(2000, [&] { qa.lookup_decode_batch(toks, 16u, ctx, nullptr, 0u, out.data()); });
    const double db = best_us(2000, [&] { qb.lookup_decode_batch(toks, 16u, ctx, nullptr, 0u, out.data()); });
    std::vector<int32_t> ids(4096);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = int32_t(i * 7919u % 250000u);
    int64_t c2[2] = {1, 2};
    const double sa = best_us(20, [&] { qa.lookup_seq(ids.data(), 4096u, c2, out.data()); });
    const double sb = best_us(20, [&] { qb.lookup_seq(ids.data(), 4096u, c2, out.data()); });
    frozen_ds::Host da2;
    dw::EngramHost db2;
    if (!da2.open(f.tables, &e) || !db2.open(f.tables, &e)) return;
    const dw::EngramTables& t = db2.tables();
    std::vector<int64_t> dids(16u * t.layers() * t.cols());
    for (size_t i = 0; i < dids.size(); ++i) dids[i] = int64_t(i * 31u % t.tables[0].rows);
    std::vector<uint16_t> dout(16u * t.width());
    const double ga = best_us(2000, [&] { da2.gather(0u, dids.data(), 16u, 4u, 1u, dout.data(), &e); });
    const double gb = best_us(2000, [&] { db2.gather(0u, dids.data(), 16u, 4u, 1u, dout.data(), &e); });
    std::printf("[info] host us (frozen -> shared): q4 decode B16 %.2f -> %.2f, q4 prompt T4096 %.1f -> %.1f, "
                "ds gather 16 pos %.2f -> %.2f\n", da, db, sa, sb, ga, gb);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "test_scratch/core_ngram_table";
    if (std::system(("mkdir -p '" + dir + "'").c_str()) != 0) {
        std::fprintf(stderr, "cannot make %s\n", dir.c_str());
        return 2;
    }
    setenv("BANZ_ENGRAM_PREFAULT", "0", 1);
    std::mt19937_64 rng(20261224u);
    const DsFiles ds = write_ds(dir, rng);
    dw::EngramTables t;
    std::string err;
    check(dw::load_engram_tables(ds.tables, t, &err), "ds tables load: " + err);
    ds_hash(t, rng);
    ds_host(ds, rng);
    const Q4Head h = q4_head(rng);
    const std::string q4 = dir + "/q4_table.bin";
    check(write_q4(q4, h, kQ4Size, rng, true), "q4 sparse table written");
    q4_open(dir, h, rng);
    q4_lookups(q4, rng);
    q4_unopened();
    core_edges(ds);
    table_lock(dir);
    bench(ds, q4);
    ::unlink(q4.c_str());
    std::printf("core_ngram_table: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
