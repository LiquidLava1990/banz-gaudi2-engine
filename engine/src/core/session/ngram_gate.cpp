// SPDX-License-Identifier: Apache-2.0
// Model-agnostic host-side n-gram hash table loader and gather (banz/core/session/ngram_gate.hpp).
#include "banz/core/session/ngram_gate.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <unordered_set>

namespace banz::core::ngram_gate {
namespace {

namespace ng = banz::core::ngram;

constexpr uint32_t kBlock                = 32u;
constexpr float    kFp8Max               = 448.0f;
constexpr float    kInvFp8Max            = static_cast<float>(1.0 / 448.0);
constexpr float    kAmaxFloor            = 1e-4f;
constexpr size_t   kParallelMinPositions = 64u;

bool fail(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
}

std::string tag_of(const char* label) {
    return label != nullptr ? std::string(label) : std::string("ngram");
}

uint32_t crc32(const uint8_t* p, size_t n) noexcept {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1u) : c >> 1u;
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8u);
    return c ^ 0xFFFFFFFFu;
}

class Reader {
public:
    Reader(const std::vector<uint8_t>& b, size_t end) : b_(b), end_(end) {}
    template <typename T>
    bool get(T* dst, size_t count) {
        const size_t bytes = count * sizeof(T);
        if (count > end_ / sizeof(T) || pos_ + bytes > end_) return false;
        std::memcpy(dst, b_.data() + pos_, bytes);
        pos_ += bytes;
        return true;
    }
    bool at_end() const noexcept { return pos_ == end_; }

private:
    const std::vector<uint8_t>& b_;
    size_t                      end_ = 0u, pos_ = 0u;
};

bool is_prime(int64_t n) noexcept {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (int64_t f = 3; f * f <= n; f += 2) {
        if (n % f == 0) return false;
    }
    return true;
}

bool read_header(Reader& r, const TableFormat& fmt, HashTables& t, uint32_t& vocab, std::string* err) {
    const std::string tag = tag_of(fmt.label);
    char              magic[8];
    uint32_t          h[6];
    if (fmt.magic == nullptr || !r.get(magic, 8) || std::memcmp(magic, fmt.magic, 8) != 0 || !r.get(h, 6) ||
        !r.get(&t.pad, 1)) {
        return fail(err, tag + " tables: bad header magic (expected " + std::string(fmt.magic ? fmt.magic : "") + ")");
    }
    if (h[0] != fmt.version) {
        return fail(err, tag + " tables: version " + std::to_string(h[0]) + ", want " + std::to_string(fmt.version));
    }
    t.max_ngram        = h[2];
    t.heads            = h[3];
    vocab              = h[4];
    t.compressed_vocab = h[5];
    const bool ok = h[1] >= 1u && h[1] <= 64u && t.max_ngram >= 2u && t.max_ngram <= kMaxNgram && t.heads >= 1u &&
                    t.heads <= 64u && vocab >= 1u && t.compressed_vocab >= 1u && t.pad >= 0 &&
                    t.pad < int64_t(t.compressed_vocab);
    if (!ok) {
        return fail(err, tag + " tables: header out of range (layers 1..64, max_ngram 2..8, heads 1..64, pad)");
    }
    t.layer_ids.resize(h[1]);
    return true;
}

bool read_arrays(Reader& r, const TableFormat& fmt, HashTables& t, uint32_t vocab, std::string* err) {
    const size_t layers = t.layer_ids.size(), per_layer = t.cols();
    t.token_map.resize(vocab);
    t.multipliers.resize(layers * t.max_ngram);
    t.primes.resize(layers * per_layer);
    t.offsets.resize(layers * per_layer);
    const bool ok = r.get(t.layer_ids.data(), layers) && r.get(t.token_map.data(), vocab) &&
                    r.get(t.multipliers.data(), t.multipliers.size()) && r.get(t.primes.data(), t.primes.size()) &&
                    r.get(t.offsets.data(), t.offsets.size());
    return ok || fail(err, tag_of(fmt.label) + " tables: the file ends inside the hash tables");
}

bool read_layout(Reader& r, const TableFormat& fmt, HashTables& t, std::string* err) {
    const std::string tag = tag_of(fmt.label);
    uint32_t          h[3];
    if (!r.get(h, 3) || h[2] == 0u || h[2] > 4096u) return fail(err, tag + " tables: bad host table layout header");
    t.row_bytes = h[0];
    t.head_dim  = h[1];
    t.table_file.resize(h[2]);
    t.tables.resize(t.layer_ids.size());
    if (!r.get(t.table_file.data(), h[2])) return fail(err, tag + " tables: the file ends inside the table name");
    for (size_t l = 0; l < t.tables.size(); ++l) {
        uint64_t v[2];
        if (!r.get(v, 2)) return fail(err, tag + " tables: the file ends inside the table layout");
        t.tables[l] = LayerTable{t.layer_ids[l], v[0], v[1]};
    }
    if (t.table_file.find('/') != std::string::npos) return fail(err, tag + " tables: the table name has a '/'");
    const bool rows_ok = t.head_dim > 0u && t.head_dim % kBlock == 0u && t.row_bytes == t.head_dim + t.head_dim / kBlock;
    return rows_ok || fail(err, tag + " tables: a row must be head_dim E4M3 codes then head_dim / 32 E8M0 scales");
}

bool check_tables(const TableFormat& fmt, const HashTables& t, std::string* err) {
    const std::string tag   = tag_of(fmt.label);
    const auto        limit = std::numeric_limits<int64_t>::max() / int64_t(t.compressed_vocab);
    for (int64_t m : t.multipliers) {
        if (m <= 0 || m % 2 == 0 || m > limit) {
            return fail(err, tag + " tables: a multiplier is not odd or overflows");
        }
    }
    std::unordered_set<int64_t> seen;
    for (uint32_t l = 0; l < t.layers(); ++l) {
        int64_t sum = 0;
        for (uint32_t j = 0; j < t.cols(); ++j) {
            const int64_t p = t.primes[l * t.cols() + j];
            if (!is_prime(p) || !seen.insert(p).second || t.offsets[l * t.cols() + j] != sum) {
                return fail(err, tag + " tables: layer " + std::to_string(t.layer_ids[l]) + " bucket " +
                                     std::to_string(j) + " prime or offset is wrong");
            }
            sum += p;
        }
        if (uint64_t(sum) != t.tables[l].rows) {
            return fail(err, tag + " tables: layer rows differ from the primes");
        }
    }
    const bool ids_ok = std::all_of(t.token_map.begin(), t.token_map.end(),
                                    [&](uint32_t c) { return c < t.compressed_vocab; });
    return ids_ok || fail(err, tag + " tables: a compressed id is outside the compressed vocab");
}

bool read_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

float f32_of(uint32_t bits) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint32_t bits_of(float f) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

float bf16_value(uint16_t b) noexcept { return f32_of(uint32_t(b) << 16u); }

float round_e4m3(float x) noexcept {
    const float a = std::fabs(x);
    if (a < 0x1p-6f) return std::copysign((a + 16384.0f) - 16384.0f, x);
    uint32_t b = bits_of(a);
    b += 0x7FFFFu + ((b >> 20u) & 1u);
    return std::copysign(f32_of(b & 0xFFF00000u), x);
}

float pow2_ceil(float r) noexcept {
    const uint32_t b = bits_of(r), e = (b >> 23u) & 0xFFu;
    if (e == 0xFFu) return 1.0f;
    return f32_of((e + ((b & 0x7FFFFFu) != 0u ? 1u : 0u)) << 23u);
}

void requant_block(uint16_t* io, bool nan, float amax) noexcept {
    const float s   = pow2_ceil(nan ? std::numeric_limits<float>::quiet_NaN() : std::max(amax, kAmaxFloor) * kInvFp8Max);
    const float inv = 1.0f / s;
    for (uint32_t i = 0; i < kBlock; ++i) {
        io[i] = float_to_bf16(round_e4m3(std::clamp(bf16_value(io[i]) * inv, -kFp8Max, kFp8Max)) * s);
    }
}

const std::array<float, 256>& e4m3_table() {
    static const auto t = [] {
        std::array<float, 256> v{};
        for (uint32_t c = 0; c < 256u; ++c) v[c] = e4m3_value(static_cast<uint8_t>(c));
        return v;
    }();
    return t;
}

int64_t compressed_id(const HashTables& t, int64_t dead_token, int64_t token, bool keep) noexcept {
    if (token < 0 || uint64_t(token) >= t.token_map.size()) return std::numeric_limits<int64_t>::min();
    return keep ? int64_t(t.token_map[size_t(token)]) : dead_token;
}

void push_recent(NgramState& s, int64_t c, uint32_t max_ngram) noexcept {
    for (uint32_t k = max_ngram - 2u; k > 0u; --k) s.recent[k] = s.recent[k - 1u];
    s.recent[0] = c;
    ++s.seen;
}

void hash_one(const HashTables& t, int64_t dead_token, const NgramState& s, int64_t c, int64_t* out) noexcept {
    const ng::NgramRule            rule{t.max_ngram, t.heads, dead_token, t.pad, true};
    std::array<int64_t, kMaxNgram> window{};
    std::array<uint64_t, kMaxNgram> tok{};
    window[0] = c;
    for (uint32_t k = 1; k < t.max_ngram; ++k) window[k] = s.recent[k - 1u];
    ng::ngram_ids(rule, window.data(), s.seen, tok.data());
    for (uint32_t l = 0; l < t.layers(); ++l) {
        const ng::NgramLayer layer{t.multipliers.data() + size_t(l) * t.max_ngram,
                                   t.primes.data() + size_t(l) * t.cols(), t.offsets.data() + size_t(l) * t.cols()};
        ng::ngram_rows(rule, layer, tok.data(), out + size_t(l) * t.cols());
    }
}

bool map_tokens(const HashTables& t, const TableFormat& fmt, const int64_t* tokens, const uint8_t* keep, size_t n,
                std::vector<int64_t>& out, std::string* err) {
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = compressed_id(t, fmt.dead_token, tokens[i], keep == nullptr || keep[i] != 0u);
        if (out[i] == std::numeric_limits<int64_t>::min()) {
            return fail(err, tag_of(fmt.label) + " hash: token " + std::to_string(tokens[i]) + " at " +
                                 std::to_string(i) + " is outside the tokenizer's " +
                                 std::to_string(t.token_map.size()) + " ids");
        }
    }
    return true;
}

struct GatherJob {
    const HashTables* t         = nullptr;
    const int64_t*    ids       = nullptr;
    uint32_t          li        = 0u;
    bool              plus_zero = false;
    uint16_t*         out       = nullptr;

    int64_t id(size_t pos, uint32_t col) const noexcept {
        return ids[pos * size_t(t->layers()) * t->cols() + size_t(li) * t->cols() + col];
    }
};

bool rows_inside(const GatherJob& g, size_t n, const char* label, std::string* err) {
    const uint64_t rows = g.t->tables[g.li].rows;
    const uint32_t cols = g.t->cols();
    for (size_t pos = 0; pos < n; ++pos) {
        for (uint32_t col = 0; col < cols; ++col) {
            const int64_t id = g.id(pos, col);
            if (id < 0 || uint64_t(id) >= rows) {
                return fail(err, tag_of(label) + " gather: row " + std::to_string(id) + " of layer " +
                                     std::to_string(g.t->layer_ids[g.li]) + " is outside its " + std::to_string(rows) +
                                     " rows");
            }
        }
    }
    return true;
}

void gather_range(const GatherJob& g, const ng::HostTableMap& map, size_t b, size_t e) noexcept {
    const HashTables&   t      = *g.t;
    const size_t        stride = size_t(t.layers()) * t.cols();
    const ng::RowLayout layout{t.tables[g.li].offset, t.row_bytes, 0u, 0u};
    ng::walk_rows(map, layout, g.ids + b * stride + size_t(g.li) * t.cols(), stride, t.cols(), e - b,
                  [&](const uint8_t* row, size_t pos, uint32_t col) {
                      uint16_t* dst = g.out + (b + pos) * t.width() + size_t(col) * t.head_dim;
                      for (uint32_t k = 0; row != nullptr && k < t.head_dim / kBlock; ++k) {
                          decode_e4m3_block(row + k * kBlock, row[t.head_dim + k], g.plus_zero, dst + k * kBlock);
                      }
                  });
}

}  // namespace

int HashTables::layer_index(uint32_t layer_id) const noexcept {
    const auto it = std::find(layer_ids.begin(), layer_ids.end(), layer_id);
    return it == layer_ids.end() ? -1 : static_cast<int>(it - layer_ids.begin());
}

bool load_hash_tables(const std::string& path, const TableFormat& fmt, HashTables& out, std::string* err) {
    const std::string tag = tag_of(fmt.label);
    out = HashTables{};
    std::vector<uint8_t> b;
    if (!read_bytes(path, b) || b.size() < 48u) return fail(err, tag + " tables: cannot read " + path);
    uint32_t want = 0, vocab = 0;
    std::memcpy(&want, b.data() + b.size() - 4u, 4);
    if (crc32(b.data(), b.size() - 4u) != want) return fail(err, tag + " tables: crc mismatch in " + path);
    Reader     r(b, b.size() - 4u);
    HashTables t;
    if (!read_header(r, fmt, t, vocab, err) || !read_arrays(r, fmt, t, vocab, err) || !read_layout(r, fmt, t, err)) {
        return false;
    }
    if (!r.at_end()) return fail(err, tag + " tables: trailing bytes before the crc in " + path);
    if (!check_tables(fmt, t, err)) return false;
    out = std::move(t);
    return true;
}

bool hash_tokens(const HashTables& t, const TableFormat& fmt, NgramState& state, const int64_t* tokens,
                 const uint8_t* keep, size_t n, int64_t* out, std::string* err) {
    if (n == 1u) {
        const int64_t cid = compressed_id(t, fmt.dead_token, tokens[0], keep == nullptr || keep[0] != 0u);
        if (cid == std::numeric_limits<int64_t>::min()) {
            return fail(err, tag_of(fmt.label) + " hash: token " + std::to_string(tokens[0]) +
                                 " at 0 is outside the tokenizer's " + std::to_string(t.token_map.size()) + " ids");
        }
        hash_one(t, fmt.dead_token, state, cid, out);
        push_recent(state, cid, t.max_ngram);
        return true;
    }
    std::vector<int64_t> ids;
    if (!map_tokens(t, fmt, tokens, keep, n, ids, err)) return false;
    const size_t per_pos = size_t(t.layers()) * t.cols();
    for (size_t i = 0; i < n; ++i) {
        hash_one(t, fmt.dead_token, state, ids[i], out + i * per_pos);
        push_recent(state, ids[i], t.max_ngram);
    }
    return true;
}

bool state_at(const HashTables& t, const TableFormat& fmt, const int64_t* tokens, const uint8_t* keep, size_t n,
              NgramState& out, std::string* err) {
    const size_t         back  = std::min<size_t>(n, t.max_ngram - 1u);
    const size_t         first = n - back;
    std::vector<int64_t> ids;
    if (!map_tokens(t, fmt, tokens + first, keep == nullptr ? nullptr : keep + first, back, ids, err)) return false;
    out = NgramState{};
    for (int64_t c : ids) push_recent(out, c, t.max_ngram);
    out.seen = n;
    return true;
}

bool HostLookup::open(const std::string& tables_path, const TableFormat& fmt, std::string* err,
                      const std::string& table_path) {
    const std::string tag = tag_of(fmt.label);
    if (map_.is_open()) return fail(err, tag + " host: already open");
    if (!load_hash_tables(tables_path, fmt, t_, err)) return false;
    const size_t      slash = tables_path.rfind('/');
    const std::string dir   = slash == std::string::npos ? std::string(".") : tables_path.substr(0, slash);
    const std::string path  = table_path.empty() ? dir + "/" + t_.table_file : table_path;
    uint64_t          need  = 0u;
    for (const auto& lt : t_.tables) need = std::max(need, lt.offset + lt.rows * t_.row_bytes);
    const ng::MapFault f = map_.open(path, need);
    if (f == ng::MapFault::map_failed) return fail(err, tag + " host: mmap of " + path + " failed");
    if (f != ng::MapFault::none) {
        return fail(err, tag + " host: " + path + " is missing or shorter than the layout's " + std::to_string(need) +
                             " bytes");
    }
    return true;
}

bool HostLookup::warm(uint32_t threads, const char* label, std::string* err) const {
    return map_.warm(threads) || fail(err, tag_of(label) + " warm: the host is not open");
}

bool HostLookup::gather(uint32_t li, const int64_t* ids, size_t n, uint32_t world, uint32_t threads, uint16_t* out,
                        const char* label, std::string* err) const {
    if (!map_.is_open() || li >= t_.layers() || world == 0u) {
        return fail(err, tag_of(label) + " gather: the host is not open, the layer index is past the tables, or world is 0");
    }
    const GatherJob job{&t_, ids, li, world > 1u, out};
    if (!rows_inside(job, n, label, err)) return false;
    if (n == 0u) return true;
    ng::for_chunks(n, threads, [&](size_t b, size_t e) { gather_range(job, map_, b, e); }, kParallelMinPositions);
    return true;
}

void decode_e4m3_block(const uint8_t* codes, uint8_t e8m0, bool plus_zero, uint16_t* out) noexcept {
    struct Bf16Lut {
        uint16_t tbl[2][256][256];
        Bf16Lut() noexcept {
            const auto& lut = e4m3_table();
            for (uint32_t e = 0u; e < 256u; ++e) {
                const float scale = e8m0_value(static_cast<uint8_t>(e));
                for (uint32_t c = 0u; c < 256u; ++c) {
                    const uint16_t b0 = float_to_bf16(lut[c] * scale);
                    tbl[0][e][c]      = b0;
                    tbl[1][e][c]      = (b0 == 0x8000u) ? 0u : b0;
                }
            }
        }
    };
    static const Bf16Lut  kBf16Lut{};
    const uint16_t* const row     = kBf16Lut.tbl[plus_zero ? 1 : 0][e8m0];
    uint16_t              max_abs = 0u;
    for (uint32_t i = 0; i < kBlock; ++i) {
        const uint16_t b  = row[codes[i]];
        out[i]            = b;
        const uint16_t ab = static_cast<uint16_t>(b & 0x7FFFu);
        if (ab > max_abs) max_abs = ab;
    }
    if (max_abs >= 0x38D2u && max_abs < 0x7F80u) return;
    float amax = 0.0f;
    bool  nan  = false;
    for (uint32_t i = 0; i < kBlock; ++i) {
        const float m = std::fabs(bf16_value(out[i]));
        nan           = nan || (m != m);
        if (m > amax) amax = m;
    }
    if (!nan && amax >= kAmaxFloor && amax <= std::numeric_limits<float>::max()) return;
    requant_block(out, nan, amax);
}

float e4m3_value(uint8_t code) noexcept {
    const uint32_t e = (code >> 3u) & 0xFu, m = code & 7u;
    if (e == 15u && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    const float mag = e == 0u ? std::ldexp(float(m), -9) : std::ldexp(float(8u + m), int(e) - 10);
    return (code & 0x80u) ? -mag : mag;
}

float e8m0_value(uint8_t code) noexcept {
    if (code == 255u) return std::numeric_limits<float>::quiet_NaN();
    const uint32_t bits = code == 0u ? 0x00400000u : uint32_t(code) << 23u;
    float          f    = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t float_to_bf16(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    b += 0x7FFFu + ((b >> 16u) & 1u);
    return static_cast<uint16_t>(b >> 16u);
}

}  // namespace banz::core::ngram_gate
