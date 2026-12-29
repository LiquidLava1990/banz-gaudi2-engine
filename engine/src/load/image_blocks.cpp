// Block production and hashing (banz/load/image_blocks.hpp).
#include "banz/load/image_blocks.hpp"

#include "banz/bnzw_loader.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace banz::load {
namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "image blocks: " + why;
    return false;
}

bool sizes_fit(const Block& b, std::string* err) {
    const auto bad = [&](const char* why) { return fail(err, "block " + b.name + ": " + why); };
    uint64_t   in = 0u;
    for (const Source& s : b.srcs) in += s.bytes;
    switch (b.op) {
        case Op::Copy:
            return in == b.bytes || bad("the sources are not the block's length");
        case Op::Interleave:
            if (b.srcs.size() != 2u || b.rows == 0u) return bad("an interleave takes two sources and rows");
            return (b.srcs[0].bytes == static_cast<uint64_t>(b.rows) * b.w0 && b.srcs[1].bytes == static_cast<uint64_t>(b.rows) * b.w1 &&
                    b.bytes == in) || bad("the row widths do not fit the sources");
        case Op::Transpose16:
            return (b.srcs.size() == 1u && b.srcs[0].bytes == static_cast<uint64_t>(b.rows) * b.w0 * 2u && b.bytes == in) ||
                   bad("the table is not rows x cols of 2 byte values");
        case Op::Widen16:
            return (b.srcs.size() == 1u && b.srcs[0].bytes == static_cast<uint64_t>(b.w0) * 2u && b.bytes == in * 2u) ||
                   bad("the vector is not w0 values of 2 bytes widened to 4");
        case Op::SplitCols:
            return (b.srcs.size() == 1u && b.w1 != 0u && b.rows != 0u && b.srcs[0].bytes == static_cast<uint64_t>(b.rows) * b.w0 &&
                    b.w0 % b.w1 == 0u && b.bytes == in) || bad("the row does not cut into equal column parts");
        case Op::Computed:
            return bad("a computed block has no pack bytes to produce it from");
    }
    return false;
}

const uint8_t* source_bytes(const PackBytes& files, const Block& b, const Source& s, std::string* err) {
    const uint8_t* p = files.at(s.file, s.offset, s.bytes);
    if (p == nullptr) {
        fail(err, "block " + b.name + ": the source range " + std::to_string(s.offset) + " to " + std::to_string(s.offset + s.bytes) +
                      " of file " + std::to_string(s.file) + " lies outside the mapped pack: the file is short or damaged; recopy the pack");
    }
    return p;
}

// Rows [r0, r1) of an Interleave block; `a` and `c` point at row r0 of the two sources, `out` at its output row.
void interleave_rows(const Block& b, const uint8_t* a, const uint8_t* c, uint32_t r0, uint32_t r1, uint8_t* out) {
    const size_t row = static_cast<size_t>(b.w0) + b.w1;
    for (uint32_t r = 0; r < r1 - r0; ++r) {
        std::memcpy(out + r * row, a + static_cast<size_t>(r) * b.w0, b.w0);
        std::memcpy(out + r * row + b.w0, c + static_cast<size_t>(r) * b.w1, b.w1);
    }
}

void interleave(const Block& b, const uint8_t* a, const uint8_t* c, uint8_t* out) { interleave_rows(b, a, c, 0u, b.rows, out); }

// In 32 x 32 tiles, so the column writes of a large table stay in cache (the same bytes as the plain double loop).
void transpose16(const Block& b, const uint8_t* in, uint8_t* out) {
    constexpr uint32_t kTile = 32u;
    const auto*        s     = reinterpret_cast<const uint16_t*>(in);
    auto*              d     = reinterpret_cast<uint16_t*>(out);
    for (uint32_t r0 = 0; r0 < b.rows; r0 += kTile) {
        const uint32_t r1 = std::min(b.rows, r0 + kTile);
        for (uint32_t c0 = 0; c0 < b.w0; c0 += kTile) {
            const uint32_t c1 = std::min(b.w0, c0 + kTile);
            for (uint32_t r = r0; r < r1; ++r) {
                for (uint32_t c = c0; c < c1; ++c) d[static_cast<size_t>(c) * b.rows + r] = s[static_cast<size_t>(r) * b.w0 + c];
            }
        }
    }
}

void widen16(const Block& b, const uint8_t* in, uint8_t* out) {
    const auto* s = reinterpret_cast<const uint16_t*>(in);
    auto*       d = reinterpret_cast<uint32_t*>(out);
    for (uint32_t i = 0; i < b.w0; ++i) d[i] = static_cast<uint32_t>(s[i]) << 16u;
}

void split_cols(const Block& b, const uint8_t* in, uint8_t* out) {
    const size_t part = b.w0 / b.w1;
    for (uint32_t p = 0; p < b.w1; ++p) {
        for (uint32_t r = 0; r < b.rows; ++r) {
            std::memcpy(out + (static_cast<size_t>(p) * b.rows + r) * part, in + static_cast<size_t>(r) * b.w0 + p * part, part);
        }
    }
}

// Copies the sources back to back: the first source straight to `out`, the rest after it.
bool copy_sources(const PackBytes& files, const Block& b, uint8_t* out, std::string* err) {
    uint64_t at = 0u;
    for (const Source& s : b.srcs) {
        const uint8_t* p = source_bytes(files, b, s, err);
        if (p == nullptr) return false;
        std::memcpy(out + at, p, s.bytes);
        at += s.bytes;
    }
    return true;
}

uint32_t crc_of(const uint8_t* p, uint64_t n) {
    constexpr uint64_t kParallelAt = 64ull << 20;
    return n >= kParallelAt ? ge::bnzw_crc32_parallel(0u, p, static_cast<size_t>(n))
                            : ge::bnzw_crc32_update(0u, p, static_cast<size_t>(n));
}

// CRC32 of the Copy sources back to back, read where they lie.
bool copy_crc(const PackFiles& files, const Block& b, uint32_t& crc, std::string* err) {
    crc = 0u;
    for (size_t i = 0; i < b.srcs.size(); ++i) {
        const uint8_t* p = source_bytes(files, b, b.srcs[i], err);
        if (p == nullptr) return false;
        const uint32_t one = crc_of(p, b.srcs[i].bytes);
        crc                = i == 0u ? one : ge::bnzw_crc32_combine(crc, one, b.srcs[i].bytes);
    }
    return true;
}

} // namespace

#ifdef __linux__
namespace {
int64_t mtime_ns_of(const struct stat& st) { return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000ll + st.st_mtim.tv_nsec; }
} // namespace
#endif

PackFiles::~PackFiles() {
#ifdef __linux__
    for (const Mapping& m : maps_) {
        if (m.base != nullptr) ::munmap(const_cast<uint8_t*>(m.base), m.size);
    }
#endif
}

bool PackFiles::open(const ImagePlan& plan, std::string* err) {
#ifdef __linux__
    std::vector<uint64_t> needed(plan.files.size(), 0u); // the highest byte of each file the plan reads
    for (const Block& b : plan.blocks) {
        for (const Source& s : b.srcs) {
            if (s.file < needed.size()) needed[s.file] = std::max(needed[s.file], s.offset + s.bytes);
        }
    }
    for (size_t i = 0; i < plan.files.size(); ++i) {
        const std::string& path = plan.files[i];
        const int          fd   = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st {};
        if (fd < 0 || ::fstat(fd, &st) != 0) {
            if (fd >= 0) ::close(fd);
            return fail(err, "cannot open pack file " + path);
        }
        if (static_cast<uint64_t>(st.st_size) < needed[i]) {
            ::close(fd);
            return fail(err, "pack file " + path + " is " + std::to_string(st.st_size) + " bytes but the plan reads up to byte " +
                                 std::to_string(needed[i]) + ": the file is short or damaged; recopy the pack");
        }
        void* base = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) return fail(err, "cannot map pack file " + path);
        maps_.push_back({static_cast<const uint8_t*>(base), static_cast<uint64_t>(st.st_size), mtime_ns_of(st), path});
    }
    return true;
#else
    (void)plan;
    return fail(err, "pack files are mapped on Linux only");
#endif
}

bool PackFiles::unchanged(std::string* err) const {
#ifdef __linux__
    for (const Mapping& m : maps_) {
        struct stat st {};
        if (::stat(m.path.c_str(), &st) != 0) return fail(err, "pack file " + m.path + " is gone since it was mapped");
        if (static_cast<uint64_t>(st.st_size) != m.size || mtime_ns_of(st) != m.mtime_ns) {
            return fail(err, "pack file " + m.path + " changed since it was mapped (" + std::to_string(m.size) + " bytes then, " +
                                 std::to_string(st.st_size) + " now); nothing was read from it");
        }
    }
#endif
    (void)err;
    return true;
}

const uint8_t* PackFiles::at(uint32_t file, uint64_t offset, uint64_t bytes) const noexcept {
    if (file >= maps_.size()) return nullptr;
    const Mapping& m = maps_[file];
    return (offset <= m.size && bytes <= m.size - offset) ? m.base + offset : nullptr;
}

bool produce_block(const PackBytes& files, const Block& b, uint8_t* out, std::string* err) {
    if (!sizes_fit(b, err)) return false;
    if (b.op == Op::Copy) return copy_sources(files, b, out, err);
    const uint8_t* a = source_bytes(files, b, b.srcs[0], err);
    const uint8_t* c = b.srcs.size() > 1u && a != nullptr ? source_bytes(files, b, b.srcs[1], err) : a;
    if (a == nullptr || c == nullptr) return false;
    switch (b.op) {
        case Op::Interleave:  interleave(b, a, c, out); break;
        case Op::Transpose16: transpose16(b, a, out); break;
        case Op::Widen16:     widen16(b, a, out); break;
        default:              split_cols(b, a, out); break;
    }
    return true;
}

bool produce_interleave_rows(const PackBytes& files, const Block& b, uint32_t row0, uint32_t row1, uint8_t* out,
                             std::string* err) {
    if (b.op != Op::Interleave) return fail(err, "block " + b.name + " is not an interleave");
    if (!sizes_fit(b, err)) return false;
    if (row0 > row1 || row1 > b.rows) return fail(err, "block " + b.name + ": rows " + std::to_string(row0) + " to " + std::to_string(row1) + " are outside it");
    const Source sa{b.srcs[0].file, b.srcs[0].offset + static_cast<uint64_t>(row0) * b.w0, static_cast<uint64_t>(row1 - row0) * b.w0};
    const Source sc{b.srcs[1].file, b.srcs[1].offset + static_cast<uint64_t>(row0) * b.w1, static_cast<uint64_t>(row1 - row0) * b.w1};
    const uint8_t* a = source_bytes(files, b, sa, err);
    const uint8_t* c = a != nullptr ? source_bytes(files, b, sc, err) : nullptr;
    if (c == nullptr) return false;
    interleave_rows(b, a, c, row0, row1, out);
    return true;
}

bool abs_max16(const PackFiles& files, const Block& b, uint32_t threads, uint16_t& bits, std::string* err) {
    if (b.srcs.empty()) return fail(err, "block " + b.name + " has no source to scan");
    const auto* v = reinterpret_cast<const uint16_t*>(source_bytes(files, b, b.srcs[0], err));
    if (v == nullptr) return false;
    const uint64_t        n     = b.srcs[0].bytes / 2u;
    const uint32_t        parts = std::max(1u, threads);
    std::vector<uint16_t> best(parts, 0u);
    const auto            scan = [&](uint32_t t) {
        uint16_t       top = 0u;
        const uint64_t end = n * (t + 1u) / parts;
        for (uint64_t i = n * t / parts; i < end; ++i) {
            const uint16_t mag = v[i] & 0x7FFFu;
            if (mag < 0x7F80u && mag > top) top = mag;
        }
        best[t] = top;
    };
    std::vector<std::thread> pool;
    for (uint32_t t = 1u; t < parts; ++t) pool.emplace_back(scan, t);
    scan(0u);
    for (std::thread& th : pool) th.join();
    bits = *std::max_element(best.begin(), best.end());
    return true;
}

std::array<uint8_t, 65536> fp8_table(float scale, ToFp8 to_fp8) {
    std::array<uint8_t, 65536> t{};
    const float                inv = 1.0f / scale;
    for (uint32_t b = 0u; b < t.size(); ++b) t[b] = to_fp8(widen_bf16(static_cast<uint16_t>(b)) * inv);
    return t;
}

bool map16_range(const PackBytes& files, const Block& b, const uint8_t* table, uint64_t from, uint64_t bytes, uint8_t* out,
                 std::string* err) {
    if (b.srcs.empty() || b.srcs[0].bytes != b.bytes * 2u) {
        return fail(err, "block " + b.name + ": its source is not one 16 bit value per byte");
    }
    const Source   part{b.srcs[0].file, b.srcs[0].offset + from * 2u, bytes * 2u};
    const uint8_t* p = source_bytes(files, b, part, err);
    if (p == nullptr) return false;
    const auto* v = reinterpret_cast<const uint16_t*>(p);
    for (uint64_t i = 0u; i < bytes; ++i) out[i] = table[v[i]];
    return true;
}

bool block_crc(const PackFiles& files, const Block& b, uint32_t& crc, std::string* err) {
    if (b.op == Op::Copy) return sizes_fit(b, err) && copy_crc(files, b, crc, err);
    std::vector<uint8_t> buf(static_cast<size_t>(b.bytes));
    if (!produce_block(files, b, buf.data(), err)) return false;
    crc = ge::bnzw_crc32_update(0u, buf.data(), buf.size());
    return true;
}

bool hash_image(const ImagePlan& plan, const PackFiles& files, uint32_t threads, ImageHashes& out, std::string* err) {
    out = ImageHashes{};
    if (!files.unchanged(err)) return false;
    out.crc.assign(plan.blocks.size(), 0u);
    out.known.assign(plan.blocks.size(), 0u);
    std::atomic<uint64_t> bytes{0u};
    std::atomic<uint32_t> mismatches{0u};
    std::atomic<bool>     ok{true};
    std::vector<std::string> errs(std::max(1u, threads));
    const auto work = [&](uint32_t t) {
        for (size_t i = t; i < plan.blocks.size() && ok.load(); i += std::max(1u, threads)) {
            const Block& b = plan.blocks[i];
            if (b.op == Op::Computed) continue;
            if (!block_crc(files, b, out.crc[i], &errs[t])) {
                ok.store(false);
                return;
            }
            out.known[i] = 1u;
            bytes += b.bytes;
            if (b.has_crc && b.crc != out.crc[i]) ++mismatches;
        }
    };
    std::vector<std::thread> pool;
    for (uint32_t t = 1; t < std::max(1u, threads); ++t) pool.emplace_back(work, t);
    work(0u);
    for (std::thread& th : pool) th.join();
    out.hashed_bytes   = bytes.load();
    out.toc_mismatches = mismatches.load();
    if (ok.load()) return true;
    for (const std::string& e : errs) {
        if (!e.empty()) return fail(err, e);
    }
    return fail(err, "hashing stopped");
}

} // namespace banz::load
