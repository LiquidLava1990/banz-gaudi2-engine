// SPDX-License-Identifier: Apache-2.0
// A block draft sidecar (a "spine" drafter), any model: the switch that turns it on, the folder of its rank packs, the
// check of its manifest and rank file before any DMA, the HBM it frees when it replaces the built-in drafter, and the
// stage plan of one verify step. Host logic only, standard library only.
//
//   BANZ_CORE_DSPINE2      only the literal "1" turns it on; unset, empty, "0" or any other text: off, nothing here runs
//   BANZ_CORE_DSPINE2_DIR  the folder of dspine2_manifest.json and rank{r}.dspine2.bnzw
//
// A rank file is .bnzw v2 as the sidecar packers in tools/ write it: a 64 byte little endian header (magic "BNZW0001",
// version 2, 256 B alignment, then rank, world, tensor count, TOC and payload places), an 8 byte extension (TOC CRC-32,
// reserved), a compact JSON TOC, then the 256 B aligned payload. The manifest adds a SHA-256 a rank file. Routed experts
// stay in their native packed 4 bit form (I8 or U8 values, F8_E8M0 scales); an expert stored as FP8, BF16, F16 or F32 is
// an expanded pack and is refused, as is a rank whose tensor bytes pass the card budget (2,130,000,000 B).
// Freed HBM: the manifest's replaces_card_bytes (the built-in drafter's bytes a card) minus this rank's tensor bytes; the
// built-in drafter's tensors must be left out of the main pack (skip_builtin_draft), two drafters never load together.
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#define BANZ_SIDECAR_MMAP 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#define BANZ_SIDECAR_MMAP 0
#endif

namespace banz::core::drafts::sidecar {

inline constexpr char kSwitch[]       = "BANZ_CORE_DSPINE2";
inline constexpr char kDirSwitch[]    = "BANZ_CORE_DSPINE2_DIR";
inline constexpr char kManifestName[] = "dspine2_manifest.json";
inline constexpr char kRankSuffix[]   = ".dspine2.bnzw";
inline constexpr char kMagic[]        = "BNZW0001";
inline constexpr uint32_t kVersion    = 2u;
inline constexpr uint32_t kAlign      = 256u;
inline constexpr uint64_t kHeaderBytes = 64u;
inline constexpr uint64_t kExtBytes    = 8u;
inline constexpr uint64_t kCardBudgetBytes = 2'130'000'000ull;  // tensor bytes a card, the whole rank file's payload
inline constexpr uint64_t kMaxManifestBytes = 16ull << 20;
inline constexpr uint32_t kStages        = 3u;
inline constexpr uint32_t kChainCapacity = 16u;   // rows of one direct chain (direct_chain::capacity)
inline constexpr uint32_t kMaxVerifyRows = 144u;  // rows of all chats in one verify step (kMaxSpecTreeBatchRows)

// ------------------------------------------------------------------------------------------------ switch and settings

// Only the literal "1" opts in.
inline bool switch_on(const char* value) noexcept { return value != nullptr && value[0] == '1' && value[1] == '\0'; }

struct DSpine2Config {
    bool        enabled = false;
    std::string dir;                                        // BANZ_CORE_DSPINE2_DIR
    uint32_t    num_stages  = kStages;
    uint32_t    block_size  = 8u;                           // inputs a chat: the anchor, then masks
    uint32_t    gamma       = 8u;                           // drafts a step, y0 .. y(gamma - 1)
    uint32_t    verify_rows = 9u;                           // rows a chat the target checks: [anchor, y0 .. y(gamma - 1)]
    bool        zero_draft_kv = true;                       // draft rows write no target KV until accepted
    std::array<bool, kStages> hop_stages{false, true, true};  // stages with a bridge hop after attention, before experts
    uint64_t    card_budget_bytes  = kCardBudgetBytes;
    bool        verify_sha256      = true;
    bool        require_net_saving = true;                  // refuse a sidecar that frees nothing (or would load beside)
    std::string builtin_prefix     = "mtp.";                // the built-in drafter's tensors in the main pack
    // Scratch geometry a chat (stage plan): hidden width, window rows and layers, spine width, key union, readout list.
    uint32_t hidden = 5120u, window = 128u, window_layers = 3u, spine_dim = 512u, sparse_topk = 768u, pass1_topk = 1024u;

    static DSpine2Config from(const char* on, const char* dir) {
        DSpine2Config c;
        c.enabled = switch_on(on);
        c.dir     = c.enabled && dir != nullptr ? dir : "";
        return c;
    }
    static DSpine2Config from_env() { return from(std::getenv(kSwitch), std::getenv(kDirSwitch)); }
};

// The rank file of `rank` inside the folder.
inline std::string rank_file_name(uint32_t rank) { return "rank" + std::to_string(rank) + kRankSuffix; }
inline std::string rank_file(const DSpine2Config& cfg, uint32_t rank) {
    return (std::filesystem::path(cfg.dir) / rank_file_name(rank)).string();
}

// Drafts a step: gamma when on, else the built-in block drafter's `block_size - 1`.
inline uint32_t most_drafts(const DSpine2Config& cfg, uint32_t block_size) noexcept {
    if (cfg.enabled) return cfg.gamma;
    return block_size > 0u ? block_size - 1u : 0u;
}

// Why the settings cannot run, else empty (always empty when off).
inline std::string geometry_refusal(const DSpine2Config& cfg) {
    if (!cfg.enabled) return "";
    const std::string on = std::string(kSwitch) + "=1";
    if (cfg.num_stages != kStages) return on + ": " + std::to_string(cfg.num_stages) + " stages, the plan has 3";
    if (cfg.block_size == 0u || cfg.gamma == 0u || cfg.gamma > cfg.block_size) {
        return on + ": gamma " + std::to_string(cfg.gamma) + " for a block of " + std::to_string(cfg.block_size);
    }
    if (cfg.verify_rows != cfg.gamma + 1u || cfg.verify_rows > kChainCapacity) {
        return on + ": verify rows " + std::to_string(cfg.verify_rows) + " are not gamma + 1 within one chain of " +
               std::to_string(kChainCapacity);
    }
    if (!cfg.zero_draft_kv) return on + ": draft rows must not write target KV before the accept";
    return "";
}

// Why a compile with this switch cannot start, else empty (always empty when off): the folder must hold the manifest.
inline std::string config_refusal(const DSpine2Config& cfg, uint32_t world) {
    if (!cfg.enabled) return "";
    if (const std::string why = geometry_refusal(cfg); !why.empty()) return why;
    if (cfg.dir.empty()) return std::string(kSwitch) + "=1 needs " + kDirSwitch + " (the folder of " + kManifestName + ")";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(std::filesystem::path(cfg.dir) / kManifestName, ec)) {
        return std::string(kDirSwitch) + "=" + cfg.dir + " holds no " + kManifestName + ": pack the sidecar first";
    }
    if (world == 0u) return std::string(kSwitch) + "=1 at a world of 0 cards";
    return "";
}

// Leaves the built-in drafter's tensors out of the main pack (any filter with a `prefixes` list). Off: no change.
template <class Filter>
void skip_builtin_draft(const DSpine2Config& cfg, Filter& skip) {
    if (cfg.enabled && !cfg.builtin_prefix.empty()) skip.prefixes.push_back(cfg.builtin_prefix);
}

// ------------------------------------------------------------------------------------------------ checksums

inline constexpr std::array<uint32_t, 256> kCrcTable = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) != 0u ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        t[i] = c;
    }
    return t;
}();

// IEEE CRC-32 (zlib.crc32), chained through `crc`.
inline uint32_t crc32(std::span<const uint8_t> data, uint32_t crc = 0u) noexcept {
    crc = ~crc;
    for (const uint8_t b : data) crc = kCrcTable[(crc ^ b) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

class Sha256 {
public:
    void update(std::span<const uint8_t> data) noexcept {
        total_ += data.size();
        for (const uint8_t b : data) {
            buf_[used_++] = b;
            if (used_ < 64u) continue;
            block();
            used_ = 0u;
        }
    }
    std::array<uint8_t, 32> finish() noexcept {
        const uint64_t bits = total_ * 8u;
        const uint8_t  one  = 0x80u, zero = 0u;
        update({&one, 1u});
        while (used_ != 56u) update({&zero, 1u});
        std::array<uint8_t, 8> len{};
        for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        update(len);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 32; ++i) out[i] = static_cast<uint8_t>(h_[i / 4] >> (24 - 8 * (i % 4)));
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }
    void block() noexcept {
        static constexpr std::array<uint32_t, 64> k{
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
            0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
            0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
            0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
            0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
            0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
            0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        std::array<uint32_t, 64> w{};
        for (int i = 0; i < 16; ++i) {
            w[i] = uint32_t(buf_[4 * i]) << 24 | uint32_t(buf_[4 * i + 1]) << 16 | uint32_t(buf_[4 * i + 2]) << 8 | buf_[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::array<uint32_t, 8> v = h_;
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = v[7] + (rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
            const uint32_t t2 = (rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            v = {t1 + t2, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
        }
        for (int i = 0; i < 8; ++i) h_[i] += v[i];
    }

    std::array<uint32_t, 8> h_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<uint8_t, 64> buf_{};
    size_t                  used_  = 0u;
    uint64_t                total_ = 0u;
};

inline std::string sha256_hex(std::span<const uint8_t> data) {
    Sha256 s;
    s.update(data);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    for (const uint8_t b : s.finish()) out += {kHex[b >> 4], kHex[b & 15u]};
    return out;
}

// ------------------------------------------------------------------------------------------------ JSON (manifest, TOC)

struct Json {
    enum class Kind : uint8_t { null, boolean, number, string, array, object };
    Kind                     kind = Kind::null;
    std::string              text;   // a string's value, a number's text, "true" or "false"
    std::vector<std::string> keys;   // an object's keys, in order
    std::vector<Json>        items;  // an array's items or an object's values

    const Json* get(std::string_view key) const noexcept {
        for (size_t i = 0u; kind == Kind::object && i < keys.size(); ++i)
            if (keys[i] == key) return &items[i];
        return nullptr;
    }
    bool u64(uint64_t& out) const noexcept {
        if (kind != Kind::number || text.empty()) return false;
        const auto r = std::from_chars(text.data(), text.data() + text.size(), out, 10);
        return r.ec == std::errc{} && r.ptr == text.data() + text.size();
    }
    bool is_string() const noexcept { return kind == Kind::string; }
};

// Strict enough for packer output: objects, arrays, strings (\uXXXX outside ASCII reads as '?'), numbers, literals.
class JsonReader {
public:
    explicit JsonReader(std::string_view s) : s_(s) {}
    std::optional<Json> read() {
        Json v;
        if (!value(v, 0)) return std::nullopt;
        ws();
        return i_ == s_.size() ? std::optional<Json>(std::move(v)) : std::nullopt;
    }

private:
    static constexpr int kMaxDepth = 32;
    static bool num_char(char c) noexcept { return (c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E'; }
    void ws() noexcept {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    bool eat(char c) noexcept {
        ws();
        if (i_ >= s_.size() || s_[i_] != c) return false;
        ++i_;
        return true;
    }
    bool value(Json& v, int depth) {
        ws();
        if (depth > kMaxDepth || i_ >= s_.size()) return false;
        const char c = s_[i_];
        if (c == '{') return object(v, depth);
        if (c == '[') return array(v, depth);
        if (c == '"') {
            v.kind = Json::Kind::string;
            return string(v.text);
        }
        if (c == '-' || (c >= '0' && c <= '9')) return number(v);
        return literal(v);
    }
    bool object(Json& v, int depth) {
        v.kind = Json::Kind::object;
        ++i_;
        if (eat('}')) return true;
        do {
            std::string key;
            Json        item;
            ws();
            if (i_ >= s_.size() || s_[i_] != '"' || !string(key) || !eat(':') || !value(item, depth + 1)) return false;
            v.keys.push_back(std::move(key));
            v.items.push_back(std::move(item));
        } while (eat(','));
        return eat('}');
    }
    bool array(Json& v, int depth) {
        v.kind = Json::Kind::array;
        ++i_;
        if (eat(']')) return true;
        do {
            Json item;
            if (!value(item, depth + 1)) return false;
            v.items.push_back(std::move(item));
        } while (eat(','));
        return eat(']');
    }
    bool string(std::string& out) {  // at the opening quote
        for (++i_; i_ < s_.size(); ++i_) {
            const char c = s_[i_];
            if (c == '"') {
                ++i_;
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20u) return false;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (++i_ >= s_.size() || !escape(out)) return false;
        }
        return false;
    }
    bool escape(std::string& out) {
        static constexpr std::string_view from = "\"\\/bfnrt", to = "\"\\/\b\f\n\r\t";
        const char c = s_[i_];
        if (c == 'u') return unicode(out);
        const size_t at = from.find(c);
        if (at == std::string_view::npos) return false;
        out.push_back(to[at]);
        return true;
    }
    bool unicode(std::string& out) {
        unsigned v = 0u;
        if (i_ + 4u >= s_.size()) return false;
        const auto r = std::from_chars(s_.data() + i_ + 1u, s_.data() + i_ + 5u, v, 16);
        if (r.ec != std::errc{} || r.ptr != s_.data() + i_ + 5u) return false;
        out.push_back(v < 0x80u ? static_cast<char>(v) : '?');
        i_ += 4u;
        return true;
    }
    bool number(Json& v) {
        const size_t b = i_;
        while (i_ < s_.size() && num_char(s_[i_])) ++i_;
        v.kind = Json::Kind::number;
        v.text = std::string(s_.substr(b, i_ - b));
        return i_ > b;
    }
    bool literal(Json& v) {
        for (const std::string_view w : {"true", "false", "null"}) {
            if (s_.substr(i_, w.size()) != w) continue;
            i_ += w.size();
            v.kind = w == "null" ? Json::Kind::null : Json::Kind::boolean;
            v.text = std::string(w);
            return true;
        }
        return false;
    }

    std::string_view s_;
    size_t           i_ = 0u;
};

// ------------------------------------------------------------------------------------------------ rank file

namespace detail {

inline bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "block draft sidecar: " + why;
    return false;
}
inline uint32_t le32(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
inline uint64_t le64(const uint8_t* p) noexcept { return uint64_t(le32(p)) | uint64_t(le32(p + 4)) << 32; }
// [off, off + n) inside [0, size), by subtraction (no wrap).
inline bool within(uint64_t off, uint64_t n, uint64_t size) noexcept { return off <= size && n <= size - off; }
inline uint64_t align256(uint64_t n) noexcept { return (n + (kAlign - 1u)) / kAlign * kAlign; }

}  // namespace detail

// A whole file, read only: mapped where the platform maps, else read into memory.
class MappedFile {
public:
    MappedFile() = default;
    MappedFile(const MappedFile&)            = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() { close(); }

    bool open(const std::string& path, std::string* err) {
        close();
#if BANZ_SIDECAR_MMAP
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return detail::fail(err, "cannot open " + path);
        struct stat st {};
        const bool sized = ::fstat(fd, &st) == 0 && st.st_size > 0;
        void*      map   = sized ? ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        ::close(fd);
        if (map == MAP_FAILED) return detail::fail(err, "cannot map " + path + " (empty or unreadable)");
        map_  = map;
        size_ = size_t(st.st_size);
        return true;
#else
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) return detail::fail(err, "cannot open " + path);
        const std::streamoff n = in.tellg();
        if (n <= 0) return detail::fail(err, path + " is empty or unreadable");
        copy_.resize(size_t(n));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(copy_.data()), n)) return detail::fail(err, "short read of " + path);
        return true;
#endif
    }
    std::span<const uint8_t> bytes() const noexcept {
#if BANZ_SIDECAR_MMAP
        return {static_cast<const uint8_t*>(map_), size_};
#else
        return copy_;
#endif
    }

private:
    void close() noexcept {
#if BANZ_SIDECAR_MMAP
        if (map_ != nullptr) ::munmap(map_, size_);
        map_  = nullptr;
        size_ = 0u;
#else
        copy_.clear();
#endif
    }
#if BANZ_SIDECAR_MMAP
    void*  map_  = nullptr;
    size_t size_ = 0u;
#else
    std::vector<uint8_t> copy_;
#endif
};

struct BnzwHeader {
    uint32_t version = 0u, flags = 0u, rank = 0u, world = 0u, align = 0u, count = 0u;
    uint64_t toc_offset = 0u, toc_bytes = 0u, data_offset = 0u, data_bytes = 0u;
    uint32_t toc_crc32 = 0u;  // the v2 extension
};

// The header of a whole rank file, every place checked against the file's size.
inline bool read_header(std::span<const uint8_t> file, BnzwHeader& h, std::string* err) {
    const uint64_t size = file.size();
    if (size < kHeaderBytes + kExtBytes) return detail::fail(err, "shorter than a .bnzw v2 header");
    if (std::memcmp(file.data(), kMagic, 8u) != 0) return detail::fail(err, "magic is not BNZW0001");
    const uint8_t* p = file.data() + 8;
    h = {detail::le32(p), detail::le32(p + 4), detail::le32(p + 8), detail::le32(p + 12), detail::le32(p + 16),
         detail::le32(p + 20), detail::le64(p + 24), detail::le64(p + 32), detail::le64(p + 40), detail::le64(p + 48),
         detail::le32(file.data() + kHeaderBytes)};
    if (h.version != kVersion || h.align != kAlign) {
        return detail::fail(err, "version " + std::to_string(h.version) + " align " + std::to_string(h.align) + ", want 2 and 256");
    }
    if (h.toc_offset < kHeaderBytes + kExtBytes || !detail::within(h.toc_offset, h.toc_bytes, size) || h.toc_bytes == 0u) {
        return detail::fail(err, "the TOC lies outside the file");
    }
    if (h.data_offset % kAlign != 0u || h.data_offset < h.toc_offset + h.toc_bytes || !detail::within(h.data_offset, h.data_bytes, size)) {
        return detail::fail(err, "the payload is unaligned, overlaps the TOC or runs past the end of the file");
    }
    return true;
}

struct TocTensor {
    std::string name, dtype;
    uint64_t    offset = 0u, nbytes = 0u;  // offset from the payload start
};

inline bool toc_entry(const Json& j, TocTensor& t) {
    const Json *name = j.get("name"), *dtype = j.get("dtype"), *off = j.get("offset"), *nb = j.get("nbytes");
    if (name == nullptr || dtype == nullptr || off == nullptr || nb == nullptr) return false;
    if (!name->is_string() || !dtype->is_string() || name->text.empty() || !off->u64(t.offset) || !nb->u64(t.nbytes)) return false;
    t.name  = name->text;
    t.dtype = dtype->text;
    return true;
}

// Every TOC tensor: named once, 256 B aligned, in payload order without overlap, inside the payload.
inline bool read_toc(std::span<const uint8_t> file, const BnzwHeader& h, std::vector<TocTensor>& out, std::string* err) {
    const std::string_view text(reinterpret_cast<const char*>(file.data() + h.toc_offset), size_t(h.toc_bytes));
    const auto             toc  = JsonReader(text).read();
    const Json*            list = toc ? toc->get("tensors") : nullptr;
    if (list == nullptr || list->kind != Json::Kind::array) return detail::fail(err, "the TOC is not JSON with a tensors list");
    if (list->items.size() != h.count) return detail::fail(err, "the header lists " + std::to_string(h.count) + " tensors, the TOC another number");
    out.assign(list->items.size(), {});
    std::unordered_set<std::string> names;
    for (size_t i = 0u; i < out.size(); ++i) {
        if (!toc_entry(list->items[i], out[i])) return detail::fail(err, "TOC entry " + std::to_string(i) + " lacks name, dtype, offset or nbytes");
        if (!names.insert(out[i].name).second) return detail::fail(err, "tensor " + out[i].name + " is in the TOC twice");
    }
    std::vector<const TocTensor*> order;
    for (const auto& t : out) order.push_back(&t);
    std::sort(order.begin(), order.end(), [](const auto* a, const auto* b) { return a->offset < b->offset; });
    uint64_t end = 0u;
    for (const TocTensor* t : order) {
        if (t->offset % kAlign != 0u || t->offset < end || !detail::within(t->offset, t->nbytes, h.data_bytes)) {
            return detail::fail(err, "tensor " + t->name + " is unaligned, overlaps another or ends past the payload");
        }
        end = t->offset + t->nbytes;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ manifest

struct RankEntry {
    uint32_t    rank = 0u;
    std::string file, sha256;
    uint64_t    file_bytes = 0u, data_bytes = 0u, tensor_count = 0u;
    uint32_t    toc_crc32 = 0u;
};

struct SidecarManifest {
    uint32_t               world_size = 0u;
    uint64_t               replaces_card_bytes    = 0u;  // the built-in drafter's tensor bytes a card
    uint64_t               replaces_aligned_bytes = 0u;  // the same in 256 B slots; 0 when the manifest has none
    std::vector<RankEntry> ranks;

    const RankEntry* rank_entry(uint32_t rank) const noexcept {
        for (const auto& r : ranks)
            if (r.rank == rank) return &r;
        return nullptr;
    }
};

namespace detail {

// A CRC-32 as a JSON number, or as hexadecimal text with or without 0x.
inline bool crc_field(const Json* j, uint32_t& out) {
    uint64_t v = 0u;
    if (j != nullptr && j->u64(v) && v <= UINT32_MAX) {
        out = uint32_t(v);
        return true;
    }
    if (j == nullptr || !j->is_string()) return false;
    std::string_view s = j->text;
    if (s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) s.remove_prefix(2);
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out, 16);
    return !s.empty() && r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

inline bool sha_text(const std::string& s) {
    return s.size() == 64u && std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

inline bool rank_entry(const Json& j, RankEntry& r) {
    uint64_t    rank = 0u;
    const Json *file = j.get("file"), *sha = j.get("sha256"), *n = j.get("rank");
    if (n == nullptr || !n->u64(rank) || rank > UINT32_MAX || file == nullptr || !file->is_string()) return false;
    if (sha == nullptr || !sha->is_string() || !sha_text(sha->text)) return false;
    const Json *fb = j.get("file_bytes"), *db = j.get("data_bytes"), *tc = j.get("tensor_count");
    if (fb == nullptr || db == nullptr || tc == nullptr || !fb->u64(r.file_bytes) || !db->u64(r.data_bytes) || !tc->u64(r.tensor_count)) return false;
    r.rank   = uint32_t(rank);
    r.file   = file->text;
    r.sha256 = sha->text;
    return crc_field(j.get("toc_crc32"), r.toc_crc32);
}

inline std::string format_refusal(const Json& m) {
    uint64_t    version = 0u, align = 0u;
    const Json *format = m.get("format"), *magic = m.get("magic"), *v = m.get("version"), *a = m.get("align_bytes");
    if (format == nullptr || format->text != "bnzw" || magic == nullptr || magic->text != kMagic) return "format is not bnzw with magic BNZW0001";
    if (v == nullptr || !v->u64(version) || version != kVersion || a == nullptr || !a->u64(align) || align != kAlign) {
        return "version or align_bytes is not 2 and 256";
    }
    return "";
}

// Geometry keys the manifest may carry must equal the settings.
inline std::string geometry_mismatch(const Json& m, const DSpine2Config& cfg) {
    const std::pair<const char*, uint64_t> want[] = {
        {"block_size", cfg.block_size}, {"gamma", cfg.gamma}, {"verify_num_draft_tokens", cfg.verify_rows}, {"num_stages", cfg.num_stages}};
    for (const auto& [key, value] : want) {
        uint64_t got = 0u;
        const Json* j = m.get(key);
        if (j != nullptr && (!j->u64(got) || got != value)) return std::string(key) + " is not " + std::to_string(value);
    }
    const Json* z = m.get("zero_draft_kv");
    if (z != nullptr && z->text != (cfg.zero_draft_kv ? "true" : "false")) return "zero_draft_kv differs from the settings";
    return "";
}

inline std::string ranks_refusal(const Json* list, SidecarManifest& out) {
    if (list == nullptr || list->kind != Json::Kind::array || list->items.size() != out.world_size) return "ranks do not list world_size files";
    for (const Json& j : list->items) {
        RankEntry r;
        if (!rank_entry(j, r)) return "a ranks entry lacks rank, file, sha256, sizes or toc_crc32";
        if (r.rank >= out.world_size || out.rank_entry(r.rank) != nullptr) return "rank " + std::to_string(r.rank) + " is outside the world or twice";
        if (r.file != rank_file_name(r.rank)) return "rank " + std::to_string(r.rank) + " names " + r.file + ", want " + rank_file_name(r.rank);
        out.ranks.push_back(std::move(r));
    }
    return "";
}

}  // namespace detail

inline bool parse_manifest(std::string_view text, const DSpine2Config& cfg, SidecarManifest& out, std::string* err) {
    out          = SidecarManifest{};
    const auto m = JsonReader(text).read();
    if (!m || m->kind != Json::Kind::object) return detail::fail(err, std::string(kManifestName) + " is not a JSON object");
    if (const std::string why = detail::format_refusal(*m); !why.empty()) return detail::fail(err, why);
    if (const std::string why = detail::geometry_mismatch(*m, cfg); !why.empty()) return detail::fail(err, why);
    uint64_t world = 0u;
    if (m->get("world_size") == nullptr || !m->get("world_size")->u64(world) || world == 0u || world > 64u) {
        return detail::fail(err, "world_size is not 1 to 64");
    }
    out.world_size = uint32_t(world);
    const Json* rep = m->get("replaces_card_bytes");
    if (rep != nullptr && !rep->u64(out.replaces_card_bytes)) return detail::fail(err, "replaces_card_bytes is not a byte count");
    if (rep == nullptr && cfg.require_net_saving) return detail::fail(err, "replaces_card_bytes is missing: the freed HBM cannot be proven");
    const Json* aligned = m->get("replaces_aligned_bytes");
    if (aligned != nullptr && !aligned->u64(out.replaces_aligned_bytes)) return detail::fail(err, "replaces_aligned_bytes is not a byte count");
    if (const std::string why = detail::ranks_refusal(m->get("ranks"), out); !why.empty()) return detail::fail(err, why);
    return true;
}

// ------------------------------------------------------------------------------------------------ budget and freed HBM

struct PackSummary {
    uint64_t tensors = 0u, card_bytes = 0u, aligned_bytes = 0u;  // all tensors of the rank
    uint64_t expert_tensors = 0u, expert_bytes = 0u;             // routed experts, native packed 4 bit
};

// A routed expert tensor: "<..>.experts.<id>.<..>", never the shared experts.
inline bool routed_expert(std::string_view name) noexcept {
    return name.find(".experts.") != std::string_view::npos && name.find("shared_experts") == std::string_view::npos;
}
inline bool native_expert_dtype(std::string_view dtype) noexcept { return dtype == "I8" || dtype == "U8" || dtype == "F8_E8M0"; }

// Sums the rank; false naming the first routed expert stored expanded (FP8, BF16, F16, F32 or any other wide type).
inline bool summarize(const std::vector<TocTensor>& toc, PackSummary& s, std::string* err) {
    s = PackSummary{};
    for (const TocTensor& t : toc) {
        ++s.tensors;
        s.card_bytes += t.nbytes;
        s.aligned_bytes += detail::align256(t.nbytes);
        if (!routed_expert(t.name)) continue;
        if (!native_expert_dtype(t.dtype)) {
            return detail::fail(err, "routed expert " + t.name + " is " + t.dtype + ": an expanded pack; keep experts in native MXFP4");
        }
        ++s.expert_tensors;
        s.expert_bytes += t.nbytes;
    }
    return true;
}

// Why the rank passes the card budget, else empty.
inline std::string budget_refusal(const PackSummary& s, const DSpine2Config& cfg) {
    if (s.card_bytes <= cfg.card_budget_bytes) return "";
    return "rank tensors take " + std::to_string(s.card_bytes) + " B, the card budget is " + std::to_string(cfg.card_budget_bytes) +
           " B (experts " + std::to_string(s.expert_bytes) + " B)";
}

struct HbmLedger {
    bool     builtin_skipped        = false;  // the built-in drafter's tensors were left out of the main pack
    uint64_t replaced_card_bytes    = 0u, replaced_aligned_bytes = 0u;
    uint64_t sidecar_card_bytes     = 0u, sidecar_aligned_bytes  = 0u;
    int64_t  freed_bytes            = 0;      // > 0: HBM a card gains; < 0: it costs
    int64_t  freed_aligned_bytes    = 0;      // the same in 256 B slots; 0 when the manifest has no aligned figure
};

inline HbmLedger hbm_ledger(const PackSummary& s, const SidecarManifest& m, bool builtin_skipped) noexcept {
    HbmLedger l;
    l.builtin_skipped        = builtin_skipped;
    l.replaced_card_bytes    = builtin_skipped ? m.replaces_card_bytes : 0u;
    l.replaced_aligned_bytes = builtin_skipped ? m.replaces_aligned_bytes : 0u;
    l.sidecar_card_bytes     = s.card_bytes;
    l.sidecar_aligned_bytes  = s.aligned_bytes;
    l.freed_bytes            = int64_t(l.replaced_card_bytes) - int64_t(s.card_bytes);
    l.freed_aligned_bytes    = l.replaced_aligned_bytes != 0u ? int64_t(l.replaced_aligned_bytes) - int64_t(s.aligned_bytes) : 0;
    return l;
}

// ------------------------------------------------------------------------------------------------ load

struct SidecarAsk {
    uint32_t rank = 0u, world = 1u;
    bool     builtin_skipped = true;
};

struct DSpine2SidecarState {
    DSpine2Config   config;
    uint32_t        rank   = 0u;
    bool            loaded = false;  // false when off: nothing was read
    std::string     rank_path;
    SidecarManifest manifest;
    BnzwHeader      header;
    PackSummary     summary;
    HbmLedger       hbm;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    std::vector<TocTensor> tensors;  // validated metadata only, payload stays on the rank
#endif
};

namespace detail {

inline bool read_manifest(const DSpine2Config& cfg, SidecarManifest& m, std::string* err) {
    const auto    path = std::filesystem::path(cfg.dir) / kManifestName;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return fail(err, "no " + path.string());
    const std::streamoff n = in.tellg();
    if (n <= 0 || uint64_t(n) > kMaxManifestBytes) return fail(err, path.string() + " is empty or larger than 16 MiB");
    std::string text(size_t(n), '\0');
    in.seekg(0);
    if (!in.read(text.data(), n)) return fail(err, "short read of " + path.string());
    return parse_manifest(text, cfg, m, err);
}

// The rank file against its manifest row: size, header place fields, TOC CRC-32 and SHA-256.
inline bool check_rank_file(std::span<const uint8_t> file, const RankEntry& e, const SidecarAsk& ask, const DSpine2Config& cfg,
                            BnzwHeader& h, std::string* err) {
    if (file.size() != e.file_bytes) return fail(err, e.file + " has " + std::to_string(file.size()) + " B, the manifest says " + std::to_string(e.file_bytes));
    if (!read_header(file, h, err)) return false;
    if (h.rank != ask.rank || h.world != ask.world) return fail(err, e.file + " is rank " + std::to_string(h.rank) + " of " + std::to_string(h.world));
    if (h.count != e.tensor_count || h.data_bytes != e.data_bytes) return fail(err, e.file + ": tensor count or data bytes differ from the manifest");
    const uint32_t crc = crc32(file.subspan(size_t(h.toc_offset), size_t(h.toc_bytes)));
    if (crc != h.toc_crc32 || crc != e.toc_crc32) return fail(err, e.file + ": TOC CRC-32 mismatch, the file is damaged");
    if (cfg.verify_sha256 && sha256_hex(file) != e.sha256) return fail(err, e.file + ": SHA-256 mismatch, the file is damaged");
    return true;
}

}  // namespace detail

// Checks the whole sidecar of one rank before any DMA. Off: true, `out.loaded` false, no file touched.
inline bool load_sidecar(const DSpine2Config& cfg, const SidecarAsk& ask, DSpine2SidecarState& out, std::string* err) {
    out        = DSpine2SidecarState{};
    out.config = cfg;
    out.rank   = ask.rank;
    if (!cfg.enabled) return true;
    if (const std::string why = config_refusal(cfg, ask.world); !why.empty()) return detail::fail(err, why);
    if (!detail::read_manifest(cfg, out.manifest, err)) return false;
    if (out.manifest.world_size != ask.world) {
        return detail::fail(err, "packed for " + std::to_string(out.manifest.world_size) + " cards, the plan has " + std::to_string(ask.world));
    }
    const RankEntry* e = out.manifest.rank_entry(ask.rank);
    if (e == nullptr) return detail::fail(err, "no manifest row for rank " + std::to_string(ask.rank));
    out.rank_path = rank_file(cfg, ask.rank);
    MappedFile file;
    std::vector<TocTensor> toc;
    if (!file.open(out.rank_path, err) || !detail::check_rank_file(file.bytes(), *e, ask, cfg, out.header, err)) return false;
    if (!read_toc(file.bytes(), out.header, toc, err) || !summarize(toc, out.summary, err)) return false;
    if (const std::string why = budget_refusal(out.summary, cfg); !why.empty()) return detail::fail(err, why);
    out.hbm = hbm_ledger(out.summary, out.manifest, ask.builtin_skipped);
    if (cfg.require_net_saving && out.hbm.freed_bytes <= 0) {
        return detail::fail(err, "frees " + std::to_string(out.hbm.freed_bytes) + " B a card: refused (never load two drafters, never grow)");
    }
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    out.tensors = std::move(toc);
#endif
    out.loaded = true;
    return true;
}

// ------------------------------------------------------------------------------------------------ stage plan

// Rows a chat for a physical bucket: the exact chain (bucket == verify rows), inert padding rows up to one chain, or one
// row short (bucket == verify rows - 1: gamma - 1, the last draft cut). `ok` false for any other bucket.
struct BucketRows {
    bool     ok = false;
    uint32_t gamma = 0u, active = 0u, inert = 0u;
};
inline BucketRows bucket_rule(uint32_t bucket, uint32_t gamma) noexcept {
    const uint32_t verify = gamma + 1u;
    if (gamma == 0u) return {};
    if (bucket >= verify && bucket <= kChainCapacity) return {true, gamma, verify, bucket - verify};
    if (bucket + 1u == verify) return {true, gamma - 1u, bucket, 0u};
    return {};
}

struct DSpine2StagePlan {
    bool        ok = false;
    std::string why;
    uint32_t    stages = 0u, block_size = 0u, gamma = 0u, verify_rows = 0u, physical_rows = 0u, inert_rows = 0u, chats = 0u;
    std::array<bool, kStages> hop_after_attention{};
    uint32_t    active_rows_total = 0u, physical_rows_total = 0u;
    uint64_t    scratch_bytes = 0u;  // the bounded per-rank buffers of all chats (ring, last state, shortlist, recurrence)
};

inline uint64_t scratch_bytes(const DSpine2Config& c, uint32_t chats) noexcept {
    const uint64_t ring  = uint64_t(c.window_layers) * c.window * c.spine_dim * 2u;
    const uint64_t last  = uint64_t(c.hidden) * 2u + uint64_t(c.sparse_topk) * 4u;
    const uint64_t list  = uint64_t(c.block_size) * c.pass1_topk * 8u;
    const uint64_t recur = uint64_t(c.block_size) * c.spine_dim * 4u;
    return uint64_t(chats) * (ring + last + list + recur);
}

// One verify step of `chats` chats at `bucket` rows a chat. Off: ok false with the reason, the caller keeps its path.
inline DSpine2StagePlan plan_stages(const DSpine2Config& cfg, uint32_t chats, uint32_t bucket) {
    const auto refuse = [](std::string why) {
        DSpine2StagePlan p;
        p.why = std::move(why);
        return p;
    };
    if (!cfg.enabled) return refuse(std::string(kSwitch) + " is off");
    if (const std::string why = geometry_refusal(cfg); !why.empty()) return refuse(why);
    const BucketRows rows = bucket_rule(bucket, cfg.gamma);
    if (!rows.ok) return refuse("no chain fits a bucket of " + std::to_string(bucket) + " rows");
    if (chats == 0u || uint64_t(chats) * bucket > kMaxVerifyRows) {
        return refuse(std::to_string(chats) + " chats of " + std::to_string(bucket) + " rows pass " + std::to_string(kMaxVerifyRows));
    }
    return {true, "", cfg.num_stages, cfg.block_size, rows.gamma, rows.active, bucket, rows.inert, chats, cfg.hop_stages,
            chats * rows.active, chats * bucket, scratch_bytes(cfg, chats)};
}

}  // namespace banz::core::drafts::sidecar
