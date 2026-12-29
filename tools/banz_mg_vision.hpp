// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer picture stages for the row decoder tools. Drop target: tools/banz_mg_vision.hpp, the name the w42 hook
// (tools/banz_mg_vision_hook.hpp) includes. It puts Astra 42C's tower (tools/banz_mg_vision_tower.hpp, namespace
// ::mg_vision, the refs/banz_mg_vision.hpp file renamed) behind the contract that hook reads, in banz::mg_vision:
//   class VisionTower    bool init(dir, err); Config config() const (.lm_dim);
//                        bool encode_stage_file(path, OverrideRows*, std::vector<int8_t>* types, err)
//   struct OverrideRows  uint32_t n_tokens, lm_dim; const uint16_t* find(position) const (nullptr on text)
//   bool stage_path_from_request(line, path, err)
//
// Stage file "BANZMGV1", little endian, written by banz-f1-server (server/src/addons/mg_vision.rs, stage_bytes):
//   magic[8]                       "BANZMGV1"
//   u32 n_tokens                   prompt length with every picture expanded
//   u32 n_images                   1 to kMostImages
//   u32 image_token                200092
//   u32 patch, temporal, merge     14, 2, 2
//   u32 patch_values               1176 = temporal x 3 channels x 14 x 14
//   per image, in prompt order:
//     u32 start                    position of its first picture token
//     u32 grid_h, grid_w           unmerged patches, both even; (grid_h / 2) x (grid_w / 2) picture tokens from start
//     u16 x grid_h x grid_w x 1176 BF16 patches, row major, each [temporal][channel][y][x]
// Pictures do not overlap, stay inside n_tokens, and nothing follows the last one.
#pragma once

#include "banz_mg_vision_tower.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace banz::mg_vision {

namespace tower = ::mg_vision;

inline constexpr char     kStageMagic[8] = {'B', 'A', 'N', 'Z', 'M', 'G', 'V', '1'};
inline constexpr uint32_t kImageToken    = 200092u;
inline constexpr uint32_t kMostImages    = 32u;  // server/src/addons/mg_vision.rs MAX_IMAGES
inline constexpr uint32_t kPatchValues   = static_cast<uint32_t>(tower::patch_dim);
inline constexpr size_t   kHeaderBytes   = 8u + 7u * 4u;
inline constexpr size_t   kMostImageBytes =
    12u + size_t(tower::max_tokens) * tower::merge * tower::merge * kPatchValues * 2u;
static_assert(kPatchValues == 1176u, "the stage carries 2 x 3 x 14 x 14 values a patch");

inline bool fail(std::string* err, const std::string& what) {
    if (err != nullptr) *err = what;
    return false;
}

// The encoded rows of one stage: rows [picture tokens, lm_dim] BF16, found by prompt position.
struct OverrideRows {
    struct Span {
        uint32_t start = 0u, count = 0u;  // positions [start, start + count)
        size_t   first = 0u;              // their first row in `rows`
    };
    uint32_t              n_tokens = 0u, lm_dim = 0u;
    std::vector<Span>     spans;  // ascending, not overlapping
    std::vector<uint16_t> rows;

    const uint16_t* find(uint32_t position) const {
        const auto after = std::upper_bound(spans.begin(), spans.end(), position,
                                            [](uint32_t p, const Span& s) { return p < s.start; });
        if (after == spans.begin()) return nullptr;
        const Span& s = *std::prev(after);
        if (position - s.start >= s.count) return nullptr;
        return rows.data() + (s.first + (position - s.start)) * lm_dim;
    }
};

struct StageImage {
    uint32_t              start = 0u, grid_h = 0u, grid_w = 0u;
    std::vector<uint16_t> patches;
};

struct Stage {
    uint32_t                n_tokens = 0u;
    std::vector<StageImage> images;
};

namespace detail {

// Little endian reads over the stage bytes; each one checks the bytes left.
class Reader {
public:
    explicit Reader(std::span<const uint8_t> bytes) : b_(bytes) {}
    bool magic() {
        if (b_.size() < sizeof(kStageMagic) || std::memcmp(b_.data(), kStageMagic, sizeof(kStageMagic)) != 0) return false;
        at_ = sizeof(kStageMagic);
        return true;
    }
    bool u32(uint32_t* v) {
        if (b_.size() - at_ < 4u) return false;
        *v = uint32_t(b_[at_]) | uint32_t(b_[at_ + 1u]) << 8u | uint32_t(b_[at_ + 2u]) << 16u | uint32_t(b_[at_ + 3u]) << 24u;
        at_ += 4u;
        return true;
    }
    bool u16s(size_t n, std::vector<uint16_t>* out) {
        if ((b_.size() - at_) / 2u < n) return false;
        out->resize(n);
        for (size_t i = 0u; i < n; ++i) (*out)[i] = uint16_t(b_[at_ + 2u * i] | b_[at_ + 2u * i + 1u] << 8u);
        at_ += 2u * n;
        return true;
    }
    bool done() const noexcept { return at_ == b_.size(); }

private:
    std::span<const uint8_t> b_;
    size_t                   at_ = 0u;
};

inline bool size_ok(uintmax_t size, std::string* err) {
    if (size < kHeaderBytes || size > kHeaderBytes + kMostImages * kMostImageBytes) {
        return fail(err, "holds " + std::to_string(size) + " bytes, no stage of at most " + std::to_string(kMostImages) +
                             " pictures does");
    }
    return true;
}

inline bool read_file(const std::string& path, std::vector<uint8_t>* out, std::string* err) {
    std::error_code ec;
    const uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec) return fail(err, ec.message());
    if (!size_ok(size, err)) return false;
    std::ifstream in(path, std::ios::binary);
    out->resize(static_cast<size_t>(size));
    if (!in.read(reinterpret_cast<char*>(out->data()), static_cast<std::streamsize>(size))) return fail(err, "read failed");
    return true;
}

inline bool read_header(Reader& r, uint32_t* n_tokens, uint32_t* n_images, std::string* err) {
    uint32_t token = 0u, patch = 0u, temporal = 0u, merge = 0u, values = 0u;
    if (!r.magic()) return fail(err, "not a BANZMGV1 stage (wrong magic)");
    if (!r.u32(n_tokens) || !r.u32(n_images) || !r.u32(&token) || !r.u32(&patch) || !r.u32(&temporal) ||
        !r.u32(&merge) || !r.u32(&values)) {
        return fail(err, "header cut short");
    }
    if (token != kImageToken) {
        return fail(err, "picture token " + std::to_string(token) + ", Muse-Glimmer's is " + std::to_string(kImageToken));
    }
    if (patch != uint32_t(tower::patch) || temporal != uint32_t(tower::temporal) || merge != uint32_t(tower::merge) ||
        values != kPatchValues) {
        return fail(err, "geometry patch " + std::to_string(patch) + ", temporal " + std::to_string(temporal) + ", merge " +
                             std::to_string(merge) + ", " + std::to_string(values) + " values; the tower takes 14, 2, 2, 1176");
    }
    if (*n_images == 0u || *n_images > kMostImages) {
        return fail(err, std::to_string(*n_images) + " pictures; a stage holds 1 to " + std::to_string(kMostImages));
    }
    return true;
}

inline uint32_t picture_tokens(const StageImage& im) {
    return (im.grid_h / uint32_t(tower::merge)) * (im.grid_w / uint32_t(tower::merge));
}

// One picture's header and patches; `floor` is the first position past the picture before it.
inline bool read_image(Reader& r, uint32_t floor, uint32_t n_tokens, StageImage* im, std::string* err) {
    if (!r.u32(&im->start) || !r.u32(&im->grid_h) || !r.u32(&im->grid_w)) return fail(err, "picture header cut short");
    const std::string at = "picture at " + std::to_string(im->start);
    try {
        (void)tower::Grid{static_cast<int>(im->grid_h), static_cast<int>(im->grid_w)}.count();
    } catch (const std::exception& e) {
        return fail(err, at + ": grid " + std::to_string(im->grid_h) + "x" + std::to_string(im->grid_w) + ": " + e.what());
    }
    if (im->start < floor || uint64_t(im->start) + picture_tokens(*im) > n_tokens) {
        return fail(err, at + " overlaps the one before or runs past " + std::to_string(n_tokens) + " tokens");
    }
    if (!r.u16s(size_t(im->grid_h) * im->grid_w * kPatchValues, &im->patches)) return fail(err, at + ": patches cut short");
    return true;
}

}  // namespace detail

// The raw bytes of a stage file, size checked; errors read "stage <path>: <why>".
inline bool read_stage_bytes(const std::string& path, std::vector<uint8_t>* bytes, std::string* err) {
    std::string why;
    if (!detail::read_file(path, bytes, &why)) return fail(err, "stage " + path + ": " + why);
    return true;
}

// Checks stage bytes and splits them into pictures; `label` (the stage path) names them in errors.
inline bool parse_stage(std::span<const uint8_t> bytes, const std::string& label, Stage* out, std::string* err) {
    std::string why;
    if (!detail::size_ok(bytes.size(), &why)) return fail(err, "stage " + label + ": " + why);
    detail::Reader r(bytes);
    uint32_t       n_images = 0u;
    if (!detail::read_header(r, &out->n_tokens, &n_images, &why)) return fail(err, "stage " + label + ": " + why);
    out->images.assign(n_images, StageImage{});
    uint32_t floor = 0u;
    for (StageImage& im : out->images) {
        if (!detail::read_image(r, floor, out->n_tokens, &im, &why)) return fail(err, "stage " + label + ": " + why);
        floor = im.start + detail::picture_tokens(im);
    }
    if (!r.done()) return fail(err, "stage " + label + ": bytes follow the last picture");
    return true;
}

// Reads and checks a whole stage file.
inline bool read_stage(const std::string& path, Stage* out, std::string* err) {
    std::vector<uint8_t> bytes;
    return read_stage_bytes(path, &bytes, err) && parse_stage(bytes, path, out, err);
}

// The tower the w42 hook loads. `Encoder` is built from the sidecar folder and turns the BF16 patches of one grid into
// BF16 rows [grid / merge^2, LmDim] (tower::MgVisionTower::encode_bf16); tests give their own.
template <class Encoder, uint32_t LmDim = static_cast<uint32_t>(tower::lm_dim)>
class BasicVisionTower {
public:
    struct Config {
        uint32_t lm_dim = 0u;
    };

    bool init(const std::string& dir, std::string* err) {
        try {
            encoder_ = std::make_unique<Encoder>(std::filesystem::path(dir));
        } catch (const std::exception& e) {
            return fail(err, std::string("Muse-Glimmer vision sidecar: ") + e.what());
        }
        return true;
    }
    Config config() const { return {encoder_ != nullptr ? LmDim : 0u}; }

    // Reads the stage at `path` and encodes every picture: `out` gets their rows, `types` 1 at picture positions and
    // -1 at text.
    bool encode_stage_file(const std::string& path, OverrideRows* out, std::vector<int8_t>* types, std::string* err) const {
        if (encoder_ == nullptr) return fail(err, kNotStarted);
        std::vector<uint8_t> bytes;
        return read_stage_bytes(path, &bytes, err) && encode_stage_bytes(bytes, path, out, types, err);
    }

    // The same from stage bytes already read (the hook hashes them for its cache first); `label` names them in errors.
    bool encode_stage_bytes(std::span<const uint8_t> bytes, const std::string& label, OverrideRows* out,
                            std::vector<int8_t>* types, std::string* err) const {
        if (encoder_ == nullptr) return fail(err, kNotStarted);
        Stage stage;
        if (!parse_stage(bytes, label, &stage, err)) return false;
        *out          = OverrideRows{};
        out->n_tokens = stage.n_tokens;
        out->lm_dim   = LmDim;
        types->assign(stage.n_tokens, int8_t{-1});
        for (const StageImage& im : stage.images) {
            if (!encode_image(im, out, err)) return false;
            std::fill_n(types->begin() + im.start, detail::picture_tokens(im), int8_t{1});
        }
        return true;
    }

private:
    static constexpr const char* kNotStarted = "the Muse-Glimmer vision tower was never started (init)";

    bool encode_image(const StageImage& im, OverrideRows* out, std::string* err) const {
        const uint32_t        count = detail::picture_tokens(im);
        std::vector<uint16_t> rows;
        try {
            rows = encoder_->encode_bf16(im.patches, tower::Grid{static_cast<int>(im.grid_h), static_cast<int>(im.grid_w)});
        } catch (const std::exception& e) {
            return fail(err, "picture at " + std::to_string(im.start) + ": " + e.what());
        }
        if (rows.size() != size_t(count) * LmDim) {
            return fail(err, "picture at " + std::to_string(im.start) + ": the tower gave " + std::to_string(rows.size()) +
                                 " values, " + std::to_string(count) + " rows of " + std::to_string(LmDim) + " want " +
                                 std::to_string(size_t(count) * LmDim));
        }
        out->spans.push_back({im.start, count, out->rows.size() / LmDim});
        out->rows.insert(out->rows.end(), rows.begin(), rows.end());
        return true;
    }

    std::unique_ptr<Encoder> encoder_;
};

using VisionTower = BasicVisionTower<tower::MgVisionTower>;

namespace detail {

// `at` is on a string's opening quote; moves it to the closing one (false: the line ends inside the string).
inline bool skip_string(std::string_view s, size_t& at) noexcept {
    for (++at; at < s.size(); ++at) {
        if (s[at] == '\\') {
            ++at;
        } else if (s[at] == '"') {
            return true;
        }
    }
    return false;
}

// Where the value of the JSON object `line`'s top level field `key` starts, npos when it has none.
inline size_t top_value(std::string_view line, std::string_view key) noexcept {
    int depth = 0;
    for (size_t i = 0u; i < line.size(); ++i) {
        const char c = line[i];
        depth += (c == '{' || c == '[') ? 1 : ((c == '}' || c == ']') ? -1 : 0);
        if (c != '"') continue;
        const size_t name = i + 1u;
        if (!skip_string(line, i)) return std::string_view::npos;
        if (depth != 1 || line.substr(name, i - name) != key) continue;
        const size_t colon = line.find_first_not_of(" \t\r\n", i + 1u);
        if (colon != std::string_view::npos && line[colon] == ':') return line.find_first_not_of(" \t\r\n", colon + 1u);
    }
    return std::string_view::npos;
}

inline int hex_digit(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// A \uXXXX escape with `at` on the 'u', as UTF-8; NUL and surrogates name no path and are refused.
inline bool unicode(std::string_view s, size_t& at, std::string* out) {
    if (s.size() - at < 5u) return false;
    uint32_t cp = 0u;
    for (size_t k = 1u; k <= 4u; ++k) {
        const int d = hex_digit(s[at + k]);
        if (d < 0) return false;
        cp = cp << 4u | uint32_t(d);
    }
    at += 4u;
    if (cp == 0u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
    if (cp < 0x80u) return out->push_back(char(cp)), true;
    if (cp < 0x800u) return out->append({char(0xC0u | cp >> 6u), char(0x80u | (cp & 0x3Fu))}), true;
    out->append({char(0xE0u | cp >> 12u), char(0x80u | ((cp >> 6u) & 0x3Fu)), char(0x80u | (cp & 0x3Fu))});
    return true;
}

// One escape with `at` on the character after the backslash.
inline bool unescape(std::string_view s, size_t& at, std::string* out) {
    switch (s[at]) {
        case '"': case '\\': case '/': out->push_back(s[at]); return true;
        case 'b': out->push_back('\b'); return true;
        case 'f': out->push_back('\f'); return true;
        case 'n': out->push_back('\n'); return true;
        case 'r': out->push_back('\r'); return true;
        case 't': out->push_back('\t'); return true;
        case 'u': return unicode(s, at, out);
        default: return false;
    }
}

// The JSON string whose opening quote is at `at`, unescaped.
inline bool json_string(std::string_view s, size_t at, std::string* out) {
    if (at >= s.size() || s[at] != '"') return false;
    out->clear();
    for (size_t i = at + 1u; i < s.size(); ++i) {
        if (s[i] == '"') return true;
        if (s[i] != '\\') {
            out->push_back(s[i]);
        } else if (++i >= s.size() || !unescape(s, i, out)) {
            return false;
        }
    }
    return false;
}

}  // namespace detail

// The request line's top level "vision_stage": true with `path` (empty: none or null), false when it is not a string.
inline bool stage_path_from_request(std::string_view line, std::string* path, std::string* err) {
    path->clear();
    if (line.find("\"vision_stage\"") == std::string_view::npos) return true;
    const size_t at = detail::top_value(line, "vision_stage");
    if (at == std::string_view::npos || line.compare(at, 4u, "null") == 0) return true;
    if (detail::json_string(line, at, path) && !path->empty()) return true;
    path->clear();
    return fail(err, "vision_stage must be a JSON string naming the server's stage file");
}

}  // namespace banz::mg_vision
