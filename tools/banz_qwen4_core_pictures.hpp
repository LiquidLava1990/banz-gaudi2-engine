// SPDX-License-Identifier: Apache-2.0
// Qwen4's pictures on the core serve loop (BANZ_VISION=1). A request line's `images` (qwen_vision.hpp: digest, prompt
// span, patch grid, the staged rows' file) is the request's picture stage as it stands; the runs are checked against the
// prompt when the chat is taken in and made rows when it takes its seat (EngineCard::seat_chat: the card encodes and
// splices them itself). The prefix store keys such a chat by its ids before the first picture.
#pragma once

#include "banz/core/serve/picture_rows.hpp"
#include "banz/core/stdio/json_tree.hpp"
#include "banz/qwen_vision.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace banz_qwen4_core_serve {

// The pictures of a request line on a prompt of `n_prompt` ids; false with the client's error.
inline bool read_pictures(const std::string& line, size_t n_prompt, std::vector<banz::qvis::Image>& out, std::string& err) {
    banz::core::stdio::JsonVal root;
    if (!banz::core::stdio::JsonParser(line).parse(root, &err)) return false;
    err = banz::qvis::parse_images(root, n_prompt, out);
    return err.empty();
}

// The core Inbox's stage reader: a line with an `images` value is its own stage, any other line has none.
inline bool picture_stage(std::string_view line, std::string* stage, std::string*) {
    stage->clear();
    if (line.find("\"images\"") == std::string_view::npos) return true;
    banz::core::stdio::JsonVal root;
    if (!banz::core::stdio::JsonParser(line).parse(root, nullptr)) return true;  // the line's own parser says why
    using Kind          = banz::core::stdio::JsonVal::Kind;
    const auto* images  = root.get("images");
    const bool  nothing = images == nullptr || images->kind == Kind::Null || (images->kind == Kind::Array && images->arr.empty());
    if (!nothing) *stage = std::string(line);
    return true;
}

class PictureRuns final : public banz::core::serve::PictureTower {
public:
    bool encode_stage_file(const std::string&, banz::core::serve::PictureRows*, std::vector<int8_t>*,
                           std::string* err) override {
        return (*err = "the card makes the rows of its pictures", false);
    }
    bool place(const std::string& stage, const std::vector<int32_t>& prompt, banz::core::serve::PictureRows* out,
               std::string* err) override {
        std::vector<banz::qvis::Image> images;
        if (!read_pictures(stage, prompt.size(), images, *err)) return false;
        *out          = {};
        out->n_tokens = uint32_t(prompt.size());
        for (const banz::qvis::Image& im : images) {
            const uint64_t digest = std::stoull(im.digest.substr(0u, 16u), nullptr, 16);
            out->runs.push_back({im.start, im.len, 0u, banz::core::serve::mix64(digest)});
            out->key_tokens = std::min(out->key_tokens, im.start);
        }
        return true;
    }
};

}  // namespace banz_qwen4_core_serve
