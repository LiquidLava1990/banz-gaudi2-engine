// SPDX-License-Identifier: Apache-2.0
// Common core, a measuring tool, never for serving: BANZ_CORE_GIVEN_TEXT=<file> (unset: off, every chat as before).
// A chat whose request matches a line of the file writes that line's text instead of the target's own words, and its
// drafts are checked against the text. So the checks and kept drafts of a drafter are counted on words that are fixed
// before the run: another engine's answer, or the same answer under two settings. The target still runs every row, so
// the drafter sees the hidden states of the text, and a step costs what it always costs.
// The file: one text a line, "<prompt tokens> <max tokens> <word id> <word id> ...", the first two numbers as in the
// request. A text without an end word that is shorter than max tokens goes on with the target's own words.
// A chat that ends says: [GIVEN_TEXT] prompt=<tokens> most=<max tokens> words=<n> checks=<n> kept=<n>
// (kept: rows of the checks that stayed, the checked word of each among them).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::serve {

class GivenTexts {
public:
    using Text = std::vector<int32_t>;

    // The switch, read here only: nullptr with `err` empty is off, nullptr with a reason is a file that cannot be used.
    static std::shared_ptr<const GivenTexts> from_env(std::string& err) {
        err.clear();
        const char* path = std::getenv("BANZ_CORE_GIVEN_TEXT");
        if (path == nullptr || *path == '\0') return nullptr;
        std::ifstream in(path);
        auto          out = std::make_shared<GivenTexts>();
        std::string   line, why = in ? "" : "cannot be read";
        for (uint32_t no = 1u; why.empty() && std::getline(in, line); ++no) {
            if (!line.empty() && !out->add(line)) why = "line " + std::to_string(no) + " is no new text";
        }
        if (why.empty() && out->texts_.empty()) why = "holds no text";
        if (why.empty()) return out;
        err = std::string("BANZ_CORE_GIVEN_TEXT=") + path + ": " + why;
        return nullptr;
    }

    size_t size() const noexcept { return texts_.size(); }

    const Text* find(size_t prompt_tokens, uint32_t max_tokens) const {
        const auto it = texts_.find({prompt_tokens, max_tokens});
        return it == texts_.end() ? nullptr : &it->second;
    }

private:
    bool add(const std::string& line) {
        std::istringstream in(line);
        size_t             prompt = 0u;
        uint32_t           most   = 0u;
        Text               ids;
        if (!(in >> prompt >> most)) return false;
        for (int32_t v = 0; in >> v;) ids.push_back(v < 0 ? -1 : v);
        if (!in.eof() || ids.empty() || ids.size() > most) return false;
        for (const int32_t v : ids) {
            if (v < 0) return false;
        }
        return texts_.emplace(std::pair{prompt, most}, std::move(ids)).second;
    }

    std::map<std::pair<size_t, uint32_t>, Text> texts_;
};

// The text's words from place `at` on over the target's picks of a check's rows. A pick below 0 (a row with no finite
// value) stays, so a fault still ends the chat.
inline void lay_over(const GivenTexts::Text& text, size_t at, std::span<int32_t> picks) noexcept {
    for (size_t i = 0u; i < picks.size() && at + i < text.size(); ++i) {
        if (picks[i] >= 0) picks[i] = text[at + i];
    }
}

inline void say_given_end(size_t prompt, uint32_t most, uint64_t words, uint64_t checks, uint64_t kept) {
    std::fprintf(stderr, "[GIVEN_TEXT] prompt=%zu most=%u words=%llu checks=%llu kept=%llu\n", prompt, most,
                 static_cast<unsigned long long>(words), static_cast<unsigned long long>(checks),
                 static_cast<unsigned long long>(kept));
}

}  // namespace banz::core::serve
