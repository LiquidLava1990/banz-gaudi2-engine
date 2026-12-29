// SPDX-License-Identifier: Apache-2.0
// A card replaced by written replies, for the rehearsal of a card session (a runner's --stand-in FILE): request lines,
// scheduler, prompt pieces, end tokens and frames are the real program's; only the step is made up. It says nothing
// about a card, a speed or a model's answers.
//
// FILE: a line a reply, "<needle ids> ; <reply ids>", ids apart by spaces. A chat gets the first reply whose needle
// stands in its tokens; an empty needle stands in all of them, so it comes last.
#pragma once

#include "banz/core/serve/batch_stepper.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::serve::stand_in {

using Ids = std::vector<int32_t>;

class Replies {
public:
    // "" when read, else why not. Every id must be one of the `vocab` tokens.
    std::string load(const std::string& path, uint32_t vocab) {
        std::ifstream in(path);
        if (!in) return "stand-in: cannot read " + path;
        for (std::string line; std::getline(in, line);) {
            const size_t cut = line.find(';');
            if (cut == std::string::npos) return "stand-in: " + path + ": a line without ';'";
            std::pair<Ids, Ids> one;
            if (!ids(line.substr(0u, cut), vocab, one.first) || !ids(line.substr(cut + 1u), vocab, one.second)) {
                return "stand-in: " + path + ": not a token id";
            }
            if (one.second.empty()) return "stand-in: " + path + ": an empty reply";
            replies_.push_back(std::move(one));
        }
        return replies_.empty() ? "stand-in: " + path + ": no replies" : "";
    }

    // The reply's token after as much of the reply as `text` already ends with; past its end the last one again. -1:
    // no reply for this text.
    int32_t next_token(const Ids& text) const {
        for (const auto& [needle, reply] : replies_) {
            const auto at = std::search(text.begin(), text.end(), needle.begin(), needle.end());
            if (at == text.end() && !needle.empty()) continue;
            size_t said = std::min(text.size(), reply.size());
            while (said > 0u && !std::equal(reply.begin(), reply.begin() + std::ptrdiff_t(said), text.end() - std::ptrdiff_t(said))) --said;
            return reply[std::min(said, reply.size() - 1u)];
        }
        return -1;
    }

private:
    static bool ids(const std::string& text, uint32_t vocab, Ids& out) {
        std::istringstream in(text);
        for (int64_t v = 0; in >> v;) {
            if (v < 0 || v >= int64_t(vocab)) return false;
            out.push_back(int32_t(v));
        }
        return in.eof();
    }

    std::vector<std::pair<Ids, Ids>> replies_;
};

inline constexpr uint64_t kCardBytes = 94ull << 30u;  // what a card offers a rank

// The serve loop's card call from written replies. It keeps every chat's tokens by position, so a row fed at a wrong
// position, or a chat that was not reset, gives another reply or none.
class Stepper final : public BatchStepper {
public:
    // `held`: the bytes a rank's pack takes, so the free memory it reports is that of a loaded card (a real one has less).
    Stepper(Replies replies, uint32_t vocab, uint64_t held)
        : replies_(std::move(replies)), vocab_(vocab), free_(held < kCardBytes ? kCardBytes - held : 0u) {}

    bool reset_slot(uint32_t slot_id, std::string&) override {
        texts_[slot_id].clear();
        return true;
    }
    bool step_batch(const std::vector<BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits,
                    std::string& err) override {
        logits.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            const BatchRow& r    = rows[i];
            Ids&            text = texts_[r.slot_id];
            if (r.position < 0 || size_t(r.position) > text.size()) {
                return (err = "stand-in: slot " + std::to_string(r.slot_id) + " skips to position " + std::to_string(r.position), false);
            }
            text.resize(size_t(r.position));
            text.push_back(r.token);
            if (!r.want_logits) continue;
            const int32_t next = replies_.next_token(text);
            if (next < 0) return (err = "stand-in: no reply for a chat", false);
            logits[i].assign(vocab_, 0.0f);
            logits[i][size_t(next)] = 20.0f;
        }
        return true;
    }
    uint64_t free_hbm_bytes() const override { return free_; }

private:
    Replies                 replies_;
    std::map<uint32_t, Ids> texts_;
    uint32_t                vocab_;
    uint64_t                free_;
};

}  // namespace banz::core::serve::stand_in
