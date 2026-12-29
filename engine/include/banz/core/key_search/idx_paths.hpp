#pragma once
// Index search path counter (`BANZ_DSV41_IDX_PATHS`, "1" = on, default off: nothing is counted or printed).
//
// Which path scored the key index on each launch of the first candidate layer (the lowest layer with a candidate
// select op in the step graph; one count a launch, not a step): the plain matrix index (a layer without candidates,
// built now or ahead), the matrix with the prefix-uniform candidate list or
// the matrix dense candidate path, counted once their launch went in, the matrix windows of a step with rows of
// several chats (the idx_runs switch, counted once all windows of the launch went in), or the slow TPC idx_score with
// its reason (rows of several chats, no matrix plan for the row count, dense refused, ...). Rank 0 says the first
// launch of each path and reason per chat class (1, 2 to 4, 5 to 8, 9 or more chats in the step) once a process, and
// the totals since the last request end at each request end. Host only: nothing on the card changes.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::key_search::idx_paths {

enum class Path { kMatrixPrefix, kMatrixDense, kSlow, kMatrixWindows, kMatrixPlain };

inline bool on() {
    static const bool v = [] {
        const char* s = std::getenv("BANZ_DSV41_IDX_PATHS");
        const bool  o = s != nullptr && std::strcmp(s, "1") == 0;
        if (o) {
            std::fprintf(stderr, "[INFO] dsv41 idx_paths: on (index search path per launch of the first candidate "
                                 "layer, rank 0)\n");
        }
        return o;
    }();
    return v;
}

// The counted layer: -1 until the first step names it (set_layer), then fixed for the process.
inline std::atomic<int32_t>& layer_slot() {
    static std::atomic<int32_t> lid{-1};
    return lid;
}

inline int32_t layer() {
    return layer_slot().load(std::memory_order_relaxed);
}

inline void set_layer(int32_t lid) {
    int32_t unset = -1;
    if (lid >= 0) layer_slot().compare_exchange_strong(unset, lid, std::memory_order_relaxed);
}

// The lowest layer whose index ops carry a candidate select (map of layer id to ops with `cand_select`); -1 if none.
template <class Layers>
int32_t first_cand_layer(const Layers& layers) {
    int32_t first = -1;
    for (const auto& [lid, ops] : layers) {
        if (ops.cand_select != nullptr && (first < 0 || lid < first)) first = static_cast<int32_t>(lid);
    }
    return first;
}

// Distinct chat slots among the first `r_real` rows that are real (position not -1); at least 1.
inline uint32_t chats_in_step(const int32_t* slots, size_t slots_count, const int32_t* pos, size_t pos_count,
                              uint32_t r_real) {
    if (slots == nullptr) return 1u;
    std::set<int32_t> seen;
    const size_t      n = std::min<size_t>(r_real, slots_count);
    for (size_t j = 0u; j < n; ++j) {
        if (pos != nullptr && j < pos_count && pos[j] < 0) continue;
        seen.insert(slots[j]);
    }
    return seen.empty() ? 1u : static_cast<uint32_t>(seen.size());
}

inline const char* chat_class(uint32_t chats) {
    if (chats <= 1u) return "1";
    if (chats <= 4u) return "2 to 4";
    if (chats <= 8u) return "5 to 8";
    return "9 or more";
}

inline const char* path_name(Path p) {
    switch (p) {
        case Path::kMatrixPrefix: return "matrix prefix";
        case Path::kMatrixDense: return "matrix dense";
        case Path::kSlow: return "slow score";
        case Path::kMatrixWindows: return "matrix windows";
        case Path::kMatrixPlain: return "matrix plain";
    }
    return "?";
}

class Counter {
public:
    // Counts one launch; returns its first line when this path, reason and chat class is new, else "".
    std::string note(Path p, const std::string& why, uint32_t chats) {
        ++totals_[static_cast<size_t>(p)];
        if (p == Path::kSlow) add_reason(why);
        std::string what = path_name(p);
        if (!why.empty()) what += " (" + why + ")";
        const std::string cls = chat_class(chats);
        if (!said_.insert(what + "|" + cls).second) return "";
        return "[IDX_PATHS] L" + std::to_string(layer()) + " first launch on " + what + " at " + cls +
               (chats <= 1u ? " chat" : " chats") + " in the step";
    }

    // The totals since the last call, then counts start again (first lines stay said).
    std::string totals_line() {
        std::string out = "[IDX_PATHS] L" + std::to_string(layer()) +
                          " launches since the last request end: matrix prefix " +
                          std::to_string(totals_[0]) + ", matrix dense " + std::to_string(totals_[1]) +
                          ", slow score " + std::to_string(totals_[2]);
        if (totals_[3] != 0u) out += ", matrix windows " + std::to_string(totals_[3]);
        if (totals_[4] != 0u) out += ", matrix plain " + std::to_string(totals_[4]);
        for (size_t i = 0u; i < reasons_.size(); ++i) {
            out += (i == 0u ? " (" : ", ") + reasons_[i].first + " " + std::to_string(reasons_[i].second);
        }
        if (!reasons_.empty()) out += ")";
        std::fill(std::begin(totals_), std::end(totals_), 0u);
        reasons_.clear();
        return out;
    }

private:
    void add_reason(const std::string& why) {
        for (auto& r : reasons_) {
            if (r.first == why) {
                ++r.second;
                return;
            }
        }
        reasons_.emplace_back(why, 1u);
    }

    uint64_t                                       totals_[5] = {0u, 0u, 0u, 0u, 0u};
    std::vector<std::pair<std::string, uint64_t>> reasons_;
    std::set<std::string>                          said_;
};

struct Shared {
    std::mutex mu;
    Counter    counter;
};

inline Shared& shared() {
    static Shared s;
    return s;
}

// Counts a step and prints its first line; callers check on() and rank 0.
inline void say(Path p, const std::string& why, uint32_t chats) {
    Shared& s = shared();
    const std::lock_guard<std::mutex> lock(s.mu);
    const std::string line = s.counter.note(p, why, chats);
    if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
}

inline void say_totals() {
    Shared& s = shared();
    const std::lock_guard<std::mutex> lock(s.mu);
    std::fprintf(stderr, "%s\n", s.counter.totals_line().c_str());
}

// Chats of a step from its inputs ("step.row_slots", "step.positions", int32 each); 1 without them.
template <class Inputs>
uint32_t step_chats(const Inputs& in) {
    const auto rit = in.find("step.row_slots");
    if (rit == in.end() || (rit->second.size() % 4u) != 0u) return 1u;
    const auto     pit   = in.find("step.positions");
    const bool     has_p = pit != in.end() && (pit->second.size() % 4u) == 0u;
    const size_t   ns    = rit->second.size() / 4u;
    std::vector<int32_t> slots(ns), pos(has_p ? pit->second.size() / 4u : 0u);
    if (ns != 0u) std::memcpy(slots.data(), rit->second.data(), ns * 4u);
    if (!pos.empty()) std::memcpy(pos.data(), pit->second.data(), pos.size() * 4u);
    return chats_in_step(slots.data(), ns, has_p ? pos.data() : nullptr, pos.size(), static_cast<uint32_t>(ns));
}

// Each step: the counted layer from the step graph's index ops, and a step the MME indexer has no plan for (row count
// under its floor), whose counted layer takes the slow score.
template <class Layers, class Inputs>
void note_step(const Layers& layers, bool no_plan, const Inputs& in) {
    if (layer() < 0) set_layer(first_cand_layer(layers));
    if (no_plan && layer() >= 0) say(Path::kSlow, "no matrix plan for this row count", step_chats(in));
}

}  // namespace banz::core::key_search::idx_paths
