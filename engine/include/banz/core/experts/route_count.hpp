// SPDX-License-Identifier: Apache-2.0
#pragma once
// Expert pick counts per layer, for planning a fixed expert placement (diagnostic, off by default).
//
// The setting a model names (RouteCountNames::env, a folder) turns it on. Rank 0 of the main model only (the expert
// loop has its routes on the host there anyway). Picks of every (layer, expert) are counted apart for prompt steps (64
// or more rows) and for decode steps. Every kWindowSteps steps the window is written to <dir>/route_count_<pid>.txt
// (appended) and cleared, so windows of different prompts can be compared: fit a placement on some windows, score it on
// others.
// Line format: "<window> <prompt|decode> <layer> <steps> <count of expert 0> ... <count of expert n-1>".
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace banz::core::experts {

struct RouteCountNames {
    const char* env;  // the setting that names the folder
    const char* tag;  // the model's word in the log line
};

class RouteCount {
public:
    static constexpr uint32_t kMaxLayers   = 64u;
    static constexpr uint32_t kMaxExperts  = 512u;
    static constexpr uint32_t kWindowSteps = 64u;
    static constexpr uint32_t kPromptRows  = 64u;

    RouteCount(std::string dir, const RouteCountNames& names) : dir_(std::move(dir)), names_(names) {}
    ~RouteCount() { flush(); }
    RouteCount(const RouteCount&)            = delete;
    RouteCount& operator=(const RouteCount&) = delete;

    // The count into the folder the setting names; none when it is unset or empty.
    static std::unique_ptr<RouteCount> from_env(const RouteCountNames& names) {
        const char* dir = std::getenv(names.env);
        if (dir == nullptr || dir[0] == '\0') return nullptr;
        return std::make_unique<RouteCount>(dir, names);
    }

    // One layer's routes: rows x top_k global expert ids, negative ids are padding.
    void record(int32_t lid, bool step_start, const int32_t* ids, uint32_t rows, uint32_t top_k) {
        if (ids == nullptr || lid < 0 || static_cast<uint32_t>(lid) >= kMaxLayers || rows == 0u) return;
        if (step_start && ++steps_ % kWindowSteps == 0u) flush();
        Table& t = rows >= kPromptRows ? prompt_ : decode_;
        Row& row = t[static_cast<size_t>(lid)];
        if (row.counts.empty()) row.counts.assign(kMaxExperts, 0u);
        ++row.steps;
        for (size_t i = 0u, n = size_t(rows) * top_k; i < n; ++i) {
            const int32_t e = ids[i];
            if (e >= 0 && static_cast<uint32_t>(e) < kMaxExperts) ++row.counts[static_cast<size_t>(e)];
            if (e >= 0) top_ = e > top_ ? e : top_;
        }
    }

private:
    struct Row {
        uint32_t              steps = 0u;
        std::vector<uint32_t> counts;
    };
    using Table = std::array<Row, kMaxLayers>;

    void write_table(std::FILE* f, const char* kind, Table& t) {
        for (uint32_t lid = 0u; lid < kMaxLayers; ++lid) {
            Row& row = t[lid];
            if (row.steps == 0u) continue;
            std::fprintf(f, "%u %s %u %u", window_, kind, lid, row.steps);
            for (int32_t e = 0; e <= top_; ++e) std::fprintf(f, " %u", row.counts[static_cast<size_t>(e)]);
            std::fputc('\n', f);
            row.steps = 0u;
            row.counts.assign(kMaxExperts, 0u);
        }
    }

    void flush() {
        if (top_ < 0) return;
        const std::string path = dir_ + "/route_count_" + std::to_string(static_cast<long>(getpid())) + ".txt";
        std::FILE* f = std::fopen(path.c_str(), "a");
        if (f == nullptr) {
            std::fprintf(stderr, "[WARN] %s route_count: cannot append %s; check %s\n", names_.tag, path.c_str(),
                         names_.env);
            return;
        }
        write_table(f, "prompt", prompt_);
        write_table(f, "decode", decode_);
        std::fclose(f);
        ++window_;
    }

    std::string     dir_;
    RouteCountNames names_;
    Table       prompt_{};
    Table       decode_{};
    uint32_t    steps_  = 0u;
    uint32_t    window_ = 0u;
    int32_t     top_    = -1;
};

// A step of the main model on rank 0: the only one counted (a draft plan has at most 8 layers).
inline bool route_count_step(uint32_t rank, size_t plan_layers) noexcept { return rank == 0u && plan_layers > 8u; }

} // namespace banz::core::experts
