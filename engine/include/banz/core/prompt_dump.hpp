// Core prompt dump (BANZ_CORE_PROMPT_DUMP=<folder>, off when unset): after a long prompt the caller reads what the
// prompt left (its key and value rows, index keys, the last row's answer, the drafter's input rows) and writes each part
// as raw bytes under the folder, so two ways of reading the same prompt compare on the host byte for byte. Debug only:
// it reads the card after the prompt, never inside a step. At most `max_prompts` prompts a worker, each of at least
// `min_rows` rows (BANZ_CORE_PROMPT_DUMP_MIN, default 8192), only at a prompt's end (PromptDumpLatch). With
// BANZ_CORE_PROMPT_DUMP_AT=<rows> also after the prompt piece that ends at exactly that many rows (what the lower rows
// left for the next piece), at most `max_pieces` a worker. No model facts here: the caller names the parts and gives
// the row addresses.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace banz::core {

inline constexpr const char* kPromptDumpEnv    = "BANZ_CORE_PROMPT_DUMP";
inline constexpr const char* kPromptDumpMinEnv = "BANZ_CORE_PROMPT_DUMP_MIN";
inline constexpr const char* kPromptDumpAtEnv  = "BANZ_CORE_PROMPT_DUMP_AT";

struct PromptDumpConfig {
    std::string dir;                // empty: off
    uint32_t    min_rows    = 8192u;
    uint32_t    max_prompts = 4u;   // a worker's prompts dumped at most (a read alone, again, then two at once)
    uint32_t    at_rows     = 0u;   // >0: also after the prompt piece ending at this many rows; 0: off
    uint32_t    max_pieces  = 6u;   // a worker's piece end dumps at most

    bool on() const noexcept { return !dir.empty(); }
};

// A row count from `text`: `fallback` when unset, empty, unreadable or 0.
inline uint32_t parse_dump_rows(const char* text, uint32_t fallback) {
    if (text == nullptr || text[0] == '\0') return fallback;
    char*               end = nullptr;
    const unsigned long v   = std::strtoul(text, &end, 10);
    return (end != nullptr && *end == '\0' && v > 0ul && v <= 0xFFFFFFFFul) ? static_cast<uint32_t>(v) : fallback;
}

// `dir` unset or empty: off. `min` unset, empty or unreadable: 8192; at least 1. `at` unset, empty or unreadable: no
// piece end dump.
inline PromptDumpConfig parse_prompt_dump(const char* dir, const char* min, const char* at = nullptr) {
    PromptDumpConfig c;
    if (dir == nullptr || dir[0] == '\0') return c;
    c.dir      = dir;
    c.min_rows = parse_dump_rows(min, c.min_rows);
    c.at_rows  = parse_dump_rows(at, 0u);
    return c;
}

inline const PromptDumpConfig& prompt_dump_config() {
    static const PromptDumpConfig c =
        parse_prompt_dump(std::getenv(kPromptDumpEnv), std::getenv(kPromptDumpMinEnv), std::getenv(kPromptDumpAtEnv));
    return c;
}

// Which prompts a worker dumps: an answer row is a prompt's end when its step also carried prompt rows of its slot (rows
// asking no answer: the prompt's last piece), when it is its slot's first, or when it lies more than kPromptDumpStepMax
// rows after the slot's last one (a new chat); it is dumped when it is a prompt's end of at least `min_rows` rows and the
// worker has dumped fewer than `max_prompts`. An answer step carries answer rows only (one, or a run verifying drafts),
// so a draft rollback (an end at or below the last) is no new prompt (cmp1b: two rollbacks of read 1 took the dumps
// meant for read 2). The number of the prompt (0, 1, ...) when taken, -1 when not. Every answer row must pass through
// take. Piece end dumps (take_piece) are numbered from kPromptDumpPieceBase so their files sort apart. Shared by the
// workers.
inline constexpr uint32_t kPromptDumpStepMax   = 64u;
inline constexpr int      kPromptDumpPieceBase = 100;

class PromptDumpLatch {
public:
    int take(uint32_t worker, uint32_t slot, uint32_t end, bool prompt_rows, const PromptDumpConfig& c) {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto [it, first] = last_.try_emplace(std::make_pair(worker, slot), end);
        const uint32_t         last   = it->second;
        it->second                    = end;
        const bool fresh = first || prompt_rows || (end > last && end - last > kPromptDumpStepMax);
        if (!fresh || end < c.min_rows) return -1;
        uint32_t& n = count_[worker];
        if (n >= c.max_prompts) return -1;
        return static_cast<int>(n++);
    }

    // A piece end dump: the step's last row of a slot ends the prompt rows at exactly `at_rows` and asks no answer.
    // kPromptDumpPieceBase + n when taken (at most `max_pieces` a worker), -1 when not.
    int take_piece(uint32_t worker, uint32_t end, bool answer, const PromptDumpConfig& c) {
        if (c.at_rows == 0u || end != c.at_rows || answer) return -1;
        const std::lock_guard<std::mutex> lock(mu_);
        uint32_t& n = pieces_[worker];
        if (n >= c.max_pieces) return -1;
        return kPromptDumpPieceBase + static_cast<int>(n++);
    }

private:
    std::mutex                                       mu_;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> last_;
    std::map<uint32_t, uint32_t>                     count_;
    std::map<uint32_t, uint32_t>                     pieces_;
};

inline PromptDumpLatch& prompt_dump_latch() {
    static PromptDumpLatch latch;
    return latch;
}

// A row gives an answer (and so may end a prompt) when it asks for logits, greedy or top k: serving rows ask greedy or
// top k only, logits only under a mask (cmp1 found no dump with logits alone).
inline bool answer_row(bool want_logits, bool want_greedy, bool want_topk) noexcept {
    return want_logits || want_greedy || want_topk;
}

// Rows a worker handed on, by (slot, position), the newest `keep` positions a slot (the drafter's input rows, so a dump
// shows what it was fed). take returns the rows of [from, to) in position order and empties the slot.
class RowStore {
public:
    struct Taken {
        std::vector<int32_t>  positions;
        std::vector<uint16_t> rows;
    };

    explicit RowStore(size_t keep) : keep_(keep) {}

    void put(uint32_t worker, uint32_t slot, int32_t position, const std::vector<uint16_t>& row) {
        const std::lock_guard<std::mutex> lock(mu_);
        std::map<int32_t, std::vector<uint16_t>>& at = rows_[std::make_pair(worker, slot)];
        at[position] = row;
        while (at.size() > keep_) at.erase(at.begin());
    }

    Taken take(uint32_t worker, uint32_t slot, int32_t from, int32_t to) {
        const std::lock_guard<std::mutex> lock(mu_);
        Taken      out;
        const auto it = rows_.find(std::make_pair(worker, slot));
        if (it == rows_.end()) return out;
        for (const auto& [pos, row] : it->second) {
            if (pos < from || pos >= to) continue;
            out.positions.push_back(pos);
            out.rows.insert(out.rows.end(), row.begin(), row.end());
        }
        rows_.erase(it);
        return out;
    }

private:
    size_t                                                                        keep_;
    std::mutex                                                                    mu_;
    std::map<std::pair<uint32_t, uint32_t>, std::map<int32_t, std::vector<uint16_t>>> rows_;
};

// Runs of rows lying back to back in memory: (first index, rows) over `vas` in order, `row_bytes` apart; a 0 address
// (a row the caller could not place) is a run of its own so the caller can say so.
inline std::vector<std::pair<size_t, size_t>> contiguous_runs(const std::vector<uint64_t>& vas, uint64_t row_bytes) {
    std::vector<std::pair<size_t, size_t>> runs;
    for (size_t i = 0u; i < vas.size(); ++i) {
        const bool joins = !runs.empty() && vas[i] != 0u && vas[i - 1u] != 0u && vas[i] == vas[i - 1u] + row_bytes;
        if (joins) {
            ++runs.back().second;
        } else {
            runs.emplace_back(i, 1u);
        }
    }
    return runs;
}

// The file of one part: "<dir>/p<prompt>_w<worker>_<part>.bin".
inline std::string prompt_dump_path(const std::string& dir, int prompt, uint32_t worker, const std::string& part) {
    return dir + "/p" + std::to_string(prompt) + "_w" + std::to_string(worker) + "_" + part + ".bin";
}

// Writes `bytes` at `path` (replacing it); false with the reason.
inline bool write_dump_part(const std::string& path, const void* data, size_t bytes, std::string* err) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        if (err != nullptr) *err = "prompt dump: cannot open " + path;
        return false;
    }
    const bool ok = bytes == 0u || std::fwrite(data, 1u, bytes, f) == bytes;
    const bool closed = std::fclose(f) == 0;
    if ((!ok || !closed) && err != nullptr) *err = "prompt dump: short write to " + path;
    return ok && closed;
}

}  // namespace banz::core
