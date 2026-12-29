// Core: the proof that a kernel variant RAN (BANZ_TPC_VARIANTS), not only loaded. The load line
// (ge::tpc_variant_read_note) shows a loader read the variant's file at boot; a step executor keeps this book of the
// launches of every kernel the switch maps, so a run log shows the variant was used:
//   [TPC_VARIANTS] ran <variant>.o for <kernel> (op <op>, layer <L>, rows <R>)   at the kernel's first launch
//   [TPC_VARIANTS] launches <variant>.o for <kernel>: <N> (so far)               at 16, 32, 64, ... launches
//   [TPC_VARIANTS] launches <variant>.o for <kernel>: <N> (end)                  when the executor ends
// No switch of its own: a book without rows (no variant loaded, or not rank 0) is empty and costs one test a chain
// segment. Model free.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::variant_runs {

inline constexpr uint64_t kFirstCountLine = 16u;

struct Row {
    std::string kernel;                        // the name the loads and the step ops ask for
    std::string variant;                       // the ELF stem read in its place
    uint64_t    launches        = 0u;
    uint64_t    next_count_line = kFirstCountLine;
    std::string first_line;                    // the ran line, once noted
};

inline std::string ran_line(const Row& r, std::string_view op, int32_t layer, uint32_t rows) {
    return "[TPC_VARIANTS] ran " + r.variant + ".o for " + r.kernel + " (op " + std::string(op) + ", layer " +
           std::to_string(layer) + ", rows " + std::to_string(rows) + ")";
}

inline std::string count_line(const Row& r, const char* when) {
    return "[TPC_VARIANTS] launches " + r.variant + ".o for " + r.kernel + ": " + std::to_string(r.launches) + " (" +
           when + ")";
}

class Book {
public:
    Book() = default;
    explicit Book(const std::vector<std::pair<std::string, std::string>>& kernel_variant) {
        rows_.reserve(kernel_variant.size());
        for (const auto& [kernel, variant] : kernel_variant) {
            Row r;
            r.kernel  = kernel;
            r.variant = variant;
            rows_.push_back(std::move(r));
        }
    }

    bool                    empty() const noexcept { return rows_.empty(); }
    const std::vector<Row>& rows() const noexcept { return rows_; }

    // The row of `kernel`, or -1 when the switch does not map it.
    int find(std::string_view kernel) const noexcept {
        for (size_t i = 0u; i < rows_.size(); ++i) {
            if (rows_[i].kernel == kernel) return static_cast<int>(i);
        }
        return -1;
    }

    // One launch of row `i`: the line to print ("" for none): the ran line at the first launch, a count line at 16,
    // 32, 64, ... launches. A row outside the book counts nothing.
    std::string note(int i, std::string_view op, int32_t layer, uint32_t rows) {
        if (i < 0 || static_cast<size_t>(i) >= rows_.size()) return {};
        Row& r = rows_[static_cast<size_t>(i)];
        ++r.launches;
        if (r.launches == 1u) {
            r.first_line = ran_line(r, op, layer, rows);
            return r.first_line;
        }
        if (r.launches != r.next_count_line) return {};
        r.next_count_line *= 2u;
        return count_line(r, "so far");
    }

    // One count line a row that launched, for the executor's end.
    std::vector<std::string> end_lines() const {
        std::vector<std::string> out;
        for (const Row& r : rows_) {
            if (r.launches > 0u) out.push_back(count_line(r, "end"));
        }
        return out;
    }

private:
    std::vector<Row> rows_;
};

}  // namespace banz::core::variant_runs
