// A log line once for every row count of a plan (core, any model). A bit a row count is not enough: with 64 bits all plans
// of 64 rows and more share one, and the 64 row plan of a start hid the line of the 2,048 row plan (card session xw1).
#pragma once

#include <cstdint>
#include <unordered_set>

namespace banz::core {

class RowsOnce {
public:
    bool first(uint32_t rows) { return seen_.insert(rows).second; }

private:
    std::unordered_set<uint32_t> seen_;
};

}  // namespace banz::core
