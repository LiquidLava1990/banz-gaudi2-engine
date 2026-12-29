#pragma once
// Which Qwen4 prompt pieces print the time split of BANZ_PF_BREAKDOWN: "1" pieces of 256 rows and more, "2" every piece.
#include <cstdint>

namespace banz {

inline bool pf_breakdown_wanted(const char* flag, uint32_t rows) noexcept {
    if (flag == nullptr) return false;
    return flag[0] == '2' || (flag[0] == '1' && rows >= 256u);
}

}  // namespace banz
