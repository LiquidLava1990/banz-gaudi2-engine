// Which prompt pieces print their time split: BANZ_PF_BREAKDOWN=1 from 256 rows up, =2 every piece, anything else none.
#include "banz/qwen4_pf_breakdown.hpp"

#include <cstdio>

int main() {
    struct Case { const char* flag; unsigned rows; bool want; };
    const Case cases[] = {{nullptr, 4096, false}, {"", 4096, false}, {"0", 4096, false}, {"1", 255, false}, {"1", 256, true},
                          {"2", 1, true},          {"2", 59, true},  {"2", 4096, true},  {"x", 4096, false}};
    int bad = 0;
    for (const Case& c : cases) {
        if (banz::pf_breakdown_wanted(c.flag, c.rows) == c.want) continue;
        ++bad;
        std::printf("flag %s rows %u: want %d\n", c.flag ? c.flag : "(unset)", c.rows, int(c.want));
    }
    std::printf("prompt time split: %d failed\n", bad);
    return bad ? 1 : 0;
}
