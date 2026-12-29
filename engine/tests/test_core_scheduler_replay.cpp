// Replays recorded schedules (engine/tests/data/sched/*.jsonl) through the core scheduler under the settings each
// recording names in its config line. A file passes when every plan and every log rule line matches.
#include "banz/core/sched_trace.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    namespace tr = banz::core::sched::trace;
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <trace.jsonl>...\n", argv[0]);
        return 2;
    }
    int bad = 0;
    for (int i = 1; i < argc; ++i) {
        std::vector<tr::Record> recs;
        std::string             why;
        if (tr::load(argv[i], recs, why)) why = tr::replay(recs);
        std::printf("%s %s (%zu lines)%s%s\n", why.empty() ? "PASS" : "FAIL", argv[i], recs.size(),
                    why.empty() ? "" : ": ", why.c_str());
        bad += why.empty() ? 0 : 1;
    }
    std::printf("%s: %d of %d recordings equal\n", bad == 0 ? "PASS" : "FAIL", argc - 1 - bad, argc - 1);
    return bad == 0 ? 0 : 1;
}
