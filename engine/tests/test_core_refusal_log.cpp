// RefusalLog (engine/include/banz/core/refusal_log.hpp): the first refusal of each reason on each unit prints one line,
// later ones are counted, a reason's count prints again at 64, 128, ...; safe from several threads.
#include "banz/core/refusal_log.hpp"

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;

void expect(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

// Everything the log wrote to its file.
std::string read_all(std::FILE* f) {
    std::fflush(f);
    std::rewind(f);
    std::string text;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), f) != nullptr) text += buf;
    return text;
}

size_t lines_with(const std::string& text, const std::string& needle) {
    size_t n = 0u;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1u)) ++n;
    return n;
}

void check_once_per_reason_and_unit() {
    std::FILE* f = std::tmpfile();
    banz::core::RefusalLog log("grouped MoE", f);
    const bool first = log.note("scratch alloc", 3u);
    const bool again = log.note("scratch alloc", 3u);
    const bool other_unit = log.note("scratch alloc", 4u);
    const bool other_reason = log.note("bucket table", 3u);
    const std::string text = read_all(f);
    std::fclose(f);
    expect(first && !again && other_unit && other_reason,
           "once: first of (reason, layer) prints, the same pair again does not, a new layer or reason does");
    expect(lines_with(text, "[REFUSAL] grouped MoE layer 3: scratch alloc") == 1u &&
               lines_with(text, "[REFUSAL] grouped MoE layer 4: scratch alloc") == 1u &&
               lines_with(text, "[REFUSAL] grouped MoE layer 3: bucket table") == 1u,
           "once: each printed line names the part, the layer and the reason");
    expect(log.count("scratch alloc") == 3u && log.count("bucket table") == 1u && log.total() == 4u,
           "once: every refusal is counted, printed or not");
    expect(log.summary() == "bucket table x1; scratch alloc x3", "once: summary lists every reason with its count");
}

void check_counts_print_at_powers_of_two() {
    std::FILE* f = std::tmpfile();
    banz::core::RefusalLog log("grouped MoE", f);
    for (int i = 0; i < 300; ++i) log.note("scratch alloc", 7u);
    const std::string text = read_all(f);
    std::fclose(f);
    expect(lines_with(text, "scratch alloc now 64 times") == 1u && lines_with(text, "now 128 times") == 1u &&
               lines_with(text, "now 256 times") == 1u && lines_with(text, "[REFUSAL]") == 4u,
           "counts: one line for the first refusal, then the count at 64, 128 and 256 only");
}

void check_threads() {
    std::FILE* f = std::tmpfile();
    banz::core::RefusalLog log("grouped MoE", f);
    std::vector<std::thread> pool;
    for (uint32_t t = 0u; t < 4u; ++t) {
        pool.emplace_back([&log, t] {
            for (uint32_t i = 0u; i < 1000u; ++i) log.note("decode", t * 10u + (i % 10u));
        });
    }
    for (auto& th : pool) th.join();
    const std::string text = read_all(f);
    std::fclose(f);
    expect(log.total() == 4000u && lines_with(text, "[REFUSAL] grouped MoE layer ") == 40u,
           "threads: 4 x 1000 notes counted, 40 (reason, layer) firsts printed once each");
}

}  // namespace

int main() {
    check_once_per_reason_and_unit();
    check_counts_print_at_powers_of_two();
    check_threads();
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
