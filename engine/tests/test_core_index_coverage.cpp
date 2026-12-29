// CPU test of the common core's index coverage (banz/core/index_coverage.hpp) at shapes no model uses yet: per layer
// borrow marks, ring place 0 put back by an own write only, and the count of steps that read every token.
#include "banz/core/index_coverage.hpp"

#include <cstdio>

using banz::core::IndexGap;
static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

static void per_layer_marks() {
    banz::core::IndexCoverage<8u, 128u, 32u> c;
    c.configure(2u);
    c.borrowed(0u);
    for (uint32_t layer = 0u; layer < 31u; ++layer) c.wrote_layer(layer, 0u, 0u, 1025u);
    check(c.gap(0u, 1025u) == IndexGap::kRawKeyLost, "one layer not yet put back keeps the mark (32 layers)");
    c.wrote_layer(31u, 0u, 0u, 1025u);
    check(c.covers(0u, 1025u), "the last layer's own write clears it");
}

static void ring_place0_only() {
    banz::core::IndexCoverage<8u, 128u, 2u> c;
    c.configure(1u);
    for (uint32_t layer = 0u; layer < 2u; ++layer) c.wrote_layer(layer, 0u, 0u, 1024u);
    c.borrowed(0u);
    for (uint32_t layer = 0u; layer < 2u; ++layer) c.wrote_layer(layer, 0u, 1024u, 0u);
    check(c.gap(0u, 1025u) == IndexGap::kRawKeyLost, "an empty write puts nothing back");
    for (uint32_t layer = 0u; layer < 2u; ++layer) c.wrote_layer(layer, 0u, 1024u, 3u);
    check(c.covers(0u, 1027u), "a write that starts at ring place 0 puts it back");
    c.borrowed(0u);
    for (uint32_t layer = 0u; layer < 2u; ++layer) c.wrote_layer(layer, 0u, 1027u, 2u);
    check(c.gap(0u, 1029u) == IndexGap::kRawKeyLost, "a write inside one ring turn does not");
    for (uint32_t layer = 0u; layer < 2u; ++layer) c.wrote_layer(layer, 0u, 1029u, 124u);
    check(c.covers(0u, 1153u), "a write that crosses ring place 0 does");
}

static void gap_stats() {
    banz::core::IndexGapStats s;
    s.note(IndexGap::kNone);
    s.note(IndexGap::kRawKeyLost);
    s.note(IndexGap::kKeysBehind);
    s.note(IndexGap::kKeysBehind);
    check(s.steps() == 3u && s.count(IndexGap::kKeysBehind) == 2u && s.count(IndexGap::kRawKeyLost) == 1u,
          "steps are counted by gap, a step with no gap is not");
    check(s.count(IndexGap::kNone) == 0u, "none is never counted");
}

int main() {
    per_layer_marks();
    ring_place0_only();
    gap_stats();
    std::printf("core index coverage: %d failed\n", failures);
    return failures != 0;
}
