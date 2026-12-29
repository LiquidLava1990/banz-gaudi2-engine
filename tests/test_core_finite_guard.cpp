// The core non-finite step guard (banz/core/finite_guard.hpp): the switch (on unless 0 or off), the scan of a step's
// per row values (first bad row, count of bad rows; NaN, +inf and -inf are bad, -0 and subnormals are not), and the
// step latch that keeps the first layer a rank saw bad, its first bad row and the message that refuses the step.
#include "banz/core/finite_guard.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

namespace fg = banz::core::finite;

constexpr float kNan  = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf  = std::numeric_limits<float>::infinity();
constexpr float kTiny = std::numeric_limits<float>::denorm_min();

std::vector<float> rows_of(uint32_t rows, uint32_t per_row) {
    std::vector<float> v(size_t(rows) * per_row);
    for (size_t i = 0; i < v.size(); ++i) v[i] = 0.125f * float(i % 7u) - 0.25f;
    return v;
}

void test_switch() {
    check(fg::parse_switch(nullptr), "unset is on");
    check(fg::parse_switch(""), "empty is on");
    check(fg::parse_switch("1"), "1 is on");
    check(fg::parse_switch("on"), "on is on");
    check(!fg::parse_switch("0"), "0 is off");
    check(!fg::parse_switch("off"), "off is off");
    check(fg::parse_switch("2"), "anything else stays on (the guard fails safe)");
}

void test_value_rule() {
    check(fg::bad_value(kNan), "NaN is bad");
    check(fg::bad_value(-kNan), "negative NaN is bad");
    check(fg::bad_value(kInf), "+inf is bad");
    check(fg::bad_value(-kInf), "-inf is bad");
    check(!fg::bad_value(0.0f) && !fg::bad_value(-0.0f), "zeros are finite");
    check(!fg::bad_value(kTiny), "a subnormal is finite");
    check(!fg::bad_value(std::numeric_limits<float>::max()), "the largest float is finite");
}

void test_scan_clean_and_empty() {
    const std::vector<float> v = rows_of(8u, 6u);
    check(fg::first_bad_row(v.data(), 8u, 6u) == -1, "finite rows give -1");
    check(fg::bad_rows(v.data(), 8u, 6u) == 0u, "finite rows count 0");
    check(fg::first_bad_row(nullptr, 8u, 6u) == -1, "no data gives -1");
    check(fg::first_bad_row(v.data(), 0u, 6u) == -1, "no rows gives -1");
    check(fg::first_bad_row(v.data(), 8u, 0u) == -1, "no values a row gives -1");
}

void test_scan_finds_rows() {
    std::vector<float> v = rows_of(8u, 6u);
    v[3u * 6u + 2u] = kNan;
    v[6u * 6u + 5u] = -kInf;
    check(fg::first_bad_row(v.data(), 8u, 6u) == 3, "first bad row is 3");
    check(fg::bad_rows(v.data(), 8u, 6u) == 2u, "two bad rows");
    check(fg::first_bad_row(v.data(), 3u, 6u) == -1, "rows past the count are not read");
    std::vector<float> last = rows_of(2048u, 6u);
    last.back() = kInf;
    check(fg::first_bad_row(last.data(), 2048u, 6u) == 2047, "the last value of a wide step is read");
}

void test_latch_keeps_first_layer() {
    fg::StepLatch latch;
    std::vector<float> ok = rows_of(8u, 6u);
    std::vector<float> bad7 = ok;
    bad7[4u * 6u] = kNan;
    bad7[5u * 6u + 1u] = kNan;
    std::vector<float> bad9 = ok;
    bad9[0] = kInf;
    check(!latch.note(5, ok.data(), 8u, 6u) && !latch.tripped(), "a finite layer leaves the latch open");
    check(latch.note(7, bad7.data(), 8u, 6u) && latch.tripped(), "a bad layer trips the latch");
    check(!latch.note(9, bad9.data(), 8u, 6u), "a later bad layer does not move the latch");
    check(latch.layer == 7 && latch.row == 4 && latch.rows_bad == 2u && latch.rows == 8u, "layer 7, row 4, 2 of 8");
    const std::string m = latch.message(1u, "router weights");
    check(m.find("rank 1") != std::string::npos, "message names the rank");
    check(m.find("layer 7") != std::string::npos, "message names the layer");
    check(m.find("row 4") != std::string::npos && m.find("2 of 8 rows") != std::string::npos, "message names the rows");
    check(m.find("router weights") != std::string::npos, "message names what was read");
    check(m.find("refused") != std::string::npos, "message says the step is refused");
    latch.reset();
    check(!latch.tripped() && latch.layer == -1 && latch.row == -1 && latch.rows_bad == 0u, "reset clears the latch");
}

void test_latch_ignores_negative_layer() {
    fg::StepLatch latch;
    std::vector<float> bad = rows_of(4u, 6u);
    bad[0] = kNan;
    check(!latch.note(-1, bad.data(), 4u, 6u) && !latch.tripped(), "a record without a layer is not latched");
}

}  // namespace

int main() {
    test_switch();
    test_value_rule();
    test_scan_clean_and_empty();
    test_scan_finds_rows();
    test_latch_keeps_first_layer();
    test_latch_ignores_negative_layer();
    std::printf("SUMMARY test_core_finite_guard: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
