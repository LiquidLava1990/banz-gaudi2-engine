// The core fresh memory fill (banz/core/fresh_fill.hpp): the switch (off unless 1 or on), 0xFF bytes read as NaN in
// bf16, f16, f32, FP8 E4M3 and E5M2, the merge of noted spans, and the fill through a fake card: every noted byte
// becomes 0xFF, no byte outside, copies of at most one chunk, the idle wait first, a failure named and the notes
// cleared either way.
#include "banz/core/fresh_fill.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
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

namespace ff = banz::core::fresh_fill;

// A card of `size` bytes at address kBase, holding 0x11 everywhere until written.
struct FakeCard {
    static constexpr uint64_t kBase = 0x100000u;
    std::vector<uint8_t>      mem;
    std::vector<uint8_t>      host;
    std::vector<uint64_t>     copy_sizes;
    bool                      idle_ok    = true;
    bool                      idle_first = false;  // the idle wait came before the first copy
    int                       fail_copy  = -1;     // this copy fails (-1: none)

    FakeCard(uint64_t size, uint64_t chunk) : mem(size, 0x11u), host(chunk, 0u) {}

    ff::Port port() {
        ff::Port p;
        p.chunk = host.size();
        p.host  = [this]() { return host.data(); };
        p.idle  = [this](std::string* err) {
            idle_first = copy_sizes.empty();
            if (!idle_ok && err != nullptr) *err = "card busy";
            return idle_ok;
        };
        p.copy = [this](uint64_t va, uint64_t n, std::string* err) {
            if (static_cast<int>(copy_sizes.size()) == fail_copy) {
                if (err != nullptr) *err = "copy failed";
                return false;
            }
            copy_sizes.push_back(n);
            std::memcpy(mem.data() + (va - kBase), host.data(), static_cast<size_t>(n));
            return true;
        };
        return p;
    }

    size_t count(uint8_t v, uint64_t from, uint64_t to) const {
        size_t n = 0u;
        for (uint64_t i = from; i < to; ++i) n += mem[static_cast<size_t>(i)] == v ? 1u : 0u;
        return n;
    }
};

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t bits = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void test_switch() {
    check(!ff::parse_switch(nullptr), "unset is off");
    check(!ff::parse_switch(""), "empty is off");
    check(ff::parse_switch("1"), "1 is on");
    check(ff::parse_switch("on"), "on is on");
    check(!ff::parse_switch("0"), "0 is off");
    check(!ff::parse_switch("yes"), "anything else is off");
}

// 0xFF bytes are NaN in every type a read before a write would see.
void test_fill_byte_is_nan() {
    uint8_t b[4];
    std::memset(b, ff::kFillByte, sizeof(b));
    float f32 = 0.0f;
    std::memcpy(&f32, b, sizeof(f32));
    check(std::isnan(f32), "f32 0xFFFFFFFF is NaN");
    uint16_t h = 0u;
    std::memcpy(&h, b, sizeof(h));
    check(std::isnan(bf16_bits_to_f32(h)), "bf16 0xFFFF is NaN");
    check((h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u, "f16 0xFFFF is NaN (exponent all ones, mantissa not 0)");
    const uint8_t fp8 = b[0];
    check((fp8 & 0x7Fu) == 0x7Fu, "FP8 E4M3 0xFF is its NaN (S.1111.111)");
    check((fp8 & 0x7Cu) == 0x7Cu && (fp8 & 0x03u) != 0u, "FP8 E5M2 0xFF is NaN (exponent all ones, mantissa not 0)");
}

void test_merge() {
    ff::Notes n;
    n.note(0x1000u, 0x100u, "a");
    n.note(0x1080u, 0x100u, "b");   // overlaps a
    n.note(0x1180u, 0x80u, "c");    // touches b
    n.note(0x3000u, 0x10u, "d");
    n.note(0x2000u, 0u, "empty");   // ignored
    n.note(0u, 0x10u, "null");      // ignored
    n.note(~0ull - 4u, 0x10u, "wraps");  // ignored
    const std::vector<ff::Span> m = n.merged();
    check(m.size() == 2u, "overlapping and touching spans merge, empty, null and wrapping are dropped");
    check(m.size() == 2u && m[0].va == 0x1000u && m[0].bytes == 0x200u && m[0].what == "a", "merged span bounds");
    check(m.size() == 2u && m[1].va == 0x3000u && m[1].bytes == 0x10u, "separate span kept");
    ff::Notes inside;
    inside.note(0x1000u, 0x1000u, "outer");
    inside.note(0x1100u, 0x10u, "inner");
    const std::vector<ff::Span> mi = inside.merged();
    check(mi.size() == 1u && mi[0].bytes == 0x1000u, "a span inside another does not shrink it");
}

void test_fill_exact_bytes() {
    FakeCard card(0x10000u, 0x400u);
    ff::Notes n;
    n.note(FakeCard::kBase + 0x100u, 0x900u, "moe_gu");
    n.note(FakeCard::kBase + 0x800u, 0x300u, "moe_rout");  // overlaps: one span to 0xB00, copies 0x400, 0x400, 0x200
    n.note(FakeCard::kBase + 0x8000u, 0x10u, "scratch");
    std::string err;
    const ff::Result r = ff::fill(n, card.port(), &err);
    check(r.ok && err.empty(), "fill succeeds");
    check(r.spans == 2u && r.bytes == 0xA00u + 0x10u, "spans and bytes counted once");
    check(card.count(0xFFu, 0x100u, 0xB00u) == 0xA00u, "every noted byte is 0xFF");
    check(card.count(0xFFu, 0x8000u, 0x8010u) == 0x10u, "the second span is 0xFF");
    check(card.count(0x11u, 0u, 0x100u) == 0x100u && card.count(0x11u, 0xB00u, 0x8000u) == 0x7500u &&
              card.count(0x11u, 0x8010u, 0x10000u) == 0x10000u - 0x8010u,
          "no byte outside the spans is written");
    bool small = true;
    for (uint64_t s : card.copy_sizes) small = small && s <= 0x400u;
    check(small && r.copies == card.copy_sizes.size() && r.copies == 4u, "copies of at most one chunk");
    check(card.idle_first, "the card is idle before the first copy");
    check(n.empty(), "notes cleared after the fill");
    const ff::Result again = ff::fill(n, card.port(), &err);
    check(again.ok && again.spans == 0u && card.copy_sizes.size() == 4u, "a fill with no notes copies nothing");
}

void test_failures() {
    FakeCard busy(0x1000u, 0x100u);
    busy.idle_ok = false;
    ff::Notes n;
    n.note(FakeCard::kBase, 0x200u, "arena");
    std::string err;
    ff::Result r = ff::fill(n, busy.port(), &err);
    check(!r.ok && err == "card busy" && busy.copy_sizes.empty(), "an idle wait that fails writes nothing");
    check(n.empty(), "notes cleared after a failed fill");

    FakeCard broken(0x1000u, 0x100u);
    broken.fail_copy = 1;
    n.note(FakeCard::kBase, 0x300u, "arena");
    err.clear();
    r = ff::fill(n, broken.port(), &err);
    check(!r.ok && err == "copy failed" && r.copies == 1u, "a failed copy stops the fill and names why");
    check(ff::line(2u, 8u, r, err).find("FAILED: copy failed") != std::string::npos, "the log line names the failure");

    ff::Port none;
    n.note(FakeCard::kBase, 0x10u, "arena");
    err.clear();
    r = ff::fill(n, none, &err);
    check(!r.ok && err.find("port") != std::string::npos, "an empty port is refused");
}

void test_line() {
    ff::Result r;
    r.spans = 41u;
    r.bytes = 123456u;
    const std::string s = ff::line(2u, 8u, r, "");
    check(s == "[FRESH_FILL] rank 2 rows 8: 41 spans, 123456 B filled with 0xFF before the first launch "
               "(BANZ_CORE_FRESH_FILL)",
          "log line names rank, rows, spans and bytes");
}

}  // namespace

int main() {
    test_switch();
    test_fill_byte_is_nan();
    test_merge();
    test_fill_exact_bytes();
    test_failures();
    test_line();
    std::printf("test_core_fresh_fill: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
