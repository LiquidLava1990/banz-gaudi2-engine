// The one set of switch readers (core/switch_text.hpp) against the hand written forms it replaces, over every text a
// setting is likely to hold: empty, signs, blanks, letters after a number, edges of the ranges, and too long numbers.
#include "banz/core/switch_text.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace sw = banz::core::sw;
namespace {

constexpr const char* kName = "BANZ_TEST_SWITCH_TEXT";
int g_bad = 0;

const char* get() { return std::getenv(kName); }

// The old bodies, word for word but for the numbers.
bool old_is_one() { const char* v = get(); return v != nullptr && std::strcmp(v, "1") == 0; }
bool old_not_zero() { const char* v = get(); return v == nullptr || std::strcmp(v, "0") != 0; }
bool old_starts_one() { const char* v = get(); return v != nullptr && v[0] == '1'; }
bool old_nonzero_off() { const char* e = get(); return (e && *e) ? (std::atoi(e) != 0) : false; }
bool old_nonzero_on() { const char* e = get(); return (!e || !*e) ? true : (std::atoi(e) != 0); }
bool old_not_starts_zero() { const char* v = get(); return v == nullptr || v[0] != '0'; }
uint32_t old_in_range() {
    const char* v = get();
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end != v && *end == '\0' && parsed >= 2ul && parsed <= 256ul) return static_cast<uint32_t>(parsed);
    }
    return 4u;
}
uint32_t old_in_range_loose() {
    const char* v = get();
    if (v == nullptr || v[0] == '\0') return 256u;
    const unsigned long parsed = std::strtoul(v, nullptr, 10);
    if (parsed >= 6ul && parsed <= 2048ul) return static_cast<uint32_t>(parsed);
    return 256u;
}
uint32_t old_clamped_digit() {
    const char* v = get();
    if (v == nullptr || v[0] < '0' || v[0] > '9') return 7u;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') return 7u;
    if (parsed < 1ul) return 1u;
    if (parsed > 128ul) return 128u;
    return static_cast<uint32_t>(parsed);
}
uint32_t old_one_of_loose() {
    if (const char* v = get(); v != nullptr && v[0] != '\0') {
        const unsigned long parsed = std::strtoul(v, nullptr, 10);
        if (parsed == 64ul || parsed == 128ul || parsed == 256ul) return static_cast<uint32_t>(parsed);
    }
    return 0u;
}
int old_digit() {
    const char* v = get();
    if (v == nullptr || v[0] == '\0') return -1;
    if (std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "1") == 0) return 1;
    if (std::strcmp(v, "2") == 0) return 2;
    return -1;
}

template <class T>
void same(const char* rule, const char* text, T was, T is) {
    if (was == is) return;
    ++g_bad;
    std::printf("%s(%s): was %lld, is %lld\n", rule, text == nullptr ? "unset" : text, static_cast<long long>(was),
                static_cast<long long>(is));
}

void check(const char* text) {
    if (text == nullptr) unsetenv(kName);
    else setenv(kName, text, 1);
    same("is_one", text, old_is_one(), sw::is_one(kName));
    same("not_zero", text, old_not_zero(), sw::not_zero(kName));
    same("starts_one", text, old_starts_one(), sw::starts_one(kName));
    same("not_starts_zero", text, old_not_starts_zero(), sw::not_starts_zero(kName));
    same("nonzero off", text, old_nonzero_off(), sw::nonzero(kName, false));
    same("nonzero on", text, old_nonzero_on(), sw::nonzero(kName, true));
    same("in_range", text, old_in_range(), sw::in_range(kName, 2ul, 256ul, 4u));
    same("in_range loose", text, old_in_range_loose(), sw::in_range(kName, 6ul, 2048ul, 256u, sw::Num::Loose));
    same("clamped digit", text, old_clamped_digit(), sw::clamped(kName, 1ul, 128ul, 7u, sw::Num::Digit));
    same("one_of loose", text, old_one_of_loose(), sw::one_of(kName, {64ul, 128ul, 256ul}, 0u, sw::Num::Loose));
    same("digit", text, old_digit(), sw::digit(kName, '0', '2', -1));
}

}  // namespace

int main() {
    std::vector<std::string> texts = {"", "00", "01", "02", "0x", "1x", "2 ", "-1", "+1", "+64", " 1", "1 ", " 64", "64x", "auto",
                                      "on", "true", "0.5", "1.0", "x1", "4294967296", "18446744073709551615",
                                      "18446744073709551616", "99999999999999999999999"};
    for (int n = 0; n <= 2050; ++n) texts.push_back(std::to_string(n));
    check(nullptr);
    for (const std::string& t : texts) check(t.c_str());
    std::printf("core switch text: %zu texts, %d differ\n", texts.size() + 1u, g_bad);
    return g_bad == 0 ? 0 : 1;
}
