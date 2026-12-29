// Core switches: how an engine setting's text reads, one place for every reader. Each rule names what it takes; the
// caller keeps its own `static const` when the value must not change while the process runs. Header only.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>

namespace banz::core::sw {

inline bool text_is_one(const char* v) noexcept { return v != nullptr && std::strcmp(v, "1") == 0; }
inline bool text_not_zero(const char* v) noexcept { return v == nullptr || std::strcmp(v, "0") != 0; }
inline bool text_starts_one(const char* v) noexcept { return v != nullptr && v[0] == '1'; }
inline bool text_not_starts_zero(const char* v) noexcept { return v == nullptr || v[0] != '0'; }

// Off unless the setting is exactly "1".
inline bool is_one(const char* name) noexcept { return text_is_one(std::getenv(name)); }
// On unless the setting is exactly "0".
inline bool not_zero(const char* name) noexcept { return text_not_zero(std::getenv(name)); }
// The same two by the first letter alone ("1x" is on, "0x" is off).
inline bool starts_one(const char* name) noexcept { return text_starts_one(std::getenv(name)); }
inline bool not_starts_zero(const char* name) noexcept { return text_not_starts_zero(std::getenv(name)); }

// On when the setting's leading number is not 0 (a word reads as 0); `other` when unset or empty.
inline bool nonzero(const char* name, bool other) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) != 0 : other;
}

// What a number's text may look like. Loose: letters after the digits are left out ("16x" is 16). Digit: the first
// letter is a digit, so no sign and no blank; Digit and Strict: nothing may follow the number.
enum class Num : unsigned char { Strict, Loose, Digit };

inline std::optional<unsigned long> text_number(const char* v, Num form = Num::Strict) noexcept {
    if (v == nullptr || v[0] == '\0' || (form == Num::Digit && (v[0] < '0' || v[0] > '9'))) return std::nullopt;
    char*               end = nullptr;
    const unsigned long n   = std::strtoul(v, &end, 10);
    if (form != Num::Loose && (end == v || *end != '\0')) return std::nullopt;
    return n;
}

// The number when it lies in [lo, hi], else `other`.
template <class T>
T in_range(const char* name, unsigned long lo, unsigned long hi, T other, Num form = Num::Strict) noexcept {
    const auto n = text_number(std::getenv(name), form);
    return n && *n >= lo && *n <= hi ? static_cast<T>(*n) : other;
}
// The number, brought into [lo, hi]; `other` when there is none.
template <class T>
T clamped(const char* name, unsigned long lo, unsigned long hi, T other, Num form = Num::Strict) noexcept {
    const auto n = text_number(std::getenv(name), form);
    return n ? static_cast<T>(std::max(lo, std::min(*n, hi))) : other;
}
// The number when the list has it, else `other`.
template <class T>
T one_of(const char* name, std::initializer_list<unsigned long> list, T other, Num form = Num::Strict) noexcept {
    const auto n = text_number(std::getenv(name), form);
    return n && std::find(list.begin(), list.end(), *n) != list.end() ? static_cast<T>(*n) : other;
}
// A mode of one digit, written as exactly that digit, from `lo` to `hi`; else `other`.
template <class T>
T digit(const char* name, char lo, char hi, T other) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] >= lo && v[0] <= hi && v[1] == '\0' ? static_cast<T>(v[0] - '0') : other;
}

}  // namespace banz::core::sw
