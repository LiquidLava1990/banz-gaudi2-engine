// Core link probe: see banz/core/link_probe.hpp.
#include "banz/core/link_probe.hpp"

#include <algorithm>

namespace banz::core {

namespace {

bool refuse_group(const std::string& list, const std::string& why, std::vector<uint32_t>& out, std::string* err) {
    out.clear();
    if (err != nullptr) *err = "link group \"" + list + "\" refused: " + why;
    return false;
}

// One decimal module id from list[pos, end); false if empty, not digits or 8 or more.
bool parse_module(const std::string& list, size_t pos, size_t end, uint32_t& id) {
    if (pos == end || end - pos > 2u) return false;
    id = 0u;
    for (size_t i = pos; i < end; ++i) {
        if (list[i] < '0' || list[i] > '9') return false;
        id = id * 10u + static_cast<uint32_t>(list[i] - '0');
    }
    return id < kLinkProbeMaxModules;
}

}  // namespace

bool parse_link_group(const std::string& list, std::vector<uint32_t>& out, std::string* err) {
    out.clear();
    for (size_t pos = 0u; pos <= list.size();) {
        const size_t comma = std::min(list.find(',', pos), list.size());
        uint32_t     id    = 0u;
        if (!parse_module(list, pos, comma, id)) return refuse_group(list, "a module must be 0 to 7", out, err);
        if (std::find(out.begin(), out.end(), id) != out.end()) {
            return refuse_group(list, "module " + std::to_string(id) + " named twice", out, err);
        }
        out.push_back(id);
        pos = comma + 1u;
    }
    if (out.size() < 2u || out.size() > kLinkProbeMaxModules) {
        return refuse_group(list, "a group holds 2 to 8 modules", out, err);
    }
    return true;
}

std::vector<std::pair<uint32_t, uint32_t>> link_pairs(uint32_t ways) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    for (uint32_t a = 0u; a < ways; ++a) {
        for (uint32_t b = 0u; b < ways; ++b) {
            if (a != b) out.emplace_back(a, b);
        }
    }
    return out;
}

namespace {

uint8_t pattern_byte(uint32_t from, uint32_t to, size_t i) {
    const uint32_t x = static_cast<uint32_t>(i) * 2654435761u + from * 40503u + to * 9973u + 0x5Au;
    return static_cast<uint8_t>((x >> 13u) ^ (x >> 5u) ^ 0xA5u);
}

}  // namespace

void fill_link_pattern(uint32_t from, uint32_t to, std::vector<uint8_t>& out) {
    for (size_t i = 0u; i < out.size(); ++i) out[i] = pattern_byte(from, to, i);
}

int64_t first_link_mismatch(uint32_t from, uint32_t to, const std::vector<uint8_t>& got) {
    for (size_t i = 0u; i < got.size(); ++i) {
        if (got[i] != pattern_byte(from, to, i)) return static_cast<int64_t>(i);
    }
    return -1;
}

}  // namespace banz::core
