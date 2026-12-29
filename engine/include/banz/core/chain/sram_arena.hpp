// Core step chain: the SRAM scratch arena a model's step layout is cut from. Regions are 256 B aligned, the arena
// refuses a region past its budget and validate() checks alignment, bounds and that no two regions overlap.
// Header only.
#pragma once

#include "banz/core/chain/chain_math.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core {

inline constexpr uint64_t kChainSramAlignBytes = 256ULL;

struct SramRegion {
    const char* name  = "";
    uint64_t    addr  = 0ULL;
    uint64_t    bytes = 0ULL;
    uint64_t    end() const noexcept { return addr + bytes; }
};

class SramArenaBuilder {
public:
    SramArenaBuilder(uint64_t usable_base, uint64_t budget_bytes) noexcept
        : base_(chain_align_up(usable_base, kChainSramAlignBytes)),
          cursor_(base_),
          limit_(base_ + budget_bytes) {}

    uint64_t alloc(const char* name, uint64_t raw_bytes, uint64_t align = kChainSramAlignBytes) {
        const uint64_t a     = std::max<uint64_t>(align, kChainSramAlignBytes);
        const uint64_t start = chain_align_up(cursor_, a);
        const uint64_t sz    = chain_align_up(std::max<uint64_t>(raw_bytes, 1ULL), kChainSramAlignBytes);
        if (start < base_ || start + sz > limit_) {
            overflow_      = true;
            overflow_name_ = name;
            return 0ULL;
        }
        regions_.push_back(SramRegion{name, start, sz});
        cursor_ = start + sz;
        return start;
    }

    bool     overflow() const noexcept { return overflow_; }
    uint64_t base() const noexcept { return base_; }
    uint64_t used_bytes() const noexcept { return cursor_ - base_; }
    uint64_t limit_bytes() const noexcept { return limit_ - base_; }
    const std::vector<SramRegion>& regions() const noexcept { return regions_; }

    bool validate(std::string* err = nullptr) const {
        if (overflow_) {
            if (err != nullptr) {
                *err = std::string("SRAM arena overflow allocating ") + overflow_name_;
            }
            return false;
        }
        if (used_bytes() > limit_bytes()) {
            if (err != nullptr) *err = "SRAM arena exceeds configured budget";
            return false;
        }
        for (size_t i = 0u; i < regions_.size(); ++i) {
            const SramRegion& a = regions_[i];
            if (a.bytes == 0ULL || (a.addr & (kChainSramAlignBytes - 1ULL)) != 0ULL) {
                if (err != nullptr) *err = std::string("Unaligned or empty SRAM region: ") + a.name;
                return false;
            }
            if (a.addr < base_ || a.addr + a.bytes > limit_) {
                if (err != nullptr) *err = std::string("Out-of-bounds SRAM region: ") + a.name;
                return false;
            }
            for (size_t j = i + 1u; j < regions_.size(); ++j) {
                const SramRegion& b = regions_[j];
                if (a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes) {
                    if (err != nullptr) {
                        *err = std::string("Overlapping SRAM regions: ") + a.name + " vs " + b.name;
                    }
                    return false;
                }
            }
        }
        return true;
    }

private:
    uint64_t                base_          = 0ULL;
    uint64_t                cursor_        = 0ULL;
    uint64_t                limit_         = 0ULL;
    bool                    overflow_      = false;
    const char*             overflow_name_ = "";
    std::vector<SramRegion> regions_;
};

}  // namespace banz::core
