#pragma once
// One device scratch region per card, reserved once at start and never given back, lent whole to one owner at a time.
// Parts that run one after another (inside a layer, each returning only after its last launch is waited) share it
// instead of each freeing and growing its own scratch, which fails once other memory has taken the card's room. A
// second owner while one holds it is refused loudly (the launch order the sharing relies on is broken); a need over
// the region is refused so the owner splits its piece into more launches over the same region. Every refusal and split
// is counted. The memory comes through Port, so a host test can stand in for the card.
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <string_view>

namespace banz::core {

class ScratchRegion {
public:
    struct Block {
        uint64_t va    = 0u;
        uint64_t bytes = 0u;
    };
    // Allocates `bytes` (false with `err` set when it cannot); frees a block it gave.
    struct Port {
        std::function<bool(uint64_t bytes, Block& out, std::string* err)> alloc;
        std::function<void(const Block&)>                                  free;
    };
    enum class Refusal : uint8_t { kNone, kNotReserved, kHeld, kTooSmall };

    // The whole region for one owner until released or destroyed; empty when refused (see refusal()).
    class Lease {
    public:
        Lease() = default;
        Lease(Lease&& o) noexcept { *this = std::move(o); }
        Lease& operator=(Lease&& o) noexcept;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() { release(); }

        explicit operator bool() const noexcept { return region_ != nullptr; }
        uint64_t va() const noexcept { return va_; }
        uint64_t bytes() const noexcept { return bytes_; }
        // True when another owner (or nobody yet) held the region since this owner last did: its contents are not
        // what this owner left there.
        bool     fresh() const noexcept { return fresh_; }
        Refusal  refusal() const noexcept { return refusal_; }
        void     release() noexcept;

    private:
        friend class ScratchRegion;
        ScratchRegion* region_  = nullptr;
        uint64_t       va_      = 0u;
        uint64_t       bytes_   = 0u;
        bool           fresh_   = false;
        Refusal        refusal_ = Refusal::kNone;
    };

    explicit ScratchRegion(std::string name, std::FILE* out = stderr) : name_(std::move(name)), out_(out) {}
    ScratchRegion(const ScratchRegion&) = delete;
    ScratchRegion& operator=(const ScratchRegion&) = delete;

    // Reserves `bytes` once (rounded up to 4 KiB) and prints its size; false with `err` when the room is not there or
    // a region is already reserved.
    bool reserve(const Port& port, uint64_t bytes, std::string* err);

    // Lends the region to `owner` for a need of `need` bytes. Refused with kNotReserved, kHeld (another lease is
    // open: a [FAULT] line, the first and then at 2, 4, 8 ... overlaps) or kTooSmall (the owner splits its piece).
    Lease acquire(std::string_view owner, uint64_t need);

    // Counts a piece of `need` bytes that `owner` ran as `parts` launches over the region; prints once per owner.
    void note_split(std::string_view owner, uint64_t need, uint32_t parts);

    // Gives the block back when the card closes; refused (false) while a lease is open.
    bool release_all();

    bool     reserved() const;
    uint64_t bytes() const;
    uint64_t leases() const;
    uint64_t overlaps() const;
    uint64_t splits() const;
    uint64_t largest_need() const;

private:
    void end_lease_() noexcept;

    std::string           name_;
    std::FILE*            out_ = stderr;
    mutable std::mutex    mu_;
    Port                  port_{};
    Block                 block_{};
    std::string           holder_;
    std::string           last_owner_;
    bool                  held_     = false;
    uint64_t              leases_   = 0u;
    uint64_t              overlaps_ = 0u;
    uint64_t              splits_   = 0u;
    uint64_t              largest_  = 0u;
    std::set<std::string, std::less<>> split_named_;
};

}  // namespace banz::core
