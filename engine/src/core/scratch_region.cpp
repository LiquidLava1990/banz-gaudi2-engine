// ScratchRegion (engine/include/banz/core/scratch_region.hpp): one reservation at start, one owner at a time.
#include "banz/core/scratch_region.hpp"

#include <utility>

namespace banz::core {

namespace {

constexpr uint64_t kPage = 4096u;

// A fault line prints the first time and then at 2, 4, 8 ... times, so a broken order stays loud without flooding.
bool line_due(uint64_t n) noexcept { return n != 0u && (n & (n - 1u)) == 0u; }

}  // namespace

ScratchRegion::Lease& ScratchRegion::Lease::operator=(Lease&& o) noexcept {
    if (this != &o) {
        release();
        region_  = std::exchange(o.region_, nullptr);
        va_      = o.va_;
        bytes_   = o.bytes_;
        fresh_   = o.fresh_;
        refusal_ = o.refusal_;
    }
    return *this;
}

void ScratchRegion::Lease::release() noexcept {
    if (region_ == nullptr) return;
    region_->end_lease_();
    region_ = nullptr;
}

bool ScratchRegion::reserve(const Port& port, uint64_t bytes, std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (block_.bytes != 0u) {
        if (err != nullptr) *err = name_ + " is already reserved (" + std::to_string(block_.bytes) + " bytes)";
        return false;
    }
    if (!port.alloc || !port.free || bytes == 0u) {
        if (err != nullptr) *err = name_ + ": no size or no card port given";
        return false;
    }
    const uint64_t want = (bytes + kPage - 1u) & ~(kPage - 1u);
    Block got{};
    if (!port.alloc(want, got, err) || got.va == 0u) return false;
    port_  = port;
    block_ = {got.va, want};
    std::fprintf(out_, "[SCRATCH] %s reserved %.2f MiB once at start, lent to one part at a time\n", name_.c_str(),
                 double(want) / 1048576.0);
    std::fflush(out_);
    return true;
}

ScratchRegion::Lease ScratchRegion::acquire(std::string_view owner, uint64_t need) {
    std::lock_guard<std::mutex> lk(mu_);
    Lease l;
    if (need > largest_) largest_ = need;
    if (block_.bytes == 0u) {
        l.refusal_ = Refusal::kNotReserved;
        return l;
    }
    if (held_) {
        l.refusal_ = Refusal::kHeld;
        if (line_due(++overlaps_)) {
            std::fprintf(out_, "[FAULT] %s: %.*s asked while %s holds it; the parts sharing it must run one after "
                               "another (%llu overlaps so far)\n",
                         name_.c_str(), int(owner.size()), owner.data(), holder_.c_str(),
                         static_cast<unsigned long long>(overlaps_));
            std::fflush(out_);
        }
        return l;
    }
    if (need > block_.bytes) {
        l.refusal_ = Refusal::kTooSmall;
        return l;
    }
    held_ = true;
    holder_.assign(owner);
    ++leases_;
    l.region_ = this;
    l.va_     = block_.va;
    l.bytes_  = block_.bytes;
    l.fresh_  = last_owner_ != owner;
    last_owner_.assign(owner);
    return l;
}

void ScratchRegion::note_split(std::string_view owner, uint64_t need, uint32_t parts) {
    std::lock_guard<std::mutex> lk(mu_);
    ++splits_;
    if (need > largest_) largest_ = need;
    if (!split_named_.emplace(owner).second) return;
    std::fprintf(out_, "[SCRATCH] %s: a %.*s piece needs %llu bytes, %llu reserved: split into %u launches over the "
                       "region (the first here; later ones counted)\n",
                 name_.c_str(), int(owner.size()), owner.data(), static_cast<unsigned long long>(need),
                 static_cast<unsigned long long>(block_.bytes), parts);
    std::fflush(out_);
}

bool ScratchRegion::release_all() {
    std::lock_guard<std::mutex> lk(mu_);
    if (held_ || block_.bytes == 0u) return false;
    port_.free(block_);
    block_ = {};
    return true;
}

bool ScratchRegion::reserved() const {
    std::lock_guard<std::mutex> lk(mu_);
    return block_.bytes != 0u;
}

uint64_t ScratchRegion::bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return block_.bytes;
}

uint64_t ScratchRegion::leases() const {
    std::lock_guard<std::mutex> lk(mu_);
    return leases_;
}

uint64_t ScratchRegion::overlaps() const {
    std::lock_guard<std::mutex> lk(mu_);
    return overlaps_;
}

uint64_t ScratchRegion::splits() const {
    std::lock_guard<std::mutex> lk(mu_);
    return splits_;
}

uint64_t ScratchRegion::largest_need() const {
    std::lock_guard<std::mutex> lk(mu_);
    return largest_;
}

void ScratchRegion::end_lease_() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    held_ = false;
    holder_.clear();
}

}  // namespace banz::core
