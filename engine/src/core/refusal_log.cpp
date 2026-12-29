// RefusalLog: see engine/include/banz/core/refusal_log.hpp.
#include "banz/core/refusal_log.hpp"

namespace banz::core {

namespace {

// A reason's running count prints again at 64, 128, 256 ...
bool count_line_due(uint64_t n) noexcept { return n >= 64u && (n & (n - 1u)) == 0u; }

}  // namespace

bool RefusalLog::note(std::string_view reason, uint32_t unit) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = counts_.find(reason);
    if (it == counts_.end()) it = counts_.emplace(std::string(reason), 0u).first;
    const uint64_t n = ++it->second;
    const bool first_here = seen_.emplace(it->first, unit).second;
    if (out_ == nullptr) return false;
    if (first_here) {
        std::fprintf(out_, "[REFUSAL] %s layer %u: %s (the first here; later ones counted)\n", part_.c_str(), unit,
                     it->first.c_str());
    }
    if (count_line_due(n)) {
        std::fprintf(out_, "[REFUSAL] %s: %s now %llu times\n", part_.c_str(), it->first.c_str(),
                     static_cast<unsigned long long>(n));
    }
    return first_here || count_line_due(n);
}

uint64_t RefusalLog::count(std::string_view reason) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = counts_.find(reason);
    return it == counts_.end() ? 0u : it->second;
}

uint64_t RefusalLog::total() const {
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t n = 0u;
    for (const auto& [reason, c] : counts_) n += c;
    return n;
}

std::string RefusalLog::summary() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::string out;
    for (const auto& [reason, c] : counts_) {
        if (!out.empty()) out += "; ";
        out += reason + " x" + std::to_string(c);
    }
    return out;
}

}  // namespace banz::core
