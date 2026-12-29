// Core command pool: the one rule for programs that take card command memory (hbm_shared), for any model and card
// count, and the pool's own voice. A program names itself and says where it may live:
//   kCardOnly   card memory, or a refusal the caller must handle (EDMA copy programs hang when run from host memory);
//   kCardFirst  card memory, else host memory (vector and matrix programs run from there, only slower).
// Neither a refusal nor a move to host memory is silent: each program name has a counter and a line at its 1st, 2nd,
// 4th ... time. The gauge prints how full the pool is at its first reading and at every new high of 10 percent, over the
// part single programs share: chain slabs and fixed buffers are set aside, freed buffers kept for reuse count as free.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace banz::core {

enum class ProgramHome : uint8_t { kCardOnly, kCardFirst };
enum class ProgramPlace : uint8_t { kCard, kHost, kNone };

struct CommandPoolUse {
    uint64_t total = 0ULL, free = 0ULL;  // as the pool's allocator counts them
    uint64_t set_aside = 0ULL;           // chain slabs and fixed buffers inside it
    uint64_t kept = 0ULL;                // freed launch buffers kept for reuse, given back before any refusal

    uint64_t room() const noexcept { return total - std::min(total, set_aside); }
    uint64_t used() const noexcept { return room() - std::min(room(), free + kept); }
    uint32_t percent() const noexcept { return room() == 0ULL ? 100u : static_cast<uint32_t>(used() * 100ULL / room()); }
};

class CommandPoolWatch {
public:
    static constexpr uint32_t kStep = 10u;  // percent between two lines of the gauge

    explicit CommandPoolWatch(std::FILE* out = stderr) noexcept : out_(out) {}

    // A fresh card: `card` names it in every line, counters and the high mark start again.
    void open(std::string card) {
        const std::lock_guard<std::mutex> lock(mu_);
        card_ = std::move(card);
        next_ = 0u;
        refused_.clear();
        to_host_.clear();
    }

    // The gauge; true when it printed a line.
    bool note_use(const CommandPoolUse& u) {
        const std::lock_guard<std::mutex> lock(mu_);
        const uint32_t pct = u.percent();
        if (pct < next_) return false;
        std::fprintf(out_, "[INFO] command pool %s: %s %u %% of %.1f MiB used (%.1f MiB set aside, %.1f MiB kept for reuse)\n",
                     card_.c_str(), next_ == 0u ? "start" : "new high", pct, mib(u.room()), mib(u.set_aside), mib(u.kept));
        next_ = (pct / kStep + 1u) * kStep;
        return true;
    }

    void note_place(const char* program, uint64_t bytes, ProgramPlace place, ProgramHome home = ProgramHome::kCardOnly) {
        if (place == ProgramPlace::kCard) return;
        const std::lock_guard<std::mutex> lock(mu_);
        const bool     host = place == ProgramPlace::kHost;
        const uint64_t n    = ++(host ? to_host_ : refused_)[program];
        if ((n & (n - 1ULL)) != 0ULL) return;
        const char* const what = host                               ? "went to host memory"
                                 : home == ProgramHome::kCardFirst ? "refused, card and host memory full"
                                                                   : "refused, card memory only";
        std::fprintf(out_, "[WARN] command pool %s full: %s (%llu bytes) %s, %llu times\n", card_.c_str(), program,
                     static_cast<unsigned long long>(bytes), what, static_cast<unsigned long long>(n));
    }

    uint64_t refused(const std::string& program) const { return count(refused_, program); }
    uint64_t to_host(const std::string& program) const { return count(to_host_, program); }

private:
    using Counts = std::map<std::string, uint64_t>;

    static double mib(uint64_t bytes) noexcept { return static_cast<double>(bytes) / (1024.0 * 1024.0); }
    uint64_t count(const Counts& c, const std::string& program) const {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = c.find(program);
        return it == c.end() ? 0ULL : it->second;
    }

    std::FILE*         out_;
    mutable std::mutex mu_;
    std::string        card_ = "?";
    uint32_t           next_ = 0u;  // the percent that prints the next line
    Counts             refused_, to_host_;
};

// take_card() and take_host() -> bool place the program; a kCardOnly program never reaches take_host.
template <typename TakeCard, typename TakeHost>
ProgramPlace place_program(CommandPoolWatch& watch, const char* program, uint64_t bytes, ProgramHome home,
                           TakeCard&& take_card, TakeHost&& take_host) {
    ProgramPlace place = ProgramPlace::kNone;
    if (take_card()) {
        place = ProgramPlace::kCard;
    } else if (home == ProgramHome::kCardFirst && take_host()) {
        place = ProgramPlace::kHost;
    }
    watch.note_place(program, bytes, place, home);
    return place;
}

}  // namespace banz::core
