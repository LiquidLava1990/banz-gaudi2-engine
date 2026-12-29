#pragma once
// Order check of a chain's memory banks: which earlier ops an op waits for through the signal slots, and the first
// pair of ops that touch the same bank (at least one writing) without one waiting for the other.
//   Wait rule (as prepare_chain compiles explicit slots): an op that waits on slot b waits for every signal on b made
//   by an op listed before it, so the order is the list order of the signals, closed over the waited ops' own waits.
//   No order is taken from the engine queues: two kernels in one queue can overlap on different cores, so only waits
//   order them.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace banz::core {

struct BankUse {
    uint64_t va    = 0ULL;  // bank base address
    bool     write = false;
};

struct OrderedOp {
    int                  signal_slot = -1;  // slot this op signals when done, -1 none
    uint32_t             wait_mask   = 0u;  // slots it waits on before it starts
    std::vector<BankUse> uses;
};

struct BankRace {
    bool     found  = false;
    size_t   first  = 0u;
    size_t   second = 0u;
    uint64_t va     = 0ULL;
};

namespace detail {

inline bool waits_on(const OrderedOp& waiter, const OrderedOp& signaller) noexcept {
    const int s = signaller.signal_slot;
    return s >= 0 && s < 32 && ((waiter.wait_mask >> static_cast<uint32_t>(s)) & 1u) != 0u;
}

inline void add_all(std::vector<bool>& into, const std::vector<bool>& from) {
    for (size_t k = 0u; k < from.size(); ++k) into[k] = into[k] || from[k];
}

// True (and the bank) when a and b touch one bank and at least one of them writes it.
inline bool share_bank(const OrderedOp& a, const OrderedOp& b, uint64_t& va) noexcept {
    for (const BankUse& ua : a.uses) {
        for (const BankUse& ub : b.uses) {
            if (ua.va == ub.va && (ua.write || ub.write)) {
                va = ua.va;
                return true;
            }
        }
    }
    return false;
}

}  // namespace detail

// before[j][i]: op i is done before op j starts (i < j), by waits only.
inline std::vector<std::vector<bool>> ordered_before(const std::vector<OrderedOp>& ops) {
    const size_t n = ops.size();
    std::vector<std::vector<bool>> before(n, std::vector<bool>(n, false));
    for (size_t j = 0u; j < n; ++j) {
        for (size_t i = 0u; i < j; ++i) {
            if (!detail::waits_on(ops[j], ops[i])) continue;
            before[j][i] = true;
            detail::add_all(before[j], before[i]);
        }
    }
    return before;
}

// The first pair (in list order of the later op) that shares a bank with a write and no wait between them.
inline BankRace first_bank_race(const std::vector<OrderedOp>& ops) {
    const std::vector<std::vector<bool>> before = ordered_before(ops);
    for (size_t j = 0u; j < ops.size(); ++j) {
        for (size_t i = 0u; i < j; ++i) {
            uint64_t va = 0ULL;
            if (!before[j][i] && detail::share_bank(ops[i], ops[j], va)) return BankRace{true, i, j, va};
        }
    }
    return BankRace{};
}

}  // namespace banz::core
