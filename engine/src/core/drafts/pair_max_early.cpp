// Early pair bound (common core), see banz/core/drafts/pair_max_early.hpp.
#include "banz/core/drafts/pair_max_early.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <utility>

namespace banz::core::drafts {

bool pair_bound_early_from(const char* raw) noexcept { return raw != nullptr && std::strcmp(raw, "1") == 0; }

bool pair_bound_early_on() noexcept { return pair_bound_early_from(std::getenv("BANZ_CORE_PAIR_BOUND_EARLY")); }

PairMaxEarly::~PairMaxEarly() {
    if (worker_.joinable()) worker_.join();
}

bool PairMaxEarly::start(const banz::spec::PairTables& t, unsigned threads) {
    if (started_ || !t.ready()) return false;
    started_ = true;
    worker_  = std::thread([this, t, threads] {
        try {
            built_ = pm_.build(t, threads);
        } catch (const std::exception&) {
            built_ = false;  // take() reports false and the caller builds as before
        }
    });
    return true;
}

bool PairMaxEarly::take(PairMax& out, double& wait_ms) {
    wait_ms = 0.0;
    if (!started_ || taken_) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (worker_.joinable()) worker_.join();
    wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    taken_  = true;
    if (!built_) return false;
    out = std::move(pm_);
    return true;
}

}  // namespace banz::core::drafts
