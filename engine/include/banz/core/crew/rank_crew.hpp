// SPDX-License-Identifier: Apache-2.0
// The ranks of a model at work (any model, 1 to 8 cards): each on a thread of its own from its start to its end (a card
// belongs to the thread that opened it), one order at a time on all of them through the spin then park barrier: a rank
// takes and reports an order without a lock, the crew's own lock keeps the orders' side and a failure.
// The first rank that fails is the one told; it calls the abort, so no other waits for its part of a sum. A step some
// rank refused runs once more on all (step_rerun.hpp). What an order is and does is the model's.
#pragma once

#include "banz/core/card_idle.hpp"
#include "banz/core/fanout_barrier.hpp"
#include "banz/core/rank_place.hpp"
#include "banz/core/step_rerun.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace banz::core::crew {

struct CrewForm {
    uint32_t ranks   = 1u;
    uint32_t spin_us = 0u;     // a waiting side stays awake so long before it sleeps (kFanoutSpinForever: always)
    bool     stay    = false;  // a rank that failed waits on for the crew's end; else its thread ends at once
    bool     place   = false;  // rank threads on free physical cores (rank_place.hpp, by its own switch)
};

template <typename Work>
class RankCrew {
public:
    using Lock = std::unique_lock<std::mutex>;
    using Lead = std::function<bool(const Work&, std::string&)>;

    // `abort` (or none) lets go of the ranks that wait in a sum: called once, at the first failure. With `lead` rank 0
    // has no thread: the thread that gives the orders does its part of each.
    RankCrew(const CrewForm& form, std::function<void()> abort, Lead lead = {})
        : form_(form), abort_(std::move(abort)), lead_(std::move(lead)), gate_(form.ranks, form.spin_us) {}
    ~RankCrew() { stop(); }
    RankCrew(const RankCrew&)            = delete;
    RankCrew& operator=(const RankCrew&) = delete;

    // `rank_main(rank)` is a rank's thread from start to end: it opens its card, calls serve() once and shuts the card.
    // Returns when every rank told how its opening went.
    bool start(std::function<void(uint32_t rank)> rank_main, std::string* err) {
        rank_main_ = std::move(rank_main);
        if (form_.place) place_.start(form_.ranks);
        gate_.begin();
        for (uint32_t r = lead_ ? 1u : 0u; r < form_.ranks; ++r) {
            threads_.emplace_back([this, r] {
                if (form_.place) place_.enroll(r);
                rank_main_(r);
            });
        }
        if (lead_) report(0u, gate_.kOpening, true, {});
        Lock lock(mu_);
        await(lock);
        return healthy(err);
    }

    // On a rank's thread: tells how its opening went, then `apply(work, err)` for every order until the crew's end.
    template <typename Apply>
    void serve(uint32_t rank, bool opened, const std::string& why, Apply&& apply) {
        uint64_t seen = gate_.kOpening;
        report(rank, seen, opened, why);
        for (bool ok = opened; ok || form_.stay;) {
            const Work* work = gate_.next(seen);
            if (work == nullptr) return;
            std::string err;
            ok = apply(*work, err);
            report(rank, seen, ok, err);
        }
    }

    // On a rank's thread, before it serves: waits until every rank opened its card or one failed, so no rank's weight
    // load takes the host memory another card's opening needs.
    bool all_open(uint32_t rank, bool ok, std::string& err) {
        Lock lock(mu_);
        if (!ok && open_err_.empty()) open_err_ = "rank " + std::to_string(rank) + ": " + err;
        ++open_;
        open_cv_.notify_all();
        open_cv_.wait(lock, [this] { return open_ == form_.ranks || !open_err_.empty(); });
        if (ok && !open_err_.empty()) err = "aborted after open_card failure (" + open_err_ + ")";
        return open_err_.empty();
    }

    // What follows every order that came back from a crew in health, on the orders' thread under the crew's lock.
    void on_back(std::function<void()> hook) { back_ = std::move(hook); }

    // One order on every rank, waited for. After a failure every later order is refused with the first reason.
    bool run(const Work& w, std::string* err) {
        Lock lock(mu_);
        if (!open_door(lock, err)) return false;
        send(lock, w);
        came_back();
        return healthy(err);
    }

    // A step some rank may refuse: `refusal_of(rank)` gives its note, `put_back()` the host state the step moved on
    // every rank (the ranks are idle between orders), `again` is the order of the rerun. A second refusal leaves the
    // crew in health and refused() true.
    template <typename RefusalOf, typename PutBack>
    bool run_step(const Work& first, const Work& again, uint32_t rows, RefusalOf&& refusal_of, PutBack&& put_back,
                  std::string* err) {
        Lock lock(mu_);
        if (!open_door(lock, err)) return false;
        const Work* now = &first;
        const auto  once = [&] {
            send(lock, *now);
            if (now == &first) came_back();
            now = &again;
            return rerun::join_ranks(failed_, err_, form_.ranks, refusal_of);
        };
        const auto     back = [&](std::string*) { return put_back(), true; };
        const auto     log  = [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
        rerun::Attempt last;
        const auto     out = rerun::run_with_rerun(once, back, log, rows, form_.ranks, reruns_, last);
        if (out == rerun::Outcome::kFailed) return tell(err, failed_ ? err_ : last.why);
        if (out != rerun::Outcome::kRefusedTwice) return true;
        put_back();
        refused_ = true;
        return tell(err, "rank " + std::to_string(last.rank) + ": " + last.why);
    }

    // An order sent without a wait; the next order, finish() or stop() waits for it first. Its failure is the crew's.
    bool post(const Work& w, std::string* err) {
        Lock lock(mu_);
        settle(lock);
        if (failed_ || stopped_) return tell(err, why_not());
        send(lock, w, /*wait=*/false);
        return true;
    }

    // Waits for the order post() sent, if any.
    bool finish(std::string* err) {
        Lock lock(mu_);
        settle(lock);
        return healthy(err);
    }

    // The crew's lock once no order is out: what ranks and the orders' thread share is safe to read and move under it.
    Lock idle() {
        Lock lock(mu_);
        settle(lock);
        return lock;
    }
    Lock lock() const { return Lock(mu_); }

    // Under lock() or idle(): the last step failed or was refused twice.
    bool step_bad() const noexcept { return failed_ || refused_; }

    // The last order was a step refused twice and the crew is in health.
    bool refused() const {
        const Lock held(mu_);
        return refused_ && !failed_;
    }
    rerun::Counts reruns() const {
        const Lock held(mu_);
        return reruns_;
    }

    // Takes a failure back when the model knows its cards are sound (a refused job): the crew serves on. Needs `stay`.
    void forgive() {
        const Lock held(mu_);
        failed_ = false;
        err_.clear();
    }

    // Ends the threads after the order that is out. Runs once; later orders are refused.
    void stop() {
        {
            Lock lock(mu_);
            if (stopped_) return;
            if (std::exchange(out_, false)) await(lock);
            stopped_ = true;
            gate_.close();
        }
        place_.stop();
        for (std::thread& t : threads_) t.join();
    }

private:
    static bool tell(std::string* err, std::string why) {
        if (err != nullptr) *err = std::move(why);
        return false;
    }
    std::string why_not() const { return failed_ ? err_ : std::string("the crew stopped"); }
    bool        healthy(std::string* err) const { return !failed_ || tell(err, err_); }

    void came_back() {
        if (!failed_ && back_) back_();
    }

    // Until every rank reported; the lock is free meanwhile, a rank that fails needs it.
    void await(Lock& lock) {
        lock.unlock();
        gate_.wait_all_done();
        lock.lock();
    }

    void settle(Lock& lock) {
        if (!std::exchange(out_, false)) return;
        await(lock);
        came_back();
    }

    bool open_door(Lock& lock, std::string* err) {
        refused_ = false;  // only this order can leave a refusal behind
        settle(lock);
        return (!failed_ && !stopped_) || tell(err, why_not());
    }

    void send(Lock& lock, const Work& w, bool wait = true) {
        gate_.post(w);
        if (lead_) {
            lock.unlock();
            std::string why;
            const bool  ok = lead_(w, why);
            report(0u, gate_.serial(), ok, why);
            lock.lock();
        }
        if (wait) await(lock);
        else out_ = true;
    }

    void report(uint32_t rank, uint64_t seen, bool ok, const std::string& why) {
        if (!ok) failed(rank, why);
        gate_.report(rank, seen);
    }

    // The first to fail is the cause; the others fail because it aborted the sums.
    void failed(uint32_t rank, const std::string& why) {
        const Lock held(mu_);
        if (std::exchange(failed_, true)) return;
        err_ = "rank " + std::to_string(rank) + ": " + why;
        if (abort_) abort_();
    }

    const CrewForm                     form_;
    std::function<void()>              abort_, back_;
    Lead                               lead_;
    std::function<void(uint32_t rank)> rank_main_;
    rank_place::Placer                 place_;
    std::vector<std::thread>           threads_;
    FanoutBarrier<Work>                gate_;  // orders out, reports back
    mutable std::mutex                 mu_;    // guards all below
    std::condition_variable            open_cv_;
    uint32_t                           open_ = 0u;
    std::string                        open_err_, err_;
    bool                               out_ = false;  // post() left an order out
    bool                               failed_ = false, stopped_ = false, refused_ = false;
    rerun::Counts                      reruns_{};
};

// Opens rank `rank`'s card, again after 2 s when the host had no memory block for it, three times at most.
template <typename OpenFn, typename ShutFn>
bool open_with_retry(uint32_t rank, OpenFn&& open, ShutFn&& shut, std::string& err) {
    constexpr uint32_t kTries = 3u, kWaitSec = 2u;
    for (uint32_t t = 1u;; ++t) {
        err.clear();
        if (open(err)) return true;
        if (!card_open_no_block(err) || t == kTries) return false;
        std::fprintf(stderr, "[WARN] rank %u: no host block for the card open (attempt %u/%u), retrying in %us\n", rank, t,
                     kTries, kWaitSec);
        shut();
        std::this_thread::sleep_for(std::chrono::seconds(kWaitSec));
    }
}

}  // namespace banz::core::crew
