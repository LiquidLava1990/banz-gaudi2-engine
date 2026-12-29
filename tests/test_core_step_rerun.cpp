// The core step rerun (banz/core/step_rerun.hpp) on a fake crew: rank threads that meet at a host barrier for every
// layer's collective, a card state (one value a slot and position, written only at the step's own positions from
// the position before) and a host state the step moves (a slot's n-gram history). A refusing rank poisons its own
// writes, notes its reason and goes on with the step, as the session does under the crew.

#include "banz/core/step_rerun.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace rr = banz::core::rerun;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

uint64_t mix(uint64_t a, uint64_t b) {
    uint64_t x = a * 0x9E3779B97F4A7C15ull ^ (b + 0x632BE59BD9B4E019ull + (a << 6) + (a >> 2));
    x ^= x >> 29;
    return x * 0xBF58476D1CE4E5B9ull;
}

// All ranks of one collective: the sum of what each brings, or false after a timeout (a rank that never came).
class HostCollective {
public:
    explicit HostCollective(uint32_t ranks) : ranks_(ranks) {}

    bool all_reduce(uint64_t mine, uint64_t& sum) {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t gen = gen_;
        acc_ += mine;
        if (++arrived_ == ranks_) {
            last_    = acc_;
            acc_     = 0u;
            arrived_ = 0u;
            ++gen_;
            cv_.notify_all();
        } else if (!cv_.wait_for(lk, std::chrono::seconds(5), [&] { return gen_ != gen; })) {
            return false;
        }
        sum = last_;
        return true;
    }

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    uint32_t                ranks_   = 1u;
    uint32_t                arrived_ = 0u;
    uint64_t                gen_     = 0u;
    uint64_t                acc_     = 0u;
    uint64_t                last_    = 0u;
};

struct Row {
    uint32_t slot     = 0u;
    uint32_t position = 0u;
    uint64_t token    = 0u;
};

constexpr uint32_t kLayers    = 3u;
constexpr uint32_t kPositions = 64u;

struct FakeRank {
    std::vector<std::vector<uint64_t>> kv;  // [slot][position], the card state
    std::vector<uint64_t>              ngram, ngram_before;  // the host state a step moves
    rr::StepRefusal                    refusal;
    std::vector<uint64_t>              out;  // a value a row
    uint32_t                           runs = 0u;
};

class FakeCrew {
public:
    FakeCrew(uint32_t ranks, uint32_t slots) : ranks_(ranks), coll_(ranks) {
        for (uint32_t i = 0u; i < ranks; ++i) {
            FakeRank r;
            r.kv.assign(slots, std::vector<uint64_t>(kPositions, 0u));
            r.ngram.assign(slots, 7u);
            rank_.push_back(std::move(r));
        }
    }

    std::set<std::pair<uint32_t, uint32_t>> refuse;  // {attempt, rank}
    int32_t                                 fail_rank = -1;
    bool                                    restore_ok = true;
    uint32_t                                restores   = 0u;

    // One step of `rows` on every rank, rerun once on a refusal; the outputs are rank 0's.
    rr::Outcome step(const std::vector<Row>& rows, rr::Counts& counts, rr::Attempt& last) {
        attempt_ = 0u;
        for (FakeRank& r : rank_) r.ngram_before = r.ngram;
        return rr::run_with_rerun([&] { return run_once(rows); }, [&](std::string* e) { return restore(e); },
                                  [&](const std::string& line) { lines.push_back(line); },
                                  static_cast<uint32_t>(rows.size()), ranks_, counts, last);
    }

    const FakeRank&          rank(uint32_t i) const { return rank_[i]; }
    std::vector<std::string> lines;

private:
    rr::Attempt run_once(const std::vector<Row>& rows) {
        std::vector<std::thread> th;
        std::vector<char>        ok(ranks_, 1);
        std::vector<std::string> errs(ranks_);
        for (uint32_t i = 0u; i < ranks_; ++i) {
            th.emplace_back([&, i] { ok[i] = run_rank(i, rows, errs[i]) ? 1 : 0; });
        }
        for (std::thread& t : th) t.join();
        ++attempt_;
        bool        failed = false;
        std::string failure;
        for (uint32_t i = 0u; i < ranks_ && !failed; ++i) {
            failed  = ok[i] == 0;
            failure = errs[i];
        }
        return rr::join_ranks(failed, failure, ranks_, [&](uint32_t i) -> const rr::StepRefusal& {
            return rank_[i].refusal;
        });
    }

    bool run_rank(uint32_t i, const std::vector<Row>& rows, std::string& err) {
        FakeRank& r = rank_[i];
        r.refusal.reset();
        ++r.runs;
        if (static_cast<int32_t>(i) == fail_rank) return (err = "rank " + std::to_string(i) + " card fault", false);
        const bool poison = refuse.count({attempt_, i}) != 0u;
        r.out.assign(rows.size(), 0u);
        for (size_t j = 0u; j < rows.size(); ++j) {
            const Row& w = rows[j];
            r.ngram[w.slot] = mix(r.ngram[w.slot], w.token);
            uint64_t x      = w.position == 0u ? 0u : r.kv[w.slot][w.position - 1u];
            for (uint32_t l = 0u; l < kLayers; ++l) {
                const uint64_t mine = poison && l == 1u ? 0xFFFFFFFFFFFFFFFFull : mix(mix(x, r.ngram[w.slot]), l + i);
                uint64_t       sum  = 0u;
                if (!coll_.all_reduce(mine, sum)) return (err = "collective timed out", false);
                x = mix(sum, l);
            }
            r.kv[w.slot][w.position] = x;
            r.out[j]                 = x;
        }
        if (poison) r.refusal.note("non-finite values on rank " + std::to_string(i));
        return true;
    }

    bool restore(std::string* err) {
        ++restores;
        if (!restore_ok) return (*err = "fake restore refused", false);
        for (FakeRank& r : rank_) r.ngram = r.ngram_before;
        return true;
    }

    uint32_t              ranks_;
    HostCollective        coll_;
    std::vector<FakeRank> rank_;
    uint32_t              attempt_ = 0u;
};

// `chats` chats, each its anchor and two drafts at consecutive positions from `pos`.
std::vector<Row> rows_of(uint32_t chats, uint32_t pos, uint64_t salt) {
    std::vector<Row> rows;
    for (uint32_t c = 0u; c < chats; ++c) {
        for (uint32_t d = 0u; d < 3u; ++d) rows.push_back(Row{c, pos + d, mix(salt, c * 3u + d) % 1000u});
    }
    return rows;
}

void test_refusal_keeps_first() {
    rr::StepRefusal r;
    check(!r.refused() && r.why().empty(), "a new refusal is clear");
    r.note("first");
    r.note("second");
    check(r.refused() && r.why() == "first", "a refusal keeps its first reason");
    r.reset();
    check(!r.refused() && r.why().empty(), "reset clears the refusal");
}

void test_no_refusal_runs_once() {
    FakeCrew    crew(4u, 2u);
    rr::Counts  counts;
    rr::Attempt last;
    const auto  out = crew.step(rows_of(2u, 0u, 1u), counts, last);
    check(out == rr::Outcome::kStood, "no refusal: the step stands");
    check(crew.rank(0).runs == 1u && crew.restores == 0u && crew.lines.empty() && counts.reruns == 0u,
          "no refusal: one run, no restore, no line, no count (default behaviour unchanged)");
}

// One refusal then success gives the same outputs and the same state as no refusal, at every chat count.
void test_one_refusal_same_text(uint32_t chats) {
    const std::string tag = std::to_string(chats) + " chats: ";
    FakeCrew          ref(4u, chats), crew(4u, chats);
    rr::Counts        counts;
    bool              same = true;
    for (uint32_t s = 0u; s < 6u; ++s) {
        const std::vector<Row> rows = rows_of(chats, s * 3u, s + 11u);
        rr::Attempt            last;
        if (s == 2u) crew.refuse = {{0u, 1u}};
        const auto a = ref.step(rows, counts, last);
        rr::Counts c2;
        const auto b = crew.step(rows, c2, last);
        crew.refuse.clear();
        counts.reruns += c2.reruns;
        check(a == rr::Outcome::kStood && b == (s == 2u ? rr::Outcome::kStoodOnRerun : rr::Outcome::kStood),
              tag + "the refused step stands on its rerun");
        same = same && ref.rank(0).out == crew.rank(0).out;
    }
    check(same, tag + "every output equals the run with no refusal");
    bool state = true;
    for (uint32_t i = 0u; i < 4u; ++i) state = state && ref.rank(i).kv == crew.rank(i).kv && ref.rank(i).ngram == crew.rank(i).ngram;
    check(state, tag + "card and host state equal the run with no refusal");
    check(counts.reruns == 1u && crew.lines.size() == 1u && crew.lines[0].find("[STEP_RERUN]") == 0u &&
              crew.lines[0].find("stood") != std::string::npos,
          tag + "one rerun, one line");
}

void test_two_refusals_stand(uint32_t chats) {
    const std::string tag = std::to_string(chats) + " chats: ";
    FakeCrew          crew(4u, chats);
    crew.refuse = {{0u, 2u}, {1u, 0u}};
    rr::Counts  counts;
    rr::Attempt last;
    const auto  out = crew.step(rows_of(chats, 0u, 5u), counts, last);
    check(out == rr::Outcome::kRefusedTwice && last.refused && last.rank == 0u, tag + "a second refusal stands");
    check(counts.reruns == 1u && counts.refused_twice == 1u && crew.rank(0).runs == 2u, tag + "exactly one rerun");
    check(crew.lines.size() == 1u && crew.lines[0].find("refused again") != std::string::npos,
          tag + "the line says refused again");
}

// Only one rank refuses: every rank reruns, none waits on another, and all end with the same card state.
void test_ranks_disagree(uint32_t ranks) {
    const std::string tag = "TP" + std::to_string(ranks) + ": ";
    FakeCrew          crew(ranks, 4u);
    crew.refuse = {{0u, ranks - 1u}};
    rr::Counts  counts;
    rr::Attempt last;
    const auto  t0  = std::chrono::steady_clock::now();
    const auto  out = crew.step(rows_of(4u, 0u, 9u), counts, last);
    const auto  ms  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(out == rr::Outcome::kStoodOnRerun && ms < 4000.0, tag + "one rank's refusal: all rerun, no hang");
    bool equal = true;
    for (uint32_t i = 0u; i < ranks; ++i) {
        equal = equal && crew.rank(i).runs == 2u && crew.rank(i).kv == crew.rank(0).kv;
    }
    check(equal, tag + "every rank ran twice and ends with the same card state");
}

void test_failure_is_no_rerun() {
    FakeCrew crew(4u, 2u);
    crew.fail_rank = 2;
    crew.refuse    = {{0u, 1u}};
    rr::Counts  counts;
    rr::Attempt last;
    const auto  out = crew.step(rows_of(1u, 0u, 3u), counts, last);
    check(out == rr::Outcome::kFailed && last.failed && !last.why.empty() &&
              counts.reruns == 0u && crew.restores == 0u,
          "another failure wins over a refusal: no rerun, as before");
}

void test_restore_failure_fails() {
    FakeCrew crew(2u, 2u);
    crew.refuse     = {{0u, 0u}};
    crew.restore_ok = false;
    rr::Counts  counts;
    rr::Attempt last;
    const auto  out = crew.step(rows_of(1u, 0u, 3u), counts, last);
    check(out == rr::Outcome::kFailed && last.why.find("could not be put back") != std::string::npos &&
              crew.rank(0).runs == 1u,
          "a state that cannot be put back is no rerun: the step fails");
}

}  // namespace

int main() {
    test_refusal_keeps_first();
    test_no_refusal_runs_once();
    for (uint32_t chats : {1u, 2u, 4u, 8u, 12u, 16u, 24u}) {
        test_one_refusal_same_text(chats);
        test_two_refusals_stand(chats);
    }
    for (uint32_t ranks : {1u, 2u, 4u, 8u}) test_ranks_disagree(ranks);
    test_failure_is_no_rerun();
    test_restore_failure_fails();
    std::printf("SUMMARY test_core_step_rerun: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
