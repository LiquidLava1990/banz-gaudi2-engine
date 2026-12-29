// Host test of the store of saved chat states (banz/core/state/checkpoint_store.hpp): the longest saved beginning, on
// the chat's own seat, on another live one and among the idle ones, drafter rings, limits, ids and evictions.
#include "banz/core/state/checkpoint_store.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace st = banz::core::state;
using Ids    = std::vector<int32_t>;

int g_failed = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

const std::vector<uint64_t> kShape{64u, 16u, 8u};

st::Checkpoint made(Ids ids, uint64_t epoch, uint8_t tag, uint32_t seat = 0u, uint32_t ring = 0u) {
    st::Checkpoint c;
    c.epoch   = epoch;
    c.seat    = seat;
    c.seq_len = uint32_t(ids.size());
    c.tokens  = std::move(ids);
    c.shape   = kShape;
    for (const uint64_t n : kShape) c.parts.emplace_back(n, tag);
    c.ring.held   = ring != 0u;
    c.ring.blocks = ring;
    return c;
}
auto live_at(uint64_t epoch, const Ids& held) {
    return [epoch, held](const st::Checkpoint& c) { return c.held_by(epoch, held); };
}

void test_longest() {
    st::CheckpointStore s(2u, 1u << 20u);
    check(s.save(made({10, 20, 30, 40}, 7u, 1u)) && s.save(made({10, 20, 30, 40, 50, 60}, 7u, 2u)), "two are kept");
    const Ids   held{10, 20, 30, 40, 50, 60, 70, 80}, same{10, 20, 30, 40, 50, 60}, longer{10, 20, 30, 40, 50, 60, 71};
    const auto  live = live_at(7u, held);
    const auto* a    = s.find({same, kShape}, live);
    check(a != nullptr && a->seq_len == 4u && a->parts[0][0] == 1u, "at least one token is left to read");
    const auto* b = s.find({longer, kShape}, live);
    check(b != nullptr && b->seq_len == 6u, "the longest beginning");
    check(s.find({longer, kShape}, live_at(8u, held)) == nullptr, "a chat memory written over since is no match");
    check(s.find({longer, kShape}, live_at(7u, {10, 20, 30, 41, 50, 60})) == nullptr, "nor one that holds other tokens");
    const auto any = [](const st::Checkpoint&) { return true; };
    check(s.peek({Ids{10, 20, 30, 41, 50, 60, 71}, kShape}, any) == nullptr && s.peek({Ids{10, 20, 30, 40, 50, 61, 71}, kShape}, any) == a,
          "a prompt with other tokens takes none, or the shorter one before the first of them");
    const std::vector<uint64_t> half{32u, 16u, 8u};
    check(s.find({longer, half}, live) == nullptr, "nor a state of another shape");
    check(s.find({longer, kShape, 7u}, live) == nullptr, "nor one shorter than asked for");
    check(s.hits() == 2u && s.misses() == 4u, "hits and misses are counted");
    check(s.peek({longer, kShape}, live) == b && s.hits() == 2u && s.misses() == 4u, "a peek counts nothing");
    check(s.save(made({99, 98, 97}, 7u, 3u)) && s.size() == 2u && s.evictions() == 1u && s.peek({same, kShape}, live) == nullptr,
          "the one used longest ago went");
}

void test_hint() {
    st::CheckpointStore s(8u, 1u << 20u);
    st::Checkpoint      a = made({1, 2, 3}, 1u, 1u, 0u), b = made({1, 2, 3}, 2u, 2u, 1u);
    a.checkpoint_id = "11";
    b.checkpoint_id = "12";
    check(s.save(std::move(a)) && s.save(std::move(b)), "kept");
    const Ids  ids{1, 2, 3, 4};
    const auto any = [](const st::Checkpoint&) { return true; };
    st::Ask    ask{ids, kShape};
    check(s.peek(ask, any)->checkpoint_id == "11", "the first of two alike");
    ask.hint = "12";
    check(s.peek(ask, any)->checkpoint_id == "12", "the named one of two alike");
    ask.hint     = {};
    ask.not_seat = 0;
    check(s.peek(ask, any)->seat == 1u, "never the seat that asks");
}

void test_rings() {
    st::CheckpointStore s(8u, 1u << 20u);
    Ids                 prompt(6000u);
    for (size_t i = 0u; i < prompt.size(); ++i) prompt[i] = int32_t(i % 977u);
    check(s.save(made({prompt.begin(), prompt.begin() + 200}, 100u, 1u, 0u, 16u)) &&
          s.save(made({prompt.begin(), prompt.begin() + 5000}, 102u, 2u, 2u)), "kept");
    const auto any = [](const st::Checkpoint&) { return true; };
    st::Ask    ask{prompt, kShape};
    ask.ring = true;
    check(s.peek(ask, any)->seq_len == 200u, "a chat with a drafter ring takes one with a ring");
    ask.ring_blocks = 18u;
    check(s.peek(ask, any) == nullptr, "of its own size");
    ask.ring_blocks = 16u;
    check(s.peek(ask, any)->seq_len == 200u, "and finds it");
    const auto pick = [&](bool ring, uint32_t gain, uint64_t idle = 0xFFu) {
        st::Ask q{prompt, kShape};
        q.ring = ring;
        return s.pick_seat(q, idle, 8u, any, gain);
    };
    check(pick(true, st::kRingYieldNever) == 0 && pick(false, st::kRingYieldNever) == 2, "the ring wins, without one the longest");
    check(pick(true, st::kRingYieldMinGain) == 2 && pick(true, 6000u) == 0, "a much longer one without a ring wins");
    check(pick(true, st::kRingYieldNever, 0xFEu) == 2 && pick(false, st::kRingYieldNever, 0xF8u) == -1, "only idle seats");
    check(s.holds({prompt.data(), 200u}, kShape, 100u, 16u) && s.holds({prompt.data(), 200u}, kShape, 100u, 0u), "held to the token");
    check(!s.holds({prompt.data(), 200u}, kShape, 100u, 18u) && !s.holds({prompt.data(), 199u}, kShape, 100u, 0u) &&
          !s.holds({prompt.data(), 200u}, kShape, 101u, 0u) && !s.holds({prompt.data(), 5000u}, kShape, 102u, 16u), "or not held");
}

void test_seats() {
    st::CheckpointStore s(8u, 1u << 20u);
    st::Checkpoint      a = made({1, 2}, 1u, 1u, 5u), b = made({1, 2}, 2u, 1u, 3u), c = made({1, 2}, 3u, 1u, 6u);
    c.checkpoint_id = "7";
    check(s.save(std::move(a)) && s.save(std::move(b)) && s.save(std::move(c)), "kept");
    const Ids  ids{1, 2, 3};
    const auto any = [](const st::Checkpoint&) { return true; };
    st::Ask    ask{ids, kShape};
    check(s.pick_seat(ask, ~0ull, 8u, any) == 3, "the lowest seat of equals");
    ask.hint = "7";
    check(s.pick_seat(ask, ~0ull, 8u, any) == 6, "the named one first");
    check(s.pick_seat(ask, ~0ull, 6u, any) == 3, "only seats there are");
    check(s.pick_seat(ask, ~0ull, 8u, [](const st::Checkpoint& k) { return k.seat == 5u; }) == 5, "only live ones");
}

void test_limits() {
    const size_t one = made({1}, 1u, 0u).bytes();
    st::CheckpointStore s(8u, 2u * one);
    check(s.save(made({1}, 1u, 0u)) && s.save(made({2}, 1u, 0u)) && s.total_bytes() == 2u * one, "bytes are counted");
    check(s.save(made({3}, 1u, 0u)) && s.size() == 2u && s.total_bytes() == 2u * one && s.evictions() == 1u, "the oldest makes room");
    check(s.save(made({3}, 1u, 9u)) && s.size() == 2u && s.evictions() == 1u, "the same tokens of the same chat memory replace");
    check(s.save(made({3}, 2u, 9u)) && s.evictions() == 2u, "of another one they do not");
    st::Checkpoint big = made({4}, 1u, 0u);
    big.index_tail.resize(2u * one);
    check(!s.save(std::move(big)) && s.size() == 2u, "one larger than the store is refused");
    s.set_limits(100u, 5u);
    check(s.max_slots() == st::kMostCheckpoints && s.max_bytes() == 5u, "the limits are capped");
    s.set_limits(0u, 1u << 20u);
    check(!s.save(made({1}, 1u, 0u)), "a store of nothing keeps nothing");
    s.clear();
    check(s.size() == 0u && s.total_bytes() == 0u, "empty");
}

void test_ids() {
    st::CheckpointStore s(4u, 1u << 20u);
    const uint64_t      own = s.alloc_checkpoint_id(0u), given = s.alloc_checkpoint_id(1u);
    check((own & st::kRunnerCheckpointIdTag) != 0u && given == 1u && s.alloc_checkpoint_id(st::kRunnerCheckpointIdTag | 1u) == 0u,
          "own ids carry the tag, a server's never");
    const auto named = [](uint64_t id, bool server, int32_t tok) {
        st::Checkpoint c     = made({tok}, 0u, 0u);
        c.checkpoint_id      = std::to_string(id);
        c.server_supplied_id = server;
        return c;
    };
    check(s.save(named(own, false, 10)) && s.save(named(given, true, 20)) && s.size() == 2u, "kept");
    check(!s.save(named(own, true, 30)) && s.size() == 2u, "a server's id never takes over an own one");
    check(s.save(named(given, true, 40)) && s.size() == 2u, "the same name replaces");
    check(s.evict_by_id("") == 0u && s.evict_by_id("5") == 0u && s.evict_by_id(std::to_string(given)) == 1u && s.evict_by_id(std::to_string(own)) == 1u &&
          s.size() == 0u && s.total_bytes() == 0u, "evicted by name");
}

void test_env() {
    ::setenv("BANZ_PREFIX_CACHE_SLOTS", "99", 1);
    ::setenv("BANZ_PREFIX_CACHE_MIB", "16384", 1);
    ::unsetenv("BANZ_PREFIX_CACHE_MAX_MIB");
    st::CheckpointStore s;
    check(s.max_slots() == 16u && s.max_bytes() == (2048ull << 20u), "the limits as built");
    s.configure_from_env();
    check(s.max_slots() == 64u && s.max_bytes() == (16384ull << 20u), "as the settings say");
    ::setenv("BANZ_PREFIX_CACHE_MAX_MIB", "3", 1);
    s.configure_from_env();
    check(s.max_bytes() == (3ull << 20u), "the newer name first");
}
}  // namespace

int main() {
    test_longest();
    test_hint();
    test_rings();
    test_seats();
    test_limits();
    test_ids();
    test_env();
    std::printf("core_checkpoint_store: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
