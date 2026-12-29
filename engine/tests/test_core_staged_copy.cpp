// banz/core/staged_copy.hpp against a frozen copy of the loop the Qwen4 runner's weight loader ran by hand (wait the
// current slot, fill its buffer, fire, flip the slot when two are in rotation; drain waits slot 0 then 1): the same
// call sequence (wait, fire, slot, address, length) and the same bytes for one and two slots, chunked and whole puts,
// a failing wait and a failing fire; and against the DeepSeek upload stream's rotation (slot = chunks % slots, three
// slots) with acquire telling a failed wait from a slot without a buffer.
#include "banz/core/staged_copy.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct FakeCard {
    std::vector<uint8_t>     slot_buf[2] = {std::vector<uint8_t>(64), std::vector<uint8_t>(64)};
    std::vector<uint8_t>     hbm         = std::vector<uint8_t>(1024, 0);
    std::vector<std::string> calls;
    int                      fail_wait_at = -1; // call index of a wait that fails
    int                      fail_fire_at = -1;

    bool wait(int s) {
        calls.push_back("w" + std::to_string(s));
        return static_cast<int>(calls.size()) - 1 != fail_wait_at;
    }
    bool fire(int s, uint64_t dst, uint64_t n) {
        calls.push_back("f" + std::to_string(s) + "@" + std::to_string(dst) + "+" + std::to_string(n));
        if (static_cast<int>(calls.size()) - 1 == fail_fire_at) return false;
        for (uint64_t i = 0; i < n; ++i) hbm[dst + i] = slot_buf[s][i];
        return true;
    }
};

// Frozen copy of the runner's hand loop (tools/banz_qwen4_runner.cpp before the move, dense copy and scale sites).
bool old_put(FakeCard& c, int& cur, bool dbl, const uint8_t* src, uint64_t dst, uint64_t len, uint64_t chunk) {
    for (uint64_t pos = 0; pos < len; pos += chunk) {
        const uint64_t n = len - pos < chunk ? len - pos : chunk;
        if (!c.wait(cur)) return false;
        std::memcpy(c.slot_buf[dbl ? cur : 0].data(), src + pos, n);
        if (!c.fire(dbl ? cur : 0, dst + pos, n)) return false;
        if (dbl) cur ^= 1;
    }
    return true;
}

banz::core::StagedCopy make(FakeCard& c, bool dbl) {
    banz::core::StagedCopyHooks h;
    h.host      = [&c](int s) { return c.slot_buf[s].data(); };
    h.fire      = [&c](int s, uint64_t d, uint64_t n) { return c.fire(s, d, n); };
    h.wait      = [&c](int s) { return c.wait(s); };
    h.slots     = dbl ? 2 : 1;
    return banz::core::StagedCopy(std::move(h));
}

void same_run(bool dbl, int fail_wait, int fail_fire, const std::string& name) {
    std::vector<uint8_t> src(300);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 7u + 3u);
    FakeCard a, b;
    a.fail_wait_at = b.fail_wait_at = fail_wait;
    a.fail_fire_at = b.fail_fire_at = fail_fire;
    int  cur = 0;
    bool ok_a = old_put(a, cur, dbl, src.data(), 10, 150, 64) && old_put(a, cur, dbl, src.data() + 150, 400, 40, 64);
    // The runner's drain waited slot 1 too; with one slot that wait returned at once (only the two slot path set
    // its in flight mark), so the one slot oracle drains slot 0 only.
    if (ok_a) ok_a = a.wait(0) && (!dbl || a.wait(1));
    auto s    = make(b, dbl);
    bool ok_b = s.put_chunked(src.data(), 10, 150, 64) && s.put(src.data() + 150, 400, 40);
    if (ok_b) ok_b = s.drain();
    check(ok_a == ok_b, name + ": same result");
    check(a.calls == b.calls, name + ": same wait and fire sequence");
    check(a.hbm == b.hbm, name + ": same card bytes");
    if (fail_wait < 0 && fail_fire < 0) check(ok_b, name + ": succeeds");
}

void acquire_send_rotates() {
    FakeCard c;
    auto     s = make(c, true);
    check(s.slot() == 0, "starts on slot 0");
    uint8_t* h = s.acquire();
    check(h == c.slot_buf[0].data(), "acquire gives slot 0's buffer");
    h[0] = 9u;
    check(s.send(5, 1), "send ok");
    check(s.slot() == 1 && c.hbm[5] == 9u, "send rotates and copies");
    check(s.acquire() == c.slot_buf[1].data(), "then slot 1");
    check(!s.put_chunked(nullptr, 0, 5, 0) && s.put_chunked(nullptr, 0, 0, 0), "chunk 0 refuses a non empty copy");
    banz::core::StagedCopy empty(banz::core::StagedCopyHooks{});
    check(empty.acquire() == nullptr && !empty.send(0, 1) && !empty.drain(), "missing hooks refuse");
}

void rotation_of_n_slots() {
    std::vector<std::vector<uint8_t>> bufs(3, std::vector<uint8_t>(8));
    std::vector<int>                  seen;
    banz::core::StagedCopyHooks       h;
    h.host  = [&](int s) { return bufs[static_cast<size_t>(s)].data(); };
    h.fire  = [&](int s, uint64_t, uint64_t) { seen.push_back(s); return true; };
    h.wait  = [](int) { return true; };
    h.slots = 3;
    banz::core::StagedCopy s(std::move(h));
    bool ok = true;
    for (int chunk = 0; chunk < 7; ++chunk) {
        ok = ok && s.acquire() == bufs[static_cast<size_t>(chunk % 3)].data() && s.send(0, 1);
    }
    check(ok && seen == std::vector<int>({0, 1, 2, 0, 1, 2, 0}), "three slots rotate as chunks % slots");
    banz::core::StagedCopyHooks none;
    none.host = [](int) -> uint8_t* { return nullptr; };
    none.wait = [](int) { return true; };
    banz::core::StagedCopy held(std::move(none));
    check(held.acquire() == nullptr && held.waited(), "a slot without a buffer: waited, no buffer");
    banz::core::StagedCopyHooks bad;
    bad.host = [&](int) { return bufs[0].data(); };
    bad.wait = [](int) { return false; };
    banz::core::StagedCopy failed(std::move(bad));
    check(failed.acquire() == nullptr && !failed.waited(), "a failed wait: not waited");
    banz::core::StagedCopyHooks zero;
    zero.slots = 0;
    zero.wait  = [](int) { return true; };
    zero.fire  = [](int, uint64_t, uint64_t) { return true; };
    banz::core::StagedCopy one(std::move(zero));
    check(one.send(0, 1) && one.slot() == 0, "zero slots count as one");
}

} // namespace

int main() {
    for (const bool dbl : {true, false}) {
        const std::string tag = dbl ? "two slots" : "one slot";
        same_run(dbl, -1, -1, tag);
        same_run(dbl, 2, -1, tag + ", wait fails");
        same_run(dbl, -1, 3, tag + ", fire fails");
    }
    acquire_send_rotates();
    rotation_of_n_slots();
    std::printf("core_staged_copy: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
