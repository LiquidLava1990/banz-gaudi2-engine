// Card open waits (core, any model, any layout): the open is tried again while the driver says an earlier process
// still holds, releases or resets the card (EBUSY, EAGAIN), and the engines must report idle before the card is used;
// both waits are bounded and read only. The idle read follows the query's own result, never errno, and only idle opens
// the card: a failed query never counts as idle. Fakes stand in for the driver; no card is touched.
#include "banz/core/card_idle.hpp"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace core = banz::core;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

// A driver that answers the listed tries in order, then the last one forever.
struct FakeOpen {
    std::vector<core::CardOpenTry> tries;
    size_t                         calls = 0u;
    core::CardOpenTry              operator()() {
        const size_t k = calls < tries.size() ? calls : tries.size() - 1u;
        ++calls;
        return tries[k];
    }
};

// A clock that moves only when the fake naps or a fake read takes its time, so that a bound is exact.
struct FakeClock {
    uint64_t now = 0u;
    uint64_t operator()() const { return now; }
};

struct FakeSleep {
    uint32_t   slept_ms = 0u;
    uint32_t   naps     = 0u;
    FakeClock* clock    = nullptr;  // moved by every nap, when the test gives the wait this clock
    void       operator()(uint32_t ms) {
        slept_ms += ms;
        ++naps;
        if (clock != nullptr) clock->now += ms;
    }
};

void test_open_waits_while_busy() {
    for (const int code : {EBUSY, EAGAIN}) {
        const std::string at = code == EBUSY ? " (EBUSY)" : " (EAGAIN)";
        FakeOpen          drv{{{-1, code}, {-1, code}, {-1, code}, {7, 0}}};
        FakeSleep         nap;
        std::string       err;
        const int         fd = core::wait_card_open(drv, nap, 10000u, "card 3", &err);
        check(fd == 7 && drv.calls == 4u && nap.naps == 3u, "the open is tried again while the driver says busy" + at);
        check(err.empty(), "a late open leaves no error" + at);
    }
    FakeOpen  neg{{{-EBUSY, 0}, {5, 0}}};
    FakeSleep nap;
    check(core::wait_card_open(neg, nap, 10000u, "card 3", nullptr) == 5, "a negative errno result counts as busy too");
}

void test_open_gives_up() {
    FakeOpen    gone{{{-1, ENOENT}}};
    FakeSleep   nap;
    std::string err;
    check(core::wait_card_open(gone, nap, 10000u, "card 3", &err) == -1 && gone.calls == 1u && nap.naps == 0u,
          "any other failure is final at once");
    check(err.find("card 3") != std::string::npos && err.find("errno " + std::to_string(ENOENT)) != std::string::npos,
          "the error names the card and the errno");
    FakeOpen    busy{{{-1, EBUSY}}};
    FakeSleep   nap2;
    std::string err2;
    check(core::wait_card_open(busy, nap2, 1000u, "card 3", &err2) == -1 && nap2.slept_ms == 1000u,
          "a busy card is given up after the bound");
    check(err2.find("1000 ms") != std::string::npos && err2.find("earlier process") != std::string::npos,
          "the error says how long it waited and why");
    FakeOpen  once{{{-1, EBUSY}, {9, 0}}};
    FakeSleep nap3;
    check(core::wait_card_open(once, nap3, 0u, "card 3", nullptr) == -1 && once.calls == 1u, "wait 0 tries the open once");
}

core::CardIdleRead busy() { return {core::CardIdleState::kBusy, 0, {0x5u}}; }
core::CardIdleRead idle() { return {core::CardIdleState::kIdle, 0, {}}; }
core::CardIdleRead failed(int err) { return {core::CardIdleState::kQueryFailed, err, {}}; }

// A fake hlthunk_get_busy_engines_mask: the given result and answer, errno left holding an old value (EAGAIN, as the
// thunk leaves it after retrying its ioctl), then the read of that call.
core::CardIdleRead read_of(int rc, uint32_t is_idle, uint64_t mask) {
    core::CardEnginesIdleInfo info{};
    info.is_idle = is_idle;
    info.mask[0] = mask;
    errno        = EAGAIN;
    return core::card_idle_read(rc, info);
}

// The read follows the call's own result only, whatever errno holds.
void test_idle_read() {
    check(read_of(0, 1u, 0u).state == core::CardIdleState::kIdle, "answered idle is idle, though errno holds EAGAIN");
    const core::CardIdleRead busy_read = read_of(0, 0u, 0x30u);
    check(busy_read.state == core::CardIdleState::kBusy && busy_read.busy_mask[0] == 0x30u && busy_read.busy_mask[1] == 0u &&
              busy_read.err == 0,
          "answered not idle is busy with its mask, though errno holds EAGAIN");
    const core::CardIdleRead unanswered = read_of(-EBUSY, 1u, 0u);
    check(unanswered.state == core::CardIdleState::kQueryFailed && unanswered.err == EBUSY,
          "-EBUSY (device not operational) is a failed read whatever the answer struct holds");
    const core::CardIdleRead fault = read_of(-EFAULT, 0u, 0u);
    check(fault.state == core::CardIdleState::kQueryFailed && fault.err == EFAULT, "-EFAULT is a failed read");
    check(read_of(1, 1u, 0u).state == core::CardIdleState::kQueryFailed, "a positive result is no answer either");
    check(core::card_idle_query_unanswered(EBUSY) && core::card_idle_query_unanswered(EAGAIN) &&
              core::card_idle_query_unanswered(EINTR) && !core::card_idle_query_unanswered(EIO) &&
              !core::card_idle_query_unanswered(ENOSYS) && !core::card_idle_query_unanswered(EFAULT),
          "only EBUSY, EAGAIN and EINTR mean the driver did not answer yet");
}

void test_idle() {
    int         reads = 0;
    FakeSleep   nap;
    std::string msg;
    check(core::wait_card_idle([&]() { return ++reads > 5 ? idle() : busy(); }, nap, 10000u, "card 3", &msg) ==
                  core::CardIdleOutcome::kIdle && reads == 6 && nap.naps == 5u,
          "the card is used once its engines report idle");
    FakeClock   clock2;
    FakeSleep   nap2;
    nap2.clock = &clock2;
    std::string err2;
    check(core::wait_card_idle([]() { return busy(); }, nap2, 1000u, "card 3", &err2, clock2) ==
                  core::CardIdleOutcome::kRefused && nap2.slept_ms == 1000u,
          "busy engines are refused after the bound");
    check(err2.find("after 1000 ms") != std::string::npos, "the refusal reports the time that passed");
    check(err2.find("card 3") != std::string::npos && err2.find("still busy") != std::string::npos &&
              err2.find("nothing was reset") != std::string::npos,
          "the refusal is clear and says nothing was reset");
    check(err2.find("query answered") != std::string::npos && err2.find("query failed") == std::string::npos &&
              err2.find("busy engines mask 0x5") != std::string::npos,
          "the refusal says the query answered, not that it failed, and names the busy mask");
    int         failed_reads = 0;
    FakeSleep   nap4;
    std::string said;
    check(core::wait_card_idle([&]() { return ++failed_reads > 2 ? failed(EIO) : busy(); }, nap4, 10000u, "card 3",
                               &said) == core::CardIdleOutcome::kQueryFailed &&
              failed_reads == 3 && nap4.naps == 2u,
          "a failed query ends the wait at once and refuses: no further reads, never idle");
    check(said.find("card 3") != std::string::npos && said.find("idle query failed") != std::string::npos &&
              said.find("errno " + std::to_string(EIO)) != std::string::npos &&
              said.find("never counts as idle") != std::string::npos && said.find("refused") != std::string::npos &&
              said.find("BANZ_CARD_IDLE_WAIT_MS=0") != std::string::npos && said.find("still busy") == std::string::npos,
          "a failed query is refused with the card, the errno and the switch, and is not a busy refusal");
    std::string nosys;
    FakeSleep   nap5;
    check(core::wait_card_idle([]() { return failed(ENOSYS); }, nap5, 10000u, "card 3", &nosys) ==
                  core::CardIdleOutcome::kQueryFailed && nap5.naps == 0u &&
              nosys.find("errno " + std::to_string(ENOSYS)) != std::string::npos,
          "a thunk without the query (ENOSYS) refuses at once");
    int         resets = 0;
    FakeSleep   nap6;
    check(core::wait_card_idle([&]() { return ++resets > 3 ? idle() : failed(EBUSY); }, nap6, 10000u, "card 3",
                               nullptr) == core::CardIdleOutcome::kIdle &&
              resets == 4 && nap6.naps == 3u,
          "a query the driver refuses while the device resets (EBUSY) is read again until idle");
    std::string never;
    FakeClock   clock7;
    FakeSleep   nap7;
    nap7.clock = &clock7;
    check(core::wait_card_idle([]() { return failed(EBUSY); }, nap7, 1000u, "card 3", &never, clock7) ==
                  core::CardIdleOutcome::kRefused && nap7.slept_ms == 1000u,
          "a query never answered is refused after the bound");
    check(never.find("not answered for 1000 ms") != std::string::npos &&
              never.find("errno " + std::to_string(EBUSY)) != std::string::npos &&
              never.find("nothing was reset") != std::string::npos && never.find("still busy") == std::string::npos,
          "that refusal names the unanswered query and its errno, not busy engines");
    int         reads_missing = 0;
    FakeSleep   nap8;
    std::string absent;
    check(core::wait_card_idle([&]() { ++reads_missing; return core::card_idle_query_missing(); }, nap8, 10000u,
                               "card 3", &absent) == core::CardIdleOutcome::kQueryFailed &&
              reads_missing == 1 && nap8.naps == 0u,
          "a thunk without the query refuses at once, never idle");
    check(absent.find("card 3") != std::string::npos && absent.find("hlthunk_get_busy_engines_mask") != std::string::npos &&
              absent.find("update") != std::string::npos && absent.find("BANZ_CARD_IDLE_WAIT_MS=0") != std::string::npos &&
              absent.find("nothing was reset") != std::string::npos && absent.find("errno") == std::string::npos,
          "that refusal names the missing symbol, the update and the switch that opens without the check");
    FakeSleep nap9;
    check(core::wait_card_idle([]() { return core::card_idle_query_missing(); }, nap9, 0u, "card 3", nullptr) ==
              core::CardIdleOutcome::kIdle,
          "wait 0 opens without the query");
    int       skipped = 0;
    FakeSleep nap3;
    check(core::wait_card_idle([&]() { return ++skipped > 99 ? idle() : busy(); }, nap3, 0u, "card 3", nullptr) ==
                  core::CardIdleOutcome::kIdle && skipped == 0,
          "wait 0 skips the idle check");
}

// The refusal text for one busy answer of the driver (a 1 ms bound: one nap, then the bound has passed).
std::string busy_refusal(const core::CardEnginesIdleInfo& info) {
    const core::CardIdleRead read = core::card_idle_read(0, info);
    FakeSleep                nap;
    std::string              said;
    check(core::wait_card_idle([&]() { return read; }, nap, 1u, "card 3", &said) == core::CardIdleOutcome::kRefused,
          "a busy answer is refused after the bound");
    return said;
}

// Gaudi 2 has more than 64 engines: the driver's busy mask is four words, and a busy engine in a later word must show.
void test_busy_mask_words() {
    core::CardEnginesIdleInfo info{};
    info.mask[1] = 0x10u;  // one busy engine, in word 1 (engines 64 to 127) only
    check(busy_refusal(info).find("busy engines mask 0x0,0x10,0x0,0x0") != std::string::npos,
          "a busy engine only in word 1 shows in the refusal");
    info         = core::CardEnginesIdleInfo{};
    info.mask[0] = 0x5u;
    info.mask[1] = 0x6u;
    info.mask[2] = 0x7u;
    info.mask[3] = 0x1ULL << 63;
    check(busy_refusal(info).find("busy engines mask 0x5,0x6,0x7,0x8000000000000000") != std::string::npos,
          "all four words show, whole (word 3 up to its top bit)");
}

// The bound is the clock's: a read that takes time counts, not only the naps. On a fake clock, reads of 400 ms and naps
// of 100 ms: reads end at 400, 900 and 1400 ms, and the third is past the 1000 ms bound.
void test_idle_bound_follows_the_clock() {
    FakeClock   clock;
    FakeSleep   nap;
    nap.clock = &clock;
    int         reads = 0;
    std::string said;
    const auto  slow_busy = [&]() {
        ++reads;
        clock.now += 400u;
        return busy();
    };
    check(core::wait_card_idle(slow_busy, nap, 1000u, "card 3", &said, clock) == core::CardIdleOutcome::kRefused,
          "slow busy reads are refused after the bound");
    check(reads == 3 && nap.slept_ms == 200u, "three reads and two naps use up the bound, not eleven reads");
    check(said.find("after 1400 ms") != std::string::npos, "the refusal reports the time that passed, 1400 ms");
}

// The default clock of a wait is the steady clock. Two reads of 150 ms use up 300 ms; counting one nominal 100 ms per
// nap reads four times and reports 300 ms.
void test_idle_bound_is_real_time() {
    int         reads = 0;
    FakeSleep   nap;
    std::string said;
    const auto  slow_busy = [&]() {
        ++reads;
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        return busy();
    };
    check(core::wait_card_idle(slow_busy, nap, 300u, "card 3", &said) == core::CardIdleOutcome::kRefused,
          "slow busy reads are refused after the bound");
    check(reads < 4, "the bound counts the time the reads took (" + std::to_string(reads) + " reads in 300 ms)");
    const size_t at = said.find("after ");
    check(at != std::string::npos && std::strtoul(said.c_str() + at + 6u, nullptr, 10) >= 300ul,
          "the refusal reports at least the 300 ms that passed");
}

void test_env() {
    unsetenv("BANZ_CARD_IDLE_WAIT_MS");
    check(core::card_idle_wait_ms() == core::kCardWaitMsDefault, "the bound defaults to 10 s");
    setenv("BANZ_CARD_IDLE_WAIT_MS", "2500", 1);
    check(core::card_idle_wait_ms() == 2500u, "the bound follows BANZ_CARD_IDLE_WAIT_MS");
    setenv("BANZ_CARD_IDLE_WAIT_MS", "0", 1);
    check(core::card_idle_wait_ms() == 0u, "0 is allowed: one open try and no idle check");
    setenv("BANZ_CARD_IDLE_WAIT_MS", "soon", 1);
    check(core::card_idle_wait_ms() == core::kCardWaitMsDefault, "a bad value keeps the default");
    unsetenv("BANZ_CARD_IDLE_WAIT_MS");
}

std::string read_source(const char* rel) {
    std::ifstream     src(std::string(BANZ_SOURCE_DIR) + rel);
    std::stringstream text;
    text << src.rdbuf();
    return text.str();
}

std::string text_after(const std::string& s, const std::string& head, size_t n) {
    const size_t at = s.find(head);
    return at == std::string::npos ? std::string() : s.substr(at, n);
}

void test_hook_point() {
    const std::string scal = read_source("/engine/src/hw_direct_scal.cpp");
    const std::string open = text_after(scal, "bool DirectScalCard::open(uint32_t module_id, std::string* err_msg) {", 900u);
    check(open.find("open_card_when_ready(hlt_api_, module_id, err_msg)") != std::string::npos &&
              open.find("card_engines_idle(hlt_api_, fd_, module_id, err_msg)") != std::string::npos,
          "the card open goes through both waits");
    const std::string ready = text_after(scal, "int wait_open(const HlThunkApiTable& api", 900u);
    check(ready.find("banz::core::wait_card_open(") != std::string::npos, "the open is tried through the core wait");
    std::string idle = text_after(scal, "bool card_engines_idle(const HlThunkApiTable& api", 4000u);
    idle             = idle.substr(0u, idle.find("\n}\n"));  // the function's body only
    check(idle.find("banz::core::wait_card_idle(") != std::string::npos &&
              idle.find("api.hlthunk_get_busy_engines_mask") != std::string::npos &&
              idle.find("card_idle_read(fn_mask(fd, &info), info)") != std::string::npos,
          "the engines are read through the driver's idle query, judged by the call's own result");
    check(idle.find("errno") == std::string::npos, "the idle check never reads errno");
    check(idle.find("banz::core::card_idle_query_missing()") != std::string::npos,
          "a thunk without the query is refused through the core text that names the missing symbol");
    check(idle.find("outcome != banz::core::CardIdleOutcome::kIdle") != std::string::npos &&
              idle.find("CardIdleOutcome::kRefused") == std::string::npos,
          "every outcome but idle refuses the open: a failed query never counts as idle");
    const std::string plumb = read_source("/engine/src/device_plumbing.cpp");
    check(plumb.find("out.hlthunk_get_busy_engines_mask = dlsym(out.handle, \"hlthunk_get_busy_engines_mask\");") !=
              std::string::npos,
          "the idle query is bound as an optional symbol");
}

}  // namespace

int main() {
    test_open_waits_while_busy();
    test_open_gives_up();
    test_idle_read();
    test_idle();
    test_busy_mask_words();
    test_idle_bound_follows_the_clock();
    test_idle_bound_is_real_time();
    test_env();
    test_hook_point();
    std::printf("SUMMARY: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
