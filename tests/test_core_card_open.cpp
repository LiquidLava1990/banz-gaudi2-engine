// SPDX-License-Identifier: Apache-2.0
// DirectScalCard::open on a fake driver (core, any model, any layout): the open waits while the driver says busy, the
// engines must report idle before the card is used, and only idle opens the card. The idle query is judged by the
// call's own result, never by errno: every fake answer leaves errno holding an old value (EAGAIN, as the real thunk
// leaves it after retrying its ioctl). Busy engines are refused with a text that says busy and names the busy mask (all
// four words of it: Gaudi 2 has more than 64 engines); a query the driver refuses while the device is not operational
// (-EBUSY, habanalabs_ioctl.c:1469 to 1473) is read again within the bound, then refused; a query that fails otherwise
// refuses at once: a failed query never counts as idle. A libhl-thunk without the query at all (dlsym finds no
// hlthunk_get_busy_engines_mask) refuses at once too, naming the missing symbol and what to do.
// The fake answers every driver entry point from this program: the program's own dlopen hands the library the program
// itself, so the real libhl-thunk and libscal are never loaded and no card is touched. The open ends at the fake's
// hlthunk_get_hw_ip_info, which fails: a start that got past the idle check shows as that error.
#include "banz/device_plumbing.hpp"
#include "banz/direct_scal.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_loader.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

// kNotOperational: the driver refuses the INFO query with EBUSY (a device in its reset after a release), for
// `unanswered_reads` reads, then answers idle (or forever when that is negative).
enum class Idle { kIdle, kBusy, kNotOperational, kQueryFails };

constexpr uint64_t kBusyMask = 0x5ULL;  // the busy engines the fake reports

// What the fake driver answers, and what it was asked.
struct Driver {
    int  busy_tries  = 0;  // opens that fail with EBUSY before a descriptor is given
    Idle idle        = Idle::kIdle;
    int  unanswered_reads = -1;
    int  busy_word   = 0;      // the word of the busy mask that holds the busy engines (Gaudi 2: four words of 64)
    bool no_idle_query = false;  // an old libhl-thunk: dlsym does not find hlthunk_get_busy_engines_mask
    int  open_calls  = 0;
    int  idle_calls  = 0;
    int  hw_ip_calls = 0;
    int  blocks      = -1;  // whole 2 MiB host blocks: an open takes one, ENOMEM without one (negative: never short)
    int  pool_blocks = 0;   // what a card's host pool takes once the card is open and idle
    int  close_calls = 0;
};
Driver g_driver;

bool is_driver(const char* path) {
    return path != nullptr && (std::strstr(path, "libscal") != nullptr || std::strstr(path, "libhl-thunk") != nullptr ||
                               std::strstr(path, "libhlml") != nullptr);
}

using DlsymFn = void* (*)(void*, const char*);

// The libc dlsym behind this program's own: by its version, as a plain lookup would find the program's again.
DlsymFn real_dlsym() {
    void* found = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");  // glibc 2.34 and later
    if (found == nullptr) found = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    return reinterpret_cast<DlsymFn>(found);
}

}  // namespace

extern "C" {

void* dlopen(const char* path, int flags) noexcept {
    using Open              = void* (*)(const char*, int);
    static const auto  next = reinterpret_cast<Open>(dlsym(RTLD_NEXT, "dlopen"));
    return next(is_driver(path) ? nullptr : path, flags);
}

// The program's own dlsym, so that a thunk without the idle query can be played: the loader gets no such symbol. The
// real dlsym is found by version (it is this one that the program defines for itself and for the library).
void* dlsym(void* handle, const char* name) noexcept {
    static const auto next = real_dlsym();
    if (g_driver.no_idle_query && std::strcmp(name, "hlthunk_get_busy_engines_mask") == 0) return nullptr;
    return next(handle, name);
}

int hlthunk_open(int, const char*) { return ::open("/dev/null", O_RDWR | O_CLOEXEC); }
int hlthunk_open_by_module_id(uint32_t) {
    if (++g_driver.open_calls <= g_driver.busy_tries) {
        errno = EBUSY;
        return -1;
    }
    if (g_driver.blocks == 0) {
        errno = ENOMEM;
        return -1;
    }
    if (g_driver.blocks > 0) --g_driver.blocks;
    return ::open("/dev/null", O_RDWR | O_CLOEXEC);
}
int hlthunk_close(int fd) {
    ++g_driver.close_calls;
    return ::close(fd);
}
int hlthunk_get_hw_ip_info(int, void*) {
    ++g_driver.hw_ip_calls;
    if (g_driver.blocks > 0) g_driver.blocks -= std::min(g_driver.blocks, g_driver.pool_blocks);
    return -1;
}
uint64_t hlthunk_device_memory_alloc(int, uint64_t, uint64_t, bool, bool) { return 0ULL; }
int      hlthunk_device_memory_free(int, uint64_t) { return 0; }
uint64_t hlthunk_device_memory_map(int, uint64_t, uint64_t) { return 0ULL; }
uint64_t hlthunk_host_memory_map(int, void*, uint64_t, uint64_t) { return 0ULL; }
uint64_t hlthunk_host_memory_map_flags(int, void*, uint64_t, uint64_t, uint32_t) { return 0ULL; }
int      hlthunk_memory_unmap(int, uint64_t) { return 0; }

}  // extern "C"

namespace {

// One HW_IDLE read of the fake: the INFO ioctl's result (0, or the negative errno) and its is_idle word. errno is
// left at EAGAIN whatever the answer, as the real thunk leaves it after it retried the ioctl (libhl-thunk.so 0x7d70).
int fake_hw_idle(uint32_t* is_idle) {
    const int n = ++g_driver.idle_calls;
    errno       = EAGAIN;
    *is_idle    = 0u;
    switch (g_driver.idle) {
        case Idle::kIdle: *is_idle = 1u; return 0;
        case Idle::kBusy: return 0;
        case Idle::kQueryFails: return -EIO;
        case Idle::kNotOperational: break;
    }
    if (g_driver.unanswered_reads < 0 || n <= g_driver.unanswered_reads) return -EBUSY;
    *is_idle = 1u;
    return 0;
}

// struct hlthunk_engines_idle_info (hlthunk.h:180).
struct FakeEnginesIdleInfo {
    uint32_t is_idle;
    uint32_t pad;
    uint64_t mask[4];
};

}  // namespace

extern "C" {

// The thunk's busy mask query (libhl-thunk.so 0x7de0): 0 with the answer filled, or the negative errno of its ioctl.
// The answer is taken as void*: a parameter of a type in the unnamed namespace would hide the symbol from dlsym.
int hlthunk_get_busy_engines_mask(int, void* out) {
    auto* info = static_cast<FakeEnginesIdleInfo*>(out);
    if (info == nullptr) return -EINVAL;
    uint32_t  idle = 0u;
    const int rc   = fake_hw_idle(&idle);
    if (rc != 0) return rc;
    *info         = FakeEnginesIdleInfo{};
    info->is_idle = idle;
    info->mask[g_driver.busy_word] = idle != 0u ? 0ULL : kBusyMask;
    return 0;
}

// The scal entry points the loader binds; the open never gets as far as calling one.
#define FAKE_SCAL(name) \
    int name() { return 1; }
FAKE_SCAL(scal_init)
FAKE_SCAL(scal_destroy)
FAKE_SCAL(scal_get_sram_size)
FAKE_SCAL(scal_get_pool_handle_by_name)
FAKE_SCAL(scal_pool_get_info)
FAKE_SCAL(scal_allocate_buffer)
FAKE_SCAL(scal_free_buffer)
FAKE_SCAL(scal_buffer_get_info)
FAKE_SCAL(scal_get_stream_handle_by_name)
FAKE_SCAL(scal_stream_set_commands_buffer)
FAKE_SCAL(scal_stream_get_info)
FAKE_SCAL(scal_stream_submit)
FAKE_SCAL(scal_get_completion_group_handle_by_name)
FAKE_SCAL(scal_completion_group_get_infoV3)
FAKE_SCAL(scal_completion_group_wait)
FAKE_SCAL(scal_get_host_fence_counter_handle_by_name)
FAKE_SCAL(scal_host_fence_counter_get_info)
FAKE_SCAL(scal_get_sm_info)
FAKE_SCAL(scal_get_so_pool_handle_by_name)
FAKE_SCAL(scal_so_pool_get_info)
FAKE_SCAL(scal_get_so_monitor_handle_by_name)
FAKE_SCAL(scal_get_cluster_handle_by_name)
FAKE_SCAL(scal_cluster_get_info)
FAKE_SCAL(scal_bg_workV2)
#undef FAKE_SCAL

}  // extern "C"

namespace {

// True when the loaders hand out this program's fakes, not a real driver library. Nothing opens a card before it is.
bool fakes_answer() {
    ge::HlThunkApiTable thunk;
    ge::ScalApiTable    scal;
    std::string         err;
    const bool          thunk_mine = ge::load_hlthunk_api(thunk, &err) &&
                            thunk.hlthunk_open_by_module_id == reinterpret_cast<void*>(&hlthunk_open_by_module_id) &&
                            thunk.hlthunk_get_busy_engines_mask ==
                                reinterpret_cast<void*>(&hlthunk_get_busy_engines_mask);
    ge::unload_hlthunk_api(thunk);
    const bool scal_mine = ge::load_scal_api(scal, &err) && scal.scal_init == reinterpret_cast<void*>(&scal_init);
    ge::unload_scal_api(scal);
    return thunk_mine && scal_mine;
}

struct OpenResult {
    bool        ok = false;
    std::string err;
    std::string warned;  // what the open printed on stderr
};

std::string drain(int fd) {
    std::string out;
    char        buf[4096];
    for (ssize_t n = ::read(fd, buf, sizeof(buf)); n > 0; n = ::read(fd, buf, sizeof(buf))) {
        out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

// One DirectScalCard::open of module 5 against the fake driver as `driver` describes it, its stderr captured.
OpenResult open_card(const Driver& driver, uint32_t wait_ms) {
    g_driver = driver;
    setenv("BANZ_CARD_IDLE_WAIT_MS", std::to_string(wait_ms).c_str(), 1);
    int pipe_fds[2];
    if (::pipe(pipe_fds) != 0) std::abort();
    std::fflush(stderr);
    const int  saved = ::dup(STDERR_FILENO);
    OpenResult r;
    ::dup2(pipe_fds[1], STDERR_FILENO);
    {
        ge::DirectScalCard card;
        r.ok = card.open(5u, &r.err);
    }
    std::fflush(stderr);
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    ::close(pipe_fds[1]);
    r.warned = drain(pipe_fds[0]);
    ::close(pipe_fds[0]);
    return r;
}

size_t count_of(const std::string& text, const std::string& what) {
    size_t n = 0u;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1u)) ++n;
    return n;
}

bool has(const std::string& text, const char* what) { return text.find(what) != std::string::npos; }

constexpr const char* kPastIdle = "hlthunk_get_hw_ip_info";  // the fake's failure: the start got past the idle check

void test_open_waits_for_the_driver() {
    Driver d;
    d.busy_tries     = 2;
    const OpenResult r = open_card(d, 5000u);
    check(g_driver.open_calls == 3 && g_driver.idle_calls == 1 && g_driver.hw_ip_calls == 1,
          "the open is tried again while the driver says busy, then the engines are read once and the open goes on");
    check(!r.ok && has(r.err, kPastIdle), "a late open that finds idle engines reaches the next step of the open");
    Driver stuck;
    stuck.busy_tries     = 1000000;
    const OpenResult s   = open_card(stuck, 300u);
    check(!s.ok && has(s.err, "the driver refused the open") && has(s.err, "earlier process"),
          "a driver that stays busy is refused after the bound, with the reason");
    check(g_driver.open_calls >= 3 && g_driver.idle_calls == 0 && g_driver.hw_ip_calls == 0,
          "a card the driver never gave is not read or used");
}

void test_idle_open_is_logged() {
    Driver d;
    const OpenResult r = open_card(d, 5000u);
    check(has(r.err, kPastIdle) && g_driver.idle_calls == 1, "idle engines with an old errno open the card at once");
    check(count_of(r.warned, "engine idle check passed") == 1 && has(r.warned, "card module 5") &&
              has(r.warned, " ms (1 read"),
          "the open says once that the idle check ran, saw idle, and how long it took");
}

void test_busy_engines_are_refused() {
    Driver d;
    d.idle           = Idle::kBusy;
    const OpenResult r = open_card(d, 300u);
    check(!r.ok && has(r.err, "still busy") && has(r.err, "nothing was reset"),
          "busy engines are refused, though errno holds an old EAGAIN");
    check(has(r.err, "query answered") && !has(r.err, "query failed") && has(r.err, "busy engines mask 0x5"),
          "the refusal says the idle query answered, not that it failed, and names the busy mask");
    check(g_driver.idle_calls >= 2 && g_driver.hw_ip_calls == 0, "busy engines are read again, and the card is not used");
}

// Gaudi 2 has more than 64 engines: the driver's busy mask is four words, and every word shows in the refusal.
void test_busy_mask_shows_every_word() {
    Driver d;
    d.idle           = Idle::kBusy;
    d.busy_word      = 1;  // a busy engine only in word 1 (engines 64 to 127)
    const OpenResult r = open_card(d, 300u);
    check(!r.ok && has(r.err, "still busy") && has(r.err, "busy engines mask 0x0,0x5,0x0,0x0"),
          "a busy engine only in word 1 of the mask shows in the refusal");
    d.busy_word = 3;
    const OpenResult s = open_card(d, 300u);
    check(!s.ok && has(s.err, "busy engines mask 0x0,0x0,0x0,0x5"), "a busy engine in word 3 shows too");
}

// An old libhl-thunk without hlthunk_get_busy_engines_mask: the check cannot run, and a missing query never counts as
// idle. The refusal names the missing symbol and what to do; wait 0 opens without the check.
void test_missing_idle_query_is_named() {
    Driver d;
    d.no_idle_query    = true;
    const OpenResult r = open_card(d, 5000u);
    check(!r.ok && !has(r.err, kPastIdle) && g_driver.hw_ip_calls == 0 && g_driver.idle_calls == 0,
          "a thunk without the idle query refuses the open at once: it never counts as idle");
    check(has(r.err, "card module 5") && has(r.err, "hlthunk_get_busy_engines_mask") && has(r.err, "update") &&
              has(r.err, "BANZ_CARD_IDLE_WAIT_MS=0") && has(r.err, "nothing was reset"),
          "the refusal names the missing symbol, the update, and the switch that opens without the check");
    const OpenResult o = open_card(d, 0u);
    check(g_driver.hw_ip_calls == 1 && has(o.err, kPastIdle) && has(o.warned, "engine idle check off"),
          "wait 0 opens a thunk without the query, saying the check is off");
}

void test_not_operational_is_read_again() {
    Driver d;
    d.idle             = Idle::kNotOperational;
    d.unanswered_reads = 3;
    const OpenResult r = open_card(d, 5000u);
    check(g_driver.idle_calls == 4 && g_driver.hw_ip_calls == 1 && has(r.err, kPastIdle),
          "a query the driver refuses while the device resets is read again until it answers idle");
    Driver stuck;
    stuck.idle         = Idle::kNotOperational;
    const OpenResult s = open_card(stuck, 300u);
    check(!s.ok && g_driver.hw_ip_calls == 0 && g_driver.idle_calls >= 2,
          "a query the driver never answers refuses the open after the bound");
    check(has(s.err, "not answered") && has(s.err, "errno 16") && has(s.err, "nothing was reset") &&
              !has(s.err, "still busy"),
          "that refusal names the unanswered query and its errno, not busy engines");
}

void test_failed_query_refuses() {
    Driver d;
    d.idle           = Idle::kQueryFails;
    const OpenResult r = open_card(d, 5000u);
    check(!r.ok && !has(r.err, kPastIdle) && g_driver.hw_ip_calls == 0,
          "an idle query that fails refuses the open: a failed query never counts as idle");
    check(g_driver.idle_calls == 1, "a failed query is not asked again");
    check(has(r.err, "idle query failed") && has(r.err, "errno 5") && has(r.err, "never counts as idle") &&
              has(r.err, "BANZ_CARD_IDLE_WAIT_MS=0") && !has(r.err, "still busy"),
          "the refusal names the failed query, its errno and the switch that opens without the check");
}

void test_wait_zero_skips_the_check() {
    Driver d;
    d.idle           = Idle::kBusy;
    const OpenResult r = open_card(d, 0u);
    check(g_driver.idle_calls == 0 && g_driver.hw_ip_calls == 1 && has(r.err, kPastIdle),
          "wait 0 tries the open once and asks nothing about the engines");
    check(has(r.warned, "engine idle check off") && !has(r.warned, "check passed"), "wait 0 says the check is off");
}

// 1,417 blocks, the count of a start that was refused twice on 12-25; a card's 1 GiB pool takes 512 of them.
Driver short_host() {
    Driver d;
    d.blocks      = 1417;
    d.pool_blocks = 512;
    return d;
}

// Four cards opened rank by rank on the fake; how many got past the open.
int cards_past_open(std::string& err) {
    int past = 0;
    for (uint32_t m = 0u; m < 4u; ++m) {
        ge::DirectScalCard card;
        std::string        why;
        (void)card.open(m, &why);
        if (has(why, kPastIdle)) ++past;
        else err = why;
    }
    return past;
}

void test_open_first_beats_the_pools() {
    setenv("BANZ_ALLOWED_MODULES", "0,1,2,3", 1);
    std::string err;
    g_driver = short_host();
    check(cards_past_open(err) == 3 && has(err, "card module 3") && has(err, "errno 12"),
          "rank by rank the first pools take the block the last card needs: " + err);

    const std::vector<uint32_t> modules = {0u, 1u, 2u, 3u};
    g_driver = short_host();
    err.clear();
    check(ge::DirectScalCard::open_first(modules, &err) && g_driver.open_calls == 4 && g_driver.hw_ip_calls == 0,
          "open_first opens every card and uses none");
    check(cards_past_open(err) == 4 && g_driver.open_calls == 4 && g_driver.close_calls == 4,
          "each card then takes its own descriptor: four driver opens in all, as before, each closed once");
    ge::DirectScalCard again;
    (void)again.open(2u, &err);
    check(g_driver.open_calls == 5, "a card opened once more asks the driver itself");
}

void test_open_first_gives_all_back() {
    const std::vector<uint32_t> modules = {0u, 1u, 2u, 3u};
    std::string                 err;
    setenv("BANZ_CARD_ROOM_WAIT_MS", "0", 1);
    g_driver        = Driver{};
    g_driver.blocks = 2;
    check(!ge::DirectScalCard::open_first(modules, &err) && has(err, "card module 2") && g_driver.close_calls == 2,
          "a card refused for good: the start ends before any rank, the open cards closed");
    unsetenv("BANZ_CARD_ROOM_WAIT_MS");
    g_driver = Driver{};
    check(ge::DirectScalCard::open_first(modules, &err), "the next start opens all");
    ge::DirectScalCard::drop_opened_first();
    check(g_driver.close_calls == 4, "descriptors no card took are closed");
    const std::vector<uint32_t> barred = {0u, 5u};
    g_driver = Driver{};
    check(!ge::DirectScalCard::open_first(barred, &err) && g_driver.open_calls == 0,
          "a module outside the allow list refuses the start before any card is opened");
}

// The switch in front of the ranks: off asks the driver nothing.
void test_rank_switch() {
    std::string err;
    g_driver = Driver{};
    unsetenv("BANZ_CORE_OPEN_FIRST");
    check(ge::open_rank_cards_first(4u, err) && g_driver.open_calls == 0, "off: no card is opened ahead");
    setenv("BANZ_CORE_OPEN_FIRST", "1", 1);
    check(ge::open_rank_cards_first(4u, err) && g_driver.open_calls == 4, "on: the cards of all ranks are open");
    ge::DirectScalCard::drop_opened_first();
    check(!ge::open_rank_cards_first(5u, err), "more ranks than allowed modules is refused");
    unsetenv("BANZ_CORE_OPEN_FIRST");
}

}  // namespace

int main() {
    setenv("BANZ_ALLOWED_MODULES", "5", 1);
    if (!fakes_answer()) {
        std::printf("FAIL: the real driver library answered, not the fake: nothing was opened\n");
        return 1;
    }
    test_open_waits_for_the_driver();
    test_idle_open_is_logged();
    test_busy_engines_are_refused();
    test_busy_mask_shows_every_word();
    test_missing_idle_query_is_named();
    test_not_operational_is_read_again();
    test_failed_query_refuses();
    test_wait_zero_skips_the_check();
    test_open_first_beats_the_pools();
    test_open_first_gives_all_back();
    test_rank_switch();
    std::printf("SUMMARY: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
