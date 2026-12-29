// CTest core_last_words: a process that dies of a fatal signal first says what it was doing (core/last_words.hpp,
// core round 15). Usage: test_core_last_words <core_last_words_hold module> <repo root>. It runs itself again as
// children (test_core_last_words child <mode> <module> <repo root>) and reads what they write to stderr.
//   Armed (BANZ_LAST_WORDS=1), a child that stores to address 0x258, aborts, or faults on a second thread prints the
//       signal, the address, the dying thread's own last launch and op and its stack with file offsets, and still
//       dies by the same signal.
//   Wired: a card launch (a closed DirectScalCard notes it, then refuses) and the op of a live step (the chain route
//       runs one and its stage faults) reach the report.
//   The handler takes no lock: it finishes while another thread holds stderr's stdio lock, the loader's object list
//       lock (inside dl_iterate_phdr) or the loader's lock (inside a dlopen constructor).
//   Two threads that fault at once give one report.
//   Off, nothing prints and the core limit stays; armed, the core limit is 0 unless BANZ_KEEP_CORE=1; a signal that
//       has its own handler keeps it.
//   No child writes a core: a child that crashes starts with core limit 0.
#include "banz/core/last_words.hpp"
#include "banz/core/chain_route.hpp"
#include "banz/hw_direct_scal.hpp"

#include <dlfcn.h>
#include <link.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace lw = banz::core::last_words;

namespace {

// Child side ---------------------------------------------------------------------------------------------------------

struct ChildArgs {
    const char* module = "";  // core_last_words_hold
    const char* root   = "";  // the repo root (models/)
};

// A store to a fixed bad address; the volatile pointer keeps the compiler from proving it bad and trapping instead.
[[noreturn]] void fault_at(uintptr_t addr) {
    int* volatile p = reinterpret_cast<int*>(addr);
    *p = 7;
    std::_Exit(90);
}

void note_sample() {
    lw::note_launch("launch_chain_async", 0xC0FFEE00u, 12u, 3u);
    lw::note_op("L7.attn_out", 66u);
}

// Waits up to 10 s for a helper thread to take its lock.
void wait_held(const std::atomic<bool>& held) {
    for (int i = 0; i < 10000 && !held.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!held.load()) std::_Exit(91);
}

int child_limit(const ChildArgs&) {
    rlimit r{};
    if (::getrlimit(RLIMIT_CORE, &r) != 0) return 92;
    const std::string v = r.rlim_cur == RLIM_INFINITY ? "unlimited" : std::to_string(r.rlim_cur);
    std::fprintf(stderr, "[CHILD] core limit %s\n", v.c_str());
    return 0;
}

int child_segv(const ChildArgs&) {
    note_sample();
    fault_at(0x258u);
}

int child_abort(const ChildArgs&) {
    note_sample();
    std::abort();
}

// The main thread launched too; the report names the dying thread's own launch.
int child_thread(const ChildArgs&) {
    note_sample();
    std::thread([] {
        lw::note_launch("launch_tpc_sync", 0xBEEF00u, 1u, 1u);
        fault_at(0x260u);
    }).join();
    return 93;
}

int child_fresh(const ChildArgs&) {
    note_sample();
    std::thread([] { fault_at(0x268u); }).join();
    return 93;
}

int child_stdio(const ChildArgs&) {
    std::atomic<bool> held{false};
    std::thread([&held] {
        ::flockfile(stderr);
        held = true;
        for (;;) ::pause();
    }).detach();
    wait_held(held);
    note_sample();
    fault_at(0x258u);
}

int hold_list(dl_phdr_info*, size_t, void* held) {
    static_cast<std::atomic<bool>*>(held)->store(true);
    for (;;) ::pause();
}

int child_loader_list(const ChildArgs&) {
    std::atomic<bool> held{false};
    std::thread([&held] { (void)::dl_iterate_phdr(hold_list, &held); }).detach();
    wait_held(held);
    note_sample();
    fault_at(0x258u);
}

int child_loader_open(const ChildArgs& a) {
    int fds[2];
    if (::pipe(fds) != 0) return 94;
    ::setenv("LW_HOLD_FD", std::to_string(fds[1]).c_str(), 1);
    const std::string path = a.module;
    std::thread([path] { (void)::dlopen(path.c_str(), RTLD_NOW); }).detach();
    char one = 0;
    if (::read(fds[0], &one, 1u) != 1) return 95;
    note_sample();
    fault_at(0x258u);
}

int child_twin(const ChildArgs&) {
    std::atomic<int> ready{0};
    auto crash = [&ready](uintptr_t addr) {
        lw::note_launch("launch_chain_sync", addr, 2u, 0u);
        ready.fetch_add(1);
        while (ready.load() < 2) {
        }
        fault_at(addr);
    };
    std::thread a(crash, uintptr_t{0x270u});
    std::thread b(crash, uintptr_t{0x278u});
    a.join();
    b.join();
    return 93;
}

void own_handler(int) {
    static constexpr char kMsg[] = "[CHILD] own handler\n";
    (void)!::write(STDERR_FILENO, kMsg, sizeof(kMsg) - 1u);
    ::_exit(42);
}

int child_taken(const ChildArgs&) {
    struct sigaction sa {};
    sa.sa_handler = own_handler;
    sigemptyset(&sa.sa_mask);
    if (::sigaction(SIGSEGV, &sa, nullptr) != 0) return 96;
    (void)lw::install();
    fault_at(0x258u);
}

// A closed card notes the launch, then refuses it.
int child_card(const ChildArgs&) {
    ge::DirectScalCard card;
    ge::PreparedChain  ch{};
    ch.tpc_exec_dev_va = 0xABC000u;
    ch.op_count        = 5u;
    std::string err;
    if (card.launch_chain_async(ch, &err)) return 98;
    fault_at(0x288u);
}

// The chain route runs one live step over the spec's graph; its stage faults inside the step.
int child_route(const ChildArgs& a) {
    banz::core::ChainRouteSetup setup;
    setup.spec_path = std::string(a.root) + "/models/qwen4_35b_a3b.json";
    setup.part_name = "last_words.route";
    setup.max_rows  = 8u;
    setup.num_tpc   = 24u;
    std::string err;
    const auto  route = banz::core::ChainRoute::make(setup, &err);
    if (route == nullptr) return 99;
    ge::ChainOpSpec op{};
    op.tpc.kernel_text_hbm_va = 0x2000u;
    const std::vector<ge::ChainOpSpec> ops(1u, op);
    const banz::core::ChainStageFn     stage = [](const std::vector<ge::ChainOpSpec>&, const ge::ChainBuildOptions&,
                                              std::string*) -> bool { fault_at(0x280u); };
    (void)route->build(ops, ge::ChainBuildOptions{}, stage, &err);
    return 100;
}

struct ChildMode {
    const char* name;
    int (*run)(const ChildArgs& args);
};

constexpr ChildMode kChildModes[] = {
    {"limit", child_limit},   {"segv", child_segv},   {"abort", child_abort},
    {"thread", child_thread}, {"fresh", child_fresh}, {"stdio", child_stdio},
    {"loader_list", child_loader_list}, {"loader_open", child_loader_open}, {"twin", child_twin},
    {"taken", child_taken},   {"card", child_card},   {"route", child_route},
};

int child_main(const char* mode, const ChildArgs& args) {
    for (const ChildMode& m : kChildModes) {
        if (std::strcmp(m.name, mode) == 0) return m.run(args);
    }
    return 97;
}

// Parent side --------------------------------------------------------------------------------------------------------

int         g_checks = 0;
int         g_fails  = 0;
std::string g_module;  // core_last_words_hold
std::string g_root;    // the repo root

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

using Env = std::vector<std::pair<std::string, std::string>>;

struct Child {
    std::string mode;
    Env         env;                 // added to the child's environment
    bool        start_core = false;  // start with a nonzero core limit; only for children that do not crash
};

struct Outcome {
    bool        hung   = false;
    int         code   = -1;  // exit code, -1 when a signal ended it
    int         signal = 0;
    std::string err;          // all the child wrote to stderr
};

// The nonzero core limit a child can start with: the hard limit, at most 1 MiB (0 when the hard limit is 0).
rlim_t start_core_limit() {
    rlimit r{};
    if (::getrlimit(RLIMIT_CORE, &r) != 0) return 0u;
    const rlim_t mib = rlim_t{1u} << 20u;
    return r.rlim_max == RLIM_INFINITY || r.rlim_max > mib ? mib : r.rlim_max;
}

void set_core_limit(rlim_t soft) {
    rlimit r{};
    if (::getrlimit(RLIMIT_CORE, &r) != 0) return;
    r.rlim_cur = soft;
    (void)::setrlimit(RLIMIT_CORE, &r);
}

[[noreturn]] void exec_child(const Child& c, int write_fd) {
    ::dup2(write_fd, STDERR_FILENO);
    ::unsetenv("BANZ_LAST_WORDS");
    ::unsetenv("BANZ_KEEP_CORE");
    for (const auto& [name, value] : c.env) ::setenv(name.c_str(), value.c_str(), 1);
    set_core_limit(c.start_core ? start_core_limit() : 0u);
    std::string a0 = "test_core_last_words", a1 = "child", a2 = c.mode, a3 = g_module, a4 = g_root;
    char*       argv[] = {a0.data(), a1.data(), a2.data(), a3.data(), a4.data(), nullptr};
    ::execv("/proc/self/exe", argv);
    ::_exit(127);
}

// Reads `fd` to its end; false when 20 s pass first.
bool read_all(int fd, std::string& out) {
    using Clock    = std::chrono::steady_clock;
    const auto end = Clock::now() + std::chrono::seconds(20);
    char       buf[4096];
    while (Clock::now() < end) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - Clock::now()).count();
        pollfd     p{fd, POLLIN, 0};
        if (::poll(&p, 1, static_cast<int>(left) + 1) <= 0) continue;
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n == 0) return true;
        if (n > 0) out.append(buf, static_cast<size_t>(n));
    }
    return false;
}

Outcome run_child(const Child& c) {
    Outcome out;
    int     fds[2];
    if (::pipe(fds) != 0) {
        out.hung = true;
        return out;
    }
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::close(fds[0]);
        exec_child(c, fds[1]);
    }
    ::close(fds[1]);
    out.hung = pid < 0 || !read_all(fds[0], out.err);
    ::close(fds[0]);
    if (pid < 0) return out;
    if (out.hung) ::kill(pid, SIGKILL);
    int st = 0;
    (void)::waitpid(pid, &st, 0);
    if (WIFEXITED(st)) out.code = WEXITSTATUS(st);
    if (WIFSIGNALED(st)) out.signal = WTERMSIG(st);
    return out;
}

struct Case {
    std::string              name;
    Child                    child;
    int                      signal  = 0;  // the signal that must end it; 0: it must exit with `code`
    int                      code    = 0;
    std::vector<std::string> has;          // texts its stderr must hold
    std::vector<std::string> lacks;        // texts its stderr must not hold
    int                      reports = -1; // "died by" lines it must print, -1: any
};

const Env kArmed = {{"BANZ_LAST_WORDS", "1"}};

const std::string kLaunch =
    "last launch on this thread: launch_chain_async id 0xc0ffee00 ops 12 module 3, number 1 on this thread";
const std::string kOp    = "last op on this thread: L7.attn_out step 66";
const std::string kFrame = "test_core_last_words+0x";  // a stack frame in this test's own file
const std::string kDies  = "core limit 0, the process now dies by signal ";

std::vector<Case> crash_cases() {
    const std::string segv = kDies + "11";
    return {
        {"armed, store to 0x258", {"segv", kArmed, false}, SIGSEGV, 0,
         {"died by SIGSEGV (signal 11, code 1) at address 0x258", kLaunch, kOp, "stack of the dying thread",
          "[LAST_WORDS] #0 0x", kFrame, segv}, {}, 1},
        {"armed, abort", {"abort", kArmed, false}, SIGABRT, 0,
         {"died by SIGABRT (signal 6, sent by pid ", kLaunch, kOp, kFrame, kDies + "6"}, {}, 1},
        {"armed, fault on a second thread", {"thread", kArmed, false}, SIGSEGV, 0,
         {"at address 0x260", "last launch on this thread: launch_tpc_sync id 0xbeef00 ops 1 module 1"},
         {"launch_chain_async"}, 1},
        {"armed, fault on a thread that never launched", {"fresh", kArmed, false}, SIGSEGV, 0,
         {"at address 0x268", "no launch noted on this thread", "no op noted on this thread"}, {}, 1},
        {"armed, another thread holds the stdio lock", {"stdio", kArmed, false}, SIGSEGV, 0,
         {kLaunch, kFrame, segv}, {}, 1},
        {"armed, another thread holds the loader's list lock", {"loader_list", kArmed, false}, SIGSEGV, 0,
         {kLaunch, kFrame, segv}, {}, 1},
        {"armed, another thread holds the loader's lock", {"loader_open", kArmed, false}, SIGSEGV, 0,
         {kLaunch, kFrame, segv}, {}, 1},
        {"armed, two threads fault at once", {"twin", kArmed, false}, SIGSEGV, 0,
         {"launch_chain_sync", segv}, {}, 1},
        {"a signal with its own handler keeps it", {"taken", {}, false}, 0, 42,
         {"[CHILD] own handler", "own handler kept for SIGSEGV"}, {}, 0},
        {"off, store to 0x258", {"segv", {}, false}, SIGSEGV, 0, {}, {"[LAST_WORDS]"}, 0},
    };
}

// The engine's own callers: the card's launch functions and the step executor's op loop.
std::vector<Case> wired_cases() {
    return {
        {"armed, a card launch reaches the report", {"card", kArmed, false}, SIGSEGV, 0,
         {"at address 0x288",
          "last launch on this thread: launch_chain_async id 0xabc000 ops 5 module 0, number 1 on this thread"},
         {}, 1},
        {"armed, a live step's op reaches the report", {"route", kArmed, false}, SIGSEGV, 0,
         {"at address 0x280", "last op on this thread: ", " step 1\n"}, {"no op noted on this thread"}, 1},
    };
}

std::vector<Case> limit_cases() {
    const std::string start = "[CHILD] core limit " + std::to_string(start_core_limit());
    const std::string armed = "[LAST_WORDS] armed for SIGSEGV SIGBUS SIGFPE SIGILL SIGABRT, core limit 0";
    Env               keep  = kArmed;
    keep.emplace_back("BANZ_KEEP_CORE", "1");
    return {
        {"armed, the core limit drops to 0", {"limit", kArmed, true}, 0, 0, {"[CHILD] core limit 0", armed}, {}, 0},
        {"off, the core limit stays", {"limit", {}, true}, 0, 0, {start}, {"[LAST_WORDS]"}, 0},
        {"armed with BANZ_KEEP_CORE=1, the core limit stays", {"limit", keep, true}, 0, 0,
         {start, "[LAST_WORDS] armed for"}, {}, 0},
    };
}

size_t count_of(const std::string& text, const std::string& what) {
    size_t n = 0u;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

void verify(const Case& c, const Outcome& o) {
    const int         fails_before = g_fails;
    const std::string got = " (got exit " + std::to_string(o.code) + ", signal " + std::to_string(o.signal) + ")";
    check(!o.hung, c.name + ": ends within 20 s");
    if (c.signal != 0) check(o.signal == c.signal, c.name + ": dies by signal " + std::to_string(c.signal) + got);
    if (c.signal == 0) check(o.code == c.code, c.name + ": exits with " + std::to_string(c.code) + got);
    for (const std::string& t : c.has) check(o.err.find(t) != std::string::npos, c.name + ": prints \"" + t + "\"");
    for (const std::string& t : c.lacks) check(o.err.find(t) == std::string::npos, c.name + ": no \"" + t + "\"");
    const size_t reports = count_of(o.err, "died by");
    if (c.reports >= 0) {
        check(reports == static_cast<size_t>(c.reports),
              c.name + ": " + std::to_string(c.reports) + " report(s), got " + std::to_string(reports));
    }
    if (g_fails != fails_before) std::fprintf(stderr, "---- %s, stderr:\n%s----\n", c.name.c_str(), o.err.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::strcmp(argv[1], "child") == 0) return child_main(argv[2], ChildArgs{argv[3], argv[4]});
    if (argc != 3) {
        std::fprintf(stderr, "usage: test_core_last_words <core_last_words_hold module> <repo root>\n");
        return 2;
    }
    g_module = argv[1];
    g_root   = argv[2];
    if (start_core_limit() == 0u) std::printf("NOTE: hard core limit 0 here, the armed drop to 0 is not observable\n");
    for (const Case& c : crash_cases()) verify(c, run_child(c.child));
    for (const Case& c : wired_cases()) verify(c, run_child(c.child));
    for (const Case& c : limit_cases()) verify(c, run_child(c.child));
    std::printf("core_last_words: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
