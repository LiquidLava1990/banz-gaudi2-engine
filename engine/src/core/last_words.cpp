// Core last words (last_words.hpp): the per thread launch and op notes, the fatal signal handler and the arming.
// Everything the handler runs is a plain system call or a pure byte routine (memcpy, strlen): write, open, read,
// close, getpid, gettid, prctl, getrlimit, clock_gettime, nanosleep, sigaction, raise, and the unwinder warmed at
// install.
#include "banz/core/last_words.hpp"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iterator>

#include <execinfo.h>
#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

namespace banz::core::last_words {

namespace {

constexpr int    kSignals[] = {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT};
constexpr size_t kOpBytes   = 48u;
constexpr int    kFrames    = 48;
constexpr size_t kPathBytes = 112u;
constexpr int    kWaitTicks = 100;  // 50 ms each: a second faulting thread waits 5 s for the first to end the process

// What the thread did last: plain stores in normal context, read only by the same thread's handler.
struct ThreadNote {
    const char* kind   = nullptr;  // static text of the last card launch, nullptr before the first
    uint64_t    id     = 0u;
    uint64_t    count  = 0u;
    int64_t     at_ns  = 0;
    uint64_t    step   = 0u;
    uint32_t    ops    = 0u;
    uint32_t    module = 0u;
    uint32_t    op_len = 0u;  // 0: no op noted
    char        op[kOpBytes] = {};
};

// Initial exec: the handler reads the note with one thread pointer relative load, never through __tls_get_addr.
[[gnu::tls_model("initial-exec")]] constinit thread_local ThreadNote t_note{};

constinit std::atomic<bool> g_armed{false};
constinit std::atomic<bool> g_installing{false};
constinit std::atomic<long> g_reporter{0};  // the thread printing its last words, 0 before any

int64_t now_ns() noexcept {
    timespec ts{};
    (void)::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

void write_all(const char* p, size_t n) noexcept {
    while (n > 0u) {
        const ssize_t w = ::write(STDERR_FILENO, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return;
        p += w;
        n -= static_cast<size_t>(w);
    }
}

// One "[LAST_WORDS] ..." line built on the stack and written with one write(2).
class Line {
public:
    Line() noexcept { text("[LAST_WORDS] "); }

    Line& text(const char* s) noexcept { return text(s, s != nullptr ? std::strlen(s) : 0u); }

    Line& text(const char* s, size_t n) noexcept {
        const size_t room = sizeof(buf_) - 1u - len_;
        n                 = n < room ? n : room;
        if (n == 0u) return *this;
        std::memcpy(buf_ + len_, s, n);
        len_ += n;
        return *this;
    }

    Line& dec(uint64_t v) noexcept {
        char   d[20];
        size_t n = 0u;
        do {
            d[sizeof(d) - 1u - n++] = static_cast<char>('0' + v % 10u);
            v /= 10u;
        } while (v != 0u);
        return text(d + sizeof(d) - n, n);
    }

    Line& hex(uint64_t v) noexcept {
        char   d[18];
        size_t n = 0u;
        do {
            d[sizeof(d) - 1u - n++] = "0123456789abcdef"[v & 0xFu];
            v >>= 4u;
        } while (v != 0u);
        d[sizeof(d) - 1u - n++] = 'x';
        d[sizeof(d) - 1u - n++] = '0';
        return text(d + sizeof(d) - n, n);
    }

    void emit() noexcept {
        buf_[len_++] = '\n';
        write_all(buf_, len_);
    }

private:
    char   buf_[512];
    size_t len_ = 0u;
};

const char* signal_name(int sig) noexcept {
    switch (sig) {
    case SIGSEGV: return "SIGSEGV";
    case SIGBUS: return "SIGBUS";
    case SIGFPE: return "SIGFPE";
    case SIGILL: return "SIGILL";
    case SIGABRT: return "SIGABRT";
    default: return "signal";
    }
}

Line& core_limit_text(Line& l) noexcept {
    rlimit r{};
    l.text("core limit ");
    if (::getrlimit(RLIMIT_CORE, &r) != 0) return l.text("unknown");
    if (r.rlim_cur == RLIM_INFINITY) return l.text("unlimited");
    return l.dec(static_cast<uint64_t>(r.rlim_cur));
}

uint64_t fault_pc(const void* uctx) noexcept {
#if defined(__x86_64__)
    if (uctx == nullptr) return 0u;
    return static_cast<uint64_t>(static_cast<const ucontext_t*>(uctx)->uc_mcontext.gregs[REG_RIP]);
#else
    (void)uctx;
    return 0u;
#endif
}

// Stack frames --------------------------------------------------------------------------------------------------------

struct Frame {
    uint64_t addr = 0u;
    uint64_t off  = 0u;   // offset in the mapped file
    char     path[kPathBytes] = {};  // "" when no file maps it
};

const char* skip_spaces(const char* p, const char* end) noexcept {
    while (p < end && *p == ' ') ++p;
    return p;
}

const char* skip_word(const char* p, const char* end) noexcept {
    while (p < end && *p != ' ') ++p;
    return p;
}

uint64_t read_hex(const char*& p, const char* end) noexcept {
    uint64_t v = 0u;
    for (; p < end; ++p) {
        const char c = *p;
        const int  d = c >= '0' && c <= '9' ? c - '0' : (c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1);
        if (d < 0) break;
        v = (v << 4u) | static_cast<uint64_t>(d);
    }
    return v;
}

// Keeps the tail of a long path: the file name is the part that matters.
void copy_path(char* dst, const char* src, size_t n) noexcept {
    if (n >= kPathBytes) {
        src += n - (kPathBytes - 1u);
        n = kPathBytes - 1u;
    }
    std::memcpy(dst, src, n);
    dst[n] = '\0';
}

// One /proc/self/maps line "start-end perms offset dev inode path": fills the frames that fall in [start, end).
void match_line(const char* p, const char* end, Frame* frames, int count) noexcept {
    const uint64_t lo = read_hex(p, end);
    if (p >= end || *p != '-') return;
    ++p;
    const uint64_t hi = read_hex(p, end);
    p                 = skip_spaces(skip_word(skip_spaces(p, end), end), end);  // past perms
    const uint64_t at = read_hex(p, end);
    p                 = skip_word(skip_spaces(skip_word(skip_spaces(p, end), end), end), end);  // past dev and inode
    p                 = skip_spaces(p, end);
    for (int i = 0; i < count; ++i) {
        Frame& f = frames[i];
        if (f.addr < lo || f.addr >= hi) continue;
        f.off = f.addr - lo + at;
        copy_path(f.path, p, static_cast<size_t>(end - p));
    }
}

// Matches the complete lines of buf[0, len) and moves the unfinished tail to the front; returns its length.
size_t take_lines(char* buf, size_t len, size_t cap, Frame* frames, int count) noexcept {
    size_t start = 0u;
    for (size_t i = 0u; i < len; ++i) {
        if (buf[i] != '\n') continue;
        match_line(buf + start, buf + i, frames, count);
        start = i + 1u;
    }
    if (start == 0u && len == cap) return 0u;  // a line longer than the buffer: dropped
    std::memmove(buf, buf + start, len - start);
    return len - start;
}

// Each frame's mapped file and offset from /proc/self/maps, read with open, read and close only.
void resolve_frames(Frame* frames, int count) noexcept {
    const int fd = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    char   buf[4096];
    size_t have = 0u;
    for (;;) {
        const ssize_t r = ::read(fd, buf + have, sizeof(buf) - have);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        have = take_lines(buf, have + static_cast<size_t>(r), sizeof(buf), frames, count);
    }
    (void)::close(fd);
}

// The dying thread's stack from the faulting code on (the handler's own frames are left out when the pc is found).
void report_stack(uint64_t pc) noexcept {
    void*     raw[kFrames];
    const int n     = ::backtrace(raw, kFrames);
    int       first = 0;
    while (first < n && reinterpret_cast<uintptr_t>(raw[first]) != pc) ++first;
    if (first == n) first = 0;
    Frame     frames[kFrames];
    const int count = n - first;
    for (int i = 0; i < count; ++i) frames[i].addr = reinterpret_cast<uintptr_t>(raw[first + i]);
    resolve_frames(frames, count);
    Line().text("stack of the dying thread, from the faulting code:").emit();
    for (int i = 0; i < count; ++i) {
        Line l;
        l.text("#").dec(static_cast<uint64_t>(i)).text(" ").hex(frames[i].addr).text(" ");
        if (frames[i].path[0] == '\0') {
            l.text("?").emit();
            continue;
        }
        l.text(frames[i].path).text("+").hex(frames[i].off).emit();
    }
}

// The report ----------------------------------------------------------------------------------------------------------

void report_head(int sig, const siginfo_t* info, uint64_t pc, long tid) noexcept {
    char name[17] = {};
    (void)::prctl(PR_GET_NAME, name);
    Line l;
    l.text("pid ").dec(static_cast<uint64_t>(::getpid())).text(" thread ").dec(static_cast<uint64_t>(tid));
    l.text(" \"").text(name).text("\" died by ").text(signal_name(sig));
    l.text(" (signal ").dec(static_cast<uint64_t>(sig));
    if (info != nullptr && info->si_code > 0) {
        l.text(", code ").dec(static_cast<uint64_t>(info->si_code)).text(") at address ");
        l.hex(reinterpret_cast<uintptr_t>(info->si_addr));
    } else if (info != nullptr) {
        l.text(", sent by pid ").dec(static_cast<uint64_t>(info->si_pid)).text(")");
    } else {
        l.text(")");
    }
    l.text(", pc ").hex(pc).emit();
}

void report_notes(const ThreadNote& t) noexcept {
    if (t.kind == nullptr) {
        Line().text("no launch noted on this thread").emit();
    } else {
        const int64_t ago = now_ns() - t.at_ns;
        Line          l;
        l.text("last launch on this thread: ").text(t.kind).text(" id ").hex(t.id).text(" ops ").dec(t.ops);
        l.text(" module ").dec(t.module).text(", number ").dec(t.count).text(" on this thread, ");
        l.dec(static_cast<uint64_t>(ago > 0 ? ago / 1000 : 0)).text(" us before the signal").emit();
    }
    if (t.op_len == 0u) {
        Line().text("no op noted on this thread").emit();
        return;
    }
    Line().text("last op on this thread: ").text(t.op, t.op_len).text(" step ").dec(t.step).emit();
}

// Puts the default action back and sends the signal again: it stays pending while the handler blocks it and ends the
// process as soon as the handler returns.
void die_by(int sig) noexcept {
    struct sigaction dfl {};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    (void)::sigaction(sig, &dfl, nullptr);
    (void)::raise(sig);
}

void on_fatal(int sig, siginfo_t* info, void* uctx) {
    const long tid  = ::syscall(SYS_gettid);
    long       none = 0;
    if (!g_reporter.compare_exchange_strong(none, tid)) {
        for (int i = 0; i < kWaitTicks; ++i) {  // the first thread ends the process
            const timespec tick{0, 50'000'000};
            (void)::nanosleep(&tick, nullptr);
        }
        die_by(sig);
        return;
    }
    const uint64_t pc = fault_pc(uctx);
    report_head(sig, info, pc, tid);
    report_notes(t_note);
    report_stack(pc);
    Line l;
    core_limit_text(l).text(", the process now dies by signal ").dec(static_cast<uint64_t>(sig)).emit();
    die_by(sig);
}

// Takes `sig` when nothing else holds it; the handler runs with every fatal signal blocked on its thread.
bool take_signal(int sig) noexcept {
    struct sigaction old {};
    if (::sigaction(sig, nullptr, &old) != 0) return false;
    if ((old.sa_flags & SA_SIGINFO) != 0 || old.sa_handler != SIG_DFL) return false;
    struct sigaction sa {};
    sa.sa_sigaction = on_fatal;
    sa.sa_flags     = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    for (const int s : kSignals) sigaddset(&sa.sa_mask, s);
    return ::sigaction(sig, &sa, nullptr) == 0;
}

void drop_core_limit() noexcept {
    rlimit r{};
    if (::getrlimit(RLIMIT_CORE, &r) != 0) return;
    r.rlim_cur = 0u;
    (void)::setrlimit(RLIMIT_CORE, &r);  // lowering the soft limit cannot fail; the armed line shows the result
}

bool flag_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

}  // namespace

bool install(const Options& opts) noexcept {
    bool first = false;
    if (!g_installing.compare_exchange_strong(first, true)) return g_armed.load(std::memory_order_acquire);
    void* warm[2];
    (void)::backtrace(warm, 2);  // loads the unwinder now, never inside the handler
    if (!opts.keep_core) drop_core_limit();
    bool took[std::size(kSignals)] = {};
    bool kept_any                  = false;
    Line l;
    l.text("armed for");
    for (size_t i = 0u; i < std::size(kSignals); ++i) {
        took[i] = take_signal(kSignals[i]);
        kept_any |= !took[i];
        if (took[i]) l.text(" ").text(signal_name(kSignals[i]));
    }
    if (kept_any) l.text(", own handler kept for");
    for (size_t i = 0u; i < std::size(kSignals); ++i) {
        if (!took[i]) l.text(" ").text(signal_name(kSignals[i]));
    }
    core_limit_text(l.text(", ")).emit();
    g_armed.store(true, std::memory_order_release);
    return true;
}

bool install_from_env() noexcept {
    if (!flag_on("BANZ_LAST_WORDS")) return false;
    Options opts;
    opts.keep_core = flag_on("BANZ_KEEP_CORE");
    return install(opts);
}

bool armed() noexcept { return g_armed.load(std::memory_order_acquire); }

void note_launch(const char* kind, uint64_t id, uint32_t ops, uint32_t module) noexcept {
    if (!g_armed.load(std::memory_order_relaxed)) return;
    ThreadNote& t = t_note;
    t.id          = id;
    t.ops         = ops;
    t.module      = module;
    t.at_ns       = now_ns();
    ++t.count;
    std::atomic_signal_fence(std::memory_order_release);  // the fields before the kind that makes them visible
    t.kind = kind;
}

void note_op(std::string_view name, uint64_t step) noexcept {
    if (!g_armed.load(std::memory_order_relaxed)) return;
    ThreadNote&  t = t_note;
    const size_t n = name.size() < kOpBytes ? name.size() : kOpBytes;
    t.op_len       = 0u;
    std::atomic_signal_fence(std::memory_order_release);
    if (n == 0u) return;
    std::memcpy(t.op, name.data(), n);
    t.step = step;
    std::atomic_signal_fence(std::memory_order_release);
    t.op_len = static_cast<uint32_t>(n);
}

namespace {

// libbanz_f1 arms it when it loads, so every runner has it without a line in its main.
[[maybe_unused]] const bool g_armed_at_load = install_from_env();

}  // namespace

}  // namespace banz::core::last_words
