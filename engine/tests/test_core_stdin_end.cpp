// How a runner ends (engine/include/banz/core/serve/line_reader.hpp, read_stdin in batch_loop.hpp): after "shutdown" it
// ends by itself with code 0 within 2 s while its stdin stays open, the same with lines arriving during the end, the
// same when stdin just closes. Without arguments on the core's inbox alone, and the reader's lines; "<runner> <args>":
// on that runner, once its ready frame came. No card.
#include "banz/core/serve/batch_loop.hpp"

#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace cs = banz::core::serve;
using Words  = std::vector<std::string>;

constexpr int         kEndMs    = 2000;
constexpr const char* kShutdown = "{\"cmd\":\"shutdown\"}\n";
constexpr const char* kPing     = "{\"cmd\":\"ping\",\"seq\":1}\n";

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}

bool send(int fd, std::string_view text) {
    while (!text.empty()) {
        const ssize_t n = ::write(fd, text.data(), text.size());
        if (n <= 0) return false;
        text.remove_prefix(size_t(n));
    }
    return true;
}

// The smallest runner: the core's writer, inbox and reader. Leaves through main's return, as a runner may.
int serve() {
    cs::Wire                 wire([](const std::string& line) { (void)send(STDOUT_FILENO, line); });
    cs::Inbox                inbox(wire, true);
    const auto               reader = cs::read_stdin(inbox);
    cs::io::StdioGenerateReq req;
    wire.put("{\"event\":\"ready\"}\n");
    while (inbox.next(req)) {}
    return 0;
}

struct Child {
    pid_t pid = -1;
    int   in  = -1;  // its stdin
    int   out = -1;  // its stdout
};

Child start(const Words& words) {
    int in[2] = {-1, -1}, out[2] = {-1, -1};
    if (::pipe2(in, O_CLOEXEC) != 0 || ::pipe2(out, O_CLOEXEC) != 0) return {};
    std::vector<char*> argv;
    for (const std::string& w : words) argv.push_back(const_cast<char*>(w.c_str()));
    argv.push_back(nullptr);
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(in[0], STDIN_FILENO);
        ::dup2(out[1], STDOUT_FILENO);
        ::execv(argv[0], argv.data());
        ::_exit(127);
    }
    ::close(in[0]);
    ::close(out[1]);
    return {pid, in[1], out[0]};
}

// Reads frames until the ready one; false: the output ended first.
bool ready(int out) {
    std::string got;
    char        c = 0;
    while (got.find("\"event\":\"ready\"") == std::string::npos) {
        if (::read(out, &c, 1u) != 1) return false;
        got.push_back(c);
    }
    return true;
}

// How the child ended within the time: "rc N", "signal N", or "still runs" (it is killed then).
std::string ending(pid_t pid) {
    const int  fd = int(::syscall(SYS_pidfd_open, pid, 0));
    pollfd     on{fd, POLLIN, 0};
    const bool ended = fd >= 0 && ::poll(&on, 1u, kEndMs) == 1;
    if (!ended) ::kill(pid, SIGKILL);
    int status = 0;
    ::waitpid(pid, &status, 0);
    ::close(fd);
    if (!ended) return "still runs";
    return WIFEXITED(status) ? "rc " + std::to_string(WEXITSTATUS(status)) : "signal " + std::to_string(WTERMSIG(status));
}

// One run of `words`: `say` speaks to its stdin once it is ready (and may close it).
void ends_clean(const Words& words, const std::string& what, const std::function<void(int&)>& say) {
    Child             c    = start(words);
    const bool        came = c.pid > 0 && ready(c.out);
    std::thread       drain([out = c.out] {
        char room[4096];
        while (::read(out, room, sizeof room) > 0) {}
    });
    if (came) say(c.in);
    const std::string how = ending(c.pid);
    check(came && how == "rc 0", what + ": " + (came ? how : "no ready frame, " + how));
    if (c.in >= 0) ::close(c.in);
    drain.join();
    ::close(c.out);
}

void check_ends(const Words& words) {
    ends_clean(words, "shutdown, stdin stays open", [](int& in) { (void)send(in, kShutdown); });
    ends_clean(words, "shutdown, lines during the end, stdin stays open", [](int& in) {
        bool taken = send(in, kShutdown);
        for (int i = 0; taken && i < 20000; ++i) taken = send(in, kPing);
    });
    ends_clean(words, "stdin closed", [](int& in) {
        ::close(in);
        in = -1;
    });
}

// What a reader hands on of `parts`, written one by one.
Words lines_of(const Words& parts) {
    int fd[2] = {-1, -1};
    if (::pipe2(fd, O_CLOEXEC) != 0) return {"no pipe"};
    Words                   got;
    std::mutex              m;
    std::condition_variable cv;
    bool                    end = false;
    {
        const cs::LineReader reader(fd[0], [&got](std::string_view l) { got.emplace_back(l); }, [&] {
            const std::lock_guard<std::mutex> lock(m);
            end = true;
            cv.notify_all();
        });
        for (const std::string& p : parts) (void)send(fd[1], p);
        ::close(fd[1]);
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&end] { return end; });
    }
    ::close(fd[0]);
    return got;
}

void check_lines() {
    const std::string wide(700000u, 'x');  // more than one read
    check(lines_of({}).empty(), "no input: no line, one end");
    check(lines_of({"a\n\nb\r\n", "c", "d\ne"}) == Words({"a", "", "b\r", "cd", "e"}), "lines, a line in two parts, a last one without newline");
    check(lines_of({wide, wide + "\nz\n"}) == Words({wide + wide, "z"}), "a line of many reads, whole");
}

// The owner ends while lines still come: the reader is gone before the inbox is (for the thread checker too).
void check_owner_first() {
    ::signal(SIGPIPE, SIG_IGN);
    size_t answered = 0u;
    for (int round = 0; round < 200; ++round) {
        int fd[2] = {-1, -1};
        if (::pipe2(fd, O_CLOEXEC) != 0) return check(false, "no pipe");
        std::thread client([to = fd[1]] {
            bool taken = send(to, kPing) && send(to, kShutdown);
            while (taken) taken = send(to, kPing);
        });
        {
            cs::Wire                 wire([&answered](const std::string&) { ++answered; });
            cs::Inbox                inbox(wire, true);
            const cs::LineReader     reader(fd[0], [&inbox](std::string_view l) { inbox.line(l); }, [&inbox] { inbox.close(); });
            cs::io::StdioGenerateReq req;
            while (inbox.next(req)) {}
        }
        ::close(fd[0]);  // the client's next line fails
        client.join();
        ::close(fd[1]);
    }
    check(answered >= 200u, "200 owners end while lines come");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "serve") return serve();
    ::signal(SIGPIPE, SIG_IGN);  // a child that ended does not end the test
    if (argc > 1) {
        check_ends(Words(argv + 1, argv + argc));
    } else {
        check_lines();
        check_owner_first();
        check_ends({"/proc/self/exe", "serve"});
    }
    return g_fail == 0 ? 0 : 1;
}
