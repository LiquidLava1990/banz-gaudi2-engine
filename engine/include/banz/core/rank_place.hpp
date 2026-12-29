// Rank threads on free physical cores (core, any model, any layout; BANZ_RANK_PLACE=1, off by default). Beside other
// programs a rank thread slows when a foreign thread runs on its SMT sibling. With the switch on, each enrolled rank
// thread is pinned to its own physical core inside the process's own CPU set (one hardware thread a rank, no two ranks
// on one core), and a watcher thread reads /proc/stat every kPeriodMs: a rank whose sibling was busy at least kHotPct
// percent in kHotReads reads in a row moves to a core whose both hardware threads were under kCoolPct percent busy and
// that holds no rank. Only the rank threads are pinned or moved. A new thread takes the cpus of the thread that makes
// it, so the threads a rank makes (build pools, list readers, async work, whenever they are made) would all sit on the
// rank's one cpu: start() makes the process's own CPU set the default of new threads (NewThreadCpus), so they run where
// they do without the switch. One [INFO] line at start, one [INFO] line a move. Parsing and the choice are plain
// functions (host tested); the watcher only reads and pins.
#pragma once

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "banz/core/wait_nap.hpp"

namespace banz::core::rank_place {

inline constexpr uint32_t kPeriodMs = 50u;
inline constexpr uint32_t kHotPct   = 50u;
inline constexpr uint32_t kCoolPct  = 10u;
inline constexpr uint32_t kHotReads = 2u;

inline bool on_from(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
inline bool on() {
    static const bool v = on_from(std::getenv("BANZ_RANK_PLACE"));
    return v;
}

// "0-13,36-47,140" -> the cpus in order; a malformed part ends the list (what was read before it is kept).
inline std::vector<int> parse_cpu_list(const std::string& text) {
    std::vector<int>  out;
    std::stringstream ss(text);
    std::string       part;
    while (std::getline(ss, part, ',')) {
        int a = -1, b = -1;
        char dash = 0;
        std::stringstream ps(part);
        if (!(ps >> a) || a < 0) break;
        b = a;
        if (ps >> dash && (dash != '-' || !(ps >> b) || b < a)) break;
        for (int c = a; c <= b; ++c) out.push_back(c);
    }
    return out;
}

struct Ticks {
    uint64_t busy  = 0u;
    uint64_t total = 0u;
};

// The "cpuN user nice system idle iowait irq softirq steal ..." lines of /proc/stat; busy = total - idle - iowait.
inline std::map<int, Ticks> parse_proc_stat(const std::string& text) {
    std::map<int, Ticks> out;
    std::stringstream    ss(text);
    std::string          line;
    while (std::getline(ss, line)) {
        if (line.size() < 4u || line.compare(0, 3, "cpu") != 0 || line[3] < '0' || line[3] > '9') continue;
        std::stringstream ls(line.substr(3));
        int               cpu = -1;
        ls >> cpu;
        uint64_t f[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        int      n    = 0;
        while (n < 8 && ls >> f[n]) ++n;
        if (cpu < 0 || n < 5) continue;
        Ticks t;
        for (int i = 0; i < n; ++i) t.total += f[i];
        t.busy   = t.total - f[3] - f[4];
        out[cpu] = t;
    }
    return out;
}

// Percent busy of each cpu between two reads (cpus missing from either read, or with no ticks, read 0).
inline std::map<int, uint32_t> busy_pct(const std::map<int, Ticks>& before, const std::map<int, Ticks>& after) {
    std::map<int, uint32_t> out;
    for (const auto& [cpu, a] : after) {
        const auto it = before.find(cpu);
        if (it == before.end() || a.total <= it->second.total || a.busy < it->second.busy) {
            out[cpu] = 0u;
            continue;
        }
        const uint64_t dt = a.total - it->second.total;
        out[cpu]          = static_cast<uint32_t>(std::min<uint64_t>(100u, (a.busy - it->second.busy) * 100u / dt));
    }
    return out;
}

// The physical cores of `allowed`: each a list of its hardware threads that are in `allowed`, in cpu order.
// `sibling_of(cpu)` gives the cpu list of that cpu's core (topology/thread_siblings_list).
template <class SiblingFn>
std::vector<std::vector<int>> cores_of(const std::vector<int>& allowed, SiblingFn&& sibling_of) {
    const std::set<int>           in(allowed.begin(), allowed.end());
    std::set<int>                 seen;
    std::vector<std::vector<int>> out;
    for (int cpu : allowed) {
        if (seen.count(cpu) != 0u) continue;
        std::vector<int> core;
        for (int c : sibling_of(cpu)) {
            if (in.count(c) != 0u && seen.insert(c).second) core.push_back(c);
        }
        if (core.empty()) core.push_back(cpu), seen.insert(cpu);
        out.push_back(core);
    }
    return out;
}

// What the choice reads: the cores, the rank cpus now (-1: not placed yet), busy percent by cpu, and how many reads in
// a row each rank's sibling was hot.
struct View {
    std::vector<std::vector<int>> cores;
    std::vector<int>              rank_cpu;
    std::map<int, uint32_t>       busy;
    std::vector<uint32_t>         hot_reads;
};

inline uint32_t busy_of(const View& v, int cpu) {
    const auto it = v.busy.find(cpu);
    return it == v.busy.end() ? 0u : it->second;
}

inline int core_index(const View& v, int cpu) {
    for (size_t i = 0; i < v.cores.size(); ++i) {
        for (int c : v.cores[i]) {
            if (c == cpu) return static_cast<int>(i);
        }
    }
    return -1;
}

// The busiest other hardware thread on `cpu`'s core (0 when the core has one thread in the set).
inline uint32_t sibling_busy(const View& v, int cpu) {
    const int k = core_index(v, cpu);
    if (k < 0) return 0u;
    uint32_t most = 0u;
    for (int c : v.cores[size_t(k)]) {
        if (c != cpu) most = std::max(most, busy_of(v, c));
    }
    return most;
}

// The coolest core that holds no rank (all its threads under `cool_pct`, or any when `cool_pct` is 101); its first
// cpu, else -1.
inline int free_core_cpu(const View& v, uint32_t cool_pct) {
    std::set<int> held;
    for (int c : v.rank_cpu) {
        if (c >= 0) held.insert(core_index(v, c));
    }
    int      best = -1;
    uint32_t low  = 0u;
    for (size_t i = 0; i < v.cores.size(); ++i) {
        if (held.count(static_cast<int>(i)) != 0u) continue;
        uint32_t most = 0u;
        for (int c : v.cores[i]) most = std::max(most, busy_of(v, c));
        if (most >= cool_pct) continue;
        if (best < 0 || most < low) best = v.cores[i].front(), low = most;
    }
    return best;
}

// New cpu of every rank (-1: stays). An unplaced rank takes the coolest free core; a placed rank whose sibling was hot
// kHotReads reads in a row moves to a free core that is cool. Ranks are served in order, so no two share a core.
inline std::vector<int> choose(View v) {
    std::vector<int> out(v.rank_cpu.size(), -1);
    for (size_t r = 0; r < v.rank_cpu.size(); ++r) {
        const bool unplaced = v.rank_cpu[r] < 0;
        const bool hot      = !unplaced && r < v.hot_reads.size() && v.hot_reads[r] >= kHotReads;
        if (!unplaced && !hot) continue;
        const int to = free_core_cpu(v, unplaced ? 101u : kCoolPct);
        if (to < 0) continue;
        out[r]        = to;
        v.rank_cpu[r] = to;
    }
    return out;
}

// After a read: a rank's hot count grows while its sibling is at least kHotPct busy and drops to 0 otherwise.
inline void count_hot(View& v) {
    v.hot_reads.resize(v.rank_cpu.size(), 0u);
    for (size_t r = 0; r < v.rank_cpu.size(); ++r) {
        const bool hot = v.rank_cpu[r] >= 0 && sibling_busy(v, v.rank_cpu[r]) >= kHotPct;
        v.hot_reads[r] = hot ? v.hot_reads[r] + 1u : 0u;
    }
}

inline std::string read_file(const std::string& path) {
    std::ifstream     f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline std::vector<int> sibling_list(int cpu) {
    return parse_cpu_list(read_file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list"));
}

inline std::vector<int> own_cpus() {
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> out;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return out;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &set)) out.push_back(c);
    }
    return out;
}

inline bool pin(pthread_t t, int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(t, sizeof(set), &set) == 0;
}

inline bool pin_set(pthread_t t, const std::vector<int>& cpus) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus) CPU_SET(c, &set);
    return !cpus.empty() && pthread_setaffinity_np(t, sizeof(set), &set) == 0;
}

// While set, every thread this process makes with default attributes (std::thread, std::async) starts on the given cpus
// and not on those of the thread that makes it; all other defaults (stack size) stay. clear() puts the defaults back.
class NewThreadCpus {
public:
    NewThreadCpus() = default;
    ~NewThreadCpus() { clear(); }
    NewThreadCpus(const NewThreadCpus&)            = delete;
    NewThreadCpus& operator=(const NewThreadCpus&) = delete;

    bool set(const std::vector<int>& cpus) {
        if (set_ || cpus.empty() || pthread_getattr_default_np(&before_) != 0) return false;
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (int c : cpus) CPU_SET(c, &mask);
        pthread_attr_t now;
        if (pthread_getattr_default_np(&now) == 0) {
            set_ = pthread_attr_setaffinity_np(&now, sizeof(mask), &mask) == 0 && pthread_setattr_default_np(&now) == 0;
            pthread_attr_destroy(&now);
        }
        if (!set_) pthread_attr_destroy(&before_);
        return set_;
    }

    void clear() {
        if (!set_) return;
        (void)pthread_setattr_default_np(&before_);
        pthread_attr_destroy(&before_);
        set_ = false;
    }

private:
    pthread_attr_t before_{};
    bool           set_ = false;
};

// A card session's arm in one start (BANZ_HOST_CURE_ARM_FILE names a file holding off, A, B or both; read by the
// watcher every kPeriodMs, so the session needs BANZ_RANK_PLACE=1 and BANZ_WAIT_NAP=1 and switches arms by writing the
// file). Any other text keeps the last arm. No file named: both cures as their switches say.
struct Arm {
    bool place = true;
    bool nap   = true;
};

inline Arm parse_arm(const std::string& text, Arm last) {
    const std::string word = text.substr(0, text.find_first_of(" \r\n"));
    if (word == "off") return Arm{false, false};
    if (word == "A") return Arm{true, false};
    if (word == "B") return Arm{false, true};
    if (word == "both") return Arm{true, true};
    return last;
}

// The runtime: enroll() from each rank thread, start() once the ranks are known, stop() before they end.
class Placer {
public:
    Placer() = default;
    ~Placer() { stop(); }
    Placer(const Placer&)            = delete;
    Placer& operator=(const Placer&) = delete;

    // Cores from this process's CPU set; `ranks` slots. Starts the watcher. Off: nothing.
    void start(uint32_t ranks) {
        if (!on() || ranks == 0u || watcher_.joinable()) return;
        const std::vector<int> allowed = own_cpus();
        if (!helper_cpus_.set(allowed)) {
            std::fprintf(stderr, "[WARN] rank place off: the cpus of new threads cannot be set, a rank's helper threads "
                                 "would share its one cpu\n");
            return;
        }
        {
            const std::lock_guard<std::mutex> lock(mu_);
            allowed_    = allowed;
            view_.cores = cores_of(allowed, sibling_list);
            view_.rank_cpu.assign(ranks, -1);
            threads_.assign(ranks, pthread_t{});
            enrolled_.assign(ranks, false);
            before_ = parse_proc_stat(read_file("/proc/stat"));
        }
        std::fprintf(stderr, "[INFO] rank place on: %u ranks on %zu physical cores of the own cpu set, read every %u ms, "
                             "move at sibling %u %% busy %u reads in a row to a core under %u %%\n",
                     ranks, view_.cores.size(), kPeriodMs, kHotPct, kHotReads, kCoolPct);
        std::fprintf(stderr, "[INFO] rank place: helper threads start on all %zu cpus of the own cpu set\n", allowed.size());
        quit_    = false;
        watcher_ = std::thread([this] { watch(); });
    }

    // Called by rank thread `rank`: pins it to a free core at once.
    void enroll(uint32_t rank) {
        if (!on()) return;
        const std::lock_guard<std::mutex> lock(mu_);
        if (rank >= threads_.size()) return;
        threads_[rank]  = pthread_self();
        enrolled_[rank] = true;
        apply(choose(view_));
    }

    void stop() {
        if (!watcher_.joinable()) return;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        watcher_.join();
        helper_cpus_.clear();
    }

    std::vector<int> rank_cpus() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return view_.rank_cpu;
    }
    uint64_t moves() const { return moves_.load(std::memory_order_relaxed); }

private:
    // Pins the enrolled ranks the choice moved (others wait for their enroll); caller holds mu_.
    void apply(const std::vector<int>& to) {
        view_.hot_reads.resize(view_.rank_cpu.size(), 0u);
        for (size_t r = 0; r < to.size(); ++r) {
            if (to[r] < 0 || !enrolled_[r] || !pin(threads_[r], to[r])) continue;
            if (view_.rank_cpu[r] >= 0) {
                std::fprintf(stderr, "[INFO] rank place: rank %zu moved from cpu %d to cpu %d (sibling busy)\n", r,
                             view_.rank_cpu[r], to[r]);
                moves_.fetch_add(1u, std::memory_order_relaxed);
            }
            view_.rank_cpu[r] = to[r];
            view_.hot_reads[r] = 0u;
        }
    }

    void watch() {
        const char*                  arm_file = std::getenv("BANZ_HOST_CURE_ARM_FILE");
        std::unique_lock<std::mutex> lock(mu_);
        while (!cv_.wait_for(lock, std::chrono::milliseconds(kPeriodMs), [this] { return quit_; })) {
            const std::map<int, Ticks> now = parse_proc_stat(read_file("/proc/stat"));
            view_.busy                     = busy_pct(before_, now);
            before_                        = now;
            count_hot(view_);
            if (arm_file != nullptr && *arm_file != '\0') follow_arm(parse_arm(read_file(arm_file), arm_));
            if (arm_.place) apply(choose(view_));
        }
    }

    // A session arm turned placing off: every enrolled rank gets the whole own cpu set back (as with no switch).
    void follow_arm(const Arm& next) {
        wait_nap::g_arm_live.store(next.nap, std::memory_order_relaxed);
        if (arm_.place && !next.place) {
            for (size_t r = 0; r < view_.rank_cpu.size(); ++r) {
                if (enrolled_[r]) (void)pin_set(threads_[r], allowed_);
                view_.rank_cpu[r] = -1;
            }
        }
        if (arm_.place != next.place || arm_.nap != next.nap) {
            std::fprintf(stderr, "[INFO] host cure arm: place %d nap %d\n", int(next.place), int(next.nap));
        }
        arm_ = next;
    }

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    bool                    quit_ = false;
    View                    view_;
    Arm                     arm_;
    std::vector<int>        allowed_;
    NewThreadCpus           helper_cpus_;
    std::vector<pthread_t>  threads_;
    std::vector<bool>       enrolled_;
    std::map<int, Ticks>    before_;
    std::thread             watcher_;
    std::atomic<uint64_t>   moves_{0u};
};

}  // namespace banz::core::rank_place
