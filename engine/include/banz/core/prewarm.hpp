// SPDX-License-Identifier: Apache-2.0
// The row buckets a runner warms at boot, ascending and once each, every bucket up to the largest batch bucket. An
// entry the boot cannot warm is printed with its reason; the first step of that size then builds the bucket, which
// costs the first prompt seconds (2,048 rows: 7.8 s on core round 13, against 0.46 warm). No model: the switches' and
// the marker file's names and the default list belong to the runner, which defines prewarm::names() once, inline, in a
// header it includes with this one (without that definition the build fails: inline used, not defined).
#pragma once

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace banz::core::prewarm {

struct Names {
    const char* buckets_switch;   // the runner's row bucket list
    const char* marks_switch;     // the marker file's place
    const char* marks_file;       // its name in the state folder
    const char* default_buckets;  // warmed when the list is not set
};

inline const Names& names() noexcept;

struct Parsed {
    std::vector<uint32_t>    buckets;  // ascending, once each
    std::vector<std::string> refused;  // "entry (reason)"
};

// One entry of the list into `out`; `no_max` is why the largest batch bucket is unknown (max_bucket 0).
inline void take(const std::string& tok, uint32_t max_bucket, const std::string& no_max, Parsed& out) {
    const bool digits = !tok.empty() && tok.size() <= 9u && tok.find_first_not_of("0123456789") == std::string::npos;
    const bool number = tok.find_first_not_of("0123456789") == std::string::npos;
    const unsigned long v = digits ? std::strtoul(tok.c_str(), nullptr, 10) : 0ul;
    if (!number) {
        out.refused.push_back(tok + " (not a row count)");
    } else if (digits && v <= 1ul) {
        out.refused.push_back(tok + " (the one row bucket is warmed on its own; 0 alone turns the list off)");
    } else if (max_bucket == 0u) {
        out.refused.push_back(tok + " (no batch bucket: " + no_max + ")");
    } else if (!digits || v > max_bucket) {
        out.refused.push_back(tok + " (above the largest batch bucket " + std::to_string(max_bucket) + ")");
    } else {
        out.buckets.push_back(static_cast<uint32_t>(v));
    }
}

// `raw` null: the default list; "" or "0": none. Entries 2 .. max_bucket are taken, every other one is refused;
// max_bucket 0 (the kernel settings were refused) refuses every row count with `no_max`.
inline Parsed parse_buckets(const char* raw, uint32_t max_bucket, const std::string& no_max = std::string()) {
    const char* cur = raw != nullptr ? raw : names().default_buckets;
    Parsed      out;
    if (cur[0] == '\0' || std::strcmp(cur, "0") == 0) return out;
    while (*cur != '\0') {
        cur += std::strspn(cur, ", \t");
        const size_t len = std::strcspn(cur, ", \t");
        if (len == 0u) continue;
        take(std::string(cur, len), max_bucket, no_max, out);
        cur += len;
    }
    std::sort(out.buckets.begin(), out.buckets.end());
    out.buckets.erase(std::unique(out.buckets.begin(), out.buckets.end()), out.buckets.end());
    return out;
}

// What this boot plans: its top bucket, positions, prefill chunk and slots.
struct Limits {
    uint32_t top       = 0u;
    uint32_t positions = 0u;
    uint32_t pchunk    = 0u;
    uint32_t max_slots = 0u;
};

// Why bucket `b` cannot be warmed with these limits ("" when it can); `allowed`: b is in the runner's bucket list.
inline std::string refusal(uint32_t b, const Limits& l, bool allowed) {
    if (!allowed) return std::string("not a bucket of ") + names().buckets_switch;
    if (b > l.top) return "above the top bucket " + std::to_string(l.top) + " this boot plans";
    if (b > l.positions) return "above the positions " + std::to_string(l.positions);
    if (b > l.pchunk && b > l.max_slots) {
        return "larger than both the prefill chunk " + std::to_string(l.pchunk) + " and the slots " +
               std::to_string(l.max_slots);
    }
    return std::string();
}

inline std::string refused_line(const std::string& what, const std::string& why) {
    return "[WARN] prewarm: " + what + " refused: " + why + "; the first step of that size builds it";
}

// A warm step that fails ends the start: a rank failure leaves the crew refusing every order (the KV reset too), and
// the process does not try to recover a card it no longer knows. Buckets up to 128 rows were always warmed, so their
// failure just ends the start. Above 128 (2,048 was never warmed before) every attempt is written down first: before
// the step a "warming" line (flushed, closed, checked), removed after a good step; a failed step adds a "failed" line
// with the reason. Each key (runner build and layout) has its own file (the given path plus the key hash), so a new
// release or layout warms again and copies of other keys never touch it; files of other keys older than 30 days are
// removed at a write. Every write takes the file's lock, reads it again, changes only its own lines (a warming line
// carries the writer's id) and replaces the file by rename from a closed and checked temp file, so a kill leaves the old
// file whole. A start skips a bucket with a failed line, or with two unfinished attempts (a kill without any message; one
// is allowed, as a person or a time limit may stop a start). When the line cannot be written (read only folder, no HOME,
// full disk) the buckets above 128 rows are skipped for this start with one reason.
inline constexpr uint32_t kStrictTop      = 128u;
inline constexpr size_t   kMaxUnfinished  = 2u;
inline constexpr int      kOtherKeyDays   = 30;

inline bool marks_on_failure(uint32_t b) noexcept { return b > kStrictTop; }

// The marks switch's value, else <state dir>/banz/<marks file> ($XDG_STATE_HOME, else ~/.local/state); "" when none of
// them is set.
inline std::string marks_path(const char* env, const char* state_home, const char* home) {
    if (env != nullptr && env[0] != '\0') return env;
    const std::string file = std::string("/banz/") + names().marks_file;
    if (state_home != nullptr && state_home[0] != '\0') return state_home + file;
    if (home != nullptr && home[0] != '\0') return std::string(home) + "/.local/state" + file;
    return std::string();
}

inline std::string no_marks_file() { return std::string("no marker file (set ") + names().marks_switch + " or HOME)"; }

// What a marker line is valid for: the runner build and the layout the warm steps ran on.
struct Layout {
    std::string build;
    uint32_t    cards     = 0u;
    uint32_t    slots     = 0u;
    uint32_t    positions = 0u;
    uint32_t    pchunk    = 0u;
};

inline std::string mark_key(const Layout& l) {
    return "build=" + l.build + ";cards=" + std::to_string(l.cards) + ";slots=" + std::to_string(l.slots) +
           ";positions=" + std::to_string(l.positions) + ";pchunk=" + std::to_string(l.pchunk);
}

inline std::string hex64(uint64_t h) {
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
    return hex;
}

inline uint64_t fnv(uint64_t h, const char* p, size_t n) {
    for (size_t i = 0u; i < n; ++i) h = (h ^ uint8_t(p[i])) * 1099511628211ull;
    return h;
}

inline constexpr uint64_t kFnvBasis = 1469598103934665603ull;

// The marker file of one key: the given path plus the key hash ("" without a path).
inline std::string marks_file(const std::string& base, const std::string& key) {
    return base.empty() ? std::string() : base + "." + hex64(fnv(kFnvBasis, key.data(), key.size()));
}

// FNV-1a 64 of a file's bytes as hex ("" when it cannot be read): the runner build in the key.
inline std::string file_hash(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    uint64_t h = kFnvBasis;
    char     buf[1 << 16];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0) h = fnv(h, buf, static_cast<size_t>(f.gcount()));
    return hex64(h);
}

// "<key>\t<warming|failed>\t<bucket>\t<reason>".
struct Mark {
    std::string key;
    std::string state;
    uint32_t    bucket = 0u;
    std::string reason;
};

inline std::string one_line(std::string s) {
    std::replace_if(s.begin(), s.end(), [](char c) { return c == '\t' || c == '\n' || c == '\r'; }, ' ');
    return s;
}

inline std::string format_mark(const Mark& m) {
    return m.key + "\t" + m.state + "\t" + std::to_string(m.bucket) + "\t" + one_line(m.reason) + "\n";
}

// One line into `out`; false for a line of another form (a torn write, an old marker).
inline bool parse_mark(const std::string& line, Mark& out) {
    std::istringstream in(line);
    std::string        num;
    if (!std::getline(in, out.key, '\t') || !std::getline(in, out.state, '\t') || !std::getline(in, num, '\t')) return false;
    std::getline(in, out.reason);
    const bool digits = !num.empty() && num.size() <= 9u && num.find_first_not_of("0123456789") == std::string::npos;
    if (!digits || (out.state != "warming" && out.state != "failed")) return false;
    out.bucket = static_cast<uint32_t>(std::strtoul(num.c_str(), nullptr, 10));
    return true;
}

inline std::vector<Mark> parse_marks(const std::string& text) {
    std::vector<Mark>  out;
    std::istringstream in(text);
    std::string        line;
    Mark               m;
    while (std::getline(in, line)) {
        if (parse_mark(line, m)) out.push_back(m);
    }
    return out;
}

// The marker file's text; "" unless it is a regular file (a device such as /dev/full reads without end), at most 1 MiB.
inline std::string read_marks(const std::string& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec)) return std::string();
    std::ifstream f(path);
    std::string   text(1u << 20, '\0');
    f.read(text.data(), static_cast<std::streamsize>(text.size()));
    text.resize(static_cast<size_t>(std::max<std::streamsize>(f.gcount(), 0)));
    return text;
}

// Writes all of `text` to fd and syncs it; false on any short write.
inline bool put_all(int fd, const std::string& text) {
    size_t done = 0u;
    while (done < text.size()) {
        const ssize_t n = ::write(fd, text.data() + done, text.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return ::fsync(fd) == 0 || errno == EINVAL;
}

// Replaces `path` by `text`: a temp file beside it is written, synced, closed and checked, then renamed over it, so a
// kill at any point leaves the old file whole. `before_rename` runs between the closed temp file and the rename.
inline bool write_file(const std::string& path, const std::string& text, std::string& err,
                       const std::function<void()>& before_rename = {}) {
    if (path.empty()) return (err = no_marks_file(), false);
    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int         fd  = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return (err = "cannot write " + tmp + ": " + std::strerror(errno), false);
    const bool wrote  = put_all(fd, text);
    const bool closed = ::close(fd) == 0;
    if (!wrote || !closed) {
        err = "cannot write " + tmp + ": " + std::strerror(errno);
        return (::unlink(tmp.c_str()), false);
    }
    if (before_rename) before_rename();
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        err = "cannot replace " + path + ": " + std::strerror(errno);
        return (::unlink(tmp.c_str()), false);
    }
    return true;
}

inline bool write_marks(const std::string& path, const std::vector<Mark>& marks, std::string& err,
                        const std::function<void()>& before_rename = {}) {
    std::string text;
    for (const Mark& m : marks) text += format_mark(m);
    return write_file(path, text, err, before_rename);
}

// The marker file a lock or temp file belongs to (<file>.lock, <file>.tmp.<pid>); the path itself otherwise.
inline std::string key_file_of(const std::string& path) {
    const size_t tmp = path.rfind(".tmp.");
    if (tmp != std::string::npos && path.find_first_not_of("0123456789", tmp + 5u) == std::string::npos) {
        return path.substr(0u, tmp);
    }
    const std::string lock = ".lock";
    const bool        is_lock = path.size() > lock.size() && path.compare(path.size() - lock.size(), lock.size(), lock) == 0;
    return is_lock ? path.substr(0u, path.size() - lock.size()) : path;
}

// Takes the lock of marker file `file` without waiting: fd >= 0 held, -1 when there is no lock file (nobody holds
// it), false when a copy holds it now.
inline bool hold_if_free(const std::string& file, int& fd) {
    fd = ::open((file + ".lock").c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT;
    if (::flock(fd, LOCK_EX | LOCK_NB) == 0) return true;
    ::close(fd);
    fd = -1;
    return false;
}

// Files beside `own` of the same marker base (other keys, their locks, temp files a kill left) older than 30 days,
// each removed while its key's lock is held; a key whose lock a copy holds now is left alone.
inline void drop_old_keys(const std::string& base, const std::string& own) {
    namespace fs = std::filesystem;
    if (base.empty()) return;
    std::error_code ec;
    const fs::path  dir    = fs::path(base).parent_path().empty() ? fs::path(".") : fs::path(base).parent_path();
    const auto      prefix = fs::path(base).filename().string() + ".";
    const auto      mine   = fs::path(own).filename().string();
    const auto      cutoff = fs::file_time_type::clock::now() - std::chrono::hours(24 * kOtherKeyDays);
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind(prefix, 0u) != 0u || name.rfind(mine, 0u) == 0u) continue;
        std::error_code tec;
        int             fd = -1;
        if (!e.is_regular_file(tec) || e.last_write_time(tec) >= cutoff) continue;
        if (hold_if_free(key_file_of(e.path().string()), fd)) fs::remove(e.path(), tec);
        if (fd >= 0) ::close(fd);
    }
}

// True when fd is still the file at `path` (a cleanup may have removed or replaced the lock file meanwhile).
inline bool same_file(int fd, const std::string& path) {
    struct stat a{}, b{};
    return ::fstat(fd, &a) == 0 && ::stat(path.c_str(), &b) == 0 && a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}

// Holds the marker file's lock (<file>.lock, flock) for one read and write.
class FileLock {
public:
    explicit FileLock(const std::string& file) {
        std::error_code ec;
        const auto      dir = std::filesystem::path(file).parent_path();
        if (!dir.empty()) std::filesystem::create_directories(dir, ec);
        for (int tries = 0; tries < 8; ++tries) {
            if (take(file + ".lock") || !err_.empty()) return;
        }
        err_ = "cannot lock " + file + ".lock: it was replaced 8 times while waiting";
    }
    ~FileLock() {
        if (fd_ >= 0) ::close(fd_);
    }
    FileLock(const FileLock&)            = delete;
    FileLock& operator=(const FileLock&) = delete;
    const std::string& error() const { return err_; }

private:
    // One attempt: true when the lock is held on the file that is at `lock` now.
    bool take(const std::string& lock) {
        if (fd_ >= 0) ::close(fd_);
        fd_ = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd_ < 0) return (err_ = "cannot open " + lock + ": " + std::strerror(errno), false);
        int rc = ::flock(fd_, LOCK_EX);
        while (rc != 0 && errno == EINTR) rc = ::flock(fd_, LOCK_EX);
        if (rc != 0) return (err_ = "cannot lock " + lock + ": " + std::strerror(errno), false);
        return same_file(fd_, lock);
    }

    int         fd_ = -1;
    std::string err_;
};

// Seconds since this process started (/proc/self/stat, /proc/uptime); -1 when unknown.
inline long process_age_s() {
    std::ifstream st("/proc/self/stat");
    std::ifstream up("/proc/uptime");
    std::string   stat;
    double        uptime = 0.0;
    if (!std::getline(st, stat) || !(up >> uptime)) return -1;
    std::istringstream rest(stat.substr(std::min(stat.size(), stat.rfind(')') + 1u)));
    std::string        field;
    for (int i = 3; i <= 22 && (rest >> field); ++i) {
        if (i < 22) continue;
        const long ticks = ::sysconf(_SC_CLK_TCK);
        return ticks > 0 ? static_cast<long>(uptime - std::strtod(field.c_str(), nullptr) / double(ticks)) : -1;
    }
    return -1;
}

// "id=<pid>-<n>-<clock>": tells this writer's warming lines from those of another copy under the same key.
inline std::string writer_id() {
    static std::atomic<uint32_t> n{0u};
    const auto clock = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::to_string(::getpid()) + "-" + std::to_string(n++) + "-" + hex64(uint64_t(clock)).substr(8u);
}

inline std::string field_of(const std::string& reason, const std::string& name) {
    const size_t at = (" " + reason).find(" " + name + "=");
    if (at == std::string::npos) return std::string();
    const size_t from = at + name.size() + 1u;
    return reason.substr(from, reason.find(' ', from) - from);
}

// When each unfinished attempt began, and the limits outside the runner that may have ended them.
inline std::string unfinished_why(const std::vector<std::string>& ages) {
    std::string out = "two unfinished warm attempts (killed in the warm step; ";
    for (size_t i = 0u; i < ages.size(); ++i) {
        out += "attempt " + std::to_string(i + 1u) + " began " +
               (ages[i].empty() ? std::string("at an unknown time") : ages[i] + " s after the process start") + ", ";
    }
    return out + "how long each ran is not known; a limit outside the runner may have stopped them: the keeper's "
                 "--boot-grace 240 s or the bridge's 300 s without output)";
}

struct Skip {
    uint32_t    bucket = 0u;
    std::string why;
};

// What one start did: skipped buckets (for the ready line), lines to print, and whether it may come up.
struct Start {
    bool                     ok = true;
    std::vector<Skip>        skipped;
    std::vector<std::string> said;
};

// The marker lines of one key in its own file. The boot copy rules buckets out; every write re-reads the file under its
// lock and changes only this writer's lines, so another copy's failed line stays.
class MarkBook {
public:
    MarkBook(std::string path, std::string key, const std::string& text, std::string base = std::string())
        : path_(std::move(path)), key_(std::move(key)), base_(std::move(base)), id_(writer_id()) {
        marks_ = own_lines(text);
    }

    static MarkBook load(const std::string& base, const std::string& key) {
        const std::string file = marks_file(base, key);
        return MarkBook(file, key, read_marks(file), base);
    }

    const std::string& path() const { return path_; }

    // Why an earlier start rules bucket b out ("" when it is warmed).
    std::string skip_reason(uint32_t b) const {
        std::vector<std::string> ages;
        for (const Mark& m : marks_) {
            if (m.bucket != b) continue;
            if (m.state == "failed") return "its warm step failed on an earlier start (" + m.reason + ")";
            ages.push_back(field_of(m.reason, "t"));
        }
        return ages.size() >= kMaxUnfinished ? unfinished_why(ages) : std::string();
    }

    bool begin(uint32_t b, std::string& err) {
        const long        age    = process_age_s();
        const std::string reason = "id=" + id_ + (age >= 0 ? " t=" + std::to_string(age) : std::string());
        return change([&](std::vector<Mark>& m) { m.push_back(Mark{key_, "warming", b, reason}); }, err);
    }

    bool fail(uint32_t b, const std::string& reason, std::string& err) {
        return change([&](std::vector<Mark>& m) {
            drop_own(m, b);
            m.push_back(Mark{key_, "failed", b, reason});
        }, err);
    }

    // Removes this writer's warming line of b; when the write fails, the next write of this book removes it.
    bool finish(uint32_t b, std::string& err) {
        done_.push_back(b);
        return change([](std::vector<Mark>&) {}, err);
    }

private:
    std::vector<Mark> own_lines(const std::string& text) const {
        std::vector<Mark> out;
        for (const Mark& m : parse_marks(text)) {
            if (m.key == key_) out.push_back(m);
        }
        return out;
    }

    void drop_own(std::vector<Mark>& marks, uint32_t b) const {
        marks.erase(std::remove_if(marks.begin(), marks.end(),
                                   [&](const Mark& m) {
                                       return m.bucket == b && m.state == "warming" && field_of(m.reason, "id") == id_;
                                   }),
                    marks.end());
    }

    // Under the lock: read the file again, apply `edit` and the finished buckets, write it by rename.
    template <class Edit>
    bool change(Edit&& edit, std::string& err) {
        if (path_.empty()) return (err = no_marks_file(), false);
        const FileLock lock(path_);
        if (!lock.error().empty()) return (err = lock.error(), false);
        std::vector<Mark> fresh = own_lines(read_marks(path_));
        for (const uint32_t b : done_) drop_own(fresh, b);
        edit(fresh);
        if (!write_marks(path_, fresh, err)) return false;
        done_.clear();
        marks_ = std::move(fresh);
        drop_old_keys(base_, path_);
        return true;
    }

    std::string           path_;
    std::string           key_;
    std::string           base_;
    std::string           id_;
    std::vector<Mark>     marks_;
    std::vector<uint32_t> done_;
};

inline std::string skipped_line(uint32_t b, const std::string& why, const std::string& path) {
    return "[WARN] prewarm: bucket=" + std::to_string(b) + " skipped: " + why + " (" + path +
           "); the first step of that size builds it; delete its lines to warm it again";
}

// `active` without the buckets above 128 rows an earlier start ruled out under this key; each skip into `s`.
inline std::vector<uint32_t> drop_marked(const std::vector<uint32_t>& active, const MarkBook& book, Start& s) {
    std::vector<uint32_t> out;
    for (const uint32_t b : active) {
        const std::string why = marks_on_failure(b) ? book.skip_reason(b) : std::string();
        if (why.empty()) {
            out.push_back(b);
            continue;
        }
        s.skipped.push_back(Skip{b, why});
        s.said.push_back(skipped_line(b, why, book.path()));
    }
    return out;
}

// The buckets from `from` on above 128 rows, skipped because the warming line cannot be written.
inline void skip_large(const std::vector<uint32_t>& buckets, size_t from, const std::string& why, Start& s) {
    std::string list;
    for (size_t i = from; i < buckets.size(); ++i) {
        if (!marks_on_failure(buckets[i])) continue;
        s.skipped.push_back(Skip{buckets[i], "marker not writable"});
        list += (list.empty() ? "" : ",") + std::to_string(buckets[i]);
    }
    s.said.push_back("[WARN] prewarm: buckets above 128 rows skipped this start (" + list + "): " + why +
                     "; a failed warm step there could not be noted, so the next start would die in it again");
}

// Warms each bucket with `warm(b, err)`; the first failure ends the list (nothing more goes to the crew) with the
// bucket and reason in `err` and s.ok false. Above 128 rows the warming line comes first and goes after a good step.
template <class Warm>
void warm_list(const std::vector<uint32_t>& buckets, Warm&& warm, MarkBook& book, Start& s, std::string& err) {
    for (size_t i = 0u; i < buckets.size(); ++i) {
        const uint32_t b     = buckets[i];
        const bool     large = marks_on_failure(b);
        std::string    merr;
        if (large && !book.begin(b, merr)) return skip_large(buckets, i, merr, s);
        if (!warm(b, err)) {
            const std::string reason = err;
            err = "bucket=" + std::to_string(b) + ": " + reason;
            if (large) err += book.fail(b, reason, merr) ? "; marked in " + book.path() + ", the next start skips it"
                                                         : "; the warming line in " + book.path() + " stays";
            s.ok = false;
            return;
        }
        if (large && !book.finish(b, merr)) s.said.push_back("[WARN] prewarm: bucket=" + std::to_string(b) + ": " + merr);
    }
}

// The ready line with `"prewarm_skipped":[...]` before its last brace; unchanged without a skip.
inline std::string ready_with_skips(std::string ready, const std::vector<Skip>& skipped) {
    if (skipped.empty() || ready.empty() || ready.back() != '}') return ready;
    std::string list;
    for (const Skip& k : skipped) list += (list.empty() ? "" : ",") + std::to_string(k.bucket);
    ready.insert(ready.size() - 1u, ",\"prewarm_skipped\":[" + list + "]");
    return ready;
}

// " skipped=<bucket>(<why>),..." for the dry run prewarm line; "" without a skip.
inline std::string dry_skips(const std::vector<Skip>& skipped) {
    std::string out;
    for (const Skip& k : skipped) out += (out.empty() ? " skipped=" : ",") + std::to_string(k.bucket) + "(" + k.why + ")";
    return out;
}

}  // namespace banz::core::prewarm
