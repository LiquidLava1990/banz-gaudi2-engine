// banz/core/prewarm.hpp with the DeepSeek runner's names: the boot warms every bucket of BANZ_DSV41_PREWARM_BUCKETS up to the largest batch bucket, and
// says each entry it refuses with the reason, never dropping one without a word. The live list 6,8,24,48,64,96,2048 lost
// 2048 to a fixed cap of 128 (core round 13: the first prompt after a start 8.27 s against 0.97). The hook point test
// reads the runner: both refusal places print. A rank failure while warming ends the start (the crew refuses every
// order after it, so no recovery inside the hurt process); above 128 rows it leaves a marker the next start skips.
#include "banz_dsv41_serve.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cstdio>
#include <chrono>
#include <filesystem>
#include <functional>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace pw = banz::dsv41::prewarm;

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what);
}

using List = std::vector<uint32_t>;

bool refused_has(const pw::Parsed& p, const std::string& text) {
    for (const std::string& r : p.refused) {
        if (r.find(text) != std::string::npos) return true;
    }
    return false;
}

void test_list() {
    check(pw::parse_buckets(nullptr, 2048u).buckets == List{6u, 8u, 24u, 48u, 64u, 96u}, "the default list");
    const pw::Parsed live = pw::parse_buckets("6,8,24,48,64,96,2048", 2048u);
    check(live.buckets == List{6u, 8u, 24u, 48u, 64u, 96u, 2048u} && live.refused.empty(),
          "the live list keeps 2048 when 2048 is the largest batch bucket");
    const pw::Parsed small = pw::parse_buckets("6,2048", 128u);
    check(small.buckets == List{6u} && small.refused.size() == 1u &&
              refused_has(small, "2048 (above the largest batch bucket 128)"),
          "above the largest batch bucket: refused with the reason");
    check(pw::parse_buckets("96, 128,8,96", 2048u).buckets == List{8u, 96u, 128u}, "sorted, once each");
    check(pw::parse_buckets("", 2048u).buckets.empty() && pw::parse_buckets("0", 2048u).buckets.empty() &&
              pw::parse_buckets("0", 2048u).refused.empty(),
          "\"\" and \"0\": none, nothing refused");
    const pw::Parsed bad = pw::parse_buckets("1,x,24,99999999999", 2048u);
    check(bad.buckets == List{24u} && bad.refused.size() == 3u && refused_has(bad, "1 (the one row bucket") &&
              refused_has(bad, "x (not a row count)") && refused_has(bad, "99999999999 (above the largest"),
          "each refused entry named with its reason");
    const std::string why  = "BANZ_DSV41_KERNELS=zz is not a kernel set";
    const pw::Parsed  none = pw::parse_buckets("6,2048", 0u, why);
    check(none.buckets.empty() && none.refused.size() == 2u && refused_has(none, "6 (no batch bucket: " + why + ")") &&
              !refused_has(none, "largest batch bucket"),
          "refused kernel settings: every entry names the real reason, not a largest batch bucket of 1");
}

// A card that fails like a rank: after the first failed step every order is refused (failed_ in the runner's crew), so
// nothing may be sent to it after the failure, not even the KV reset.
struct HurtCrew {
    uint32_t           fail_at = 0u;
    bool               failed  = false;
    std::vector<uint32_t> warmed;
    uint32_t           after_failure = 0u;
    bool warm(uint32_t b, std::string& err) {
        if (failed) return (++after_failure, err = "rank 2: the crew failed before", false);
        if (b == fail_at) return (failed = true, err = "rank 2: chain launch failed", false);
        warmed.push_back(b);
        return true;
    }
};

std::string read_all(const std::string& path) {
    std::ifstream     f(path);
    std::stringstream t;
    t << f.rdbuf();
    return t.str();
}

struct Killed {};  // the process dies inside a warm step: no message, nothing after it runs

const List kLive{6u, 8u, 24u, 48u, 64u, 96u, 2048u};

pw::Layout layout(const std::string& build, uint32_t slots) { return pw::Layout{build, 4u, slots, 163840u, 2048u}; }

// One start: the book from the file, the marked buckets dropped, the rest warmed with `warm`.
pw::Start start(const std::string& path, const pw::Layout& l, const std::function<bool(uint32_t, std::string&)>& warm,
                std::string& err) {
    pw::MarkBook book = pw::MarkBook::load(path, pw::mark_key(l));
    pw::Start    s;
    const List   list = pw::drop_marked(kLive, book, s);
    pw::warm_list(list, warm, book, s, err);
    return s;
}

// The file of one key (the given path plus the key hash), and a clean marker folder.
std::string kf(const std::string& base, const pw::Layout& l) { return pw::marks_file(base, pw::mark_key(l)); }

void clear_marks(const std::string& base) {
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(base).parent_path(), ec);
}

bool skipped(const pw::Start& s, uint32_t b) {
    for (const pw::Skip& k : s.skipped) {
        if (k.bucket == b) return true;
    }
    return false;
}

void test_rank_failure(const std::string& dir) {
    const std::string marks = dir + "/state/banz/dsv41_prewarm_marks.tsv";
    clear_marks(marks);
    HurtCrew    crew;
    crew.fail_at = 2048u;
    std::string err;
    const pw::Start s = start(marks, layout("b1", 16u), [&](uint32_t b, std::string& e) { return crew.warm(b, e); }, err);
    check(!s.ok && crew.after_failure == 0u, "a rank failure at 2048 ends the start; nothing more is sent to the hurt crew");
    check(err.find("bucket=2048") != std::string::npos && err.find("chain launch failed") != std::string::npos &&
              err.find(marks) != std::string::npos,
          "the start's error names the bucket, the reason and the marker file");
    HurtCrew        healthy;
    const pw::Start next = start(marks, layout("b1", 16u), [&](uint32_t b, std::string& e) { return healthy.warm(b, e); }, err);
    check(next.ok && skipped(next, 2048u) && healthy.warmed == List({6u, 8u, 24u, 48u, 64u, 96u}) && next.said.size() == 1u &&
              next.said[0].find("[WARN] prewarm: bucket=2048 skipped") == 0u &&
              next.said[0].find("chain launch failed") != std::string::npos,
          "the next start skips the failed bucket with its reason, warms the rest and comes up");
    HurtCrew small;
    small.fail_at = 24u;
    clear_marks(marks);
    check(!start(marks, layout("b1", 16u), [&](uint32_t b, std::string& e) { return small.warm(b, e); }, err).ok &&
              small.after_failure == 0u && read_all(kf(marks, layout("b1", 16u))).empty(),
          "up to 128 rows a failure ends the start without a marker (those buckets were always warmed)");
}

void test_killed(const std::string& dir) {
    const std::string marks = dir + "/state/banz/dsv41_prewarm_marks.tsv";
    clear_marks(marks);
    const auto dies = [](uint32_t b, std::string&) -> bool {
        if (b == 2048u) throw Killed{};
        return true;
    };
    std::string err;
    bool        died = false;
    try {
        start(marks, layout("b1", 16u), dies, err);
    } catch (const Killed&) {
        died = true;
    }
    check(died && read_all(kf(marks, layout("b1", 16u))).find("\twarming\t2048\tid=") != std::string::npos,
          "the warming line is on disk before the 2048 step runs");
    std::vector<uint32_t> warmed;
    const auto counts = [&](uint32_t b, std::string&) {
        warmed.push_back(b);
        if (b == 2048u) throw Killed{};
        return true;
    };
    try {
        start(marks, layout("b1", 16u), counts, err);
    } catch (const Killed&) {
    }
    check(!warmed.empty() && warmed.back() == 2048u, "killed once (a person or a time limit may stop a start): try again");
    HurtCrew        healthy;
    const pw::Start third = start(marks, layout("b1", 16u), [&](uint32_t b, std::string& e) { return healthy.warm(b, e); }, err);
    check(third.ok && skipped(third, 2048u) && healthy.warmed.back() == 96u &&
              third.said.size() == 1u && third.said[0].find("two unfinished warm attempts") != std::string::npos,
          "killed twice under one key: the third start skips 2048 and comes up");
    const std::string& why = third.said.empty() ? std::string() : third.said[0];
    check(why.find(" s after the process start") != std::string::npos && why.find("--boot-grace 240 s") != std::string::npos &&
              why.find("300 s without output") != std::string::npos,
          "the skip says when each attempt began in its process and names the outer limits that kill a start");
    HurtCrew        newer;
    const pw::Start rebuilt = start(marks, layout("b2", 16u), [&](uint32_t b, std::string& e) { return newer.warm(b, e); }, err);
    check(rebuilt.ok && rebuilt.skipped.empty() && newer.warmed.back() == 2048u &&
              read_all(kf(marks, layout("b2", 16u))).find("warming") == std::string::npos &&
              read_all(kf(marks, layout("b1", 16u))).find("warming") != std::string::npos,
          "a new build warms 2048 again in its own file, clears its line after a good step, leaves the old key's file");
    clear_marks(marks);
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            start(marks, layout("b1", 16u), dies, err);
        } catch (const Killed&) {
        }
    }
    HurtCrew        other;
    const pw::Start wider = start(marks, layout("b1", 32u), [&](uint32_t b, std::string& e) { return other.warm(b, e); }, err);
    check(wider.ok && wider.skipped.empty() && other.warmed.back() == 2048u, "another layout (32 slots) warms 2048 again");
}

void test_unwritable(const std::string& dir) {
    const std::string ro = dir + "/readonly";
    std::filesystem::create_directories(ro);
    std::filesystem::permissions(ro, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec);
    const std::vector<std::string> paths = {ro + "/marks.tsv", "", "/dev/full"};
    const char* what[] = {"a read only folder", "no HOME and no BANZ_DSV41_PREWARM_MARKS", "a device as the path"};
    for (size_t i = 0u; i < paths.size(); ++i) {
        HurtCrew        crew;
        std::string     err;
        const pw::Start s = start(paths[i], layout("b1", 16u), [&](uint32_t b, std::string& e) { return crew.warm(b, e); }, err);
        const bool ok = s.ok && skipped(s, 2048u) && crew.warmed == List({6u, 8u, 24u, 48u, 64u, 96u}) && s.said.size() == 1u &&
                        s.said[0].find("[WARN] prewarm: buckets above 128 rows skipped this start") == 0u;
        check(ok, (std::string(what[i]) + ": the marker cannot be written, the large buckets are skipped with one reason "
                                          "and the start comes up").c_str());
    }
    std::filesystem::permissions(ro, std::filesystem::perms::owner_all);
    std::string                 err;
    check(!pw::write_file("/dev/full", "k\twarming\t2048\t\n", err) && !err.empty(),
          "a full disk (/dev/full) fails at flush and close, and says so");
}

void test_two_keys(const std::string& dir) {
    const std::string marks = dir + "/two/banz/dsv41_prewarm_marks.tsv";
    clear_marks(marks);
    HurtCrew    a;
    a.fail_at = 2048u;
    std::string err;
    start(marks, layout("b1", 16u), [&](uint32_t b, std::string& e) { return a.warm(b, e); }, err);
    HurtCrew        b;
    const pw::Start other = start(marks, layout("b1", 32u), [&](uint32_t x, std::string& e) { return b.warm(x, e); }, err);
    HurtCrew        a2;
    const pw::Start again = start(marks, layout("b1", 16u), [&](uint32_t x, std::string& e) { return a2.warm(x, e); }, err);
    check(kf(marks, layout("b1", 16u)) != kf(marks, layout("b1", 32u)) && other.ok && b.warmed.back() == 2048u &&
              again.ok && skipped(again, 2048u),
          "two keys side by side: each has its own file, the second copy never wipes the first one's failed line");
}

void test_old_keys(const std::string& dir) {
    namespace fs = std::filesystem;
    const std::string marks = dir + "/old/banz/dsv41_prewarm_marks.tsv";
    clear_marks(marks);
    const std::string own = kf(marks, layout("b2", 16u));
    const std::string stale = kf(marks, layout("b1", 16u));
    const std::string fresh = kf(marks, layout("b1", 32u));
    std::string       err;
    fs::create_directories(fs::path(marks).parent_path());
    for (const std::string& f : {own, stale, fresh}) pw::write_file(f, "", err);
    const auto old = fs::file_time_type::clock::now() - std::chrono::hours(24 * 31);
    fs::last_write_time(stale, old);
    fs::last_write_time(own, old);
    pw::MarkBook book = pw::MarkBook::load(marks, pw::mark_key(layout("b2", 16u)));
    check(book.begin(2048u, err) && fs::exists(own) && !fs::exists(stale) && fs::exists(fresh),
          "a write removes other keys' files older than 30 days, keeps newer ones and never its own");
    // Another key's old lock while a copy holds it, and the same while nobody does.
    const std::string held = kf(marks, layout("b3", 16u)), loose = kf(marks, layout("b4", 16u));
    for (const std::string& f : {held, held + ".lock", loose, loose + ".lock"}) {
        pw::write_file(f, "", err);
        fs::last_write_time(f, old);
    }
    const int holder = ::open((held + ".lock").c_str(), O_RDWR | O_CLOEXEC);
    const bool locked = holder >= 0 && ::flock(holder, LOCK_EX | LOCK_NB) == 0;
    check(locked && book.finish(2048u, err) && fs::exists(held + ".lock") && fs::exists(held) &&
              !fs::exists(loose + ".lock") && !fs::exists(loose),
          "an old key's lock that a copy holds stays, with its file; an unheld old key goes with its lock");
    if (holder >= 0) ::close(holder);
}

void test_same_key(const std::string& dir) {
    const std::string marks = dir + "/same/banz/dsv41_prewarm_marks.tsv";
    clear_marks(marks);
    const std::string key = pw::mark_key(layout("b1", 16u));
    pw::MarkBook      one = pw::MarkBook::load(marks, key);
    pw::MarkBook      two = pw::MarkBook::load(marks, key);
    std::string       err;
    check(one.begin(2048u, err) && two.begin(2048u, err) && two.finish(2048u, err), "two copies warm 2048 at once");
    const auto left = pw::parse_marks(read_all(pw::marks_file(marks, key)));
    check(left.size() == 1u && left[0].state == "warming", "one copy's finish removes only its own warming line");
    check(one.fail(2048u, "rank 1: x", err) && two.begin(4096u, err) && two.finish(4096u, err) &&
              pw::MarkBook::load(marks, key).skip_reason(2048u).find("rank 1: x") != std::string::npos,
          "the other copy's later writes keep the first copy's failed line (re-read under the lock before each write)");
}

void test_kill_before_rename(const std::string& dir) {
    const std::string marks = dir + "/rename/banz/dsv41_prewarm_marks.tsv";
    clear_marks(marks);
    const std::string key  = pw::mark_key(layout("b1", 16u));
    pw::MarkBook      book = pw::MarkBook::load(marks, key);
    std::string       err;
    check(book.begin(2048u, err), "a warming line on disk");
    const std::string before = read_all(pw::marks_file(marks, key));
    bool              died   = false;
    try {
        const std::vector<pw::Mark> none;
        pw::write_marks(pw::marks_file(marks, key), none, err, [] { throw Killed{}; });
    } catch (const Killed&) {
        died = true;
    }
    check(died && !before.empty() && read_all(pw::marks_file(marks, key)) == before &&
              pw::MarkBook::load(marks, key).skip_reason(2048u).empty(),
          "killed between the temp file and the rename: the marker file keeps its old lines");
}

void test_finish_retry(const std::string& dir) {
    const std::string marks = dir + "/retry/banz/dsv41_prewarm_marks.tsv";
    clear_marks(marks);
    const std::string key  = pw::mark_key(layout("b1", 16u));
    pw::MarkBook      book = pw::MarkBook::load(marks, key);
    std::string       err;
    book.begin(2048u, err);
    const auto folder = std::filesystem::path(marks).parent_path();
    std::filesystem::permissions(folder, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec);
    const bool failed_finish = !book.finish(2048u, err);
    std::filesystem::permissions(folder, std::filesystem::perms::owner_all);
    check(failed_finish && book.begin(4096u, err) &&
              pw::parse_marks(read_all(pw::marks_file(marks, key))).size() == 1u,
          "a finish that cannot be written is done at the next write, so it never counts as an unfinished attempt");
}

void test_marks_format() {
    const std::string key = pw::mark_key(layout("abc", 16u));
    check(key == "build=abc;cards=4;slots=16;positions=163840;pchunk=2048", "the key: runner build and layout");
    const auto marks = pw::parse_marks(key + "\twarming\t2048\t\nbad line\n2048\told\n" + key + "\tfailed\t2048\ta b\n");
    check(marks.size() == 2u && marks[0].state == "warming" && marks[1].reason == "a b", "lines of another form are left out");
    check(pw::format_mark(pw::Mark{"k", "failed", 2048u, "x\ty\nz"}) == "k\tfailed\t2048\tx y z\n", "a reason stays on one line");
    check(pw::marks_path(nullptr, "/s", "/h") == "/s/banz/dsv41_prewarm_marks.tsv" &&
              pw::marks_path(nullptr, nullptr, "/h") == "/h/.local/state/banz/dsv41_prewarm_marks.tsv" &&
              pw::marks_path("/x.tsv", "/s", "/h") == "/x.tsv" && pw::marks_path(nullptr, nullptr, nullptr).empty(),
          "BANZ_DSV41_PREWARM_MARKS, else the state dir");
    const std::vector<pw::Skip> sk = {pw::Skip{2048u, "two unfinished warm attempts"}};
    check(pw::ready_with_skips("{\"event\":\"ready\",\"tp\":4}", sk) == "{\"event\":\"ready\",\"tp\":4,\"prewarm_skipped\":[2048]}" &&
              pw::ready_with_skips("{\"event\":\"ready\"}", {}) == "{\"event\":\"ready\"}",
          "the ready line names skipped buckets, unchanged without one");
    check(pw::dry_skips(sk) == " skipped=2048(two unfinished warm attempts)" && pw::dry_skips({}).empty(),
          "the dry run prewarm line names them too");
}

void test_limits() {
    const pw::Limits live{2048u, 163840u, 2048u, 8u};
    check(pw::refusal(2048u, live, true).empty(), "2048 passes the live limits");
    check(pw::refusal(2048u, pw::Limits{96u, 163840u, 2048u, 8u}, true).find("top bucket 96") != std::string::npos,
          "above the top bucket");
    check(pw::refusal(256u, live, false).find("BANZ_DSV41_BUCKETS") != std::string::npos, "not an allowed bucket");
    check(pw::refusal(2048u, pw::Limits{2048u, 1024u, 2048u, 8u}, true).find("positions 1024") != std::string::npos,
          "above the positions");
    check(pw::refusal(512u, pw::Limits{2048u, 163840u, 256u, 8u}, true).find("prefill chunk 256") != std::string::npos,
          "larger than the prefill chunk and the slots");
    check(pw::refused_line("bucket=2048", "x").find("[WARN] prewarm: bucket=2048 refused: x") == 0u,
          "the line a refusal prints");
}

void test_hook_points() {
    std::ifstream     src(std::string(BANZ_SOURCE_DIR) + "/tools/banz_dsv41_runner.cpp");
    std::stringstream text;
    text << src.rdbuf();
    const std::string s = text.str();
    size_t n = 0u;
    for (size_t at = s.find("pw::refused_line("); at != std::string::npos; at = s.find("pw::refused_line(", at + 1u)) ++n;
    check(n >= 3u, "the runner prints the list's refusals, the limits' refusals and a boot without batch buckets");
    check(s.find("parse_buckets(std::getenv(\"BANZ_DSV41_PREWARM_BUCKETS\"))") == std::string::npos,
          "no caller parses the list without the largest batch bucket");
    check(s.find("pw::parse_buckets(std::getenv(\"BANZ_DSV41_PREWARM_BUCKETS\"), max_b, why)") != std::string::npos,
          "the boot list gets the reason the largest batch bucket is unknown");
    const size_t warm = s.find("bool warm_buckets(");
    const size_t list = warm == std::string::npos ? warm : s.find("pw::warm_list(", warm);
    const size_t end  = warm == std::string::npos ? warm : s.find("\n}\n", warm);
    check(list != std::string::npos && list < end && s.substr(warm, list - warm).find("crew.reset") == std::string::npos,
          "the boot warms through warm_list and sends no reset before a failure is known");
    check(s.find("pw::drop_marked(") != std::string::npos && s.find("BANZ_DSV41_PREWARM_MARKS") != std::string::npos &&
              s.find("pw::MarkBook::load(") != std::string::npos,
          "the boot drops the buckets an earlier start marked under its key");
    check(s.find("pw::ready_with_skips(") != std::string::npos && s.find("pw::dry_skips(") != std::string::npos,
          "the ready line and the dry run prewarm line name skipped buckets");
}

}  // namespace

int main(int argc, char** argv) {
    test_list();
    test_limits();
    const std::string dir = argc > 1 ? argv[1] : ".";
    test_rank_failure(dir);
    test_killed(dir);
    test_unwritable(dir);
    test_two_keys(dir);
    test_old_keys(dir);
    test_same_key(dir);
    test_kill_before_rename(dir);
    test_finish_retry(dir);
    test_marks_format();
    test_hook_points();
    std::printf("test_dsv41_prewarm: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
