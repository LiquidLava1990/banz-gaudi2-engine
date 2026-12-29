// SPDX-License-Identifier: Apache-2.0
// The boot warm list (banz/core/prewarm.hpp) with another runner's names: its default list, its switch in the refusal,
// its marker file, and a failed step that the next start skips.
#include "banz/core/prewarm.hpp"

#include <cstdio>

namespace banz::core::prewarm {
inline const Names& names() noexcept {
    static constexpr Names kNames{"TOY_ROWS", "TOY_MARKS", "toy_marks.tsv", "4,12"};
    return kNames;
}
}  // namespace banz::core::prewarm

namespace pw = banz::core::prewarm;

namespace {

int g_checks = 0, g_failed = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL: %s\n", what.c_str());
}

void lists() {
    check(pw::parse_buckets(nullptr, 64u).buckets == std::vector<uint32_t>{4u, 12u}, "the runner's own default list");
    const pw::Parsed p = pw::parse_buckets("300, 12 x,12", 256u);
    check(p.buckets == std::vector<uint32_t>{12u} && p.refused.size() == 2u, "one bucket once, two refused");
    check(pw::refusal(12u, {64u, 64u, 64u, 4u}, false) == "not a bucket of TOY_ROWS", "the refusal names its switch");
    check(pw::refusal(12u, {64u, 64u, 64u, 4u}, true).empty(), "a bucket this boot plans is warmed");
}

void places() {
    check(pw::marks_path("here", "/s", "/h") == "here", "the marks switch first");
    check(pw::marks_path(nullptr, "/s", "/h") == "/s/banz/toy_marks.tsv", "the state folder");
    check(pw::marks_path(nullptr, nullptr, "/h") == "/h/.local/state/banz/toy_marks.tsv", "then the home folder");
    pw::MarkBook none("", "key", "");
    std::string  err;
    check(!none.begin(300u, err) && err == "no marker file (set TOY_MARKS or HOME)", "no place: " + err);
}

void failed_step(const std::string& base) {
    const std::string key  = pw::mark_key({"b1", 2u, 4u, 64u, 32u});
    const auto        warm = [](uint32_t b, std::string& err) { return b != 300u || (err = "toy", false); };
    pw::MarkBook      book = pw::MarkBook::load(base, key);
    pw::Start         s;
    std::string       err;
    pw::warm_list({12u, 200u, 300u, 400u}, warm, book, s, err);
    check(!s.ok && err.find("bucket=300: toy; marked in ") == 0u, "the failure ends the start: " + err);
    pw::Start next;
    check(pw::drop_marked({12u, 200u, 300u, 400u}, pw::MarkBook::load(base, key), next) ==
              std::vector<uint32_t>{12u, 200u, 400u} && next.skipped.size() == 1u, "the next start skips it");
    check(pw::ready_with_skips("{\"ok\":1}", next.skipped) == "{\"ok\":1,\"prewarm_skipped\":[300]}", "the ready line");
    pw::Start other;
    check(pw::drop_marked({300u}, pw::MarkBook::load(base, key + "x"), other).size() == 1u, "another layout warms it");
    std::filesystem::remove(pw::marks_file(base, key));
    std::filesystem::remove(pw::marks_file(base, key) + ".lock");
}

}  // namespace

int main() {
    lists();
    places();
    failed_step((std::filesystem::current_path() / "toy_prewarm_marks").string());
    std::printf("core prewarm: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
