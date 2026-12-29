// Hook point test for the DeepSeek launch tables on banz/core/host_pages (HOST_TABLES_RESULT.md step 2). Reads the
// session and its core parts (core/session): the batch tables take their host buffer from map_host_pages under the process hint (unset: Always, the old
// whole-buffer hint), and plan_buckets sets up every planned bucket's tables before ready when BANZ_HOST_TABLES_WARM=1,
// after its own checks (so a failure there is not overwritten), through point_batch_tables with padding rows only.
// Step 3: the six other host buffers the session and the attention mask DMA map take the same call.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_checks = 0, g_fails = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fails;
}

std::string read(const std::string& path) {
    std::ifstream     in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// The text of the inline function `head` from its signature to its closing brace at column 0.
std::string body(const std::string& s, const std::string& head) {
    const size_t at = s.find(head);
    if (at == std::string::npos) return {};
    const size_t end = s.find("\n}\n", at);
    return s.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

void test_table_buffer(const std::string& s) {
    const std::string tables = body(s, "inline bool point_batch_tables(R& r, B& b,");
    check(s.find("#include \"banz/core/host_pages.hpp\"") != std::string::npos, "the session includes host pages");
    const size_t      open  = tables.find("table_host.open(r.card.dev(), ");
    const std::string args  = open == std::string::npos ? "" : tables.substr(open, tables.find(';', open) - open);
    check(args.find(" 0xFFu,") != std::string::npos && args.find("banz::core::huge_hint()") != std::string::npos,
          "the batch tables map their buffer through host pages under the process hint");
    check(!tables.empty() && tables.find("MADV_HUGEPAGE") == std::string::npos,
          "the batch tables hint nothing themselves");
}

void test_warm_hook(const std::string& s) {
    const std::string plan = body(s, "inline bool plan_buckets(R& r, uint32_t max_rows, std::string& err) {");
    const size_t      lut  = plan.find("ok = plans_ok(r, err);");
    const size_t      hook = plan.find("if (ok && host_tables_warm()) ok = warm_bucket_tables(r, err);");
    check(hook != std::string::npos, "plan_buckets warms the tables when BANZ_HOST_TABLES_WARM=1");
    check(lut != std::string::npos && hook != std::string::npos && lut < hook,
          "after the plan checks, so their failure stands");
    const std::string warm = body(s, "inline bool warm_bucket_tables(R& r, std::string& err) {");
    check(warm.find("point_batch_tables(r, *b, std::vector<int32_t>(rows, -1), err)") != std::string::npos,
          "every planned bucket through point_batch_tables with padding rows");
    check(warm.find("host_pages_line()") != std::string::npos, "rank 0 prints the host pages line");
    check(s.find("inline bool warm_bucket_tables(R& r, std::string& err);") < s.find(plan.substr(0, 40)),
          "declared before plan_buckets");
}

// The buffers opened as pinned host memory (core/pinned_host.hpp) under the process hint.
size_t hinted_opens(const std::string& s) {
    size_t n = 0u;
    for (size_t at = s.find("open("); at != std::string::npos; at = s.find("open(", at + 1u)) {
        const std::string args = s.substr(at, s.find(';', at) - at);
        n += args.find("card.dev()") != std::string::npos || args.find("(dev,") != std::string::npos
                 ? size_t(args.find("banz::core::huge_hint()") != std::string::npos)
                 : 0u;
    }
    return n;
}

// Step 3: every other host buffer the card copies from takes the same call; no file hints by itself.
void test_every_site(const std::string& s, const std::string& attn, const std::string& pinned) {
    check(s.find("MADV_HUGEPAGE") == std::string::npos, "the session hints nothing itself");
    check(attn.find("MADV_HUGEPAGE") == std::string::npos, "the attention mask DMA hints nothing itself");
    check(attn.find("#include \"banz/core/host_pages.hpp\"") != std::string::npos, "mme_attn includes host pages");
    check(pinned.find(" = map_host_pages(size, fill, hint, what);") != std::string::npos,
          "pinned host memory maps through host pages with its caller's hint");
    check(pinned.find("::mmap(") == std::string::npos && pinned.find("madvise") == std::string::npos,
          "and neither maps nor hints by itself");
    size_t n = hinted_opens(s);
    for (const std::string* t : {&s, &attn}) {
        for (size_t at = t->find("map_host_pages("); at != std::string::npos; at = t->find("map_host_pages(", at + 1u)) {
            n += at > 1u && t->compare(at - 2u, 2u, "un") != 0 ? 1u : 0u;  // not where they are given back
        }
    }
    check(n == 7u, "seven buffers map through host pages (tap writeback, AR arena, writeback AR, host KV, tables, "
                   "engram DMA, attention mask DMA)");
}

// PLAN item 8: the core setup watch sees every launch table set up, before ready and after it. The tables tell it at
// their first set up; the runner says ready to it right before the ready frame and prints its line after.
void test_setup_watch(const std::string& s, const std::string& runner) {
    const std::string tables = body(s, "inline bool point_batch_tables(R& r, B& b,");
    check(s.find("#include \"banz/core/setup_watch.hpp\"") != std::string::npos, "the session includes the setup watch");
    check(tables.find("banz::core::note_setup(\"launch tables\", nrows, ") != std::string::npos,
          "a bucket's first table set up is told to the setup watch with its rows");
    check(runner.find("#include \"banz/core/setup_watch.hpp\"") != std::string::npos, "the runner includes the watch");
    const size_t warm  = runner.find("crew.mark_warm();");
    const size_t ready = runner.find("banz::core::setup_ready();");
    const size_t frame = runner.find("wire.put(pw::ready_with_skips(");
    const size_t line  = runner.find("banz::core::setup_line().c_str()");
    check(warm != std::string::npos && ready != std::string::npos && frame != std::string::npos && warm < ready &&
              ready < frame,
          "the runner says ready to the watch after its prewarm and before the ready frame");
    check(line != std::string::npos && line > frame, "and prints the watch's line after the ready frame");
}

} // namespace

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : ".";
    std::string       s    = read(root + "/tools/banz_dsv41_session.hpp");
    for (const char* part : {"bucket_plans", "step_tables", "tap_stage", "rank_sums", "row_feed", "chat_copies"}) {
        const std::string text = read(root + "/engine/include/banz/core/session/" + part + ".hpp");
        check(!text.empty(), part);
        s += text;
    }
    check(!s.empty(), "the session source is readable");
    test_table_buffer(s);
    test_warm_hook(s);
    const std::string attn = read(root + "/engine/include/banz/core/attention/mme_attn.hpp");
    check(!attn.empty(), "the attention mask DMA source is readable");
    const std::string pinned = read(root + "/engine/include/banz/core/pinned_host.hpp");
    check(!pinned.empty(), "the pinned host memory source is readable");
    test_every_site(s, attn, pinned);
    const std::string runner = read(root + "/tools/banz_dsv41_runner.cpp");
    check(!runner.empty(), "the runner source is readable");
    test_setup_watch(s, runner);
    std::printf("test_dsv41_host_tables: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
