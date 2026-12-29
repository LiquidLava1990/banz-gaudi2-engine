// CPU test of the common core's drafter walk width (banz/core/drafts/walk_width.hpp): the spec's number with 64 when
// absent, the lever over it, refusals with the reason, and the spec key read by the model spec parser.
#include "banz/core/drafts/walk_width.hpp"
#include "banz/layer_graph.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace wd = banz::core::drafts;
static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

// Refused with a reason that holds `want`; the reason is printed after the call.
static void refused(uint32_t spec, uint32_t vocab, const char* lever, const char* want, const char* what) {
    wd::WalkWidth w;
    std::string   err;
    const bool    ok = !wd::resolve_walk_width(spec, vocab, lever, w, &err) && err.find(want) != std::string::npos;
    check(ok, std::string(what) + ": " + err);
}

static void widths() {
    wd::WalkWidth w;
    std::string   err;
    check(wd::resolve_walk_width(0u, 129280u, nullptr, w, &err) && w.width == 64u && !w.from_lever,
          "no spec number and no lever: 64, today's width");
    check(wd::resolve_walk_width(1024u, 129280u, "", w, &err) && w.width == 1024u && !w.from_lever,
          "spec 1024, empty lever: 1024 from the spec");
    check(wd::resolve_walk_width(1024u, 129280u, "256", w, &err) && w.width == 256u && w.from_lever,
          "lever 256 over spec 1024");
    check(wd::walk_width_line(w) == "draft walk width 256 (lever)", "boot line names the lever");
    refused(64u, 129280u, "abc", "not a whole number", "lever text refused");
    refused(64u, 129280u, "64x", "not a whole number", "lever with trailing text refused");
    refused(64u, 129280u, "0", "outside 1 to 8192", "lever 0 refused");
    refused(9000u, 129280u, nullptr, "spec draft_walk_width 9000", "spec above the bound refused");
    refused(64u, 100u, "128", "outside 1 to 100", "lever above a small vocabulary refused");
    check(wd::resolve_walk_width(0u, 100u, "100", w, &err) && w.width == 100u, "the whole small vocabulary is allowed");
}

static std::string read_text(const std::string& path) {
    std::ifstream     f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

static void spec_key() {
    const std::string path = std::string(BANZ_SOURCE_DIR) + "/models/deepseek_v4_1_flash_1214.json";
    std::string       text = read_text(path);
    ge::ModelGraphSpec spec{};
    std::string        err;
    check(ge::ModelGraphSpec::parse_json(text, spec, &err), "shipped spec parses: " + err);
    check(spec.decode_loop.speculation.draft_walk_width == 64u, "shipped spec keeps width 64 (today's bytes)");
    const std::string key = "\"draft_walk_width\": 64";
    const size_t      at  = text.find(key);
    check(at != std::string::npos, "shipped spec names draft_walk_width");
    if (at == std::string::npos) return;
    text.replace(at, key.size(), "\"draft_walk_width\": 1024");
    ge::ModelGraphSpec wide{};
    check(ge::ModelGraphSpec::parse_json(text, wide, &err) && wide.decode_loop.speculation.draft_walk_width == 1024u,
          "spec draft_walk_width 1024 read");
    for (const std::string& k : wide.unhandled_keys) {
        check(k.find("draft_walk_width") == std::string::npos, "draft_walk_width not unread: " + k);
    }
}

int main() {
    widths();
    spec_key();
    std::printf("%s: %d failures\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
