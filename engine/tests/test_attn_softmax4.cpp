// SPDX-License-Identifier: Apache-2.0
// Switch of the 4-heads-a-pass bitmask softmax (banz/attn_softmax4.hpp): off by default, on only for "1", and every
// loader asks the header instead of naming the live kernel: no string literal of the live name is left under tools/.
// The kernel bytes are proven in the TPC simulator (softmax_ab), not here.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "banz/attn_softmax4.hpp"

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++g_fail;
    }
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool has(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

void check_values() {
    using banz::attn_softmax_kernel;
    const std::string live = banz::kAttnSoftmaxLive, quad = banz::kAttnSoftmaxQuad;
    check(live == attn_softmax_kernel(nullptr), "unset keeps the live kernel");
    check(live == attn_softmax_kernel(""), "empty keeps the live kernel");
    check(live == attn_softmax_kernel("0"), "0 keeps the live kernel");
    check(live == attn_softmax_kernel("11"), "11 keeps the live kernel");
    check(quad == attn_softmax_kernel("1"), "1 picks the quad kernel");
    check(!banz::attn_softmax4_on(nullptr) && banz::attn_softmax4_on("1"), "switch reads 1 only");
    check(std::string(banz::attn_softmax_elf()) == std::string(attn_softmax_kernel()) + ".o", "ELF name follows");
}

void check_no_live_literal_in(const std::filesystem::path& folder, const std::string& needle) {
    for (const auto& e : std::filesystem::directory_iterator(folder)) {
        const std::string ext = e.path().extension().string();
        if (ext != ".hpp" && ext != ".cpp" && ext != ".h") continue;
        std::istringstream lines(read_file(e.path()));
        std::string line;
        for (int n = 1; std::getline(lines, line); ++n) {
            check(!has(line, needle), "live softmax named outside the switch: " + e.path().filename().string() +
                                          ":" + std::to_string(n));
        }
    }
}

// Every string literal of the live name under tools/ or the core attention folder is a loader that does not follow
// the switch.
void check_no_live_literal(const std::filesystem::path& src) {
    const std::string needle = std::string("\"") + banz::kAttnSoftmaxLive;
    check_no_live_literal_in(src / "tools", needle);
    check_no_live_literal_in(src / "engine/include/banz/core/attention", needle);
}

void check_hooks(const std::filesystem::path& src) {
    const std::string tools = (src / "tools").string() + "/";
    check(has(read_file(src / "engine/include/banz/core/attention/mme_attn.hpp"),
              "banz::attn_softmax_kernel(), banz::attn_softmax_elf()"),
          "MME prompt attention loader asks the switch");
    check(has(read_file(src / "engine/include/banz/core/session/direct_start.hpp"), "load(banz::attn_softmax_kernel(), kbank.mme_dsa_softmax_bf16"),
          "session kernel bank asks the switch");
    check(has(read_file(tools + "banz_glm53_runner.cpp"), "{&k_mme_dsa_softmax,   banz::attn_softmax_elf()}"),
          "GLM kernel table of the shared prompt dispatch asks the switch");
    check(has(read_file(tools + "banz_unified_runner.cpp"), "idx_kernels.push_back(banz::attn_softmax_kernel())"),
          "unified layer plan asks the switch");
    const std::string quad = read_file(src / "kernels/src/banz_mme_dsa_softmax_quad_bf16.c");
    check(has(quad, "#define DSA_SM_QUAD 1"), "quad kernel source builds the live file with DSA_SM_QUAD 1");
}

// With the switch on, a missing quad ELF stops the start with a reason naming the switch and the path.
void check_ready() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::current_path() / "attn_softmax4_ready_probe";
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::string err;
    check(banz::attn_softmax4_ready(dir.string(), nullptr, err) && err.empty(), "switch off: missing ELF is fine");
    check(!banz::attn_softmax4_ready(dir.string(), "1", err), "switch on: missing ELF stops the start");
    check(has(err, banz::kAttnSoftmaxEnv) && has(err, (dir / banz::kAttnSoftmaxQuad).string() + ".o"),
          "the reason names the switch and the missing path");
    std::ofstream(dir / (std::string(banz::kAttnSoftmaxQuad) + ".o")) << "elf";
    err.clear();
    check(banz::attn_softmax4_ready(dir.string(), "1", err) && err.empty(), "switch on: present ELF starts");
    fs::remove_all(dir);
}

// The start stops in setup_rank before any card work, and the session bank load of the softmax is required when
// the switch is on (a failed load disables the direct decode with the reason instead of skipping silently).
void check_start_hooks(const std::filesystem::path& src) {
    const std::string sess = read_file(src / "tools/banz_dsv41_session.hpp");
    const size_t setup = sess.find("inline bool setup_rank(Rank& r, std::string& err) {");
    const size_t ready = sess.find("if (!banz::attn_softmax4_ready(r.cfg->elfs, err)) return false;");
    check(setup != std::string::npos && ready != std::string::npos && ready > setup && ready < setup + 200,
          "setup_rank stops the start first when the quad ELF is missing");
    const std::string start = read_file(src / "engine/include/banz/core/session/direct_start.hpp");
    check(has(start, "const bool softmax = load(banz::attn_softmax_kernel(), kbank.mme_dsa_softmax_bf16, banz::attn_softmax4_on());"),
          "session bank load is required when the switch is on");
    check(has(start, "return M::load_slot_lists(by_name, kbank) && softmax;"),
          "a failed load of the softmax stops the direct decode");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_attn_softmax4 <source dir>\n");
        return 2;
    }
    check_values();
    check_no_live_literal(argv[1]);
    check_hooks(argv[1]);
    check_ready();
    check_start_hooks(argv[1]);
    std::printf("%s attn_softmax4 (%d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
