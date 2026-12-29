// Prompt launch capture: the hashes see every field that picks a prompt launch, ignore the ones that
// do not, keep call order, and the note macro is a no-op unless BANZ_QWEN4_PROMPT_CAPTURE is defined.
#include "../parts/qwen4/prompt_capture.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace pc = banz::parts::qwen4;

int g_bad = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_bad;
    std::printf("FAIL %s\n", what);
}

struct FakeMmeOp { uint32_t m_pad, k, n; uint64_t a, b, c; };

enum class FakePoly : uint8_t { Deg3, Deg5 };

struct FakeFlashArgs {
    void* card = nullptr;
    const void* primary_cache = nullptr;
    uint64_t flash_kernel_va = 0x1000ULL;
    bool enabled = true, prefer_fp8 = false;
    FakePoly exp2_poly = FakePoly::Deg5;
    uint64_t sm1p_kernel_va = 0ULL;
    bool single_pass_softmax = false, use_resident_template = false;
    uint32_t resident_max_template_tiles = 32u;
    bool resident_double_buffer = true, int4_kv_swizzled = true, kv_is_bf16_linear = false;
    bool kv_is_pure3bit = false, kv_is_paged = false;
    uint32_t block_tokens = 128u, num_blocks = 4u, max_blocks = 8u;
    uint64_t block_table_va = 0x2000ULL;
    bool use_fwht = false, use_qo_fwht = false;
    uint32_t qsa_slot = 0u, h_q = 16u, h_kv = 2u, t_q = 512u, q_offset = 0u, t_kv = 512u, chunk_q = 4096u;
    uint64_t q_bf16_va = 0x3000ULL, k_va = 0x4000ULL, k_scales_va = 0x5000ULL, v_va = 0x6000ULL;
    uint64_t v_scales_va = 0x7000ULL, out_bf16_va = 0x8000ULL, sram_base = 0x9000ULL, sram_budget = 0x100000ULL;
    uint64_t sram_total_end = 0ULL, pinned_base = 0ULL, pinned_bytes = 0ULL;
    double timeout_ms = 15000.0;
};

void test_mme_ops() {
    const FakeMmeOp x{512u, 4096u, 1024u, 0x10ULL, 0x20ULL, 0x30ULL};
    const FakeMmeOp y{512u, 4096u, 1024u, 0x10ULL, 0x20ULL, 0x38ULL};
    const auto per = [](const FakeMmeOp& op) { return pc::hash_prompt_mme_op(op); };
    check(pc::hash_prompt_mme_op(x) == pc::hash_prompt_mme_op(x), "mme op hash is deterministic");
    check(pc::hash_prompt_mme_op(x) != pc::hash_prompt_mme_op(y), "mme op hash sees the output VA");
    const std::vector<FakeMmeOp> xy{x, y}, yx{y, x}, xx{x};
    check(pc::hash_prompt_ops(xy, per) != pc::hash_prompt_ops(yx, per), "group hash keeps op order");
    check(pc::hash_prompt_ops(xy, per) != pc::hash_prompt_ops(xx, per), "group hash sees op count");
}

void test_flash_args() {
    const FakeFlashArgs base{};
    const uint64_t h0 = pc::hash_prompt_flash_args(base);
    FakeFlashArgs same = base;
    int card_token = 0;
    same.card = &card_token;
    same.primary_cache = &card_token;
    same.timeout_ms = 1.0;
    check(pc::hash_prompt_flash_args(same) == h0, "flash hash ignores card, cache pointer and timeout");
    FakeFlashArgs t = base;
    t.t_q = 4096u;
    check(pc::hash_prompt_flash_args(t) != h0, "flash hash sees t_q");
    FakeFlashArgs q = base;
    q.q_offset = 512u;
    check(pc::hash_prompt_flash_args(q) != h0, "flash hash sees q_offset");
    FakeFlashArgs p = base;
    p.exp2_poly = FakePoly::Deg3;
    check(pc::hash_prompt_flash_args(p) != h0, "flash hash sees exp2_poly");
    FakeFlashArgs e = base;
    e.pinned_bytes = 64u;
    check(pc::hash_prompt_flash_args(e) != h0, "flash hash sees the last field");
}

void test_recorder() {
    pc::PromptCapture a, b;
    a.add(pc::PromptRoutine::TpcGroup, "pf_tpc_grp", 1u);
    a.add(pc::PromptRoutine::MmeGroup, nullptr, 2u);
    b.add(pc::PromptRoutine::MmeGroup, nullptr, 2u);
    b.add(pc::PromptRoutine::TpcGroup, "pf_tpc_grp", 1u);
    check(a.rows().size() == 2u && a.rows()[1].tag.empty(), "rows kept in call order, null tag is empty");
    check(a.digest() != b.digest(), "digest keeps call order");
    pc::PromptCapture c;
    c.add(pc::PromptRoutine::TpcGroup, "other", 1u);
    c.add(pc::PromptRoutine::MmeGroup, nullptr, 2u);
    check(a.digest() != c.digest(), "digest sees the tag");
    a.clear();
    check(a.rows().empty() && a.digest() == pc::PromptCapture{}.digest(), "clear empties the rows");
}

void test_sink() {
    std::FILE* f = std::tmpfile();
    check(f != nullptr, "tmpfile for the sink");
    if (f == nullptr) return;
    pc::PromptCapture s(f);
    s.add(pc::PromptRoutine::Flash, "pf_flash", 0xabcULL);
    std::rewind(f);
    char line[128] = {};
    const bool got = std::fgets(line, sizeof(line), f) != nullptr;
    std::fclose(f);
    check(got && std::string(line) == "[PROMPT-CAPTURE] 0 flash pf_flash 0000000000000abc\n", "sink line format");
}

void test_macro_off() {
#ifdef BANZ_QWEN4_PROMPT_CAPTURE
    check(false, "this test is built without BANZ_QWEN4_PROMPT_CAPTURE");
#else
    int evaluated = 0;
    BANZ_QWEN4_PROMPT_NOTE(pc::PromptRoutine::Flash, "pf_flash", static_cast<uint64_t>(++evaluated));
    check(evaluated == 0, "note macro off does not evaluate its arguments");
    check(pc::prompt_capture_global().rows().empty(), "note macro off records nothing");
#endif
}

}  // namespace

int main() {
    test_mme_ops();
    test_flash_args();
    test_recorder();
    test_sink();
    test_macro_off();
    std::printf("prompt capture: %d failed\n", g_bad);
    return g_bad ? 1 : 0;
}
