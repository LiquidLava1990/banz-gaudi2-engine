// CPU-only test of BANZ_TPC_VARIANTS (banz/tpc_variants.hpp): parsing and its refusals (syntax, a kernel named twice, a
// variant equal to its kernel, a variant without a layout or with other arguments), the file a load reads, and the env
// route through the one ELF loader every kernel load takes (run as `env on|bad|unset <folder>` with the variable set by
// CTest, one process a value, since it is read once a process): with the switch a load of the kernel's file and the
// kernel registry's reload both take the variant's .text under the kernel's name, a missing variant file refuses the
// load instead of falling back, a bad switch refuses every load, and without it every load reads its own file. Every
// load of a text of 64 KiB or more (ge::kTpcMaxTextBytes) is refused with name and size, a variant's too; a switch
// whose kernel variant is not loaded, or a variant loaded without its switch, is named (ge::switch_variant_note).
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/tpc_elf.hpp"
#include "banz/tpc_variants.hpp"
#include "synthetic_tpc_elf.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

constexpr const char* kNorm   = "banz_dsv4_hc_norm_q32_bf16";
constexpr const char* kNormV2 = "banz_dsv4_hc_norm_q32_bf16_v2";
constexpr const char* kPost   = "mhc_ms_post_bf16";
const std::vector<uint8_t> kNormText{0x01u, 0x02u, 0x03u, 0x04u};
const std::vector<uint8_t> kV2Text{0x09u, 0x08u, 0x07u, 0x06u};
const std::vector<uint8_t> kPostText{0x05u, 0x05u, 0x05u, 0x05u};

ge::TpcVariantTable parsed(const std::string& text) {
    return ge::parse_tpc_variants(text, banz::binders::LayoutRegistry::builtin());
}

bool refused(const std::string& text, const std::string& why) {
    const ge::TpcVariantTable t = parsed(text);
    if (t.error.empty()) return false;
    if (t.error.find(why) == std::string::npos) {
        std::fprintf(stderr, "[INFO] '%s' refused with '%s', expected '%s'\n", text.c_str(), t.error.c_str(),
                     why.c_str());
        return false;
    }
    return t.rows.empty();
}

void test_parse() {
    REQUIRE(parsed("").rows.empty() && parsed("").error.empty());
    const ge::TpcVariantTable four = parsed(
        "banz_dsv4_hc_norm_q32_bf16:banz_dsv4_hc_norm_q32_bf16_v2,banz_dsv4_bf16_to_f8_row:banz_dsv4_bf16_to_f8_row_v2,"
        "mhc_ms_post_bf16:mhc_ms_post_bf16_v2,banz_moe_mme_ops_bf16:banz_moe_mme_ops_bf16_v2");
    REQUIRE(four.error.empty() && four.rows.size() == 4u);
    REQUIRE(four.rows[0].kernel == kNorm && four.rows[0].variant == kNormV2);
    // The 6 row expert loop with the vector code read (kernels/tests/join6_ccv): a CMake variant of join6, its layout
    // generated from the banz_decode_variant line.
    const ge::TpcVariantTable join6 = parsed("banz_dsv4_ep4_join6_f8:banz_dsv4_ep4_join6_ccv_f8");
    REQUIRE(join6.error.empty() && join6.rows.size() == 1u && join6.rows[0].variant == "banz_dsv4_ep4_join6_ccv_f8");
    // The key list emit with the short entry path (kernels/tests/key_list_squeeze): its own layout row, the live one's args.
    const ge::TpcVariantTable emit = parsed("banz_dsv41_idx_emit_i32:banz_key_list_emit_i32");
    REQUIRE(emit.error.empty() && emit.rows.size() == 1u && emit.rows[0].variant == "banz_key_list_emit_i32");
    // The same list 64 slots a pass (same check), loaded by its own switch or here: the live one's args too.
    const ge::TpcVariantTable squeeze = parsed("banz_dsv41_idx_emit_i32:banz_key_list_squeeze_i32");
    REQUIRE(squeeze.error.empty() && squeeze.rows.size() == 1u);
    // The key score reduce with head groups in flight (kernels/tests/key_score_reduce): its own layout row, the live args.
    const ge::TpcVariantTable red = parsed("banz_dsv41_idx_mme_reduce_bf16:banz_key_score_reduce_bf16");
    REQUIRE(red.error.empty() && red.rows.size() == 1u && red.rows[0].variant == "banz_key_score_reduce_bf16");
    // The key score with slots on the lanes (kernels/tests/key_score_exact): its own layout row, the live args.
    const ge::TpcVariantTable exact = parsed("banz_dsv41_idx_score_bf16:banz_key_score_exact_bf16");
    REQUIRE(exact.error.empty() && exact.rows.size() == 1u && exact.rows[0].variant == "banz_key_score_exact_bf16");
    // The router with four rows, the shared expert's act with two chunks and the expert combine with four chunks in
    // flight (kernels/tests/rows_abreast): CMake variants, their layouts generated from the banz_decode_variant lines.
    const ge::TpcVariantTable rows =
        parsed("banz_dsv4_router_f32:banz_route_rows4_f32,banz_dsv4_shared_mid_f8:banz_shared_act_pair_f8,"
               "banz_dsv4_moe_combine_f32:banz_moe_combine_rx4_f32");
    REQUIRE(rows.error.empty() && rows.rows.size() == 3u && rows.rows[0].variant == "banz_route_rows4_f32");
    REQUIRE(refused(kNorm, "<kernel>:<variant>"));
    REQUIRE(refused(std::string(kNorm) + ":", "<kernel>:<variant>"));
    REQUIRE(refused(std::string(kNorm) + ":" + kNormV2 + ",", "<kernel>:<variant>"));
    REQUIRE(refused(std::string(kNorm) + ":" + kNormV2 + "," + kNorm + ":" + kNormV2, "twice"));
    REQUIRE(refused(std::string(kNorm) + ":" + kNorm, "itself"));
    REQUIRE(refused(std::string(kNorm) + ":mhc_ms_post_bf16_v2", "arguments"));
    REQUIRE(refused(std::string(kNorm) + ":no_such_kernel", "no argument layout"));
    REQUIRE(refused("no_such_kernel:" + std::string(kNormV2), "no argument layout"));
    std::printf("[PASS] parse and refusals\n");
}

void test_path() {
    const ge::TpcVariantTable t = parsed(std::string(kNorm) + ":" + kNormV2);
    REQUIRE(ge::tpc_variant_path("/k/" + std::string(kNorm) + ".o", t) == "/k/" + std::string(kNormV2) + ".o");
    REQUIRE(ge::tpc_variant_path(std::string(kNorm) + ".o", t) == std::string(kNormV2) + ".o");
    REQUIRE(ge::tpc_variant_path("/k/" + std::string(kPost) + ".o", t) == "/k/" + std::string(kPost) + ".o");
    REQUIRE(ge::tpc_variant_path("/k/" + std::string(kNormV2) + ".o", t) == "/k/" + std::string(kNormV2) + ".o");
    REQUIRE(ge::tpc_variant_path("/k/" + std::string(kNorm) + ".o", ge::TpcVariantTable{}) ==
            "/k/" + std::string(kNorm) + ".o");
    std::printf("[PASS] variant paths\n");
}

void write_elf(const std::filesystem::path& p, const std::vector<uint8_t>& text) {
    const std::vector<uint8_t> bytes = banz_test::make_synthetic_tpc_elf64(text, /*small_vlm=*/false);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(ofs.good());
}

bool text_is(const std::optional<ge::TpcKernelImage>& img, const std::vector<uint8_t>& want) {
    return img.has_value() && img->raw_size == want.size() && img->text_bytes.size() >= want.size() &&
           std::equal(want.begin(), want.end(), img->text_bytes.begin());
}

// A text of n bytes (a TPC text over the code limit must be refused at load, variant or not).
std::vector<uint8_t> text_of(size_t n) { return std::vector<uint8_t>(n, 0x11u); }

std::optional<ge::TpcKernelImage> load(const std::filesystem::path& dir, const char* name) {
    return ge::load_tpc_elf_text((dir / (std::string(name) + ".o")).string(), name);
}

void env_on(const std::filesystem::path& dir) {
    const std::optional<ge::TpcKernelImage> norm = load(dir, kNorm);
    REQUIRE(text_is(norm, kV2Text) && norm->name == kNorm);
    REQUIRE(text_is(load(dir, kPost), kPostText));
    ge::TpcKernelRegistry reg;
    std::string           err;
    REQUIRE(reg.reload_from_dir(dir.string(), {kNorm}, 0x1000ull, nullptr, &err, nullptr));
    const ge::TpcKernelSlot* slot = reg.find(kNorm);
    REQUIRE(slot != nullptr && slot->loaded && slot->raw_text_bytes == kV2Text.size());
    REQUIRE(std::equal(kV2Text.begin(), kV2Text.end(), slot->image.text_bytes.begin()));
    write_elf(dir / (std::string(kNormV2) + ".o"), text_of(65536u));
    REQUIRE(!load(dir, kNorm).has_value() && text_is(load(dir, kPost), kPostText));
    std::filesystem::remove(dir / (std::string(kNormV2) + ".o"));
    REQUIRE(!load(dir, kNorm).has_value());
    std::printf("[PASS] env on: the kernel's loads take the variant, a variant over the limit or missing refuses\n");
}

void test_text_limit() {
    REQUIRE(ge::kTpcMaxTextBytes == 65536u);
    REQUIRE(ge::tpc_text_size_refusal("banz_dsv4_hc_norm_q32_bf16_v2", 65280u).empty());
    const std::string why = ge::tpc_text_size_refusal("banz_moe_mme_ops_bf16_v2", 75104u);
    REQUIRE(why.find("banz_moe_mme_ops_bf16_v2") != std::string::npos && why.find("75104") != std::string::npos &&
            why.find("65536") != std::string::npos);
    REQUIRE(!ge::tpc_text_size_refusal("mhc_ms_post_bf16_v2", 65536u).empty());
    const std::filesystem::path dir = std::filesystem::current_path() / "tpc_text_limit_probe";
    std::error_code             ec;
    std::filesystem::create_directories(dir, ec);
    write_elf(dir / "fits.o", text_of(65280u));
    write_elf(dir / "at_limit.o", text_of(65536u));
    write_elf(dir / "over.o", text_of(75104u));
    REQUIRE(text_is(load(dir, "fits"), text_of(65280u)));
    REQUIRE(!load(dir, "at_limit").has_value() && !load(dir, "over").has_value());
    std::filesystem::remove_all(dir, ec);
    std::printf("[PASS] text limit: every load of a text of 64 KiB or more is refused with name and size\n");
}

void test_switch_note() {
    const ge::TpcVariantTable rope = parsed("rope_tail_bf16:rope_tail_bf16_v2");
    const ge::TpcVariantTable none = parsed("");
    const auto note = [](bool on, const ge::TpcVariantTable& t) {
        return ge::switch_variant_note("BANZ_ROPE_TAIL_SKIP_PREFIX", on, "rope_tail_bf16", "rope_tail_bf16_v2", t);
    };
    REQUIRE(note(true, rope).empty() && note(false, none).empty());
    REQUIRE(note(true, none).find("BANZ_ROPE_TAIL_SKIP_PREFIX=1 has no effect") != std::string::npos);
    REQUIRE(note(false, rope).find("rope_tail_bf16_v2") != std::string::npos &&
            note(false, rope).find("BANZ_ROPE_TAIL_SKIP_PREFIX is not 1") != std::string::npos);
    std::printf("[PASS] switch and variant mismatch named\n");
}

void test_block_grid_variants() {
    const ge::TpcVariantTable t = parsed("fp8_fake_quant_b32_bf16:fp8_fake_quant_b32_bf16_v2");
    REQUIRE(t.error.empty() && t.rows.size() == 1u && t.rows[0].variant == "fp8_fake_quant_b32_bf16_v2");
    const ge::TpcVariantTable n = parsed("banz_dsv4_hc_norm_q32_bf16:banz_hc_norm_grid_bf16");
    REQUIRE(n.error.empty() && n.rows.size() == 1u && n.rows[0].variant == "banz_hc_norm_grid_bf16");
    std::printf("[PASS] the block quant's and the norm's block grid variants take the same arguments\n");
}

void test_read_note() {
    const std::string note = ge::tpc_variant_read_note("/k/hc.o", "/k/hc_v2.o", 4096u);
    REQUIRE(note == "BANZ_TPC_VARIANTS: read /k/hc_v2.o for hc.o (4096 B of .text)");
    REQUIRE(ge::tpc_variant_read_note("/k/hc.o", "/k/hc.o", 4096u).empty());
    std::printf("[PASS] a variant read is named by the file read, a plain load says nothing\n");
}

void env_bad(const std::filesystem::path& dir) {
    REQUIRE(!ge::tpc_variants().error.empty());
    REQUIRE(!load(dir, kNorm).has_value() && !load(dir, kPost).has_value());
    std::printf("[PASS] env bad: every load refused\n");
}

void env_unset(const std::filesystem::path& dir) {
    REQUIRE(ge::tpc_variants().rows.empty() && ge::tpc_variants().error.empty());
    REQUIRE(text_is(load(dir, kNorm), kNormText) && text_is(load(dir, kPost), kPostText));
    std::printf("[PASS] env unset: every load reads its own file\n");
}

int run_env(const std::string& kind, const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    write_elf(dir / (std::string(kNorm) + ".o"), kNormText);
    write_elf(dir / (std::string(kNormV2) + ".o"), kV2Text);
    write_elf(dir / (std::string(kPost) + ".o"), kPostText);
    if (kind == "on") env_on(dir);
    else if (kind == "bad") env_bad(dir);
    else if (kind == "unset") env_unset(dir);
    else {
        std::fprintf(stderr, "[FAIL] env kind '%s' is not on, bad or unset\n", kind.c_str());
        return 2;
    }
    std::filesystem::remove_all(dir, ec);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "env") return run_env(argv[2], argv[3]);
    if (argc != 1) {
        std::fprintf(stderr, "usage: test_banz_tpc_variants [env on|bad|unset <scratch folder>]\n");
        return 2;
    }
    test_parse();
    test_path();
    test_text_limit();
    test_switch_note();
    test_block_grid_variants();
    test_read_note();
    std::printf("[PASS] test_banz_tpc_variants\n");
    return 0;
}
