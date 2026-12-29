// CTest test_dsv41_sink_lean (banz/dsv41_sink_lean.hpp, BANZ_DSV41_SINK_LEAN): the lean sink build takes a bound
// mla_dsa_attn_decode_sink_bf16 launch only where the kernel's lean setup would (list mode 3 with a ring of W rows,
// D 512 shared KV, the normalized output, power-of-two page blocks, BF16 KV) and in the member box the card A/B proved;
// each lean field flipped keeps the full build, and a launch both builds refuse is refused. The switch moves the kernel
// image and nothing else, keeps every launch as bound while off and for other kernels, and refuses every sink launch
// without a lean image. The FP4 page build takes the same launch over FP4 pages, the BF16 build never does. Boot refuses
// a missing full build and a missing lean ELF, and registers nothing then;
// given a kernel folder it loads the folder's lean ELF (.text under 64 KiB, the full build's VLM mode). No card.
// Use: test_dsv41_sink_lean [kernel folder]
#include "banz/dsv41_sink_lean.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/step_executor.hpp"
#include "banz/tpc_elf.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

namespace gb = banz::binders;
namespace dw = banz::dsv41;

int g_checks = 0, g_failures = 0;

// `err` is read when the check fails, after `ok` has run (a message built in the call could hold an older error).
void check(bool ok, const std::string& what, const std::string* err = nullptr) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s%s\n", what.c_str(), err != nullptr ? err->c_str() : "");
}

constexpr uint32_t      kRows = 6u, kHeads = 16u, kWindow = 128u, kList = 640u;
const gb::KernelImage   kFullImage{0x5000000000ull, 0xF0110ull, false};
const dw::SinkLeanImage kLeanImage{0x5000100000ull, 0x1EA40ull, false};

// The decode step's sink launch bound by its op rule: 16 heads x 6 rows, list mode 3 (W 128 of 640 entries), the BF16
// pool {512, block, 1, 100}, the window ring {512, 128, 1, 4} and shared KV (dsv41_views.cpp provide_kv).
ge::TpcLaunchParams live_launch(uint32_t block = 64u) {
    ge::OpAttentionPayload ap;
    ap.num_q_heads_local = kHeads;
    ap.head_dim          = 512u;
    ap.mask_mode         = ge::AttentionMaskMode::DSASparse;
    ap.sparse_topk       = kList;
    ap.list_window       = kWindow;
    ge::LayerOpNode node;
    node.name    = "attn_mla_dsa_sparse";
    node.payload = ap;
    const auto      pool = gb::tensor_4d(0x1000000ull, ge::kTpcDtBf16, 512u, block, 1u, 100u);
    gb::TensorTable t;
    t.va("q", 1ull << 32).view("k_cache", pool).view("v_cache", pool)
        .view("block_tables", gb::tensor_2d(0x2000000ull, ge::kTpcDtInt32, 20u, kRows))
        .va("seq_meta", 2ull << 32).va("mask_or_indices", 3ull << 32).va("out", 4ull << 32)
        .va("out_lse", 5ull << 32).va("attn_sink", 6ull << 32).va("row_slots", 7ull << 32)
        .view("win_cache", gb::tensor_4d(8ull << 32, ge::kTpcDtBf16, 512u, kWindow, 1u, 4u))
        .i32("flags", 1 << 18);
    gb::OpBindInput in;
    in.node    = &node;
    in.kernel  = ge::kAttnDecodeSinkKernel;
    in.rows    = kRows;
    in.seqs    = kRows;
    in.tensors = &t;
    ge::TpcLaunchParams p;
    std::string         err;
    check(gb::bind_op(in, kFullImage, p, &err), "the decode sink launch binds: ", &err);
    return p;
}

// Position of `name` among the sink signature's tensors or SRFs (the generated layout); SIZE_MAX when absent.
size_t arg_at(const std::string& name, bool tensor) {
    const gb::KernelArgLayout* l = gb::LayoutRegistry::builtin().find(ge::kAttnDecodeSinkKernel);
    size_t                     at = 0u;
    for (size_t i = 0; l != nullptr && i < l->args.size(); ++i) {
        if ((l->args[i].type == gb::ArgType::Tensor) != tensor) continue;
        if (l->args[i].name == name) return at;
        ++at;
    }
    return SIZE_MAX;
}

ge::BlockTpcTensor& tensor(ge::TpcLaunchParams& p, const std::string& name) { return p.tensors.at(arg_at(name, true)); }
uint32_t&           srf(ge::TpcLaunchParams& p, const std::string& name) { return p.srfs.at(arg_at(name, false)); }

using Mutate = std::function<void(ge::TpcLaunchParams&)>;

struct FieldCase {
    const char* what;
    Mutate      change;
    const char* why;  // a part of the verdict's reason
};

dw::SinkVerdict verdict_after(const Mutate& change) {
    ge::TpcLaunchParams p = live_launch();
    change(p);
    return dw::sink_lean_verdict(p);
}

void expect_fit(const std::vector<FieldCase>& cases, dw::SinkFit want, const char* outcome) {
    for (const FieldCase& c : cases) {
        const dw::SinkVerdict v = verdict_after(c.change);
        check(v.fit == want && v.why.find(c.why) != std::string::npos,
              std::string(c.what) + " " + outcome + " (why: '" + v.why + "', want '" + c.why + "')");
    }
}

void check_layouts() {
    const gb::KernelArgLayout* full = gb::LayoutRegistry::builtin().find(ge::kAttnDecodeSinkKernel);
    const gb::KernelArgLayout* lean = gb::LayoutRegistry::builtin().find(ge::kAttnDecodeSinkLeanKernel);
    bool same = full != nullptr && lean != nullptr && full->args.size() == lean->args.size();
    for (size_t i = 0; same && i < full->args.size(); ++i) {
        same = full->args[i].name == lean->args[i].name && full->args[i].type == lean->args[i].type;
    }
    check(same && full->tensor_count() == 11u && full->scalar_count() == 8u,
          "the lean build's generated layout is the full sink signature (11 tensors, 8 SRFs)");
    check(dw::sink_lean_verdict(ge::TpcLaunchParams{}).why.find("lacks") == std::string::npos,
          "the verdict finds every field it reads in the sink layout");
}

void check_live_fits() {
    for (const uint32_t block : {64u, 128u}) {
        const ge::TpcLaunchParams p = live_launch(block);
        const dw::SinkVerdict     v = dw::sink_lean_verdict(p);
        check(p.grid_size[0] == kHeads && p.grid_size[1] == kRows && p.box_size[0] == 4u && p.box_size[1] == 1u,
              "the decode launch is 16 heads x 6 rows in members of 4 heads and 1 row");
        check(v.fit == dw::SinkFit::Lean, "page block " + std::to_string(block) + " fits the lean build: " + v.why);
    }
    const dw::SinkVerdict w = verdict_after([](ge::TpcLaunchParams& p) {
        tensor(p, "mask_or_indices").dim_0_size = kWindow;
    });
    check(w.fit == dw::SinkFit::Lean, "a window layer's 128 entry list fits: " + w.why);
}

// The live launch over FP4 pages of `block` rows: U8 lines of 256, rows + rows / 8 of them.
ge::TpcLaunchParams fp4_launch(uint32_t block) {
    ge::TpcLaunchParams p = live_launch(block);
    for (const char* name : {"k_cache", "v_cache"}) {
        ge::BlockTpcTensor& pages = tensor(p, name);
        pages.tensor_config       = (pages.tensor_config & ~0xFu) | static_cast<uint32_t>(ge::kTpcDtUint8);
        pages.dim_0_size          = 256u;
        pages.dim_1_size          = block + block / 8u;
    }
    return p;
}

void check_fp4_pages() {
    for (const uint32_t block : {64u, 128u}) {
        const dw::SinkVerdict v = dw::sink_lean_verdict(fp4_launch(block), true);
        check(v.fit == dw::SinkFit::Lean, "FP4 pages of " + std::to_string(block) + " rows fit the FP4 lean build: " + v.why);
        check(dw::sink_lean_verdict(fp4_launch(block), false).fit != dw::SinkFit::Lean,
              "the BF16 lean build never takes FP4 pages of " + std::to_string(block) + " rows");
    }
    check(dw::sink_lean_verdict(live_launch(), true).fit == dw::SinkFit::Lean,
          "the FP4 lean build takes the BF16 pool view of a layer that lists no stored row");
    ge::TpcLaunchParams odd            = fp4_launch(64u);
    tensor(odd, "k_cache").dim_1_size  = 70u;
    check(dw::sink_lean_verdict(odd, true).fit != dw::SinkFit::Lean, "70 lines are no FP4 page");
    ge::TpcLaunchParams ring           = fp4_launch(64u);
    tensor(ring, "win_cache").tensor_config = tensor(ring, "k_cache").tensor_config;
    check(dw::sink_lean_verdict(ring, true).fit != dw::SinkFit::Lean, "the window ring stays BF16");
}

void check_lean_fields_keep_full() {
    expect_fit({{"mask_mode 1", [](ge::TpcLaunchParams& p) { srf(p, "mask_mode") = 1u; }, "mask_mode 1"},
                {"sliding_window 0", [](ge::TpcLaunchParams& p) { srf(p, "sliding_window") = 0u; }, "list window"},
                {"d_qk 576", [](ge::TpcLaunchParams& p) {
                     tensor(p, "q").dim_0_size         = 576u;
                     tensor(p, "win_cache").dim_0_size = 576u;
                 }, "not 512"},
                {"d_v 448", [](ge::TpcLaunchParams& p) { tensor(p, "v_cache").dim_0_size = 448u; }, "not 512"},
                {"no shared KV flag", [](ge::TpcLaunchParams& p) { srf(p, "flags") = 0u; }, "shared KV"},
                {"emit_unnormalized", [](ge::TpcLaunchParams& p) { srf(p, "emit_unnormalized") = 1u; }, "emit_unnorm"},
                {"page block 96", [](ge::TpcLaunchParams& p) { tensor(p, "k_cache").dim_1_size = 96u; }, "block 96"},
                {"ring of 160 rows", [](ge::TpcLaunchParams& p) { tensor(p, "win_cache").dim_1_size = 160u; },
                 "ring rows 160"},
                {"FP4 pages", [](ge::TpcLaunchParams& p) {
                     ge::BlockTpcTensor& k = tensor(p, "k_cache");
                     k.tensor_config       = (k.tensor_config & ~0xFu) | static_cast<uint32_t>(ge::kTpcDtUint8);
                 }, "page format"},
                {"8 heads a member", [](ge::TpcLaunchParams& p) { p.box_size[0] = 8u; }, "box 8 x 1"},
                {"2 rows a member", [](ge::TpcLaunchParams& p) { p.box_size[1] = 2u; }, "box 4 x 2"}},
               dw::SinkFit::Full, "keeps the full build");
}

void check_refusals() {
    expect_fit({{"attn_sink of 8 heads", [](ge::TpcLaunchParams& p) { tensor(p, "attn_sink").dim_0_size = 8u; },
                 "8 heads of 16"},
                {"the softcap flag", [](ge::TpcLaunchParams& p) { srf(p, "flags") |= 1u << 17; }, "softcap"},
                {"mask_mode 2", [](ge::TpcLaunchParams& p) { srf(p, "mask_mode") = 2u; }, "mask_mode 2"},
                {"d_qk 0", [](ge::TpcLaunchParams& p) { tensor(p, "q").dim_0_size = 0u; }, "head widths"},
                {"d_v 576", [](ge::TpcLaunchParams& p) { tensor(p, "v_cache").dim_0_size = 576u; }, "head widths"},
                {"no pages", [](ge::TpcLaunchParams& p) { tensor(p, "k_cache").dim_3_size = 0u; }, "empty KV"},
                {"no table", [](ge::TpcLaunchParams& p) { tensor(p, "block_tables").dim_0_size = 0u; }, "empty KV"},
                {"ring of 64 rows", [](ge::TpcLaunchParams& p) { tensor(p, "win_cache").dim_1_size = 64u; },
                 "window split"},
                {"no chat slot", [](ge::TpcLaunchParams& p) { tensor(p, "win_cache").dim_3_size = 0u; },
                 "window split"},
                {"row_slots of 3", [](ge::TpcLaunchParams& p) { tensor(p, "row_slots").dim_0_size = 3u; },
                 "window split"},
                {"10 tensors", [](ge::TpcLaunchParams& p) { p.tensors.pop_back(); }, "10 tensors and 8 SRFs"}},
               dw::SinkFit::Refused, "is refused by both builds");
}

banz::OpDispatchRecord record_of(const std::string& kernel) {
    banz::OpDispatchRecord rec{};
    rec.op_name         = "attn_mla_dsa_sparse/" + kernel;
    rec.layer_idx       = 3;
    rec.tpc_kernel_name = kernel;
    return rec;
}

bool same_launch(const ge::TpcLaunchParams& a, const ge::TpcLaunchParams& b) {
    return gb::packed_blob(a) == gb::packed_blob(b) && a.code_hash == b.code_hash;
}

void check_switch_moves_image_only() {
    const banz::OpDispatchRecord sink = record_of(ge::kAttnDecodeSinkKernel);
    const ge::TpcLaunchParams    live = live_launch();
    const dw::SinkLeanSwitch     on(kLeanImage);
    std::string                  err;
    ge::TpcLaunchParams          p = live;
    check(dw::SinkLeanSwitch().apply(sink, p, &err) && same_launch(p, live), "off: the launch stays as bound");
    ge::TpcLaunchParams want = live;
    want.kernel_text_hbm_va  = kLeanImage.text_va;
    want.code_hash           = kLeanImage.code_hash;
    want.small_vlm           = kLeanImage.small_vlm;
    check(on.apply(sink, p, &err) && same_launch(p, want), "on: a fitting launch takes the lean image only: ", &err);
    p = live;
    check(on.apply(record_of(std::string(ge::kAttnDecodeSinkKernel) + ".o"), p, &err) && same_launch(p, want),
          "a record naming the ELF file is the sink kernel too: ", &err);
    p             = live;
    p.box_size[0] = 8u;
    const ge::TpcLaunchParams unproven = p;
    check(on.apply(sink, p, &err) && same_launch(p, unproven), "on: an unproven box keeps the full build: ", &err);
    p = live;
    check(on.apply(record_of(ge::kAttnDecodeKernel), p, &err) && same_launch(p, live), "on: other kernels as bound");
}

void check_switch_refuses() {
    const banz::OpDispatchRecord sink = record_of(ge::kAttnDecodeSinkKernel);
    const ge::TpcLaunchParams    live = live_launch();
    std::string                  err;
    ge::TpcLaunchParams          p = live;
    tensor(p, "attn_sink").dim_0_size = 8u;
    const bool stopped = !dw::SinkLeanSwitch(kLeanImage).apply(sink, p, &err);
    check(stopped && err.find("refuses this launch") != std::string::npos &&
              err.find(sink.op_name) != std::string::npos && err.find("layer 3") != std::string::npos,
          "on: a launch both builds refuse is stopped on the host, naming the op and layer: ", &err);
    const dw::SinkLeanSwitch no_image{dw::SinkLeanImage{}};
    p = live;
    err.clear();
    check(!no_image.apply(sink, p, &err) && err.find("not on the card") != std::string::npos,
          "on without a lean image: a sink launch is refused, never run on the full build silently: ", &err);
    check(no_image.apply(record_of(ge::kAttnDecodeKernel), p, &err), "on without a lean image: other kernels pass");
}

ge::TpcKernelImage fake_image(const char* name, uint8_t fill) {
    ge::TpcKernelImage img{};
    img.name     = name;
    img.raw_size = 256u;
    img.text_bytes.assign(256u, fill);
    return img;
}

void check_switch_from_registry() {
    const banz::OpDispatchRecord sink = record_of(ge::kAttnDecodeSinkKernel);
    ge::TpcKernelRegistry        reg;
    std::string                  err;
    check(!dw::SinkLeanSwitch::from(reg, false).active(), "not requested: off");
    ge::TpcLaunchParams p = live_launch();
    check(dw::SinkLeanSwitch::from(reg, true).active() && !dw::SinkLeanSwitch::from(reg, true).apply(sink, p, &err),
          "requested without a lean slot: on, and every sink launch refused: ", &err);
    check(reg.register_image(fake_image(ge::kAttnDecodeSinkLeanKernel, 0x91u), 0x1000ull, &err),
          "the lean build registers by image (an image-only slot) at the load placeholder: ", &err);
    err.clear();
    const bool placeholder_refused = !dw::SinkLeanSwitch::from(reg, true).apply(sink, p, &err);
    check(placeholder_refused && err.find("not on the card") != std::string::npos,
          "a lean slot still at the load placeholder (never uploaded) refuses every sink launch: ", &err);
    check(reg.register_image(fake_image(ge::kAttnDecodeSinkLeanKernel, 0x91u), 0x5000200000ull, &err),
          "the upload moves the slot to its arena address: ", &err);
    const ge::TpcKernelSlot* slot = reg.find(ge::kAttnDecodeSinkLeanKernel);
    if (slot == nullptr) return check(false, "the lean slot is in the registry");
    check(dw::SinkLeanSwitch::from(reg, true).apply(sink, p, &err) && p.kernel_text_hbm_va == slot->hbm_va &&
              p.code_hash == slot->code_hash,
          "requested with the slot: the launch takes the slot's address and code hash: ", &err);
    check(!dw::SinkLeanSwitch::from(reg, false).active() && dw::SinkLeanSwitch::from(reg, false).bind_key() == 0u &&
              dw::SinkLeanSwitch::from(reg, true).bind_key() == slot->hbm_va + 1u,
          "a loaded slot without the request stays off; the bind key follows the switch");
}

// With the FP4 lean build in the registry the switch takes it, and moves FP4 page launches to it.
void check_switch_takes_fp4_build() {
    const banz::OpDispatchRecord sink = record_of(ge::kAttnDecodeSinkKernel);
    ge::TpcKernelRegistry        reg;
    std::string                  err;
    check(reg.register_image(fake_image(ge::kAttnDecodeSinkLeanFp4Kernel, 0x92u), 0x5000300000ull, &err),
          "the FP4 lean build registers by image: ", &err);
    const dw::SinkLeanSwitch sw = dw::SinkLeanSwitch::from(reg, true);
    for (ge::TpcLaunchParams p : {fp4_launch(64u), fp4_launch(128u), live_launch()}) {
        check(sw.apply(sink, p, &err) && p.kernel_text_hbm_va == 0x5000300000ull,
              "the FP4 build's switch moves the launch to its image: ", &err);
    }
    // The drafter's graphs copy the backbone's registry, but their stored rows stay BF16: never the FP4 build.
    ge::TpcLaunchParams p = live_launch();
    err.clear();
    check(!dw::SinkLeanSwitch::from(reg, true, true).apply(sink, p, &err) && err.find("not on the card") != std::string::npos,
          "BF16 rows without the BF16 lean build: refused, not run on the FP4 build: ", &err);
    check(reg.register_image(fake_image(ge::kAttnDecodeSinkLeanKernel, 0x91u), 0x5000200000ull, &err),
          "the BF16 lean build beside it: ", &err);
    const dw::SinkLeanSwitch bf16 = dw::SinkLeanSwitch::from(reg, true, true);
    check(bf16.apply(sink, p, &err) && p.kernel_text_hbm_va == 0x5000200000ull, "BF16 rows take the BF16 lean build: ", &err);
    p = fp4_launch(64u);
    check(bf16.apply(sink, p, &err) && p.kernel_text_hbm_va == kFullImage.text_va,
          "and leave a launch over FP4 pages on the full build: ", &err);
}

void check_boot_refusals() {
    ge::TpcKernelRegistry reg;
    std::string           err;
    check(!dw::load_sink_lean_kernel("/nonexistent", reg, false, &err) && err.find("no full sink") != std::string::npos,
          "without the full build loaded the lean build is refused: ", &err);
    check(reg.register_image(fake_image(ge::kAttnDecodeSinkKernel, 0x90u), 0x1000ull, &err), "a full build: ", &err);
    check(!dw::load_sink_lean_kernel("/nonexistent", reg, false, &err) && err.find("is missing") != std::string::npos,
          "a folder without the lean ELF refuses the boot: ", &err);
    check(!dw::load_sink_lean_kernel("/nonexistent", reg, true, &err) &&
              err.find(ge::kAttnDecodeSinkLeanFp4Kernel) != std::string::npos,
          "with FP4 KV the boot asks for the FP4 lean ELF: ", &err);
    for (const char* name : {ge::kAttnDecodeSinkLeanKernel, ge::kAttnDecodeSinkLeanFp4Kernel}) {
        const ge::TpcKernelSlot* slot = reg.find(name);
        check(slot == nullptr || !slot->loaded, "a refused boot registers no lean slot");
    }
}

void check_folder_elf(const std::string& dir, bool fp4) {
    if (dir.empty()) {
        std::printf("note: no kernel folder given; the folder's lean ELF is not loaded\n");
        return;
    }
    ge::TpcKernelRegistry reg;
    std::string           err;
    const std::string build = fp4 ? "mla_dsa_attn_decode_sink_fp4" : ge::kAttnDecodeSinkKernel;
    const auto        full  = ge::load_tpc_elf_text(dir + "/" + build + ".o", ge::kAttnDecodeSinkKernel,
                                                    /*reject_rodata=*/true);
    check(full.has_value() && reg.register_image(*full, 0x1000ull, &err), "the folder's full sink build loads: ", &err);
    if (fp4) {  // the BF16 full build in the drafter's slot, as load_fp4_kv_kernels leaves it
        const auto mtp = ge::load_tpc_elf_text(dir + "/" + ge::kAttnDecodeSinkKernel + ".o",
                                               ge::kAttnDecodeSinkBf16MtpKernel, /*reject_rodata=*/true);
        check(mtp.has_value() && reg.register_image(*mtp, 0x1000ull, &err), "the drafter's full build loads: ", &err);
    }
    check(dw::load_sink_lean_kernel(dir, reg, fp4, &err), "the folder's lean build loads: ", &err);
    const ge::TpcKernelSlot* lean = reg.find(dw::sink_lean_kernel(fp4));
    const bool ok = full.has_value() && lean != nullptr && lean->loaded && lean->raw_text_bytes < ge::kTpcMaxTextBytes &&
                    lean->raw_text_bytes < full->raw_size && lean->image.small_vlm == full->small_vlm;
    check(ok, "the lean .text is under 64 KiB and the full build's, in the full build's VLM mode");
    if (ok) std::printf("lean .text %u B, full .text %u B\n", lean->raw_text_bytes, full->raw_size);
}

}  // namespace

int main(int argc, char** argv) {
    check_layouts();
    check_live_fits();
    check_fp4_pages();
    check_lean_fields_keep_full();
    check_refusals();
    check_switch_moves_image_only();
    check_switch_refuses();
    check_switch_from_registry();
    check_switch_takes_fp4_build();
    check_boot_refusals();
    for (const bool fp4 : {false, true}) check_folder_elf(argc > 1 ? argv[1] : "", fp4);
    std::printf("test_dsv41_sink_lean: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
