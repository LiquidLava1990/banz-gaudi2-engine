// chain_record.hpp: the recorder writes each op's engine, wait, signal slot and the ranges it may touch in the form
// tools/chain_hazard_check.py reads, says which ranges the host does not know, and costs one bool when off. The hook
// point test reads compile_chain_stage1: every chain (temp sync, temp async, kept) passes there.
#include "banz/core/chain/chain_record.hpp"
#include "banz/native_mme_desc.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace cr = ge::chain_record;

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what);
}

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

ge::BlockTpcTensor tensor(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1) {
    return ge::make_tpc_tensor_2d(va, dt, d0, d1, false);
}

void test_tpc() {
    ge::ChainOpSpec op;
    op.engine_group           = ge::kScalGroupTpc;
    op.wait_before            = ge::ChainBarrierMode::kWaitMme;
    op.tpc.kernel_text_hbm_va = 0xabc000ULL;
    op.tpc.tensors            = {tensor(0x1000, ge::kTpcDtBf16, 64u, 4u), tensor(0x9000, ge::kTpcDtFp8_143, 256u, 2u)};
    const std::string j       = cr::op_json(op, 3);
    check(has(j, "\"i\":3,\"eng\":\"tpc\",\"wait\":\"mme\",\"signal\":true,\"explicit\":false"), "tpc head");
    check(has(j, "\"kernel\":\"0xabc000\""), "the kernel text address names the kernel for the checker's table");
    check(has(j, "{\"lo\":4096,\"hi\":4608,\"use\":\"?\",\"exact\":true,\"arg\":0}"),
          "a BF16 [64, 4] tensor spans 512 bytes, direction left to the table");
    check(has(j, "{\"lo\":36864,\"hi\":37376,\"use\":\"?\",\"exact\":true,\"arg\":1}"), "an FP8 [256, 2] tensor spans 512");
    check(!has(j, "unknown"), "known spans: nothing unknown");
    op.tpc.srfs = {6u, 128u, 0xFFFFFFFFu};
    check(has(cr::op_json(op, 0), "\"srfs\":[6,128,4294967295]"), "scalar args written: the checker keys kernel modes on them");
    ge::BlockTpcTensor odd = tensor(0x1000, ge::kTpcDtBf16, 8u, 1u);
    odd.tensor_config      = (odd.tensor_config & ~0xFu) | 0xEu;
    op.tpc.tensors         = {odd};
    check(has(cr::op_json(op, 0), "\"unknown\":\"tensor 0 span unknown; \""), "an unknown type is unknown, not skipped");
}

void test_explicit_and_group() {
    ge::ChainOpSpec op;
    op.flags           = ge::kChainOpExplicitSobSlots | ge::kChainOpSameGroupAsPrev;
    op.signal_sob_slot = 5u;
    op.wait_sob_mask   = 0x30u;
    op.signal_after    = false;
    const std::string j = cr::op_json(op, 0);
    check(has(j, "\"signal\":false,\"explicit\":true,\"slot\":5,\"mask\":48,\"same_group\":true"),
          "explicit slot, mask, silent signal and same group are written");
}

void test_mme() {
    ge::ChainOpSpec op;
    op.engine_group            = ge::kScalGroupMme;
    op.mme_b2b_footprint_valid = true;
    op.mme_b2b_read_count      = 2u;
    op.mme_b2b_reads[0]        = {0x100, 0x200};
    op.mme_b2b_reads[1]        = {0x300, 0x400};
    op.mme_b2b_write_count     = 1u;
    op.mme_b2b_writes[0]       = {0x500, 0x600};
    const std::string j        = cr::op_json(op, 0);
    check(has(j, "{\"lo\":256,\"hi\":512,\"use\":\"r\",\"exact\":true") &&
              has(j, "{\"lo\":1280,\"hi\":1536,\"use\":\"w\",\"exact\":true"),
          "a stamped footprint is exact: reads r, writes w");
    ge::MmeDescriptorTemplate tmpl;
    tmpl.key.m = 4u;
    tmpl.key.k = 8u;
    tmpl.key.n = 16u;
    ge::ChainOpSpec shaped;
    shaped.engine_group = ge::kScalGroupMme;
    shaped.mme_tmpl     = &tmpl;
    shaped.mme_addr_a   = 0x10000;
    shaped.mme_addr_b   = 0x20000;
    shaped.mme_addr_c   = 0x30000;
    const std::string s = cr::op_json(shaped, 0);
    check(has(s, "{\"lo\":65536,\"hi\":65600,\"use\":\"r\",\"exact\":false") &&
              has(s, "{\"lo\":131072,\"hi\":131328,\"use\":\"r\",\"exact\":false") &&
              has(s, "{\"lo\":196608,\"hi\":196736,\"use\":\"w\",\"exact\":false"),
          "from the shape key: A 4x8, B 8x16, C 4x16 BF16, marked inexact");
    ge::ChainOpSpec bare;
    bare.engine_group = ge::kScalGroupMme;
    check(has(cr::op_json(bare, 0), "\"unknown\":\"no MME template or footprint; \""), "no shape: unknown");
}

void test_unknown_kinds() {
    ge::ChainOpSpec roce;
    roce.kind = ge::ChainOpKind::kRoceInChainAr;
    check(has(cr::op_json(roce, 0), "\"eng\":\"roce\"") && has(cr::op_json(roce, 0), "NIC buffers are not in the op"),
          "the in-chain all-reduce is listed with unknown ranges");
    ge::ChainOpSpec wave;
    wave.kind = ge::ChainOpKind::kWaveMmeOp9;
    check(has(cr::op_json(wave, 0), "\"eng\":\"wave\"") && has(cr::op_json(wave, 0), "not on the host"),
          "an op9 wave is listed with unknown ranges");
}

void test_chain_and_settings() {
    std::vector<ge::ChainOpSpec> ops(2);
    ops[1].engine_group = ge::kScalGroupMme;
    ops[1].wait_before  = ge::ChainBarrierMode::kWaitTpc;
    const std::string j = cr::chain_json(ops, 7u, true);
    check(j.rfind("{\"chain\":7,\"module\":-1,\"sob_reset\":true,\"ops\":[{\"i\":0,", 0) == 0u &&
              has(j, "{\"i\":1,\"eng\":\"mme\""),
          "one line a chain with its number and SOB reset");
    const cr::Settings s = cr::settings_from("/x", "5", "12", "3");
    check(s.dir == "/x" && s.skip == 5u && s.max == 12u && s.every == 3u, "skip, max and every from the env");
    const cr::Settings d = cr::settings_from(nullptr, "y", nullptr, "0");
    check(d.dir.empty() && d.skip == 0u && d.max == 4000u && d.every == 1u, "unset is off; a bad count keeps the default");
    std::vector<uint64_t> kept;
    for (uint64_t n = 0u; n < 60u; ++n) {
        if (cr::in_window(n, s)) kept.push_back(n);
    }
    check(kept == std::vector<uint64_t>{5u, 8u, 11u, 14u, 17u, 20u, 23u, 26u, 29u, 32u, 35u, 38u},
          "after skip, every 3rd chain until max are written: the window spans the whole run");
    check(!cr::on(), "off when BANZ_CHAIN_RECORD_DIR is unset");
}

struct Layout {
    const char*     what;
    ge::MmeShapeKey key;
    uint64_t        a, b, c;  // elements the layout spans (native_mme_desc.cpp compile_mme_impl strides)
};

ge::MmeShapeKey shape(uint32_t m, uint32_t k, uint32_t n, uint32_t batch, ge::MmeDType in) {
    ge::MmeShapeKey key;
    key.m         = m;
    key.k         = k;
    key.n         = n;
    key.batch     = batch;
    key.dtype     = in;
    key.out_dtype = ge::MmeDType::BF16;
    key.trans_b   = 1u;
    return key;
}

std::vector<Layout> layouts() {
    std::vector<Layout> out;
    const auto f8 = ge::MmeDType::FP8_143, bf = ge::MmeDType::BF16;
    for (uint32_t m : {1u, 6u, 24u, 48u, 64u, 128u}) {  // compact MoE up: [m, 4096] x [4096, 2048], C rows 4096 apart
        ge::MmeShapeKey up = shape(m, 4096u, 2048u, 1u, f8);
        up.c_row_stride    = 4096u;
        out.push_back({"up, C pitch 2 x inter", up, uint64_t(m) * 4096u, 4096ull * 2048u, (m - 1ull) * 4096u + 2048u});
        out.push_back({"down", shape(m, 2048u, 4096u, 1u, f8), uint64_t(m) * 2048u, 2048ull * 4096u, uint64_t(m) * 4096u});
    }
    out.push_back({"dense BF16", shape(6u, 512u, 256u, 1u, bf), 6u * 512u, 512u * 256u, 6u * 256u});
    ge::MmeShapeKey sa = shape(24u, 1024u, 512u, 1u, bf);
    sa.a_row_stride    = 1536u;
    out.push_back({"A pitch", sa, 23u * 1536u + 1024u, 1024u * 512u, 24u * 512u});
    out.push_back({"BGEMM", shape(8u, 256u, 128u, 4u, bf), 4u * 8u * 256u, 4u * 256u * 128u, 4u * 8u * 128u});
    ge::MmeShapeKey bc = shape(8u, 256u, 128u, 4u, bf);
    bc.c_row_stride    = 192u;
    out.push_back({"BGEMM, C pitch", bc, 4u * 8u * 256u, 4u * 256u * 128u, (4u * 8u - 1u) * 192u + 128u});
    ge::MmeShapeKey il   = shape(8u, 128u, 64u, 4u, bf);
    il.batch_interleaved = true;
    out.push_back({"interleaved BGEMM", il, 8u * 4u * 128u, 4u * 128u * 64u, 8u * 4u * 64u});
    return out;
}

void test_descriptor_footprint() {
    constexpr uint64_t A = 0x100000000ull, B = 0x200000000ull, C = 0x300000000ull;
    for (const Layout& l : layouts()) {
        ge::NativeMmeOptions opts;
        opts.fp8_bias_a = opts.fp8_bias_b = l.key.dtype == ge::MmeDType::FP8_143 ? 7u : 0u;
        const auto res = ge::compile_gaudi2_mme_descriptor(l.key, opts);
        if (!res.ok) {
            check(false, (std::string("native compile: ") + l.what + ": " + res.error).c_str());
            continue;
        }
        const auto fp = ge::mme_footprint::footprint(res.tmpl, A, B, C);
        const uint64_t ie = ge::gaudi2_mme_dtype_bytes(l.key.dtype), oe = 2u;
        // A sound bound always (never narrower than the layout); exact, and flagged so, for every layout but the
        // interleaved BGEMM, whose wider bound must be flagged inexact.
        const auto fits = [&](const ge::mme_footprint::Span& s, uint64_t base, uint64_t bytes) {
            return s.lo == base && s.hi >= base + bytes && s.exact == (s.hi == base + bytes) &&
                   (l.key.batch_interleaved || s.hi == base + bytes);
        };
        const bool ok = fp.unknown.empty() && fp.reads.size() == 2u && fp.writes.size() == 1u &&
                        fits(fp.reads[0], A, l.a * ie) && fits(fp.reads[1], B, l.b * ie) && fits(fp.writes[0], C, l.c * oe);
        char what[320];
        std::snprintf(what, sizeof(what), "%s m=%u: descriptor span is a sound bound, equal and exact but for interleaved (A %llu of %llu, B %llu of %llu, "
                      "C %llu of %llu bytes) %s", l.what, l.key.m,
                      static_cast<unsigned long long>(fp.reads.empty() ? 0u : fp.reads[0].hi - fp.reads[0].lo),
                      static_cast<unsigned long long>(l.a * ie),
                      static_cast<unsigned long long>(fp.reads.size() < 2u ? 0u : fp.reads[1].hi - fp.reads[1].lo),
                      static_cast<unsigned long long>(l.b * ie),
                      static_cast<unsigned long long>(fp.writes.empty() ? 0u : fp.writes[0].hi - fp.writes[0].lo),
                      static_cast<unsigned long long>(l.c * oe), fp.unknown.c_str());
        check(ok, what);
    }
}

void test_strided_rows() {
    ge::MmeShapeKey up = shape(48u, 4096u, 2048u, 1u, ge::MmeDType::FP8_143);
    up.c_row_stride    = 4096u;
    ge::NativeMmeOptions opts;
    opts.fp8_bias_a = opts.fp8_bias_b = 7u;
    const auto res = ge::compile_gaudi2_mme_descriptor(up, opts);
    ge::ChainOpSpec op;
    op.engine_group = ge::kScalGroupMme;
    op.mme_tmpl     = &res.tmpl;
    op.mme_addr_a   = 0x100000000ull;
    op.mme_addr_b   = 0x200000000ull;
    op.mme_addr_c   = 0x300000000ull;
    check(res.ok && has(cr::op_json(op, 0), "\"use\":\"w\",\"exact\":true,\"arg\":-1,\"pitch\":8192,\"row\":4096}"),
          "gate and up write every other half row: C carries its pitch and row, so the two halves never clash");
    ge::ChainOpSpec t;
    t.tpc.tensors = {tensor(0x1000, ge::kTpcDtBf16, 64u, 4u)};
    t.tpc.tensors[0].dim_1_stride = 128u;
    check(has(cr::op_json(t, 0), "\"lo\":4096,\"hi\":4992,\"use\":\"?\",\"exact\":true,\"arg\":0,\"pitch\":256,\"row\":128}"),
          "a TPC tensor whose rows sit apart carries pitch and row");
}

// Dword of the C tensor in a Gaudi 2 MME descriptor (native_mme_desc.cpp kDwTensorC): valid elements 0..4, loop
// strides 5..9, ROI 10..13, spatial strides 14..17, start offsets 18..21.
constexpr uint32_t kTensorC = 58u;

// The gate and up template (C rows 8,192 bytes apart, 4,096 written) and its C span at 0x300000000.
struct GateUp {
    ge::MmeDescriptorTemplate tmpl;
    bool                      ok = false;
};

GateUp gate_up() {
    ge::MmeShapeKey up = shape(48u, 4096u, 2048u, 1u, ge::MmeDType::FP8_143);
    up.c_row_stride    = 4096u;
    ge::NativeMmeOptions opts;
    opts.fp8_bias_a = opts.fp8_bias_b = 7u;
    auto res = ge::compile_gaudi2_mme_descriptor(up, opts);
    return GateUp{res.tmpl, res.ok && res.tmpl.descs.size() == 2u};
}

ge::mme_footprint::Span c_span(const ge::MmeDescriptorTemplate& t) {
    const auto fp = ge::mme_footprint::footprint(t, 0x100000000ull, 0x200000000ull, 0x300000000ull);
    return fp.writes.empty() ? ge::mme_footprint::Span{} : fp.writes[0];
}

// The C span is the good one's hull (0x300000000 .. +389,120) and is flagged inexact with no rows.
bool dense_same_hull(const ge::mme_footprint::Span& s) {
    return s.lo == 0x300000000ull && s.hi == 0x300000000ull + 389120u && !s.exact && s.pitch == 0u && s.row == 0u;
}

void test_rows_from_walks() {
    GateUp g = gate_up();
    const ge::mme_footprint::Span good = c_span(g.tmpl);
    check(g.ok && good.exact && good.pitch == 8192u && good.row == 4096u && good.hi - good.lo == 389120u,
          "the compiled gate and up template walks its rows: pitch 8192, row 4096");
    // Every engine walks 6,144 elements in dim 0 (row plus gap) with dim 1 steps of two pitches: the same hull, gaps written.
    GateUp gaps = gate_up();
    for (auto& e : gaps.tmpl.descs) {
        e.dwords[kTensorC + 0u]  = 6144u;
        e.dwords[kTensorC + 14u] = 8192u;
    }
    check(gaps.ok && dense_same_hull(c_span(gaps.tmpl)),
          "a descriptor that writes the gaps (same hull) gets no rows: dense and inexact");
    // Engine 0 has wide rows (dim 0 of 6,144) and one row less, under the hull engine 1 sets.
    GateUp wide = gate_up();
    wide.tmpl.descs[0].dwords[kTensorC + 0u] = 6144u;
    wide.tmpl.descs[0].dwords[kTensorC + 1u] = 196608u - 4096u;
    check(wide.ok && dense_same_hull(c_span(wide.tmpl)),
          "one wide early engine among good ones gets no rows: dense and inexact");
    // Engine 1 starts 2,048 bytes into a row with one row less: its rows run past the row end.
    GateUp off = gate_up();
    off.tmpl.descs[1].delta_c = 2048;
    off.tmpl.descs[1].dwords[kTensorC + 1u] = 196608u - 4096u;
    check(off.ok && dense_same_hull(c_span(off.tmpl)),
          "a base offset that pushes a row over its end gets no rows: dense and inexact");
}

void test_module_names_and_exact_mme() {
    check(cr::current_module() == -1, "no card scope: module -1");
    {
        const cr::Scope scope(3);
        check(cr::current_module() == 3, "inside a card's scope: its module");
        check(has(cr::chain_json(std::vector<ge::ChainOpSpec>(1), 0u, true), "\"module\":3,"), "the chain names its card");
        const cr::Scope mute(3, true);
        check(cr::muted(), "a cache's own template compile is muted");
    }
    check(cr::current_module() == -1 && !cr::muted(), "the scopes end with the call");
    check(has(cr::chain_json(std::vector<ge::ChainOpSpec>(1), 5u, true, "arc_wave", true), "],\"via\":\"arc_wave\",\"hit\":true}"),
          "an ARC wave launch says so and whether its template was cached");
    const auto res = ge::compile_gaudi2_mme_descriptor(shape(6u, 512u, 256u, 1u, ge::MmeDType::BF16), {});
    ge::ChainOpSpec op;
    op.engine_group = ge::kScalGroupMme;
    op.mme_tmpl     = &res.tmpl;
    op.mme_addr_a   = 0x1000;
    op.mme_addr_b   = 0x100000;
    op.mme_addr_c   = 0x200000;
    const std::string j = cr::op_json(op, 0);
    check(res.ok && has(j, "{\"lo\":4096,\"hi\":10240,\"use\":\"r\",\"exact\":true") &&
              has(j, "{\"lo\":2097152,\"hi\":2100224,\"use\":\"w\",\"exact\":true") && !has(j, "\"exact\":false"),
          "an MME op with a template gets its descriptor span, exact");
    check(cr::kernel_line(3, 0xabc000ULL, "banz_x") == "3\t0xabc000\tbanz_x", "one name line a kernel: module, address, name");
}

void test_hook_point() {
    std::ifstream     src(std::string(BANZ_SOURCE_DIR) + "/engine/src/hw_direct_scal.cpp");
    std::stringstream text;
    text << src.rdbuf();
    const std::string s    = text.str();
    const size_t      fn   = s.find("bool compile_chain_stage1(const std::vector<ChainOpSpec>& ops,");
    const size_t      hook = fn == std::string::npos ? fn : s.find("chain_record::record(ops, opts.in_chain_sob_reset);", fn);
    check(fn != std::string::npos && hook != std::string::npos && hook - fn < 600u,
          "compile_chain_stage1 records every chain at its top");
    size_t scopes = 0u;
    for (size_t at = s.find("chain_record::Scope rec_scope("); at != std::string::npos;
         at = s.find("chain_record::Scope rec_scope(", at + 1u)) {
        ++scopes;
    }
    check(scopes >= 3u, "compile_chain_images and both temp launches name their card");
    const auto read = [](const char* rel) {
        std::ifstream     f(std::string(BANZ_SOURCE_DIR) + "/" + rel);
        std::stringstream t;
        t << f.rdbuf();
        return t.str();
    };
    check(has(read("engine/src/tpc_code_upload.cpp"), "chain_record::note_kernel("),
          "every kernel upload names its text address for the checker");
}

}  // namespace

int main() {
    test_tpc();
    test_explicit_and_group();
    test_mme();
    test_unknown_kinds();
    test_chain_and_settings();
    test_descriptor_footprint();
    test_module_names_and_exact_mme();
    test_strided_rows();
    test_rows_from_walks();
    test_hook_point();
    std::printf("test_chain_record: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
