// The one RMW MoE op builder (banz/core/chain/rmw_moe_ops.hpp) under the decode step: the op lists hash to the
// values the former builder gave (recorded from it before the move), over counts, caps, banks and flags.
#include "banz_dsv41_direct_decode.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace banz::dsv41;

namespace {

struct Hash {
    uint64_t v = 14695981039346656037ULL;
    void add(uint64_t x) { v = (v ^ x) * 1099511628211ULL, v ^= v >> 29u; }
};

void add_tpc(Hash& h, const ::ge::TpcLaunchParams& p) {
    h.add(p.kernel_text_hbm_va), h.add(p.code_hash), h.add(p.small_vlm);
    h.add(p.wr_rate_limit_rst_token), h.add(p.rd_rate_limit_rst_token);
    for (uint32_t d = 0u; d < 5u; ++d) h.add(p.base_cord[d]), h.add(p.grid_size[d]), h.add(p.box_size[d]);
    h.add(p.tensors.size());
    for (const ::ge::BlockTpcTensor& t : p.tensors) {
        const auto* w = reinterpret_cast<const uint8_t*>(&t);
        for (size_t i = 0u; i < sizeof(t); ++i) h.add(w[i]);
    }
    h.add(p.srfs.size());
    for (uint32_t s : p.srfs) h.add(s);
}

// `w13` and `w2` stand for the two matrix templates, whose addresses differ from run to run.
void add_ops(Hash& h, const std::vector<::ge::ChainOpSpec>& ops, const void* w13, const void* w2) {
    h.add(ops.size());
    for (const ::ge::ChainOpSpec& op : ops) {
        h.add(op.engine_group), h.add(static_cast<uint64_t>(op.wait_before)), h.add(op.signal_after);
        h.add(op.tpc_start_engine), h.add(op.flags), h.add(static_cast<uint64_t>(op.kind)), h.add(op.signal_sob_slot);
        h.add(op.wait_sob_mask), h.add(op.mme_b2b_footprint_valid), h.add(op.mme_engine_mask);
        h.add(op.mme_tmpl == nullptr ? 0u : op.mme_tmpl == w13 ? 1u : op.mme_tmpl == w2 ? 2u : 3u);
        h.add(op.mme_addr_a), h.add(op.mme_addr_b), h.add(op.mme_addr_c), h.add(op.mme_addr_cout1);
        add_tpc(h, op.tpc);
    }
}

DirectDecodeRmwSramLayout tiles() {
    DirectDecodeRmwSramLayout s{};
    uint64_t va = 0x7FF0000000ULL;
    for (uint64_t& x : s.rmw_slot) x = va += 0xB40000ULL;
    for (auto* pair : {&s.x_tile, &s.xs_tile, &s.hq_tile, &s.hs_tile, &s.gu_raw, &s.out_raw})
        for (uint64_t& x : *pair) x = va += 0x10000ULL;
    return s;
}

template <typename Workspace>
Workspace rows_of_step() {
    Workspace ws{};
    ws.ffn_x_fp8_va = 0x1001000000ULL, ws.ffn_x_scale_va = 0x1002000000ULL, ws.se_out_hbm_va = 0x1003000000ULL;
    ws.se_hs_hbm_va = 0x1004000000ULL, ws.comm_acc_f32_va = 0x1005000000ULL;
    return ws;
}

const DirectDecodeKernelEntry kKernel{0x1234560000ULL, 0xABCDEF12345ULL, true, -1};
constexpr uint32_t            kCounts[] = {0u, 1u, 2u, 3u, 9u, 24u};

// Bits of `f`: 1 epilogue, 2 shared, 4 own expert addresses.
uint64_t step_hash(bool sharded, uint32_t cap, bool strides) {
    DirectDecodeDims d{};
    d.moe_tp_sharded = sharded;
    if (sharded) d.local_experts = 384u;
    DirectDecodeKernelBank kb{};
    kb.rmw_2op_f8 = kKernel;
    const auto                  s  = tiles();
    const auto                  ws = rows_of_step<DirectDecodeWorkspaceVas>();
    ::ge::MmeDescriptorTemplate w13{}, w2{};
    const uint32_t              x = strides ? 256u : 0u;
    Hash h;
    for (uint32_t k : kCounts)
        for (uint32_t f = 0u; f < 8u; ++f)
            add_ops(h, detail_dag::build_rmw_moe_chain_ops(k, cap, 96u, 5u * (f & 1u), 48u, (f & 1u) != 0u, false, d, s,
                                                           kb, &w13, &w2, ws, x * 7u, x * 5u, x * 3u, x,
                                                           (f & 4u) != 0u, (f & 2u) != 0u),
                    &w13, &w2);
    return h.v;
}

int g_bad = 0;

void expect(const char* what, uint64_t got, uint64_t want) {
    if (got != want) ++g_bad;
    std::printf("%s %s got 0x%016llXULL want 0x%016llXULL\n", got == want ? "ok  " : "FAIL", what,
                static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
}

}  // namespace

int main() {
    expect("step cap 8", step_hash(false, 8u, false), 0x749DCB312410E234ULL);
    expect("step cap 32", step_hash(false, 32u, false), 0x6AAE4CF9B6683BD3ULL);
    expect("step given strides", step_hash(false, 8u, true), 0x9AEE0EA36B0F8EAAULL);
    expect("step sharded experts", step_hash(true, 32u, true), 0xF562FE059FA2AA9FULL);
    return g_bad == 0 ? 0 : 1;
}
