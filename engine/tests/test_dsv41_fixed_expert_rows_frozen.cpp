// CTest test_dsv41_fixed_expert_rows_frozen: the fixed bucket chain of the many row expert loop, now one order for the chain
// made at start and the one made on demand, is launch for launch that of the two hand written builders of 22b85f8.
// Cases: 2 to 9 experts, 2 to 16 rows an expert, both matrix forms, near and far banks, FP8 and BF16, one pass and split middles.
//   --print writes the table below, --all one line a list.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define main dsv41_direct_decode_test_main
#include "test_dsv41_direct_decode.cpp"
#undef main
#pragma GCC diagnostic pop

#include "launch_list_hash.hpp"

#include "banz_dsv41_experts.hpp"

namespace {

constexpr launch_hash::Book::Frozen kFrozen[] = {
#include "dsv41_fixed_expert_rows_frozen.inc"
};

using Cache = CompactMoeCache;
constexpr int32_t kLayer = 5;

struct Case {
    uint32_t experts, rows_each, hidden, inter;
    bool     fp8, far_banks, close_scales, gather_loaded;
    uint32_t walk;  // Bit 0: up as recorded, bit 1: down as recorded
    std::string name() const {
        std::string s;
        for (uint32_t v : {experts, rows_each, hidden, inter, uint32_t(fp8), uint32_t(far_banks), uint32_t(close_scales), uint32_t(gather_loaded), walk})
            s += "_" + std::to_string(v);
        return s;
    }
};

std::vector<std::vector<::ge::TpcLaunchParams>> unpack_launches(uint32_t tiles, const std::vector<uint64_t>& banks, uint64_t& va) {
    std::vector<std::vector<::ge::TpcLaunchParams>> out(tiles);
    for (uint32_t ti = 0u; ti < tiles; ++ti) {
        for (uint32_t j = 0u; j <= ti % 3u; ++j) {
            ::ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va = 0x7000ULL + j;
            p.tensors = {tpc_tensor_2d(va += 0x1000ULL, ::ge::kTpcDtUint8, 64u, 8u),
                         tpc_tensor_2d(banks[ti], ::ge::kTpcDtFp8_143, 128u, 8u)};
            p.srfs = {ti, j};
            out[ti].push_back(p);
        }
    }
    return out;
}

// The step's own records of `tiles` tiles, unpack and matrix job in turns of every kind.
struct Records {
    std::vector<banz::OpDispatchRecord>        own;
    std::vector<const banz::OpDispatchRecord*> list;
    Records(const std::vector<std::vector<::ge::TpcLaunchParams>>& expands, bool piped) {
        using banz::TilePipe;
        for (uint32_t ti = 0u; ti < expands.size(); ++ti) {
            const uint8_t bank = piped ? uint8_t((ti & 1u) + 1u) : uint8_t(0u);
            for (size_t j = 0u; j < expands[ti].size(); ++j)
                add(banz::StepOpKind::TPC, "layer/x" + std::to_string(ti), j != 0u ? TilePipe::kExpandSibling : ti == 0u ? TilePipe::kOff : TilePipe::kExpandLead, bank);
            add(banz::StepOpKind::MME, "layer/t" + std::to_string(ti), ti + 1u == expands.size() ? TilePipe::kMmeLead : TilePipe::kMmeSibling, bank);
        }
        for (const auto& r : own) list.push_back(&r);
    }
    void add(banz::StepOpKind kind, std::string name, banz::TilePipe pipe, uint8_t bank) {
        banz::OpDispatchRecord r{};
        r.op_kind = kind, r.op_name = std::move(name), r.tile_pipe = pipe, r.tile_bank = bank;
        own.push_back(std::move(r));
    }
};

void set_cache(Cache& c, const Case& k) {
    c.gather_va = k.gather_loaded ? 0x20000ULL : 0ULL, c.gather_hash = 0x21ULL, c.gather_small_vlm = true;
    c.fp8_scales.row_va = 0x30000ULL, c.fp8_scales.row_hash = 0x31ULL;
    c.fp8_scales.n_local = k.experts, c.fp8_scales.scale_base_va = 0x0000500000000000ULL;
    c.fp8_scales.up_scale_stride = 0x5000ULL, c.fp8_scales.dn_scale_stride = 0x6000ULL, c.fp8_scales.layer_scale_bytes = 0x1000000ULL;
    c.fp8_scales.layer_slot[size_t(kLayer)] = 3;
}

CompactMoeLayerPlan layer_plan(const Case& k) {
    CompactMoeLayerPlan lp{};
    lp.rows = 24u, lp.hidden = k.hidden, lp.inter = k.inter, lp.n_local = k.experts, lp.m_exp = k.rows_each, lp.cap = k.experts * k.rows_each;
    uint64_t va = 0x0000300000000000ULL;
    launch_hash::fill_vas(&lp.ffn_in_q8_va, &lp.ovf_row_scale_va + 1, va);
    if (k.close_scales) lp.act_row_scale_va = lp.x_row_scale_va + 0x400ULL;
    else lp.act_row_scale_va = lp.x_row_scale_va - 0x400ULL;
    const uint64_t b0 = 0x1001000000ULL, b1 = b0 + (k.far_banks ? 0x2800000ULL : 0x1000000ULL);
    for (uint32_t ti = 0u; ti < 2u * k.experts; ++ti) lp.up_bank_vas.push_back((ti & 1u) ? b1 : b0);
    for (uint32_t ti = 0u; ti < k.experts; ++ti) lp.down_bank_vas.push_back((ti & 1u) ? b1 : b0);
    lp.up_expands   = unpack_launches(2u * k.experts, lp.up_bank_vas, va);
    lp.down_expands = unpack_launches(k.experts, lp.down_bank_vas, va);
    return lp;
}

void add_case(launch_hash::Book& book, CompactMoePlanIndex& pi, const Case& k) {
    static Cache c{};
    set_cache(c, k);
    const CompactMoeLayerPlan lp = layer_plan(k);
    pi.use_fp8 = k.fp8, pi.dual_up = pi.dual_down = true;
    pi.swiglu_va = 0x40000ULL, pi.swiglu_hash = 0x41ULL, pi.swiglu_small_vlm = true;
    auto* t = &pi.tmpl_up;
    for (uint32_t i = 0u; i < 6u; ++i) t[i] = make_synthetic_mme_tmpl(k.rows_each, 512u + 128u * i, 256u, ::ge::MmeDType::BF16);
    const Records          up(lp.up_expands, k.far_banks), down(lp.down_expands, k.far_banks);
    Cache::FixedWalk       walk{(k.walk & 1u) != 0u ? &up.list : nullptr, (k.walk & 2u) != 0u ? &down.list : nullptr};
    std::vector<::ge::ChainOpSpec> ops;
    if (!c.fixed_chain_ops(pi, lp, kLayer, walk, ops)) std::abort();
    const std::string group = std::string(k.fp8 ? "fp8_" : "bf16_") + (k.walk == 0u ? "pairs" : k.walk == 3u ? "recorded" : "mixed");
    book.add(group, k.name(), ops, &pi);
    book.add("four_slots", k.name(), (walk.quad_up ? 1u : 0u) | (walk.quad_down ? 2u : 0u), 0u);
}

// A record that names no tile of the plan, or one unpack too many, is refused.
void add_refusals(launch_hash::Book& book, const CompactMoePlanIndex& pi) {
    Cache                     c{};
    const Case                k{3u, 4u, 5120u, 2304u, true, true, true, true, 3u};
    set_cache(c, k);
    const CompactMoeLayerPlan lp = layer_plan(k);
    for (const char* name : {"layer/x99", "layer/t99", "layer/q", "layer/x0"}) {
        for (const bool on_down : {false, true}) {
            Records good_up(lp.up_expands, true), good_down(lp.down_expands, true), bad(on_down ? lp.down_expands : lp.up_expands, true);
            banz::OpDispatchRecord r = bad.own.front();
            r.op_name = name;
            if (std::string(name) == "layer/t99") r.op_kind = banz::StepOpKind::MME;
            bad.list.push_back(&r);
            Cache::FixedWalk walk{on_down ? &good_up.list : &bad.list, on_down ? &bad.list : &good_down.list};
            std::vector<::ge::ChainOpSpec> ops;
            book.add("refusals", name, c.fixed_chain_ops(pi, lp, kLayer, walk, ops) ? 1u : 0u, 0u);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string arg = argc > 1 ? argv[1] : "";
    launch_hash::Book book(arg == "--all");
    const auto        pi = std::make_unique<CompactMoePlanIndex>();
    for (const auto& [hidden, inter] : {std::pair{5120u, 2304u}, std::pair{5120u, 576u}, std::pair{4224u, 1536u}}) {
        for (const uint32_t experts : {2u, 3u, 4u, 5u, 8u, 9u}) {
            for (const uint32_t rows_each : {2u, 4u, 8u, 16u}) {
                for (uint32_t bits = 0u; bits < 64u; ++bits) {
                    const auto on = [bits](uint32_t i) { return (bits >> i & 1u) != 0u; };
                    add_case(book, *pi, {experts, rows_each, hidden, inter, on(0u), on(1u), on(2u), on(3u), bits >> 4u});
                }
            }
        }
    }
    add_refusals(book, *pi);
    if (arg == "--print") return book.print(), 0;
    return arg == "--all" ? 0 : book.check(kFrozen);
}
