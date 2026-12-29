// CTest moe_windows: the expert part of a prompt piece in on-chip weight windows (tools/banz_moe_windows.hpp), with
// the runner's own expansion launch and jobs sorted by size as the runner sorts them. The chains are walked op by op:
// every matrix job must read the expert of its bucket. That order once made a split of the job list read experts not
// yet expanded (BANZ_MOE_DGU_WAVES, removed).
#include "banz_qwen4_p3_helpers.hpp"

#include <cstdio>
#include <map>
#include <random>

namespace {

using banz_moe_windows::Side;

constexpr uint64_t kActivation = 77ULL, kScatter = 78ULL;
constexpr uint32_t kHidden = 2048u, kExperts = 256u;
constexpr uint64_t kIds = 0x1001000100000000ULL, kRows = 0x1001000200000000ULL, kOut = 0x1001000400000000ULL,
                   kList = 0x1001000800000000ULL, kDummy = 0x1001000010000000ULL, kText = 0x1001000020000000ULL,
                   kWeights = 0x1001001000000000ULL, kScales = 0x1001002000000000ULL, kChip = 0x1000300000010000ULL;
constexpr uint64_t kChipBytes = (48ULL << 20) - 65536ULL;

int g_failed = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

uint64_t address(const ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32) | t.base_addr_low; }

struct Case {
    uint32_t                                 inner;   // rows of the activation on one card
    std::vector<int32_t>                     ids;     // the piece's experts, first seen first
    std::vector<banz_moe_mme::MmeOpItem>     ops[2];  // up, down
    std::map<uint64_t, int32_t>              want[2]; // output address -> expert
    std::map<uint32_t, ge::MmeDescriptorTemplate> shape[2];
};

uint64_t part_bytes(const Case& c, int side) { return uint64_t(kHidden) * c.inner * (side == 0 ? 4u : 2u); }

Case make_case(uint32_t inner, uint32_t experts, std::mt19937& rng) {
    Case c;
    c.inner = inner;
    std::vector<int32_t> all(kExperts);
    for (uint32_t i = 0u; i < kExperts; ++i) all[i] = int32_t(i);
    std::shuffle(all.begin(), all.end(), rng);
    c.ids.assign(all.begin(), all.begin() + experts);
    const ge::MmeDescriptorCache cache;
    for (uint32_t m = 16u; m <= 256u; m += 16u) {
        using ge::MmeDType;
        c.shape[0][m] = *cache.lookup_or_synthesize({m, kHidden, 2u * inner, MmeDType::BF16, 0u, 0u, MmeDType::BF16, 1u});
        c.shape[1][m] = *cache.lookup_or_synthesize({m, inner, kHidden, MmeDType::BF16, 0u, 0u, MmeDType::BF16, 1u});
    }
    uint64_t row = 0u;
    for (uint32_t e = 0u; e < experts; ++e) {
        for (uint32_t n = 1u + rng() % 2u; n > 0u; --n) {
            const uint32_t m = 16u * (1u + rng() % 16u);
            for (int side = 0; side < 2; ++side) {
                const uint64_t out = kOut + (uint64_t(side) << 32) + row * (side == 0 ? 4u * inner : 2u * kHidden);
                c.ops[side].push_back({&c.shape[side].at(m), kRows + (uint64_t(side) << 32) + row * (side == 0 ? 2u * kHidden : 2u * inner),
                                       kList + e * part_bytes(c, side), out, 0ULL, false, false});
                c.want[side][out] = c.ids[e];
            }
            row += m;
        }
    }
    for (auto& ops : c.ops)
        std::stable_sort(ops.begin(), ops.end(), [](const auto& a, const auto& b) { return a.tmpl->key.m > b.tmpl->key.m; });
    return c;
}

void set_expand(Side& s, uint32_t n_dim, uint32_t k_dim) {
    s.expand = [=](uint64_t dst, uint64_t ids, uint32_t count) {
        return banz_qwen4_p3::make_fast_fp8_dequant_mode1_params(kText, 1ULL, kWeights, kScales, dst, ids, kDummy, n_dim,
                                                                 k_dim, kExperts, count, true, false, 0u);
    };
}

std::string plan(const Case& c, const banz::core::WindowSwitch& w, uint64_t chip_bytes, Side& up, Side& down) {
    set_expand(up, 2u * c.inner, kHidden);
    set_expand(down, kHidden, c.inner);
    const uint32_t experts = uint32_t(c.ids.size());
    std::string why = plan_side({kChip, chip_bytes}, part_bytes(c, 0), experts, w.banks, w.up, up);
    return why.empty() ? plan_side({kChip, chip_bytes}, part_bytes(c, 1), experts, w.banks, w.down, down) : why;
}

// The expert each on-chip address holds after the launches so far, against what each job's bucket needs.
void walk(const std::vector<ge::ChainOpSpec>& ops, const std::vector<int32_t>& ids, const Case& c, const std::string& tag) {
    std::map<uint64_t, int32_t> chip;
    uint32_t                    wrong = 0u, outside = 0u, jobs = 0u;
    int                         side  = 0; // the activation ends the up side
    for (const ge::ChainOpSpec& op : ops) {
        const uint64_t part = part_bytes(c, side);
        if (op.engine_group == ge::kScalGroupMme) {
            ++jobs;
            const auto it = chip.find(op.mme_addr_b);
            wrong += it == chip.end() || it->second != c.want[side].at(op.mme_addr_c) ? 1u : 0u;
            continue;
        }
        if (op.signal_sob_slot == 0u) { // gather, activation, scatter
            if (op.tpc.code_hash == kActivation) side = 1;
            if (op.tpc.code_hash == kActivation) chip.clear();
            continue;
        }
        const uint64_t dst   = address(op.tpc.tensors[2]);
        const size_t   first = size_t((address(op.tpc.tensors[3]) - kIds) / 4u);
        const uint32_t count = op.tpc.grid_size[2];
        outside += dst < kChip || dst + count * part > kChip + kChipBytes || first % 16u != 0u ? 1u : 0u;
        for (uint32_t i = 0u; i < count; ++i) chip[dst + i * part] = ids.at(first + i);
    }
    check(wrong == 0u && jobs == c.ops[0].size() + c.ops[1].size(),
          tag + ": " + std::to_string(wrong) + " of " + std::to_string(jobs) + " jobs read another expert");
    check(outside == 0u, tag + ": every window inside the chip's region, its id list on its own line");
}

banz_moe_windows::Piece piece(const Case& c, const Side& up, const Side& down) {
    ge::TpcLaunchParams plain[3];
    for (auto& t : plain) t = up.expand(kChip, kIds, 1u);
    plain[1].code_hash = kActivation;
    plain[2].code_hash = kScatter;
    return {up, down, banz_moe_windows::jobs_of(c.ops[0], kList, part_bytes(c, 0)),
            banz_moe_windows::jobs_of(c.ops[1], kList, part_bytes(c, 1)), kIds, plain[0], plain[1], plain[2]};
}

// The expansions behind the activation wait for it, the scatter waits for every matrix job of its chain.
void check_plain(const std::vector<ge::ChainOpSpec>& ops, const Side& down, const std::string& tag) {
    if (ops.front().tpc.code_hash == kActivation)
        check(ops.front().wait_sob_mask == 0u && ops[1].wait_sob_mask == 1u, tag + ": the first expansion waits for the activation");
    if (ops.back().tpc.code_hash != kScatter || ops.back().engine_group != ge::kScalGroupTpc) return;
    uint32_t signalled = 0u;
    for (const auto& op : ops)
        if (op.engine_group == ge::kScalGroupMme) signalled |= 1u << (ge::ChainSyncConfig::kNumTpcSobs + op.signal_sob_slot);
    check((ops.back().wait_sob_mask & signalled) == signalled && signalled != 0u && down.plan.banks < 8u,
          tag + ": the scatter waits for every matrix job");
}

void test_piece(uint32_t inner, uint32_t experts, const char* text, std::mt19937& rng) {
    const std::string        tag = "inner " + std::to_string(inner) + ", " + std::to_string(experts) + " experts, " + text;
    const Case               c   = make_case(inner, experts, rng);
    banz::core::WindowSwitch w;
    Side                     up, down;
    check(parse_window_switch(text, w).empty(), tag + ": switch");
    const std::string why = plan(c, w, kChipBytes, up, down);
    check(why.empty(), tag + ": " + why);
    if (!why.empty()) return;
    std::vector<int32_t> ids = c.ids;
    banz_moe_windows::pack_ids(up, down, ids);
    check(ids.size() * 4u <= banz_moe_windows::max_id_bytes(experts), tag + ": the id lists fit their allocation");
    banz_moe_windows::Chains chains;
    check(chains.set(piece(c, up, down)).empty(), tag + ": chains");
    std::vector<ge::ChainOpSpec> all, ops;
    size_t                       bytes = 0u, longest = 0u;
    for (uint32_t i = 0u; i < chains.size(); ++i) {
        const std::string fault = chains.build(i, ops);
        check(fault.empty(), tag + ": chain " + std::to_string(i) + " " + fault);
        ge::CompiledChainImages img{};
        std::string             err;
        check(compile_chain_images(ops, ge::ChainSyncConfig{}, banz_moe_windows::build_options(), img, &err), tag + ": " + err);
        bytes += img.tpc_img.size() + img.mme_img.size();
        longest = std::max<size_t>(longest, img.mme_op_count);
        check_plain(ops, down, tag);
        all.insert(all.end(), ops.begin(), ops.end());
    }
    walk(all, ids, c, tag);
    std::printf("%s: up %ux%u of %u experts, down %ux%u, %u chains, longest %zu jobs, %zu bytes\n", tag.c_str(),
                up.plan.windows(), up.plan.banks, up.plan.per_window, down.plan.windows(), down.plan.per_window,
                chains.size(), longest, bytes);
}

void test_refusals(std::mt19937& rng) {
    const Case               c = make_case(512u, 40u, rng);
    banz::core::WindowSwitch w;
    Side                     up, down;
    check(!plan(c, w, 7ULL << 20, up, down).empty(), "a chip region under two experts is refused");
    check(!plan(c, w, 0ULL, up, down).empty(), "no chip region is refused");
    check(parse_window_switch("6x10", w).empty() && !plan(c, w, kChipBytes, up, down).empty(), "two banks of six are refused");
    check(plan(c, {}, kChipBytes, up, down).empty(), "the free size fits");
    auto bad    = piece(c, up, down);
    bad.up_jobs = banz_moe_windows::jobs_of(c.ops[0], kList - part_bytes(c, 0) * 5u, part_bytes(c, 0));
    banz_moe_windows::Chains chains;
    check(!chains.set(std::move(bad)).empty(), "a planted job past the last expert is refused");
}

} // namespace

int main() {
    std::mt19937 rng(5u);
    for (uint32_t inner : {512u, 256u})
        for (uint32_t experts : {1u, 2u, 40u, 181u, 256u})
            for (const char* text : {"on", "5x10", "3x6x3"}) test_piece(inner, experts, text, rng);
    test_refusals(rng);
    std::printf("moe_windows: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
