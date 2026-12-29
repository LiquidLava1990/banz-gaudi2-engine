// CPU test of what a launch takes along into a smaller row bucket's plan (banz/core/ladder_carry.hpp,
// BANZ_CORE_LADDER_ROWS). On real DeepSeek plans of 2,048, 1,024 and 512 rows, at a layer in the middle and one below
// the pinned drafter taps: exactly the residual streams and the pre mix cross, their layout is the one the reading
// kernel is bound with, and no copy writes over a byte still to be read. The copies, run on host bytes: every needed
// row lands on its place, the padding holds real rows, in both layouts; planted faults (a buffer without a twin, one
// written over, an empty crossing, rows past the launch) are refused.
#include "banz/core/ladder_carry.hpp"
#include "banz/core/prompt_pass.hpp"
#include "dsv41_step_window.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

namespace act = banz::act;
namespace dw  = banz::dsv41;
using banz::core::CardCopy;
using banz::core::CarriedBuffer;
using banz::core::CarryPlan;

constexpr uint64_t kArena = 0x0000001000000000ull;

uint32_t lanes_of(const std::string& name) { return name.ends_with("ffn_pre") ? 4u : 1u; }

struct Plan {
    dw::StepViews  views;  // before the driver: its External provider points here
    dw::RankDriver d;
};

std::unique_ptr<Plan> plan_of(const std::string& repo, uint32_t rows) {
    dw::DriverOptions o;
    o.spec_path       = repo + "/models/deepseek_v4_1_flash_1214.json";
    o.world           = 4u;
    o.rows            = rows;
    o.layers          = {20u, 23u, 24u, 35u, 36u, 37u, 38u, 39u};
    o.indexer_on_card = true;
    o.kernel_mode     = dw::KernelMode::Rgemv;
    o.hidden_tap.assign(dw::kMtpTapLayers.begin(), dw::kMtpTapLayers.end());
    auto        p = std::make_unique<Plan>();
    std::string err;
    bool        ok = p->d.compile(o, &err);
    if (ok) p->views = banz::testing::fake_step_views(p->d.graph(), rows);
    ok = ok && p->d.plan(banz::testing::fake_weight_addrs(p->d.graph(), true), dw::external_views(p->views), &err);
    if (!ok) std::fprintf(stderr, "plan of %u rows: %s\n", rows, err.c_str());
    REQUIRE(ok);
    return p;
}

// The kernel that reads carried buffer `c` of `d` from op `cut` on is bound with rows in dim 0 when its rows run
// fastest, in the last dim when a row lies together.
void check_layout(const dw::RankDriver& d, size_t cut, const CarriedBuffer& c) {
    const banz::LiveStepBuffers bufs = d.buffers(kArena);
    std::string                 why;
    for (size_t i = cut; i < d.trace().ops.size(); ++i) {
        ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = 0x1800000000ull;  // the caller names the kernel's image
        std::string         err;
        if (d.trace().ops[i].op_kind != banz::StepOpKind::TPC) continue;
        if (!bufs.tpc_params_cb(d.trace().ops[i], p, &err)) {
            why = why.empty() ? err : why;
            continue;
        }
        for (const auto& t : p.tensors) {
            if ((uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u)) != kArena + c.to) continue;
            REQUIRE(c.lanes == 1u ? (t.dim_2_size == d.rows() || t.dim_1_size == d.rows()) : t.dim_0_size == d.rows());
            return;
        }
    }
    std::fprintf(stderr, "no kernel past the cut is bound to %s: %s\n", c.name.c_str(), why.c_str());
    std::exit(1);
}

void test_real_plans(const std::string& repo) {
    std::vector<std::unique_ptr<Plan>> d;
    for (const uint32_t rows : {2048u, 1024u, 512u}) d.push_back(plan_of(repo, rows));
    for (const auto& [a, b] : std::array<std::pair<size_t, size_t>, 3>{{{0u, 1u}, {1u, 2u}, {0u, 2u}}}) {
        for (const uint32_t layer : {24u, 36u}) {
            const auto part = [&](size_t i) {
                return CarryPlan{d[i]->d.activation_plan(), d[i]->d.rows(), banz::core::ladder_cut_op(d[i]->d.trace().ops, layer)};
            };
            std::vector<CarriedBuffer> c;
            std::string                err;
            const bool                 ok = banz::core::ladder_carry(part(a), part(b), lanes_of, c, &err);
            if (!ok) std::fprintf(stderr, "layer %u: %s\n", layer, err.c_str());
            REQUIRE(ok && c.size() == 2u);
            const std::string below = "L" + std::to_string(layer - 1u);
            for (const CarriedBuffer& x : c) {
                REQUIRE(x.name == below + ".hc" || x.name == below + ".ffn_pre");
                REQUIRE(x.row_bytes * x.lanes == (x.lanes == 1u ? 4u * 5120u * 2u : 16u));
                check_layout(d[b]->d, part(b).cut, x);
            }
            REQUIRE(!banz::core::ladder_carry(part(b), part(a), lanes_of, c, &err));  // never into a larger plan
        }
    }
}

// Two small plans of one buffer pair and a step input; the smaller plan's places are half the larger's.
act::ActivationPlan small_plan(uint32_t rows, uint64_t hc_at, uint64_t in_at) {
    act::ActivationPlan p;
    const auto buffer = [&](const char* name, act::Role kind, uint64_t bytes, uint64_t at, uint32_t first) {
        act::PlannedBuffer b;
        std::tie(b.name, b.kind, b.bytes, b.offset, b.first, b.last) = std::tuple(name, kind, bytes, at, first, 1u);
        p.buffers.push_back(b);
    };
    buffer("hc", act::Role::Out, 8u * rows, hc_at, 0u);
    buffer("pre", act::Role::Out, 16u * rows, hc_at + 8u * rows, 0u);
    buffer("held", act::Role::Out, 4u * rows, hc_at + 24u * rows, 0u);  // alive past the cut, read by nobody there
    buffer("in", act::Role::StepIn, 4u * rows, in_at, 0u);
    p.records.resize(2u);
    p.records[1].params = {{"x", act::Role::In, 0u, {}, 0u}, {"pre", act::Role::In, 1u, {}, 0u}, {"w", act::Role::Weight, 2u, {}, 0u}};
    return p;
}

void test_refusals() {
    const auto lanes = [](const std::string& n) { return n == "pre" ? 4u : 1u; };
    const act::ActivationPlan  big = small_plan(8u, 1024u, 0u), small = small_plan(4u, 512u, 0u);
    std::vector<CarriedBuffer> c;
    std::string                err;
    const auto carry = [&](const act::ActivationPlan& a, const act::ActivationPlan& b) {
        return banz::core::ladder_carry({a, 8u, 1u}, {b, 4u, 1u}, lanes, c, &err);
    };
    REQUIRE(carry(big, small) && c.size() == 2u && c[0].name == "hc" && c[1].name == "pre" && c[1].row_bytes == 4u);
    REQUIRE(!carry(big, small_plan(4u, 1040u, 0u)) && err.find("write over hc") != std::string::npos);
    REQUIRE(!carry(big, small_plan(4u, 512u, 1100u)) && err.find("by in") != std::string::npos);  // a step input
    act::ActivationPlan other = big;
    other.buffers[0].name     = "x";
    REQUIRE(!carry(other, small) && err.find("no twin") != std::string::npos);
    other = big;
    other.buffers[1].bytes += 16u;
    REQUIRE(!carry(other, small) && err.find("no twin") != std::string::npos);
    other = small;
    other.records[1].params.clear();
    REQUIRE(!carry(big, other) && err.find("nothing crosses") != std::string::npos);
    REQUIRE(!banz::core::ladder_carry({big, 8u, 0u}, {small, 4u, 1u}, lanes, c, &err));  // no clean cut in one plan
}

void test_copies() {
    constexpr uint32_t               kFrom = 16u, kTo = 8u, kFirst = 11u, kRows = 5u;
    const std::vector<CarriedBuffer> c{{"hc", 1024u, 256u, 8u, 1u}, {"pre", 1280u, 384u, 4u, 4u}};
    std::vector<uint8_t>             mem(2048u, 0xEEu);
    const auto word = [&](uint64_t at) { uint32_t v = 0u; std::memcpy(&v, &mem[at], 4u); return v; };
    const auto put  = [&](uint64_t at, uint32_t v) { std::memcpy(&mem[at], &v, 4u); };
    for (uint32_t j = 0u; j < kFrom; ++j) {
        for (uint32_t v = 0u; v < 2u; ++v) put(1024u + 8u * j + 4u * v, 1000u + 10u * j + v);
        for (uint32_t v = 0u; v < 4u; ++v) put(1280u + 4u * (kFrom * v + j), 5000u + 10u * j + v);
    }
    for (const CardCopy& m : banz::core::carry_copies(c, kFrom, kTo, kFirst, kRows)) {
        std::memcpy(&mem[m.to], &mem[m.from], m.bytes);
    }
    for (uint32_t j = 0u; j < kTo; ++j) {
        const uint32_t row = j < kRows ? kFirst + j : j - kRows;  // the needed rows, then the launch's first ones
        for (uint32_t v = 0u; v < 2u; ++v) REQUIRE(word(256u + 8u * j + 4u * v) == 1000u + 10u * row + v);
        for (uint32_t v = 0u; v < 4u; ++v) REQUIRE(word(384u + 4u * (kTo * v + j)) == 5000u + 10u * row + v);
    }
    REQUIRE(mem[255] == 0xEEu && mem[256u + 64u] == 0xEEu && mem[384u + 128u] == 0xEEu);
    REQUIRE(banz::core::carry_copies(c, kFrom, kTo, 8u, kTo).size() == 5u);  // a full bucket has no padding
    REQUIRE(banz::core::carry_copies(c, kFrom, kTo, 12u, 5u).empty() && banz::core::carry_copies(c, kFrom, kTo, 0u, 9u).empty());
    REQUIRE(banz::core::carry_copies(c, kFrom, kTo, 0u, 0u).empty());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_core_ladder_carry <repo root>\n");
        return 2;
    }
    test_copies();
    test_refusals();
    test_real_plans(argv[1]);
    std::printf("PASS test_core_ladder_carry\n");
    return 0;
}
