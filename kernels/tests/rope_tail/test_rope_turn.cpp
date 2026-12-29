// The built rope_tail_bf16 in the simulator against the host model the step tests use (engine/tests/rope_turn.hpp): which
// two values of a head turn together, and by which table lane. The two were once unlike (pairs here, halves there), and
// every host test passed while the card was wrong. Built with TURN_FAULT_HALVES the model turns halves and must be seen.
// The laid out cases are a model that does turn halves (mimo_v26_flash: 64 query and 8 key heads of 128, theta 1e6): its
// head rows in the order the weight loader gives them (core/attention/rope_order.hpp, paired_row) come out of the
// kernel as its own turn, in that order. Built with TURN_FAULT_STORED they go in as stored and must be seen.
//
// usage: test_rope_turn <libtpcsim.so> <rope_tail.o>
#include <algorithm>
#include <cmath>
#include <random>

#include "../../../engine/include/banz/core/attention/rope_order.hpp"
#include "../../../engine/tests/rope_turn.hpp"
#include "../sim_ab.hpp"

namespace {

struct Case { uint32_t width, heads, rows, rope_dim; double theta = 500000.0; bool laid_out = false; };
constexpr Case     kCases[] = {{128u, 32u, 3u, 128u}, {128u, 2u, 5u, 128u}, {128u, 3u, 2u, 64u}, {256u, 2u, 2u, 128u},
                               {128u, 64u, 3u, 128u, 1000000.0, true}, {128u, 8u, 3u, 128u, 1000000.0, true}};
constexpr uint32_t kPositions = 512u;

float of_bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

// Value i of the last 128 turned with value i + 64, as a model that turns halves writes it.
std::vector<float> halves(const std::vector<float>& in, const std::vector<float>& table, uint32_t rope_dim) {
    std::vector<float> x  = in;
    const size_t       at = x.size() - 128u;
    for (size_t i = 64u - rope_dim / 2u; i < 64u; ++i) {
        x[at + i]       = in[at + i] * table[i] - in[at + i + 64u] * table[64u + i];
        x[at + i + 64u] = in[at + i + 64u] * table[i] + in[at + i] * table[64u + i];
    }
    return x;
}

// The value of a stored head row that lies at `i` on the card.
size_t stored_at(const Case& c, size_t i) {
#ifndef TURN_FAULT_STORED
    if (c.laid_out) return banz::core::paired_row(i);
#endif
    (void)c;
    return i;
}

// What the kernel must give for the stored head row `x`, in the order of the card.
std::vector<float> turned(const Case& c, std::vector<float> x, const std::vector<float>& table) {
    if (c.laid_out) {
        const std::vector<float> want = halves(x, table, c.rope_dim);
        for (size_t i = 0u; i < x.size(); ++i) x[i] = want[banz::core::paired_row(i)];
        return x;
    }
#ifdef TURN_FAULT_HALVES
    return halves(x, table, c.rope_dim);
#else
    banz::testing::rope_tail_turn(x, table, c.rope_dim);
    return x;
#endif
}

// Values further off than two BF16 steps of the row's largest one.
size_t wrong(const uint16_t* got, const std::vector<float>& want) {
    float  top = 0.0f;
    size_t n   = 0u;
    for (const float v : want) top = std::max(top, std::fabs(v));
    for (size_t i = 0u; i < want.size(); ++i) n += std::fabs(of_bf16(got[i]) - want[i]) <= top / 64.0f ? 0u : 1u;
    return n;
}

bool run(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c) {
    std::mt19937                    rng(1225u + c.rows);
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<uint16_t>           x(size_t(c.width) * c.heads * c.rows);
    std::vector<float>              table(size_t(128u) * kPositions);
    std::vector<int32_t>            at(c.rows);
    for (uint16_t& v : x) v = simab::to_bf16(d(rng));
    std::vector<uint16_t> card(x.size());  // the stored rows as they lie on the card
    for (size_t i = 0u; i < x.size(); ++i) card[i] = x[i - i % c.width + stored_at(c, i % c.width)];
    for (uint32_t r = 0u; r < c.rows; ++r) at[r] = int32_t((r * 131u + 1u) % kPositions);
    for (size_t i = 0u; i < table.size(); ++i) {
        const double a = double(i / 128u) / std::pow(c.theta, double(i % 64u) / 64.0);
        table[i]       = static_cast<float>(i % 128u < 64u ? std::cos(a) : std::sin(a));
    }
    simab::Bench b;
    const int    in = simab::add_vec(b, card, false), pos = simab::add_vec(b, at, false), tab = simab::add_vec(b, table, false);
    const int    out = simab::add_out(b, x.size() * 2u), none = simab::add_vec(b, std::vector<float>(64u), false);
    using tsim::Dt;
    b.launch.tensors = {simab::ten(in, Dt::BF16, {c.width, c.heads, 1u, c.rows}), simab::ten(pos, Dt::I32, {c.rows}),
                        simab::ten(tab, Dt::F32, {128u, kPositions}), simab::ten(out, Dt::BF16, {c.width, c.heads, 1u, c.rows}),
                        simab::ten(none, Dt::F32, {64u}), simab::ten(none, Dt::F32, {64u})};
    b.launch.srfs    = {0u, 0u, c.rope_dim};
    b.launch.grid    = {c.heads, c.rows, 1u, 1u, 1u};
    b.mem.text       = &text;
    tsim::run_box(api, b.mem, text, b.launch, {0, 0, 0, 0, 0}, {int(c.heads), int(c.rows), 1, 1, 1}, nullptr);
    b.mem.text       = nullptr;
    const auto* got = reinterpret_cast<const uint16_t*>(b.mem.regions[size_t(out)].data());
    size_t      bad = 0u;
    for (uint32_t h = 0u; h < c.heads * c.rows; ++h) {
        std::vector<float> head(c.width);
        for (uint32_t i = 0u; i < c.width; ++i) head[i] = of_bf16(x[size_t(h) * c.width + i]);
        const float* line = table.data() + size_t(at[h / c.heads]) * 128u;
        bad += wrong(got + size_t(h) * c.width, turned(c, std::move(head), {line, line + 128}));
    }
    const bool ok = bad == 0u && simab::clean(b);
    std::printf("case width %u heads %u rows %u rope %u %s wrong=%zu %s\n", c.width, c.heads, c.rows, c.rope_dim,
                c.laid_out ? "laid out" : "stored", bad, ok ? "EQUAL" : "DIFF");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return std::fprintf(stderr, "usage: test_rope_turn <libtpcsim.so> <rope_tail.o>\n"), 2;
    tsim::Api api;
    api.load(argv[1]);
    const auto text = tsim::elf_text(argv[2]);
    bool       ok   = true;
    for (const Case& c : kCases) ok = run(api, text, c) && ok;
    return ok ? 0 : 1;
}
