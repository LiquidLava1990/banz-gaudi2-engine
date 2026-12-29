// The expert loop's row launches of banz_moe_mme_ops_bf16 (and its K permuted build) against plain_ref.hpp, launched as the
// engine does (engine/include/banz/core/experts/compact_loop.hpp, rescale_params.hpp):
//   gather_*  mode 7: the token row of every slot as FP8 codes and a row scale; perm_*: the K permuted build
//   bytes_*   mode 0: the same rows copied
//   back_*    mode 2: matrix output times the expert's column scale and the slot's row scale, in place
// A slot without a token (-1): zero codes, or not written with `skip`; cyclic: rows dealt to the cores 8 at a time.
#include "plain_rig.hpp"

namespace {

using namespace plain;
using simab::ten;
using tsim::Dt;

constexpr uint32_t kSkip = 8u, kCyclic = 16u, kMostBoxes = 5u;

struct Slots {
    uint32_t hidden, rows, slots;
    bool     skip;
};

std::vector<int32_t> slot_ids(std::mt19937& g, uint32_t slots, uint32_t of) {  // runs of one id, every ninth slot empty
    std::vector<int32_t> v(slots);
    for (uint32_t m = 0; m < slots; ++m) v[m] = m % 9u == 8u ? -1 : (m % 4u == 1u && m > 0u && v[m - 1u] >= 0 ? v[m - 1u] : int32_t(g() % of));
    return v;
}
uint32_t slot_box(uint32_t slots) { return ceil_div(slots, std::min(slots, kCores)); }

void gather(Rig& rig, uint32_t seed, const Slots& c, bool k_permuted) {
    std::mt19937   g(503u + seed * 7919u + c.slots * 3u + c.rows);
    const Row      x = mixed_rows(g, c.hidden, c.rows, 2.0f);
    const auto     tok = slot_ids(g, c.slots, c.rows);
    const int      codes = rig.out(size_t(c.hidden) * c.slots), scale = rig.out(c.slots * 4u);
    const auto     unread = ten(rig.in(std::vector<float>(1, 0.0f)), Dt::F32, {1u, 1u});
    const bool     cyclic = c.skip && c.slots >= kCores * 8u;
    rig.run({ten(rig.in(x), Dt::BF16, {c.hidden, c.rows}), ten(rig.in(tok), Dt::I32, {c.slots, 1u}), unread,
             ten(codes, Dt::U8, {c.hidden, c.slots}), ten(scale, Dt::F32, {c.slots, 1u}), unread},
            {7u, c.hidden, c.slots, cyclic ? kCores : 0u, (c.skip ? kSkip : 0u) | (cyclic ? kCyclic : 0u), 0u},
            {cyclic ? kCores : c.slots, 1u, 1u}, {cyclic ? 1u : slot_box(c.slots), 1u, 1u}, kMostBoxes);
    for (uint32_t m = 0; m < c.slots; ++m) {
        if (!rig.ran(cyclic ? m / 8u % kCores : m) || (tok[m] < 0 && c.skip)) continue;
        const uint8_t* got = rig.claim<uint8_t>(codes, size_t(m) * c.hidden, c.hidden);
        const float    s   = *rig.claim<float>(scale, m, 1u);
        if (tok[m] >= 0) { check_codes(rig, m, got, s, part(x, size_t(tok[m]) * c.hidden, c.hidden), k_permuted); continue; }
        for (uint32_t k = 0; k < c.hidden; ++k) rig.check((got[k] & 0x7Fu) == 0u, "empty slot", m, k, got[k], 0.0);
    }
}

void copy(Rig& rig, uint32_t seed, const Slots& c) {
    std::mt19937 g(601u + seed * 7919u + c.slots * 3u + c.rows);
    const Row    x = random_row(g, size_t(c.hidden) * c.rows, 2.0f);
    const auto   tok = slot_ids(g, c.slots, c.rows);
    const int    out = rig.out(size_t(c.hidden) * c.slots * 2u);
    const auto   unread = ten(rig.in(std::vector<float>(1, 0.0f)), Dt::F32, {1u, 1u});
    rig.run({ten(rig.in(x), Dt::U8, {c.hidden * 2u, c.rows}), ten(rig.in(tok), Dt::I32, {c.slots, 1u}), unread,
             ten(out, Dt::U8, {c.hidden * 2u, c.slots}), unread, unread},
            {0u, c.hidden * 2u, c.slots, 0u, 4u, 0u}, {c.slots, 1u, 1u}, {slot_box(c.slots), 1u, 1u}, kMostBoxes);
    for (uint32_t m = 0; m < c.slots; ++m) {
        if (!rig.ran(m)) continue;
        const uint16_t* got = rig.claim<uint16_t>(out, size_t(m) * c.hidden, c.hidden);
        for (uint32_t k = 0; k < c.hidden; ++k) {
            const uint16_t want = tok[m] < 0 ? uint16_t(0) : x[size_t(tok[m]) * c.hidden + k];
            rig.check(got[k] == want, "copied", m, k, got[k], want);
        }
    }
}

void back(Rig& rig, uint32_t seed, const Slots& c) {
    constexpr uint32_t experts = 96u;
    std::mt19937       g(701u + seed * 7919u + c.slots * 3u + c.hidden);
    const Row          x = mixed_rows(g, c.hidden, c.slots, 60.0f);
    const auto         id = slot_ids(g, c.slots, experts);
    const auto         rs = uniform(g, c.slots, 0.001f, 0.1f), cs = uniform(g, size_t(c.hidden) * experts, 0.001f, 0.02f);
    const int          io = rig.io(x);
    const auto         unread = ten(rig.in(std::vector<float>(1, 0.0f)), Dt::F32, {1u, 1u});
    const uint32_t     chunks = c.hidden / 128u, across = std::max(1u, kCores / std::min(c.slots, kCores));
    const bool         tiles = c.skip && chunks % 8u == 0u && c.slots >= 6u;
    const Grid         box = tiles ? Grid{chunks / 8u, ceil_div(c.slots, 3u), 1u} : Grid{ceil_div(chunks, across), slot_box(c.slots), 1u};
    rig.run({ten(io, Dt::BF16, {c.hidden, c.slots, 1u}), ten(rig.in(cs), Dt::F32, {c.hidden, 1u, experts}), ten(rig.in(id), Dt::I32, {c.slots, 1u}),
             ten(rig.in(rs), Dt::F32, {c.slots, 1u}), ten(io, Dt::BF16, {c.hidden, c.slots}), unread},
            {2u, c.hidden, c.slots, 1u, 2u | (c.skip ? 16u : 0u), 0u}, {chunks, c.slots, 1u}, box, kMostBoxes);
    for (uint32_t i = 0; i < c.slots * chunks; ++i) {
        const uint32_t m = i / chunks, col = i % chunks * 128u;
        if (!rig.ran(i % chunks, m) || (id[m] < 0 && c.skip)) continue;
        const uint16_t* got = rig.claim<uint16_t>(io, size_t(m) * c.hidden + col, 128u);
        for (uint32_t k = col; k < col + 128u; ++k) {
            const uint16_t want = id[m] < 0 ? uint16_t(0) : rescale(x[size_t(m) * c.hidden + k], cs[size_t(id[m]) * c.hidden + k], rs[m]);
            rig.take("scaled back", m, k, got[k - col], exact(want));
        }
    }
}

std::vector<Case> cases() {
    std::vector<Case> out;
    for (uint32_t slots : {1u, 6u, 25u, 96u, 191u, 192u, 777u, 2304u}) {
        for (const bool skip : {false, true}) {
            const std::string end = (skip ? "skip_" : "") + std::to_string(slots);
            const Slots       c{5120u, std::min(slots, 2048u), slots, skip};
            out.push_back({"gather_" + end, [=](Rig& r, uint32_t s) { gather(r, s, c, false); }});
            out.push_back({"perm_" + end, [=](Rig& r, uint32_t s) { gather(r, s, c, true); }});
            if (!skip) out.push_back({"bytes_" + end, [=](Rig& r, uint32_t s) { copy(r, s, c); }});
            out.push_back({"back_" + end, [=](Rig& r, uint32_t s) { back(r, s, c); }});
            out.push_back({"back_up_" + end, [=](Rig& r, uint32_t s) { back(r, s, {4608u, 0u, slots, skip}); }});
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) { return main_of(cases(), argc, argv); }
