// Simulator test of a pack kernel's counting build (BANZ_PACK_STAGE_COUNTS=1) against the build without it: every output
// holds the same bytes, and the count region behind the latch row holds what the core part says a launch writes
// (banz/core/stage_counts.hpp): its own layer's counts, every other layer's count row full, its own log row. The early
// fetch word (config 197) is set as in every plan, the count block starts behind it.
// usage: test_pack_counts <libtpcsim.so> <pack A.o> <pack B.o> <case> <seed>   (no args: the cases)
#include <algorithm>
#include <cstdlib>
#include <string>

#include "../pack_case.hpp"
#include "banz/core/stage_counts.hpp"

namespace {

namespace bc = banz::core;

constexpr uint32_t kBlock = 198u, kEarly = 2u, kSlots = 40u, kLatchTensor = 13u, kConfigTensor = 12u, kCountTensor = 6u;

struct Case {
    std::string         name;
    packcase::PackShape shape;
    uint32_t            slot;
};

const std::vector<Case>& cases() {
    static const std::vector<Case> all{{"r6", {6u, 18u, 0u, 1u}, 0u},      {"r6_same", {6u, 18u, 80u, 0u}, 17u},
                                       {"r1", {1u, 18u, 50u, 3u}, 23u},    {"r1_last", {1u, 18u, 0u, 2u}, 39u},
                                       {"r6_k36", {6u, 36u, 30u, 2u}, 24u}};
    return all;
}

// The TPC and matrix sections of a ring of `k` stages, wave A at two thirds (the EP4 plan's form).
bc::CountLayout layout_of(uint32_t k) {
    const uint32_t head = k * 2u / 3u + 2u;
    bc::CountLayout l;
    l.slots    = kSlots;
    l.row_base = 64u;
    l.sections = {{0u, 1u, head}, {head, 1u, k - head}, {0u, 2u, 2u}, {2u, 2u, k / 2u - 2u}, {0u, 1u, k}, {0u, 2u, k / 2u}};
    return l;
}

template <typename T>
T* words(simab::Bench& b, uint32_t tensor) {
    return reinterpret_cast<T*>(b.mem.regions[size_t(b.launch.tensors[tensor].region)].data());
}

// The launch with the early fetch word and, for the counting build, the block of `slot` and a region of rows that hold
// another launch's counts everywhere, so a row nobody wrote shows.
bool build(simab::Bench& b, const Case& c, uint32_t seed, bool counts, std::vector<uint32_t>& before) {
    std::mt19937 g(seed);
    packcase::build_pack(b, g, c.shape);
    uint32_t* cfg = words<uint32_t>(b, kConfigTensor);
    cfg[197]      = kEarly;
    const bc::CountLayout l = layout_of(c.shape.k_sram);
    std::string           err;
    if (counts && !bc::write_count_block(l, c.slot, cfg, 256u, kBlock, &err)) return false;
    before.assign(bc::region_words(l), 0u);
    bc::fill_full(l, before.data());
    bc::apply_launch(l, (c.slot + 1u) % kSlots, 1u, before.data());
    b.launch.tensors[kLatchTensor] = simab::ten(simab::add_vec(b, before, true), tsim::Dt::I32, {uint32_t(before.size())});
    return true;
}

uint64_t run(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text) {
    uint64_t most = 0u;
    for (uint32_t x = 0u; x < 24u; ++x) most = std::max(most, simab::run_box(api, b, text, x, 1u));
    return most;
}

bool check(const tsim::Api& api, const std::vector<uint8_t>& ta, const std::vector<uint8_t>& tb, const Case& c, uint32_t seed) {
    simab::Bench          a, b;
    std::vector<uint32_t> want;
    if (!build(a, c, seed, false, want) || !build(b, c, seed, true, want)) return false;
    const uint64_t ca = run(api, a, ta), cb = run(api, b, tb);
    const uint32_t active = bc::active_from_hits(words<int32_t>(b, kCountTensor), c.shape.k_sram, 64u);
    const uint32_t* a_rows = words<uint32_t>(a, kLatchTensor);
    const bool plain_wrote_none = std::equal(want.begin() + 64, want.end(), a_rows + 64);
    bc::apply_launch(layout_of(c.shape.k_sram), c.slot, active, want.data());
    std::copy(a_rows, a_rows + 64, want.begin());  // the latch row is the plain build's
    std::copy(want.begin(), want.end(), words<uint32_t>(a, kLatchTensor));
    size_t       first = 0u;
    const size_t n     = simab::diff_bytes(a, b, &first);
    const bool   ok = n == 0u && plain_wrote_none && active > 0u && simab::clean(a) && simab::clean(b) && simab::written_bytes(b) > 0u;
    std::printf("case %-10s seed %u slot %u active %u diff_bytes=%zu cycles A=%llu B=%llu  %s\n", c.name.c_str(), seed, c.slot,
                active, n, (unsigned long long)ca, (unsigned long long)cb, ok ? "EQUAL" : "FAIL");
    if (n != 0u) std::printf("    first diff region %zu byte %zu\n", first >> 32u, first & 0xFFFFFFFFu);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : cases()) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    if (argc != 6) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const auto a = tsim::elf_text(argv[2]), b = tsim::elf_text(argv[3]);
    for (const Case& c : cases())
        if (c.name == argv[4]) return check(api, a, b, c, uint32_t(std::atoi(argv[5]))) ? 0 : 1;
    return 2;
}
