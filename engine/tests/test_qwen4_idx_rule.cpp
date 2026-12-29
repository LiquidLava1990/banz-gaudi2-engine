// CPU test of the index bookkeeping for the model's rule: prompt launches, ring positions of an unfinished group, coverage.
#include "banz/qwen4_idx_rule.hpp"

#include <algorithm>
#include <cstdio>

namespace ir = banz::qwen4::idx_rule;
static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

static void launches() {
    const auto big = ir::prompt_launches(4096u), small = ir::prompt_launches(2u);
    check(big[0].first == 0u && big[0].grid == 4096u && (big[0].flags & ir::kKeys) && !(big[0].flags & ir::kSaveRing), "keys of all rows first");
    check(big[1].first == 4032u && big[1].grid == 64u && (big[1].flags & ir::kSaveRing) && !(big[1].flags & ir::kKeys), "then the last 64 raw keys");
    check(small[1].first == 0u && small[1].grid == 2u, "a piece shorter than the ring saves all its rows");
    check((ir::step_flags(false) & ir::kQueries) == 0u && (ir::step_flags(true) & ir::kQueries) != 0u, "queries only for a step that picks");
}

static void unfinished_group() {
    check(ir::unfinished(4300u, 2u).bytes == 0u, "a finished group needs no raw keys");
    const auto u = ir::unfinished(4303u, 2u);
    check(u.bytes == 3u * 256u && u.ring_offset == (2ull * 64u + 4300u % 64u) * 256u, "three raw keys at their ring places");
    bool inside = true;
    for (uint32_t len = 1u; len < 300u; ++len) {
        const auto x = ir::unfinished(len, 0u);
        inside = inside && x.ring_offset + x.bytes <= uint64_t(ir::kRing) * ir::kKeyBytes;
    }
    check(inside, "never past the ring's end");
    check(ir::group_key_bytes(4303u) == 1075ull * 256u, "only finished groups are copied");
}

static void coverage() {
    ir::Coverage c;
    c.configure(2u);
    c.wrote(0u, 0u, 4096u);
    c.wrote(0u, 4096u, 8u);
    check(c.covers(0u, 4104u) && !c.covers(0u, 4105u), "pieces and steps join up");
    c.wrote(0u, 4099u, 8u);
    check(c.covers(0u, 4107u) && !c.covers(0u, 4108u), "rejected drafts are written again");
    c.wrote(0u, 5000u, 8u);
    check(!c.covers(0u, 5008u), "a gap is not covered");
    c.copy(0u, 1u, 4001u);
    check(c.covers(1u, 4001u) && !c.covers(1u, 4002u), "a copied chat is covered up to the copy");
    c.cut(0u, 100u);
    c.wrote(0u, 101u, 1u);
    check(c.covers(0u, 100u) && !c.covers(0u, 101u), "a cut chat goes on from the cut only");
    c.wrote_layer(3u, 1u, 4001u, 7u);
    check(!c.covers(1u, 4008u), "one layer alone does not cover a chat");
    c.clear();
    check(!c.covers(1u, 1u) && !c.covers(7u, 0u), "cleared and unknown slots are not covered");
}

// A padding row of a decode step writes token 0's place in the ring of the slot it borrows.
static void borrowed_slot() {
    ir::Coverage c;
    c.configure(2u);
    c.wrote(0u, 0u, 4108u);
    c.borrowed(0u);
    check(c.covers(0u, 4100u) && c.covers(0u, 4096u), "a chat that needs no raw key at ring place 0 goes on");
    check(!c.covers(0u, 4097u) && !c.covers(0u, 4099u), "a chat whose open group holds ring place 0 does not");
    c.wrote(0u, 4100u, 8u);
    check(c.covers(0u, 4108u) && c.covers(0u, 4097u), "its next step clears the mark");
    c.borrowed(0u);
    c.wrote(0u, 4098u, 8u);
    check(!c.covers(0u, 4106u), "no picks after a group with a lost raw key");
    ir::Coverage d;
    d.configure(2u);
    d.wrote(0u, 0u, 4099u);
    d.borrowed(0u);
    d.restored(0u, 4099u);
    check(d.covers(0u, 4099u), "restored raw keys clear the mark");
}

// A prompt read the way the runner does it: pieces of 4,096 rows, each layer after another.
static void read_prompt(ir::Coverage& c, uint32_t slot, uint32_t from, uint32_t len) {
    for (uint32_t pos = from; pos < len; pos += 4096u) {
        const uint32_t rows = std::min(4096u, len - pos);
        for (uint32_t layer = 0u; layer < ir::kLayers; ++layer) c.wrote_layer(layer, slot, pos, rows);
    }
}

// Card 7, 12-23: a slot borrowed by padding after its chat ended kept the mark through the next chat's prompt read, so a
// next chat of 39,297 tokens (39,297 mod 64 = 1) lost its picks for good and every step holding it read all 39K tokens.
static void borrow_before_prompt() {
    ir::Coverage c;
    c.configure(8u);
    c.wrote(0u, 0u, 4400u);
    c.cut(0u, 0u);
    c.borrowed(0u);
    read_prompt(c, 0u, 0u, 39297u);
    check(c.covers(0u, 39297u), "a prompt read writes ring place 0 again: a borrow before it is no loss");
    c.wrote(0u, 39297u, 8u);
    check(c.covers(0u, 39305u), "the new chat's steps keep their picks");
    check(c.gap(0u, 39305u) == ir::Gap::kNone, "and name no gap");

    read_prompt(c, 1u, 0u, 39297u);
    c.borrowed(1u);
    read_prompt(c, 1u, 39297u, 39298u);
    check(!c.covers(1u, 39298u), "a last piece that misses ring place 0 keeps a borrow after the piece before");
    check(c.gap(1u, 39298u) == ir::Gap::kRawKeyLost, "that gap is named a lost raw key");
    check(c.gap(1u, 40000u) == ir::Gap::kKeysBehind, "a chat past its keys is named keys behind");
    check(c.gap(9u, 1u) == ir::Gap::kUnknownSlot, "a slot past the table is named");
    check(!c.wrote(1u, 39298u, 1u) && c.raw_key_losses() == 1u, "a step that meets the lost key reports and counts it");
    check(c.wrote(0u, 39305u, 8u), "a step without a loss reports none");
}

int main() {
    launches();
    unfinished_group();
    coverage();
    borrowed_slot();
    borrow_before_prompt();
    std::printf("idx rule: %d failed\n", failures);
    return failures != 0;
}
