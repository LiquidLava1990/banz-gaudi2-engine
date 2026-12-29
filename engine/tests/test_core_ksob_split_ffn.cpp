// CTest test_core_ksob_split_ffn: when the kSob exchange splits the FFN all reduce of a step
// (roce_ksob_split_ffn_for, banz/core/exchange_ksob.hpp). Rows 8, 23, 24, 25, 32 and 48 padded to their row bucket
// first (9 to 16 rows as well, in a list with size 16), modes 1 and 2 (and 0), with and without the small batch expert path (VMoE), on 1, 2, 4 and 8 cards, against a
// table written out by hand; then roce_ksob_split_ffn_active reads its two switches once per process. Host only.
#include "banz/core/exchange_ksob.hpp"
#include "banz/step_executor.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

namespace ks = banz::dsv41;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint32_t kRows[]  = {8u, 23u, 24u, 25u, 32u, 48u};
constexpr uint32_t kWorld[] = {1u, 2u, 4u, 8u};

// One row of the table: the switches, the VMoE path, and per entry of kRows '1' (split) or '0' on 2 or more cards.
struct Case {
    int         mode;
    uint32_t    min_rows;
    bool        vmoe;
    const char* want;
};

constexpr Case kCases[] = {
    {2, 24u, false, "011111"},  // live: 23 pads to 24
    {2, 25u, false, "000111"},  // 23 pads to 24 (below), 25 pads to 32
    {2, 64u, false, "000000"},  // the default minimum
    {2, 0u, false, "111111"},   // every bucket
    {2, 64u, true, "111111"},   // VMoE always splits
    {1, 24u, false, "000000"},  // mode 1 ignores the minimum
    {1, 24u, true, "111111"},
    {0, 0u, true, "000000"},    // off
};

void check_buckets() {
    const uint32_t want[] = {8u, 24u, 24u, 32u, 32u, 48u};
    for (size_t i = 0; i < 6u; ++i) {
        check(banz::padded_row_bucket(kRows[i]) == want[i],
              "rows " + std::to_string(kRows[i]) + " pad to " + std::to_string(want[i]));
    }
}

void check_table() {
    for (const Case& c : kCases) {
        for (const uint32_t world : kWorld) {
            for (size_t i = 0; i < 6u; ++i) {
                const uint32_t bucket = banz::padded_row_bucket(kRows[i]);
                const bool     want   = world > 1u && c.want[i] == '1';
                const bool     got    = ks::roce_ksob_split_ffn_for(c.mode, c.min_rows, bucket, c.vmoe, world);
                check(got == want, "mode " + std::to_string(c.mode) + " min " + std::to_string(c.min_rows) +
                                       (c.vmoe ? " vmoe" : " no vmoe") + " cards " + std::to_string(world) +
                                       " rows " + std::to_string(kRows[i]) + (want ? " splits" : " keeps one phase"));
            }
        }
    }
}

// 2 chats run 12 rows in size 16: a minimum of 24 leaves that size in one phase, 16 splits it, size 8 stays as it is.
void check_size_16() {
    const uint32_t        list[] = {1u, 6u, 8u, 16u, 24u, 32u, 48u};
    banz::BucketProvider  sizes;
    std::string           err;
    check(banz::BucketProvider::over(list, sizes, &err), "the size list with 16: " + err);
    for (uint32_t rows = 9u; rows <= 16u; ++rows) {
        const uint32_t    b   = sizes.bucket(rows);
        const std::string tag = std::to_string(rows) + " rows in size " + std::to_string(b);
        check(b == 16u, tag);
        check(!ks::roce_ksob_split_ffn_for(2, 24u, b, false, 4u), tag + ": minimum 24 keeps one phase");
        check(ks::roce_ksob_split_ffn_for(2, 16u, b, false, 4u), tag + ": minimum 16 splits");
    }
    for (const uint32_t rows : {6u, 8u}) {
        check(!ks::roce_ksob_split_ffn_for(2, 16u, sizes.bucket(rows), false, 4u), "minimum 16 leaves small sizes");
    }
}

// The per step reader keeps the values it read first, as live sets them.
void check_read_once() {
    ::setenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN", "2", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_MIN_ROWS", "24", 1);
    check(ks::roce_ksob_split_ffn_active(24u, false, 4u), "live switches: bucket 24 splits on 4 cards");
    check(!ks::roce_ksob_split_ffn_active(8u, false, 4u), "live switches: bucket 8 keeps one phase");
    check(!ks::roce_ksob_split_ffn_active(48u, false, 1u), "one card never splits");
    ::setenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN", "0", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_MIN_ROWS", "64", 1);
    check(ks::roce_ksob_split_ffn_active(24u, false, 4u), "a later switch change is not read again");

    // Two values taking turns in one start (BANZ_CORE_AB): bucket 16 splits only on the side with 16.
    std::string why;
    check(ks::g_split_ffn_min_rows.open("24", "16", why), "the smallest split bucket may take turns");
    check(!ks::roce_ksob_split_ffn_active(16u, false, 4u), "side a (24): bucket 16 keeps one phase");
    ks::g_split_ffn_min_rows.turn(1u);
    check(ks::roce_ksob_split_ffn_active(16u, false, 4u) && !ks::roce_ksob_split_ffn_active(8u, false, 4u),
          "side b (16): bucket 16 splits, bucket 8 does not");
    ks::g_split_ffn_min_rows.turn(0u);
    check(!ks::roce_ksob_split_ffn_active(16u, false, 4u), "back on side a");
    ks::g_split_ffn_min_rows.close();
    check(!ks::roce_ksob_split_ffn_active(16u, false, 4u), "closed: the value read at the start");
}

}  // namespace

int main() {
    check_buckets();
    check_table();
    check_size_16();
    check_read_once();
    std::printf("test_core_ksob_split_ffn: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
