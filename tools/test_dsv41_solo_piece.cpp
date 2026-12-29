// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_SOLO_PIECE on a DeepSeek rank (tools/banz_dsv41_session.hpp solo_piece_shape): unset keeps the launch
// shape; set, a slot's launch, window rings and compressor tails take the solo rows while the shared piece, and so the
// truncate room the reuse and the ladder use, stay the prefill chunk's; every refusal names what to set. Host only.
#include "banz_dsv41_session.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

namespace dw = banz::dsv41;
namespace se = banz::dsv41::session;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::printf("FAIL %s\n", what.c_str());
}

// A rank as launch_shape leaves it: 2,048 row chunks and pieces, buckets up to `max_bucket`.
void fill_rank(se::Rank& r, se::Config& cfg, uint32_t max_bucket, uint32_t chunk = 2048u) {
    r.cfg        = &cfg;
    r.max_bucket = max_bucket;
    r.chunk      = chunk;
    r.piece      = chunk;
}

// `value` for the switch (nullptr: unset), then the shape; `err` the refusal.
bool shape(se::Rank& r, const char* value, std::string& err) {
    if (value == nullptr) ::unsetenv(banz::core::serve::solo_piece::kEnvSwitch);
    else ::setenv(banz::core::serve::solo_piece::kEnvSwitch, value, 1);
    err.clear();
    const bool ok = se::solo_piece_shape(r, err);
    ::unsetenv(banz::core::serve::solo_piece::kEnvSwitch);
    return ok;
}

void test_shape() {
    se::Config  cfg;
    cfg.split = true;
    std::string err;
    se::Rank    off;
    fill_rank(off, cfg, 4096u);
    check(shape(off, nullptr, err) && off.chunk == 2048u && off.piece == 2048u, "unset: the launch shape as today");
    se::Rank zero;
    fill_rank(zero, cfg, 4096u);
    check(shape(zero, "0", err) && zero.chunk == 2048u, "0: off");
    se::Rank small;
    fill_rank(small, cfg, 4096u);
    check(shape(small, "2048", err) && small.chunk == 2048u, "rows not above the piece: nothing widens");
    se::Rank on;
    fill_rank(on, cfg, 4096u);
    check(shape(on, "4096", err) && on.chunk == 4096u && on.piece == 2048u, "4096: chunk 4,096, shared piece 2,048");
    check(se::ring_rows(on) == 128u + 4096u && se::ring_rows(off) == 128u + 2048u, "rings: window plus the solo rows");
    check(se::tail_rows(on.chunk) > se::tail_rows(off.chunk), "compressor tails grow with the solo rows");

    se::Rank low;
    fill_rank(low, cfg, 2048u);
    check(!shape(low, "4096", err) && err.find("BANZ_DSV41_MAX_BATCH_BUCKET") != std::string::npos && low.chunk == 2048u,
          "largest bucket 2,048: refused naming BANZ_DSV41_MAX_BATCH_BUCKET (" + err + ")");
    se::Rank odd;
    fill_rank(odd, cfg, 4096u);
    check(!shape(odd, "3000", err) && err.find("BANZ_CORE_SOLO_PIECE=3000") != std::string::npos,
          "3,000 rows: refused, no row bucket of its own");
    se::Rank bad;
    fill_rank(bad, cfg, 4096u);
    check(!shape(bad, "yes", err) && err.find("BANZ_CORE_SOLO_PIECE") != std::string::npos, "a bad value refused");
    se::Rank unlisted;
    fill_rank(unlisted, cfg, 4096u, 512u);
    check(!shape(unlisted, "1024", err) && err.find("BANZ_DSV41_BUCKETS") != std::string::npos,
          "rows outside BANZ_DSV41_BUCKETS refused (" + err + ")");
}

// The truncate room the runner hands the loop (Crew::note_verify_depth) comes from the shared piece: the same 2,031
// rows as today with 4,224 row rings; the solo chunk itself would give 4,079.
void test_truncate_room_kept() {
    dw::StepViews v;
    dw::DenseKvVa kv;
    kv.window = 128u;
    kv.ring   = 128u + 4096u;
    v.kv.push_back(kv);
    const se::ChunkLimits shared = se::chunk_limits(v, 2048u, 4096u);
    const se::ChunkLimits solo   = se::chunk_limits(v, 4096u, 4096u);
    check(shared.ring_room - 1u - 16u == 2031u, "shared piece: truncate room 2,031 as today");
    check(solo.ring_room == 4096u && se::piece_rows(solo, 0, 4096u) == 4096u, "a solo launch holds 4,096 rows");
}

}  // namespace

int main() {
    ::setenv("BANZ_DSV41_BUCKETS", "1,8,512,2048,4096", 1);  // read once by allowed_buckets
    test_shape();
    test_truncate_room_kept();
    std::printf("%s: %d passed, %d failed\n", g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
