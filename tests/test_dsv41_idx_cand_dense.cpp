// Candidate layers above 16K on the dense indexer: gathering each row's candidate slots from dense position scores
// must give idx_score_bf16's candidate scores bit for bit (host references from banz/core/key_search/mme_indexer.hpp).
// Rows hold different candidate lists, as from 16,384 positions on. Also reports how the matrix engine model
// (mme_indexer_bf16_cpu_ref, dense) gathered compares with the TPC model: that is the rounding question for the
// quality gate, printed, not asserted.
#include "banz/core/key_search/idx_cand_dense.hpp"
#include "banz/core/key_search/mme_indexer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

namespace cd  = banz::core::key_search::cand_dense;
namespace ref = banz::core::key_search::mme_indexer_ref;

constexpr uint32_t kR = 16, kH = 2, kB = 64, kMC = 48, kS = 8 * kMC, kSd = 640, kMB = 10;
constexpr float    kWScale = 1.0f / 64.0f;

struct Data {
    std::vector<uint16_t> q, w, keys;
    std::vector<int32_t>  pos, bt, cand;
};

uint16_t rnd_bf16(std::mt19937& g) {
    std::normal_distribution<float> n(0.0f, 1.0f);
    return ref::f32_to_bf16_rhne(n(g));
}

// Row r: kMC of its ceil(C / 8) blocks, ascending, its own last block always kept, a few rows keep fewer (-1 after).
std::vector<int32_t> cand_row(uint32_t C, uint32_t r, std::mt19937& g) {
    const uint32_t nb = (C + 7u) / 8u;
    std::vector<int32_t> all(nb - 1u);
    for (uint32_t i = 0; i + 1u < nb; ++i) all[i] = int32_t(i);
    std::shuffle(all.begin(), all.end(), g);
    const uint32_t keep = (r % 5u == 3u) ? kMC - 7u : kMC;
    std::vector<int32_t> row(all.begin(), all.begin() + (keep - 1u));
    row.push_back(int32_t(nb - 1u));
    std::sort(row.begin(), row.end());
    row.resize(kMC, -1);
    return row;
}

Data make_data() {
    std::mt19937 g(2026u);
    Data d;
    d.q.resize(size_t(kR) * kH * 128u);
    d.w.resize(size_t(kR) * kH);
    d.keys.resize(size_t(kMB) * kB * 128u);
    for (auto* v : {&d.q, &d.w, &d.keys})
        for (auto& x : *v) x = rnd_bf16(g);
    for (uint32_t r = 0; r < kR; ++r) {
        d.pos.push_back(r == 6u ? -1 : int32_t(600u + r));
        for (uint32_t b = 0; b < kMB; ++b) d.bt.push_back(int32_t(kMB - 1u - b));
        const auto row = cand_row(d.pos.back() < 0 ? 600u : uint32_t(d.pos.back() + 1), r, g);
        d.cand.insert(d.cand.end(), row.begin(), row.end());
    }
    return d;
}

size_t diff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i] ? 1u : 0u;
    return n;
}

uint32_t prefix_rows(const Data& d) {
    uint32_t n = 0;
    const int32_t* last = d.cand.data() + size_t(kR - 1u) * kMC;
    for (uint32_t r = 0; r < kR; ++r) {
        const int32_t* row = d.cand.data() + size_t(r) * kMC;
        bool pre = true;
        for (uint32_t j = 0; j < kMC && row[j] >= 0; ++j) pre = pre && row[j] == last[j];
        n += pre ? 1u : 0u;
    }
    return n;
}

// A card with no room left for the dense scratch: the step goes on with the TPC score (false, no error, no scratch held
// or a smaller one lost for good), whole and in windows; with room the scratch at hand is taken. The card here is not
// open, so it gives no block.
bool no_room_is_no_error() {
    namespace ks = banz::core::key_search;
    ::setenv("BANZ_DSV41_IDX_CAND_DENSE", "1", 1);
    ge::DirectScalCard  dev;
    ks::MmeIndexerCache c;
    ks::MmeIndexerPlanIndex pi;
    ks::MmeIndexerLayerPlan lp;
    c.cg_va           = 1ULL;
    pi.r_tile         = kR;
    lp.rows           = kR;
    lp.ratio          = 1u;
    lp.use_cand       = 1u;
    lp.bt_t.dim_1_size = 1u;
    std::vector<int32_t> pos(kR);
    for (uint32_t r = 0u; r < kR; ++r) pos[r] = int32_t(262144u - kR + r);
    const uint64_t need = uint64_t(262144u) * kR * sizeof(uint16_t);
    c.dense_hbm.dev_va = 1ULL << 32u;
    c.dense_hbm.bytes  = need;
    const bool taken   = c.windows_ready(dev, lp, pos.data(), kR, 0u);
    const bool quiet   = cd::no_room().line().empty();
    c.dense_hbm.bytes  = need - 256u;  // one step longer than the scratch at hand
    std::string err;
    const bool  ran = c.run_cand_dense(dev, pi, lp, 24, 16384u, kR, nullptr, 0u, pos.data(), pos.size(), 0u, &err, false, 0u);
    const bool  windows = c.windows_ready(dev, lp, pos.data(), kR, 2u);
    const std::string counts = cd::no_room().line();
    const bool  counted = quiet && cd::no_room().line().empty() &&
                         counts == "[STATS] key search: no room for the dense scratch, layers on the slow score since the start: card 0 1, card 2 1";
    std::printf("no room for the dense scratch: at hand %d, ran %d, windows %d, error \"%s\", said %d\n", taken, ran, windows,
                err.c_str(), c.logged_cand_fallback);
    std::printf("%s\n", counts.c_str());
    return counted && taken && !ran && !windows && err.empty() && c.logged_cand_fallback && !c.dense_hbm.valid();
}

}  // namespace

int main() {
    const bool room = no_room_is_no_error();
    const Data d    = make_data();
    std::vector<uint16_t> want(size_t(kR) * kS, 0u), dense(size_t(kR) * kSd, 0u), mme(size_t(kR) * kSd, 0u);
    ref::idx_score_bf16_cpu_ref(d.q.data(), d.w.data(), d.pos.data(), d.bt.data(), d.keys.data(), d.cand.data(),
                                want.data(), kR, kH, kS, kB, kMB, kMC, 1u, true, kWScale);
    ref::idx_score_bf16_cpu_ref(d.q.data(), d.w.data(), d.pos.data(), d.bt.data(), d.keys.data(), nullptr,
                                dense.data(), kR, kH, kSd, kB, kMB, 0u, 1u, false, kWScale);
    ref::mme_indexer_bf16_cpu_ref(d.q.data(), d.w.data(), d.pos.data(), d.bt.data(), d.keys.data(), nullptr,
                                  mme.data(), kR, kH, kSd, kB, kMB, kMB, 0u, 1u, false, kWScale, kR, 128u, 0u);
    const cd::GatherShape sh{kR, kS, kSd, kMC, kB, kMB, 1u};
    std::vector<uint16_t> got(want.size(), 0u), got_mme(want.size(), 0u);
    cd::gather_ref(dense.data(), d.pos.data(), d.cand.data(), got.data(), sh);
    cd::gather_ref(mme.data(), d.pos.data(), d.cand.data(), got_mme.data(), sh);
    const size_t bad = diff(got, want), bad_mme = diff(got_mme, want);
    const uint32_t pre = prefix_rows(d);
    std::printf("rows prefix of the last row: %u of %u (the MME prefix test would refuse)\n", pre, kR);
    std::printf("dense TPC ref gathered vs idx_score_bf16 candidate ref: %zu of %zu values differ\n", bad, want.size());
    std::printf("dense MME ref gathered vs idx_score_bf16 candidate ref: %zu of %zu values differ (rounding, info)\n",
                bad_mme, want.size());
    const bool ok = bad == 0u && pre < kR && room;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
