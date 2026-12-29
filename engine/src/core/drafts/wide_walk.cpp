// Wide drafter walk (wide_walk.hpp): top select by block maxima, the pair bound table, the bounded walk step.
#include "banz/core/drafts/wide_walk.hpp"

#include "banz/core/drafts/fast_walk.hpp"
#include "walk_rules.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BANZ_WIDE_WALK_X86 1
#endif

namespace banz::core::drafts {
namespace {

constexpr uint32_t kBlock    = 16u;   // one 512 bit vector of logits
constexpr uint32_t kPrevs    = 8u;    // prev tokens a pass of the bound kernel
constexpr uint32_t kTileRows = 512u;  // succ rows a tile (512 KiB at rank 256), kept in L2 over a thread's prevs
constexpr float    kNegInf   = -std::numeric_limits<float>::infinity();

bool accept(float x, bool reject_inf) noexcept { return reject_inf ? std::isfinite(x) : !std::isnan(x); }

bool avx512() noexcept {
#ifdef BANZ_WIDE_WALK_X86
    static const bool on = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") != 0;
    }();
    return on;
#else
    return false;
#endif
}

void block_max_scalar(const float* row, uint32_t first, uint32_t n, bool reject_inf, float* bmax) noexcept {
    for (uint32_t b = first; b * kBlock < n; ++b) {
        float m = kNegInf;
        for (uint32_t i = b * kBlock; i < std::min(n, (b + 1u) * kBlock); ++i) {
            if (accept(row[i], reject_inf) && row[i] > m) m = row[i];
        }
        bmax[b] = m;
    }
}

#ifdef BANZ_WIDE_WALK_X86
__attribute__((target("avx512f"))) void block_max_avx512(const float* row, uint32_t n, bool reject_inf,
                                                          float* bmax) noexcept {
    const uint32_t full = n / kBlock;
    const __m512   lo   = _mm512_set1_ps(-std::numeric_limits<float>::max());
    const __m512   hi   = _mm512_set1_ps(std::numeric_limits<float>::max());
    for (uint32_t b = 0u; b < full; ++b) {
        const __m512 v = _mm512_loadu_ps(row + size_t(b) * kBlock);
        const __mmask16 ok = reject_inf ? __mmask16(_mm512_cmp_ps_mask(v, lo, _CMP_GE_OQ) &
                                                    _mm512_cmp_ps_mask(v, hi, _CMP_LE_OQ))
                                        : _mm512_cmp_ps_mask(v, v, _CMP_EQ_OQ);
        bmax[b] = _mm512_mask_reduce_max_ps(ok, v);
    }
    block_max_scalar(row, full, n, reject_inf, bmax);
}
#endif

void block_max(const float* row, uint32_t n, bool reject_inf, float* bmax) noexcept {
#ifdef BANZ_WIDE_WALK_X86
    if (avx512()) return block_max_avx512(row, n, reject_inf, bmax);
#endif
    block_max_scalar(row, 0u, n, reject_inf, bmax);
}

// The k-th largest of `vals` (k at least 1, at most the size).
float kth_largest(const float* vals, size_t size, uint32_t k) {
    thread_local std::vector<float> tmp;
    tmp.assign(vals, vals + size);
    std::nth_element(tmp.begin(), tmp.begin() + std::ptrdiff_t(k - 1u), tmp.end(), std::greater<float>());
    return tmp[k - 1u];
}

// Every accepted element of block `b` at or above `floor`, in id order.
void collect_scalar(const float* row, uint32_t n, uint32_t b, float floor, bool reject_inf,
                    std::vector<TopCand>& out) {
    for (uint32_t i = b * kBlock; i < std::min(n, (b + 1u) * kBlock); ++i) {
        if (accept(row[i], reject_inf) && row[i] >= floor) out.push_back(TopCand{row[i], int32_t(i)});
    }
}

#ifdef BANZ_WIDE_WALK_X86
// The same for whole blocks, one compare a block; NaN fails the compare, +inf is cut by the upper limit when asked.
__attribute__((target("avx512f"))) void collect_avx512(const float* row, uint32_t b, float floor, bool reject_inf,
                                                        std::vector<TopCand>& out) {
    const __m512 v  = _mm512_loadu_ps(row + size_t(b) * kBlock);
    __mmask16    ok = _mm512_cmp_ps_mask(v, _mm512_set1_ps(floor), _CMP_GE_OQ);
    if (reject_inf) ok &= _mm512_cmp_ps_mask(v, _mm512_set1_ps(std::numeric_limits<float>::max()), _CMP_LE_OQ);
    for (uint32_t m = ok; m != 0u; m &= m - 1u) {
        const uint32_t i = b * kBlock + uint32_t(__builtin_ctz(m));
        out.push_back(TopCand{row[i], int32_t(i)});
    }
}
#endif

void collect(const float* row, uint32_t n, const std::vector<float>& bmax, float floor, bool reject_inf,
             std::vector<TopCand>& out) {
    const bool wide = avx512() && floor != kNegInf;
    for (uint32_t b = 0u; b < bmax.size(); ++b) {
        if (floor != kNegInf && !(bmax[b] >= floor)) continue;
#ifdef BANZ_WIDE_WALK_X86
        if (wide && (b + 1u) * kBlock <= n) {
            collect_avx512(row, b, floor, reject_inf, out);
            continue;
        }
#endif
        collect_scalar(row, n, b, floor, reject_inf, out);
    }
    (void)wide;
}

// The best k of `all` (collected in id order) into out: every one above the k-th value, then the ones equal to it in
// id order (the lower ids win a tie).
uint32_t best_k(const std::vector<TopCand>& all, uint32_t k, TopCand* out) {
    if (all.size() <= k) {
        std::copy(all.begin(), all.end(), out);
        return uint32_t(all.size());
    }
    thread_local std::vector<float> vals;
    vals.resize(all.size());
    for (size_t i = 0u; i < all.size(); ++i) vals[i] = all[i].val;
    const float tau     = kth_largest(vals.data(), vals.size(), k);
    uint32_t    above   = 0u;
    for (const TopCand& c : all) above += c.val > tau;
    uint32_t ties = k - above, n = 0u;
    for (const TopCand& c : all) {
        if (c.val > tau || (c.val == tau && ties > 0u && ties--)) out[n++] = c;
    }
    return n;
}

}  // namespace

uint32_t top_select(const float* row, uint32_t n, uint32_t k, bool reject_inf, TopCand* out,
                    std::vector<TopCand>& scratch) {
    return fast_walk_on() ? fast_select(row, n, k, reject_inf, out, scratch)
                          : plain_select(row, n, k, reject_inf, out, scratch);
}

uint32_t plain_select(const float* row, uint32_t n, uint32_t k, bool reject_inf, TopCand* out,
                      std::vector<TopCand>& scratch) {
    if (row == nullptr || out == nullptr || n == 0u || k == 0u) return 0u;
    thread_local std::vector<float> bmax;
    bmax.resize((n + kBlock - 1u) / kBlock);
    block_max(row, n, reject_inf, bmax.data());
    // Floor: the k-th largest block maximum (k blocks hold an element at or above it, so every one of the top k
    // reaches it); -inf when there are not more blocks than k (then every accepted element is collected).
    const float floor = k < bmax.size() ? kth_largest(bmax.data(), bmax.size(), k) : kNegInf;
    scratch.clear();
    collect(row, n, bmax, floor, reject_inf, scratch);
    const uint32_t keep = best_k(scratch, k, out);
    std::make_heap(out, out + keep, worse);
    return keep;
}

namespace {

float dot_scalar(const float* a, const float* b, uint32_t n) noexcept {
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) s += a[i] * b[i];
    return s;
}

// Running max of pred[p] . succ[c] for up to kPrevs prevs `p` over succ rows [c0, c1).
void bound_pass_scalar(const banz::spec::PairTables& t, const uint32_t* p, uint32_t np, uint32_t c0, uint32_t c1,
                       float* best) noexcept {
    for (uint32_t c = c0; c < c1; ++c) {
        const float* s = t.succ + size_t(c) * t.rank;
        for (uint32_t j = 0u; j < np; ++j) best[j] = std::max(best[j], dot_scalar(t.pred + size_t(p[j]) * t.rank, s, t.rank));
    }
}

#ifdef BANZ_WIDE_WALK_X86
__attribute__((target("avx512f,fma"))) void bound_pass_avx512(const banz::spec::PairTables& t, const uint32_t* p,
                                                               uint32_t np, uint32_t c0, uint32_t c1,
                                                               float* best) noexcept {
    const float* pr[kPrevs];
    for (uint32_t j = 0u; j < kPrevs; ++j) pr[j] = t.pred + size_t(p[std::min(j, np - 1u)]) * t.rank;
    for (uint32_t c = c0; c < c1; ++c) {
        const float* s = t.succ + size_t(c) * t.rank;
        __m512       acc[kPrevs];
        for (uint32_t j = 0u; j < kPrevs; ++j) acc[j] = _mm512_setzero_ps();
        for (uint32_t r = 0u; r < t.rank; r += 16u) {
            const __m512 sv = _mm512_loadu_ps(s + r);
            for (uint32_t j = 0u; j < kPrevs; ++j) acc[j] = _mm512_fmadd_ps(_mm512_loadu_ps(pr[j] + r), sv, acc[j]);
        }
        for (uint32_t j = 0u; j < np; ++j) best[j] = std::max(best[j], _mm512_reduce_add_ps(acc[j]));
    }
}
#endif

void bound_pass(const banz::spec::PairTables& t, const uint32_t* p, uint32_t np, uint32_t c0, uint32_t c1,
                float* best) noexcept {
#ifdef BANZ_WIDE_WALK_X86
    if (avx512() && t.rank % 16u == 0u) return bound_pass_avx512(t, p, np, c0, c1, best);
#endif
    bound_pass_scalar(t, p, np, c0, c1, best);
}

float norm(const float* v, uint32_t n) noexcept { return std::sqrt(dot_scalar(v, v, n)); }

// The CPUs this process may run on (its affinity mask, so a container's cpuset counts), else the hardware threads.
unsigned usable_cpus() noexcept {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) return unsigned(CPU_COUNT(&set));
#endif
    return std::thread::hardware_concurrency();
}

// Prevs [lo, hi): succ tiles outside, blocks of kPrevs inside, so each tile is read from memory once a thread.
void bound_range(const banz::spec::PairTables& t, uint32_t lo, uint32_t hi, float succ_max, float* out) {
    std::vector<float> best(size_t(hi - lo), kNegInf);
    uint32_t           ids[kPrevs];
    for (uint32_t c0 = 0u; c0 < t.vocab; c0 += kTileRows) {
        const uint32_t c1 = std::min(t.vocab, c0 + kTileRows);
        for (uint32_t p = lo; p < hi; p += kPrevs) {
            const uint32_t np = std::min(kPrevs, hi - p);
            for (uint32_t j = 0u; j < np; ++j) ids[j] = p + j;
            bound_pass(t, ids, np, c0, c1, best.data() + (p - lo));
        }
    }
    // Rounding margin: an fp32 dot of `rank` terms in another order differs by at most about rank x eps x
    // sum |p_r s_r| <= rank x eps x |p| x max |s|; doubled.
    const float eps = std::numeric_limits<float>::epsilon();
    for (uint32_t p = lo; p < hi; ++p) {
        const float margin = 2.0f * float(t.rank) * eps * norm(t.pred + size_t(p) * t.rank, t.rank) * succ_max + 1e-6f;
        out[p] = best[p - lo] + margin;
    }
}

}  // namespace

bool PairMax::build(const banz::spec::PairTables& t, unsigned threads) {
    bound_.clear();
    if (!t.ready()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (threads == 0u) threads = std::clamp(usable_cpus(), 1u, 32u);
    float succ_max = 0.0f;
    for (uint32_t c = 0u; c < t.vocab; ++c) succ_max = std::max(succ_max, norm(t.succ + size_t(c) * t.rank, t.rank));
    std::vector<float>       out(t.vocab, 0.0f);
    std::vector<std::thread> pool;
    const uint32_t           per = (t.vocab + threads - 1u) / threads;
    for (uint32_t lo = 0u; lo < t.vocab; lo += per) {
        pool.emplace_back(bound_range, std::cref(t), lo, std::min(t.vocab, lo + per), succ_max, out.data());
    }
    for (std::thread& th : pool) th.join();
    bound_    = std::move(out);
    build_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

namespace {

// The segment whose heap top ranks first (global unary order), -1 when every heap is empty.
int best_segment(const std::vector<TopCand>& work, const std::vector<Segment>& segs) noexcept {
    int best = -1;
    for (size_t i = 0u; i < segs.size(); ++i) {
        if (segs[i].size == 0u) continue;
        if (best < 0 || worse(work[segs[size_t(best)].begin], work[segs[i].begin])) best = int(i);
    }
    return best;
}

TopCand pop_top(std::vector<TopCand>& work, Segment& seg) {
    const auto first = work.begin() + std::ptrdiff_t(seg.begin);
    std::pop_heap(first, first + std::ptrdiff_t(seg.size), worse);
    seg.size -= 1u;
    return work[seg.begin + seg.size];
}

constexpr uint32_t kAhead = 8u;  // candidates taken from the heaps at once, their pair rows loaded together

// The next up to kAhead candidates in global unary order (at most `room`), their pair rows asked for ahead.
uint32_t take_ahead(const banz::spec::PairTables& t, std::vector<TopCand>& work, std::vector<Segment>& segs,
                    uint32_t room, TopCand* ahead) {
    uint32_t n = 0u;
    for (int s = -1; n < std::min(room, kAhead) && (s = best_segment(work, segs)) >= 0;) ahead[n++] = pop_top(work, segs[size_t(s)]);
    for (uint32_t i = 0u; i < n; ++i) ask_pair_row(t, ahead[i].id);
    return n;
}

}  // namespace

Pick lazy_pick(const banz::spec::PairTables& t, const PairMax& pm, DotFn dot, std::vector<TopCand>& work,
               std::vector<Segment>& segs, uint32_t width, uint32_t head, int32_t prev) {
    return fast_walk_on() ? fast_pick(t, pm, dot, work, segs, width, head, prev)
                          : plain_pick(t, pm, dot, work, segs, width, head, prev);
}

Pick plain_pick(const banz::spec::PairTables& t, const PairMax& pm, DotFn dot, std::vector<TopCand>& work,
                std::vector<Segment>& segs, uint32_t width, uint32_t head, int32_t prev) {
    StepScore step(t, pm, dot, head, prev);
    TopCand   ahead[kAhead];
    for (uint32_t i = 0u, n = 0u; step.visited() < width; ++i) {
        if (i == n && (i = 0u, n = take_ahead(t, work, segs, width - step.visited(), ahead)) == 0u) break;
        if (!step.visit(ahead[i])) break;
    }
    return step.finish();
}

}  // namespace banz::core::drafts
