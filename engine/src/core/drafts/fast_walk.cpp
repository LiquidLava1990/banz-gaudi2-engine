// Fast drafter walk (fast_walk.hpp): vector select, radix ordered walk step.
#include "banz/core/drafts/fast_walk.hpp"

#include "banz/core/ab_switch.hpp"
#include "walk_rules.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BANZ_FAST_WALK_X86 1
#endif

namespace banz::core::drafts {

bool parse_fast_walk(const char* text) noexcept { return text != nullptr && std::strcmp(text, "1") == 0; }

namespace {
ab::Live<bool> g_fast_walk_turns{kFastWalkEnv, ab::parse_01};

bool own_fast_walk() noexcept {
    static const bool on = parse_fast_walk(std::getenv(kFastWalkEnv));
    return on;
}
}  // namespace

bool fast_walk_on() noexcept { return g_fast_walk_turns.pick(own_fast_walk()); }

bool fast_walk_any_on() noexcept {
    return g_fast_walk_turns.any(own_fast_walk(), [](bool on) { return on; });
}

#ifdef BANZ_FAST_WALK_X86
namespace {

#define BANZ_FAST_WALK_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))

constexpr uint32_t kLane  = 16u;           // floats a vector
constexpr uint32_t kGroup = 16u * kLane;   // elements whose lane wise maxima are 16 strided blocks
constexpr uint32_t kAsk   = 24u;           // pair rows asked for ahead of the one scored
constexpr float    kNegInf = -std::numeric_limits<float>::infinity();

// The lanes that count: finite ones, or all but NaN.
BANZ_FAST_WALK_TARGET inline __mmask16 taken(__m512 v, bool reject_inf) noexcept {
    if (!reject_inf) return _mm512_cmp_ps_mask(v, v, _CMP_ORD_Q);
    const __m512 top = _mm512_set1_ps(std::numeric_limits<float>::max());
    return _mm512_cmp_ps_mask(_mm512_abs_ps(v), top, _CMP_LE_OQ);
}

BANZ_FAST_WALK_TARGET inline __m512 load_part(const float* p, uint32_t n) noexcept {
    return n >= kLane ? _mm512_loadu_ps(p) : _mm512_mask_loadu_ps(_mm512_set1_ps(kNegInf), __mmask16((1u << n) - 1u), p);
}

// Writes the elements of a[0..n) above and below `pivot` to `hi` and `lo`; returns how many (the rest equal it).
BANZ_FAST_WALK_TARGET std::array<uint32_t, 2> split(const float* a, uint32_t n, float pivot, float* hi, float* lo) noexcept {
    const __m512 pv = _mm512_set1_ps(pivot);
    uint32_t     nh = 0u, nl = 0u;
    for (uint32_t i = 0u; i < n; i += kLane) {
        const __mmask16 in = n - i >= kLane ? __mmask16(0xFFFFu) : __mmask16((1u << (n - i)) - 1u);
        const __m512    v  = _mm512_maskz_loadu_ps(in, a + i);
        const __mmask16 h  = _mm512_mask_cmp_ps_mask(in, v, pv, _CMP_GT_OQ);
        const __mmask16 l  = _mm512_mask_cmp_ps_mask(in, v, pv, _CMP_LT_OQ);
        _mm512_storeu_ps(hi + nh, _mm512_maskz_compress_ps(h, v));
        _mm512_storeu_ps(lo + nl, _mm512_maskz_compress_ps(l, v));
        nh += uint32_t(__builtin_popcount(h));
        nl += uint32_t(__builtin_popcount(l));
    }
    return {nh, nl};
}

float median3(float a, float b, float c) noexcept { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }

// The k-th largest of vals[0..n) (1 <= k <= n, no NaN). Every split drops the pivot, so it ends.
float kth_value(const float* vals, uint32_t n, uint32_t k) {
    thread_local std::vector<float> buf[3];
    for (std::vector<float>& b : buf) b.resize(std::max<size_t>(b.size(), size_t(n) + kLane));
    std::copy_n(vals, n, buf[0].data());
    float *cur = buf[0].data(), *hi = buf[1].data(), *lo = buf[2].data();
    while (n > 32u) {
        const float pivot   = median3(cur[n / 4u], cur[n / 2u], cur[n - 1u - n / 4u]);
        const auto [nh, nl] = split(cur, n, pivot, hi, lo);
        if (k > nh && k <= n - nl) return pivot;
        const bool up = k <= nh;
        if (!up) k -= n - nl;
        n = up ? nh : nl;
        std::swap(cur, up ? hi : lo);
    }
    std::nth_element(cur, cur + (k - 1u), cur + n, [](float a, float b) noexcept { return a > b; });
    return cur[k - 1u];
}

// Lane wise maxima over groups of 16 vectors: every value is the maximum of its own up to 16 elements.
BANZ_FAST_WALK_TARGET void strided_max(const float* row, uint32_t n, bool reject_inf, float* out) noexcept {
    for (uint32_t g = 0u; g < n; g += kGroup, out += kLane) {
        __m512 m = _mm512_set1_ps(kNegInf);
        for (uint32_t i = g; i < std::min(n, g + kGroup); i += kLane) {
            const __m512 v = load_part(row + i, n - i);
            m              = _mm512_mask_max_ps(m, taken(v, reject_inf), m, v);
        }
        _mm512_storeu_ps(out, m);
    }
}

// Bit i of words[i / 64]: element i counts and is at or above `floor`.
BANZ_FAST_WALK_TARGET void reach_bits(const float* row, uint32_t n, float floor, bool reject_inf, uint64_t* words) noexcept {
    const __m512 fl = _mm512_set1_ps(floor);
    for (uint32_t i = 0u; i < n; i += 4u * kLane) {
        uint64_t w = 0u;
        for (uint32_t v = 0u; v < 4u && i + v * kLane < n; ++v) {
            const uint32_t  at = i + v * kLane;
            const __mmask16 in = n - at >= kLane ? __mmask16(0xFFFFu) : __mmask16((1u << (n - at)) - 1u);
            const __m512    x  = _mm512_maskz_loadu_ps(in, row + at);
            w |= uint64_t(_mm512_mask_cmp_ps_mask(in & taken(x, reject_inf), x, fl, _CMP_GE_OQ)) << (v * kLane);
        }
        words[i / (4u * kLane)] = w;
    }
}

// Every element that counts at or above `floor`, in id order: values and ids apart. Two passes: marking and picking in
// one loop mispredicts at about every second hit.
uint32_t filter(const float* row, uint32_t n, float floor, bool reject_inf, float* vals, int32_t* ids) {
    thread_local std::vector<uint64_t> words;
    words.resize((n + 63u) / 64u);
    reach_bits(row, n, floor, reject_inf, words.data());
    uint32_t m = 0u;
    for (uint32_t w = 0u; w < words.size(); ++w) {
        for (uint64_t left = words[w]; left != 0u; left &= left - 1u) {
            const uint32_t i = w * 64u + uint32_t(__builtin_ctzll(left));
            vals[m]  = row[i];
            ids[m++] = int32_t(i);
        }
    }
    return m;
}

// The best k of the m filtered elements in id order: all above the k-th value, then its ties, lower ids first.
uint32_t keep_best(const float* vals, const int32_t* ids, uint32_t m, uint32_t k, TopCand* out) {
    if (m <= k) {
        for (uint32_t i = 0u; i < m; ++i) out[i] = TopCand{vals[i], ids[i]};
        return m;
    }
    const float tau   = kth_value(vals, m, k);
    uint32_t    above = 0u, n = 0u;
    for (uint32_t i = 0u; i < m; ++i) above += vals[i] > tau;
    uint32_t ties = k - above;
    for (uint32_t i = 0u; i < m; ++i) {
        const bool tie = vals[i] == tau && ties > 0u;
        ties -= tie;
        if (tie || vals[i] > tau) out[n++] = TopCand{vals[i], ids[i]};
    }
    return n;
}

// Larger values get smaller keys; both zeros the same key.
uint32_t key_of(float v) noexcept {
    uint32_t b = 0u;
    v += 0.0f;
    std::memcpy(&b, &v, 4u);
    return (b >> 31u) != 0u ? b : ~b & 0x7FFFFFFFu;
}

// `c` in the walk's visit order (value desc, lower id on ties): 4 stable byte passes, then the ties by id.
void visit_order(std::vector<TopCand>& c, std::vector<TopCand>& tmp) {
    uint32_t at[4][256] = {};
    for (const TopCand& x : c) {
        const uint32_t k = key_of(x.val);
        for (uint32_t b = 0u; b < 4u; ++b) ++at[b][(k >> (8u * b)) & 255u];
    }
    tmp.resize(c.size());
    for (uint32_t b = 0u; b < 4u; ++b) {
        uint32_t sum = 0u;
        for (uint32_t& x : at[b]) sum += std::exchange(x, sum);
        for (const TopCand& x : c) tmp[at[b][(key_of(x.val) >> (8u * b)) & 255u]++] = x;
        c.swap(tmp);
    }
    for (size_t i = 0u, j; i < c.size(); i = j) {
        for (j = i + 1u; j < c.size() && c[j].val == c[i].val;) ++j;
        if (j - i > 1u) std::sort(c.begin() + std::ptrdiff_t(i), c.begin() + std::ptrdiff_t(j), [](const TopCand& a, const TopCand& b) noexcept { return a.id < b.id; });
    }
}

// The best `width` of every card's candidates in visit order.
void best_in_order(const std::vector<TopCand>& work, const std::vector<Segment>& segs, uint32_t width,
                   std::vector<TopCand>& out) {
    thread_local std::vector<float>   vals;
    thread_local std::vector<TopCand> tmp;
    out.clear();
    for (const Segment& s : segs) out.insert(out.end(), work.begin() + std::ptrdiff_t(s.begin), work.begin() + std::ptrdiff_t(s.begin + s.size));
    if (out.size() > width) {
        vals.resize(out.size());
        for (size_t i = 0u; i < out.size(); ++i) vals[i] = out[i].val;
        const float tau = kth_value(vals.data(), uint32_t(vals.size()), width);
        out.erase(std::remove_if(out.begin(), out.end(), [tau](const TopCand& c) noexcept { return c.val < tau; }), out.end());
    }
    visit_order(out, tmp);
    if (out.size() > width) out.resize(width);
}

}  // namespace

bool fast_walk_usable() noexcept {
    static const bool on = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
    }();
    return on;
}

uint32_t fast_select(const float* row, uint32_t n, uint32_t k, bool reject_inf, TopCand* out,
                     std::vector<TopCand>& scratch) {
    if (!fast_walk_usable()) return plain_select(row, n, k, reject_inf, out, scratch);
    if (row == nullptr || out == nullptr || n == 0u || k == 0u) return 0u;
    thread_local std::vector<float>   tops, vals;
    thread_local std::vector<int32_t> ids;
    vals.resize(std::max<size_t>(vals.size(), size_t(n) + kLane));
    ids.resize(vals.size());
    const uint32_t blocks = (n + kGroup - 1u) / kGroup * kLane;
    float          floor  = kNegInf;
    if (k < blocks) {
        tops.resize(blocks);
        strided_max(row, n, reject_inf, tops.data());
        floor = kth_value(tops.data(), blocks, k);
    }
    const uint32_t m = filter(row, n, floor, reject_inf, vals.data(), ids.data());
    return keep_best(vals.data(), ids.data(), m, k, out);
}

Pick fast_pick(const banz::spec::PairTables& t, const PairMax& pm, DotFn dot, std::vector<TopCand>& work,
               std::vector<Segment>& segs, uint32_t width, uint32_t head, int32_t prev) {
    if (!fast_walk_usable() || width == 0u) return plain_pick(t, pm, dot, work, segs, width, head, prev);
    thread_local std::vector<TopCand> order;
    best_in_order(work, segs, width, order);
    const HalfRows* half = pm.half_rows(dot);
    StepScore       step(t, pm, dot, head, prev, half);
    const size_t    n = order.size();
    for (size_t i = 0u; i < std::min<size_t>(n, kAsk); ++i) ask_pair_row(t, order[i].id, half);
    for (size_t i = 0u; i < n && step.visit(order[i]); ++i) {
        if (i + kAsk < n) ask_pair_row(t, order[i + kAsk].id, half);
    }
    return step.finish();
}

#else

bool fast_walk_usable() noexcept { return false; }

uint32_t fast_select(const float* row, uint32_t n, uint32_t k, bool reject_inf, TopCand* out,
                     std::vector<TopCand>& scratch) {
    return plain_select(row, n, k, reject_inf, out, scratch);
}

Pick fast_pick(const banz::spec::PairTables& t, const PairMax& pm, DotFn dot, std::vector<TopCand>& work,
               std::vector<Segment>& segs, uint32_t width, uint32_t head, int32_t prev) {
    return plain_pick(t, pm, dot, work, segs, width, head, prev);
}

#endif

}  // namespace banz::core::drafts
