// BF16 word rows of the pair table (half_rows.hpp).
#include "banz/core/drafts/half_rows.hpp"

#include "banz/core/drafts/fast_walk.hpp"
#include "banz/core/host_pages.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sys/mman.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BANZ_HALF_ROWS_X86 1
#endif

namespace banz::core::drafts {
namespace {

constexpr uint32_t kStride = 64u;  // values a pass of 4 vectors
constexpr uint32_t kProbes = 4096u;

#ifdef BANZ_HALF_ROWS_X86
#define BANZ_HALF_ROWS_TARGET __attribute__((target("avx512f,avx512bw,fma")))

BANZ_HALF_ROWS_TARGET inline __m512 widen(const uint16_t* p) noexcept {
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
}

BANZ_HALF_ROWS_TARGET float half_dot(const float* a, const uint16_t* b, uint32_t n) noexcept {
    __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    for (uint32_t i = 0u; i < n; i += kStride) {
        for (uint32_t v = 0u; v < 4u; ++v) {
            acc[v] = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u * v), widen(b + i + 16u * v), acc[v]);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3])));
}
#else
float half_dot(const float*, const uint16_t*, uint32_t) noexcept { return 0.0f; }
#endif

// succ's high halves into `out`; false at the first value with a low half.
bool narrow(const banz::spec::PairTables& t, uint16_t* out) noexcept {
    const size_t n   = size_t(t.vocab) * t.rank;
    uint32_t     low = 0u;
    for (size_t i = 0u; i < n; ++i) {
        uint32_t b = 0u;
        std::memcpy(&b, t.succ + i, 4u);
        low |= b & 0xFFFFu;
        out[i] = uint16_t(b >> 16u);
    }
    return low == 0u;
}

}  // namespace

float half_order_dot(const float* a, const float* b, uint32_t n) noexcept {
    float acc[kStride] = {};
    for (uint32_t i = 0u; i < n; ++i) acc[i % kStride] = std::fma(a[i], b[i], acc[i % kStride]);
    float lane[16];
    for (uint32_t l = 0u; l < 16u; ++l) lane[l] = (acc[l] + acc[16u + l]) + (acc[32u + l] + acc[48u + l]);
    for (uint32_t w = 8u; w > 0u; w /= 2u) {
        for (uint32_t l = 0u; l < w; ++l) lane[l] += lane[l + w];
    }
    return lane[0];
}

float HalfRows::pair(const float* pred, int32_t id) const noexcept { return half_dot(pred, row(id), rank_); }

std::shared_ptr<const HalfRows> HalfRows::make(const banz::spec::PairTables& t, DotFn dot) {
    if (!t.ready() || dot == nullptr || t.rank % kStride != 0u || !fast_walk_usable()) return nullptr;
    const size_t bytes = size_t(t.vocab) * t.rank * sizeof(uint16_t);
    auto*        mem   = static_cast<uint16_t*>(map_host_pages(bytes, 0u, huge_hint()));
    if (mem == nullptr) return nullptr;
    auto h   = std::make_shared<HalfRows>();
    h->rows_ = std::shared_ptr<uint16_t[]>(mem, [bytes](uint16_t* p) { ::munmap(p, bytes); });
    h->rank_ = t.rank;
    h->dot_  = dot;
    if (!narrow(t, mem)) return nullptr;
    for (uint32_t i = 0u; i < kProbes; ++i) {  // the caller's order of sums, on rows spread over the table
        const int32_t id   = int32_t(uint64_t(i) * t.vocab / kProbes);
        const float*  pred = t.pred + size_t((uint64_t(i) * 7919u) % t.vocab) * t.rank;
        const float   a    = dot(pred, t.succ + size_t(id) * t.rank, t.rank);
        const float   b    = h->pair(pred, id);
        if (std::memcmp(&a, &b, sizeof a) != 0) return nullptr;
    }
    return h;
}

}  // namespace banz::core::drafts
