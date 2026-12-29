// SPDX-License-Identifier: Apache-2.0
// The mean of a row's residual streams on the host (stream_mean.hpp).
#include "banz/core/stream_mean.hpp"

#include "banz/core/scalar.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace banz::core {

namespace {

using scalar::bf16_to_f32;

void mean_range(const uint8_t* raw, size_t r_begin, size_t r_end, uint32_t streams, uint32_t hidden,
                uint16_t* out_data) noexcept {
    auto load_u16 = [](const uint8_t* p) noexcept -> uint16_t {
        uint16_t v = 0u;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    const size_t h_bytes = size_t(hidden) * 2u;
    if (streams == 4u) {
#if defined(__AVX512F__)
        const __m512  v_quarter = _mm512_set1_ps(0.25f);
        const __m512i v_7fff    = _mm512_set1_epi32(0x7FFF);
        const __m512i v_one     = _mm512_set1_epi32(1);
        const __m512i v_qnan    = _mm512_set1_epi32(0x40);
        auto mean16 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                          uint16_t* dst) noexcept {
            auto load16_f32 = [](const uint8_t* p) noexcept -> __m512 {
                __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
                return _mm512_castsi512_ps(u32);
            };
            __m512 a    = load16_f32(p0);
            __m512 b    = load16_f32(p1);
            __m512 x    = load16_f32(p2);
            __m512 d    = load16_f32(p3);
            __m512 avg  = _mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(_mm512_add_ps(a, b), x), d), v_quarter);
            __m512i bits  = _mm512_castps_si512(avg);
            __mmask16 nan_m = _mm512_cmp_ps_mask(avg, avg, _CMP_UNORD_Q);
            __m512i lsb   = _mm512_and_si512(_mm512_srli_epi32(bits, 16), v_one);
            __m512i r_res = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, v_7fff), lsb), 16);
            __m512i n_res = _mm512_or_si512(_mm512_srli_epi32(bits, 16), v_qnan);
            __m512i fin   = _mm512_mask_blend_epi32(nan_m, r_res, n_res);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm512_cvtepi32_epi16(fin));
        };
#endif
        for (size_t r = r_begin; r < r_end; ++r) {
            const uint8_t* p0 = raw + (r * 4u) * h_bytes;
            const uint8_t* p1 = p0 + h_bytes;
            const uint8_t* p2 = p1 + h_bytes;
            const uint8_t* p3 = p2 + h_bytes;
            uint16_t* dst = out_data + r * hidden;
            size_t c = 0u;
#if defined(__AVX512F__)
            for (; c + 32u <= hidden; c += 32u) {
                const size_t off = c * 2u;
                __builtin_prefetch(p0 + off + 256u, 0, 0);
                __builtin_prefetch(p1 + off + 256u, 0, 0);
                __builtin_prefetch(p2 + off + 256u, 0, 0);
                __builtin_prefetch(p3 + off + 256u, 0, 0);
                mean16(p0 + off, p1 + off, p2 + off, p3 + off, dst + c);
                mean16(p0 + off + 32u, p1 + off + 32u, p2 + off + 32u, p3 + off + 32u, dst + c + 16u);
            }
            for (; c + 16u <= hidden; c += 16u) {
                const size_t off = c * 2u;
                mean16(p0 + off, p1 + off, p2 + off, p3 + off, dst + c);
            }
#endif
            for (; c < hidden; ++c) {
                const float sum = ((bf16_to_f32(load_u16(p0 + c * 2u)) + bf16_to_f32(load_u16(p1 + c * 2u))) +
                                   bf16_to_f32(load_u16(p2 + c * 2u))) + bf16_to_f32(load_u16(p3 + c * 2u));
                dst[c] = scalar::f32_to_bf16_keep_nan(sum * 0.25f);
            }
        }
    } else {
        const float div = float(streams);
        for (size_t r = r_begin; r < r_end; ++r) {
            const uint8_t* rbase = raw + r * streams * h_bytes;
            uint16_t* dst = out_data + r * hidden;
            for (size_t c = 0; c < hidden; ++c) {
                float sum = 0.0f;
                for (size_t k = 0; k < streams; ++k) sum += bf16_to_f32(load_u16(rbase + k * h_bytes + c * 2u));
                dst[c] = scalar::f32_to_bf16_keep_nan(sum / div);
            }
        }
    }
}

class MeanPool {
public:
    static constexpr uint32_t kMaxWorkers = 8u;

    MeanPool() {
        threads_.reserve(kMaxWorkers - 1u);
        for (uint32_t w = 1u; w < kMaxWorkers; ++w) {
            threads_.emplace_back([this, w] { worker_loop(w); });
        }
    }

    ~MeanPool() {
        {
            const std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        start_cv_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    MeanPool(const MeanPool&)            = delete;
    MeanPool& operator=(const MeanPool&) = delete;

    void run(const uint8_t* raw, uint32_t rows, uint32_t streams, uint32_t hidden, uint16_t* out_data) noexcept {
        std::unique_lock<std::mutex> busy_lk(busy_mu_, std::try_to_lock);
        if (!busy_lk.owns_lock()) {
            mean_range(raw, 0u, rows, streams, hidden, out_data);
            return;
        }
        const uint32_t active = std::min<uint32_t>(kMaxWorkers, std::max<uint32_t>(1u, rows / 8u));
        if (active <= 1u) {
            mean_range(raw, 0u, rows, streams, hidden, out_data);
            return;
        }
        {
            const std::lock_guard<std::mutex> lk(mu_);
            raw_      = raw;
            rows_     = rows;
            streams_       = streams;
            hidden_   = hidden;
            out_data_ = out_data;
            active_   = active;
            pending_  = active - 1u;
            ++gen_;
        }
        start_cv_.notify_all();
        const size_t b0 = 0u;
        const size_t e0 = size_t(rows) / active;
        mean_range(raw, b0, e0, streams, hidden, out_data);
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return pending_ == 0u; });
    }

private:
    void worker_loop(uint32_t w) noexcept {
        uint64_t seen = 0u;
        for (;;) {
            const uint8_t* raw = nullptr;
            uint32_t rows = 0u, streams = 0u, hidden = 0u, active = 0u;
            uint16_t* out_data = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                start_cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                if (w >= active_) continue;
                raw      = raw_;
                rows     = rows_;
                streams       = streams_;
                hidden   = hidden_;
                out_data = out_data_;
                active   = active_;
            }
            const size_t rb = size_t(rows) * w / active;
            const size_t re = size_t(rows) * (w + 1u) / active;
            if (rb < re) mean_range(raw, rb, re, streams, hidden, out_data);
            const std::lock_guard<std::mutex> lk(mu_);
            if (--pending_ == 0u) done_cv_.notify_one();
        }
    }

    std::mutex               busy_mu_;
    std::mutex               mu_;
    std::condition_variable  start_cv_;
    std::condition_variable  done_cv_;
    std::vector<std::thread> threads_;
    const uint8_t*           raw_      = nullptr;
    uint32_t                 rows_     = 0u;
    uint32_t                 streams_       = 0u;
    uint32_t                 hidden_   = 0u;
    uint32_t                 active_   = 0u;
    uint16_t*                out_data_ = nullptr;
    uint64_t                 gen_      = 0u;
    uint32_t                 pending_  = 0u;
    bool                     stop_     = false;
};

} // namespace

bool mean_streams(const uint8_t* raw, size_t bytes, uint32_t rows, uint32_t streams, uint32_t hidden,
                  std::vector<uint16_t>& out, std::string* err) {
    const size_t values = size_t(rows) * streams * hidden;
    if (raw == nullptr || streams == 0u || hidden == 0u || bytes != values * 2u) {
        if (err != nullptr) {
            *err = std::to_string(bytes) + " B is not " + std::to_string(rows) + " rows of " + std::to_string(streams) +
                   " x " + std::to_string(hidden) + " BF16 streams";
        }
        return false;
    }
    out.resize(size_t(rows) * hidden);
    if (rows >= 32u) {
        static MeanPool pool;
        pool.run(raw, rows, streams, hidden, out.data());
    } else {
        mean_range(raw, 0u, rows, streams, hidden, out.data());
    }
    return true;
}

}  // namespace banz::core
