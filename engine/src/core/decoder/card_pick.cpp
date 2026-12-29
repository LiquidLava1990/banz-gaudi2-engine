// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/card_pick.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace banz::core::decoder {
namespace {

constexpr int32_t kNone = std::numeric_limits<int32_t>::max();

uint64_t list_bytes(uint32_t rows) noexcept { return (uint64_t(rows) * kPeakParts * 4u + 255u) / 256u * 256u; }

template <typename T>
T entry(std::span<const uint8_t> lists, uint32_t list, uint32_t rows, uint32_t row, uint32_t part) {
    T v{};
    std::memcpy(&v, lists.data() + list * list_bytes(rows) + (uint64_t(row) * kPeakParts + part) * 4u, 4u);
    return v;
}

}  // namespace

bool card_pick_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DECODER_CARD_PICK");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

uint64_t peak_bytes(uint32_t rows) noexcept { return 3u * list_bytes(rows); }

bool peak_launch(const PeakAsk& ask, const binders::KernelImage& image, ge::TpcLaunchParams& out, std::string* err) {
    const auto list = [&](uint32_t i, ge::TpcTensorDataType dtype) {
        return binders::tensor_3d(ask.lists_va + i * list_bytes(ask.rows), dtype, 1u, kPeakParts, ask.rows);
    };
    binders::ArgTable a;
    a.tensor("logits", binders::tensor_2d_strided(ask.logits_va, ge::kTpcDtFp32, ask.words, ask.rows, ask.pitch));
    a.tensor("maxima", list(0u, ge::kTpcDtFp32)).tensor("indices", list(1u, ge::kTpcDtInt32)).tensor("nan_idx", list(2u, ge::kTpcDtInt32));
    a.i32("parts", int32_t(kPeakParts)).i32("part_offset", 0).i32("vocab_offset", int32_t(ask.first_id));
    a.space(binders::space3({kPeakParts, ask.rows, 1u}));
    return binders::bind_named(ge::kRowPeakKernel, a, image, out, err);
}

RowPeak peak_of(std::span<const uint8_t> lists, uint32_t rows, uint32_t row) {
    RowPeak best;
    for (uint32_t p = 0u; p < kPeakParts; ++p) {
        const int32_t id = entry<int32_t>(lists, 1u, rows, row, p);
        const float   v  = entry<float>(lists, 0u, rows, row, p);
        if (id != kNone && (best.id < 0 || v > best.value)) best.value = v, best.id = id;
        best.lost = best.lost || entry<int32_t>(lists, 2u, rows, row, p) == 0;
    }
    return best;
}

int32_t picked(std::span<const RowPeak> ranks) noexcept {
    const RowPeak* best = nullptr;
    for (const RowPeak& r : ranks) {
        if (r.id < 0) continue;
        if (best == nullptr || r.value > best->value) best = &r;
    }
    return best == nullptr || ranks.front().lost || !std::isfinite(best->value) ? -1 : best->id;
}

}  // namespace banz::core::decoder
