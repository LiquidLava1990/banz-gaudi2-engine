#pragma once
// The Qwen4 weights and kernels a part reads: the TPC kernel bank, the MME descriptor bank of the bucket and the
// per-layer weight VAs. Pointers to the engine's own objects; a part never owns or changes them.
// Include through banz_qwen4_direct_decode.hpp (the types are the engine's).
#include <vector>

namespace banz::parts::qwen4 {

struct Qwen4WeightsView {
    const ::banz::qwen4::Qwen4KernelBank*                 kernels = nullptr;
    const ::banz::qwen4::Qwen4MmeBank*                    mme     = nullptr;
    const std::vector<::banz::qwen4::Qwen4LayerWeights>*  layers  = nullptr;

    bool bound() const noexcept { return kernels != nullptr && mme != nullptr && layers != nullptr; }
};

}  // namespace banz::parts::qwen4
