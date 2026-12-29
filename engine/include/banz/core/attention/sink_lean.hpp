// SPDX-License-Identifier: Apache-2.0
// Model-agnostic lean sink attention switch.
// Checks launch descriptors and SRFs against the lean and full builds' constraints,
// routing eligible decode launches to the lean image while leaving others on the full build
// and refusing invalid launches on the host.
#pragma once

#include <cstdint>
#include <string>

namespace ge {
struct TpcLaunchParams;
class TpcKernelRegistry;
}  // namespace ge

namespace banz {
struct OpDispatchRecord;
}  // namespace banz

namespace banz::core::attention {

struct SinkLeanConfig {
    const char* env_var         = nullptr;
    const char* full_kernel     = nullptr;
    const char* lean_kernel     = nullptr;
    const char* lean_fp4_kernel = nullptr;
    const char* bf16_mtp_kernel = nullptr;
    const char* log_tag         = "sink lean";
};

bool sink_lean_requested(const char* env_var) noexcept;

enum class SinkFit : uint8_t { Lean = 0u, Full = 1u, Refused = 2u };

struct SinkVerdict {
    SinkFit     fit = SinkFit::Refused;
    std::string why;
};

SinkVerdict sink_lean_verdict(const ge::TpcLaunchParams& p, const char* full_kernel, bool fp4_kv = false);

struct SinkLeanImage {
    uint64_t text_va   = 0ull;
    uint64_t code_hash = 0ull;
    bool     small_vlm = false;
    bool     fp4_kv    = false;
};

class SinkLeanSwitch {
public:
    SinkLeanSwitch() = default;
    explicit SinkLeanSwitch(const SinkLeanImage& image) noexcept : image_(image), on_(true) {}

    static SinkLeanSwitch from(const ge::TpcKernelRegistry& reg, bool requested, const SinkLeanConfig& cfg,
                               bool bf16_rows = false);

    bool     active() const noexcept { return on_; }
    uint64_t bind_key() const noexcept { return on_ ? image_.text_va + 1u : 0u; }

    bool apply(const banz::OpDispatchRecord& rec, ge::TpcLaunchParams& p, const SinkLeanConfig& cfg,
               std::string* err) const;

private:
    SinkLeanImage image_{};
    bool          on_ = false;
};

bool load_sink_lean_kernel(const std::string& elf_dir, ge::TpcKernelRegistry& reg, bool fp4_kv,
                           const SinkLeanConfig& cfg, std::string* err);

}  // namespace banz::core::attention
