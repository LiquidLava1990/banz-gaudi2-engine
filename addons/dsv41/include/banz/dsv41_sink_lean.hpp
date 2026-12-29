// DeepSeek V4.1 lean sink attention switch, BANZ_DSV41_SINK_LEAN=1 (off by default).
// Thin model binding over banz/core/attention/sink_lean.hpp.
#pragma once

#include "banz/core/attention/sink_lean.hpp"

#include <cstdint>
#include <string>

namespace banz::dsv41 {

const char* sink_lean_kernel(bool fp4_kv) noexcept;
inline constexpr const char* kSinkLeanEnv = "BANZ_DSV41_SINK_LEAN";

bool sink_lean_requested() noexcept;

using SinkFit       = core::attention::SinkFit;
using SinkVerdict   = core::attention::SinkVerdict;
using SinkLeanImage = core::attention::SinkLeanImage;

SinkVerdict sink_lean_verdict(const ge::TpcLaunchParams& p, bool fp4_kv = false);

class SinkLeanSwitch {
public:
    SinkLeanSwitch() = default;
    explicit SinkLeanSwitch(const SinkLeanImage& image) noexcept : core_(image) {}
    static SinkLeanSwitch from(const ge::TpcKernelRegistry& reg, bool requested, bool bf16_rows = false);

    bool     active() const noexcept { return core_.active(); }
    uint64_t bind_key() const noexcept { return core_.bind_key(); }
    bool     apply(const banz::OpDispatchRecord& rec, ge::TpcLaunchParams& p, std::string* err) const;

private:
    core::attention::SinkLeanSwitch core_{};
};

bool load_sink_lean_kernel(const std::string& elf_dir, ge::TpcKernelRegistry& reg, bool fp4_kv, std::string* err);

}  // namespace banz::dsv41
