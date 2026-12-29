// DeepSeek V4.1 lean sink attention switch (banz/dsv41_sink_lean.hpp).
#include "banz/dsv41_sink_lean.hpp"

#include "banz/layer_graph.hpp"

namespace banz::dsv41 {
namespace {

core::attention::SinkLeanConfig sink_lean_config() noexcept {
    return core::attention::SinkLeanConfig{
        kSinkLeanEnv,
        ge::kAttnDecodeSinkKernel,
        ge::kAttnDecodeSinkLeanKernel,
        ge::kAttnDecodeSinkLeanFp4Kernel,
        ge::kAttnDecodeSinkBf16MtpKernel,
        "dsv41 sink lean",
    };
}

}  // namespace

bool sink_lean_requested() noexcept {
    return core::attention::sink_lean_requested(kSinkLeanEnv);
}

const char* sink_lean_kernel(bool fp4_kv) noexcept {
    return fp4_kv ? ge::kAttnDecodeSinkLeanFp4Kernel : ge::kAttnDecodeSinkLeanKernel;
}

SinkVerdict sink_lean_verdict(const ge::TpcLaunchParams& p, bool fp4_kv) {
    return core::attention::sink_lean_verdict(p, ge::kAttnDecodeSinkKernel, fp4_kv);
}

SinkLeanSwitch SinkLeanSwitch::from(const ge::TpcKernelRegistry& reg, bool requested, bool bf16_rows) {
    SinkLeanSwitch out;
    out.core_ = core::attention::SinkLeanSwitch::from(reg, requested, sink_lean_config(), bf16_rows);
    return out;
}

bool SinkLeanSwitch::apply(const banz::OpDispatchRecord& rec, ge::TpcLaunchParams& p, std::string* err) const {
    return core_.apply(rec, p, sink_lean_config(), err);
}

bool load_sink_lean_kernel(const std::string& elf_dir, ge::TpcKernelRegistry& reg, bool fp4_kv, std::string* err) {
    return core::attention::load_sink_lean_kernel(elf_dir, reg, fp4_kv, sink_lean_config(), err);
}

}  // namespace banz::dsv41
