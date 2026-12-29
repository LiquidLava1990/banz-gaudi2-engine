#pragma once
// The Qwen4 model state a part reads: shapes, engine settings, the SRAM plan of the bucket and the workspace VAs.
// Pointers to the engine's own objects; a part never owns or changes them.
// Include through banz_qwen4_direct_decode.hpp (the types are the engine's).

namespace banz::parts::qwen4 {

struct Qwen4StateView {
    const ::banz::qwen4::Qwen4DirectDims*       dims = nullptr;
    const ::banz::qwen4::Qwen4DirectConfig*     cfg  = nullptr;
    const ::banz::qwen4::Qwen4DirectSramLayout* sram = nullptr;
    const ::banz::qwen4::Qwen4WorkspaceVas*     ws   = nullptr;

    bool bound() const noexcept { return dims != nullptr && cfg != nullptr && sram != nullptr && ws != nullptr; }
};

}  // namespace banz::parts::qwen4
