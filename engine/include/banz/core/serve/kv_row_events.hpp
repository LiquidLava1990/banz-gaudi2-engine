#pragma once
// BANZ_CORE_KV_POOL=1 (L4 step 4 hook 3): the serve tells a second bookkeeping of every slot's rows (the core KV pool)
// of each row event, and that bookkeeping compares its rows and cut floor with the serve's own. The serve holds a
// pointer to this interface; nullptr (the default) is off and runs no call.
#include <cstdint>

namespace banz::core::serve {

// The serve's own view of one slot at an event: kept tokens, the furthest row it counts as fed, its cut floor.
struct KvSlotView {
    uint32_t rows  = 0u;
    uint32_t fed   = 0u;
    uint32_t floor = 0u;
};

enum class KvRowEvent : uint8_t {
    kAdmit      = 0,
    kCut        = 1,
    kClear      = 2,
    kRestore    = 3,
    kPrefill    = 4,
    kVerify     = 5,
    kTrim       = 6,
    kWindowSave = 7,
    kResume     = 8,
    kReset      = 9,
};

inline const char* row_event_name(KvRowEvent ev) noexcept {
    constexpr const char* kNames[] = {"admission",     "cut",  "clear",       "restore", "prefill rows",
                                      "verify commit", "trim", "window save", "resume",  "reset"};
    const auto i = static_cast<uint8_t>(ev);
    return i < sizeof(kNames) / sizeof(kNames[0]) ? kNames[i] : "unknown";
}

class KvRowEvents {
public:
    virtual ~KvRowEvents() = default;
    // The slot keeps its first `keep` rows (0: a new chat) and may reach `tokens`.
    virtual void admitted(uint32_t slot, uint32_t keep, uint32_t tokens) = 0;
    virtual void cleared(uint32_t slot, const KvSlotView& v) = 0;
    // Host RAM brought back the slot's first `tokens` rows.
    virtual void restored(uint32_t slot, uint32_t tokens, const KvSlotView& v) = 0;
    // A step kept rows up to `kept` and wrote rows up to `fed_end` (rejected draft rows included).
    virtual void fed(KvRowEvent ev, uint32_t slot, uint32_t kept, uint32_t fed_end, const KvSlotView& v) = 0;
    // A finished chat keeps `tokens` rows and gives back the rest of its reply room.
    virtual void trimmed(uint32_t slot, uint32_t tokens, const KvSlotView& v) = 0;
    // A ladder prompt: no cut or resume below `floor` in the slot's fresh chat (from admission, before any row).
    virtual void laddered(uint32_t slot, uint32_t floor) = 0;
    // The serve's window save gate at row `at`.
    virtual void window(uint32_t slot, uint32_t at, bool serve_saves) = 0;
    virtual void check(KvRowEvent ev, uint32_t slot, const KvSlotView& v) = 0;
};

}  // namespace banz::core::serve
