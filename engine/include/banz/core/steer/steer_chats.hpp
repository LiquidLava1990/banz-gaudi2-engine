// Common core: the serve loop's side of optional steering (steer_session.hpp): one on or off value a chat slot, set
// when the chat is seated and read by every card's thread in a step, and the prefix cache key of a steered chat.
// A stepper that steers returns its Chats from BatchStepper::steering(); without one the loop does nothing here.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core::steer {

// The settings file the switch names; empty (off) for unset, empty, "0" and "off".
inline std::string settings_path(const char* v) {
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return {};
    return v;
}

inline std::string settings_path_from_env() {
    return settings_path(std::getenv("BANZ_CORE_STEER"));
}

// The start of an engine without steer ops: off says nothing, on is refused, never ignored.
inline bool start_unsteered(const std::string& path, const std::string& who, std::string& err) {
    if (path.empty()) return true;
    err = "BANZ_CORE_STEER names " + path + ", but " + who + " has no steer ops: unset it to start";
    return false;
}

class Chats {
public:
    // `key` names the settings (Plan::key): rows written under other settings are never read by a steered chat.
    explicit Chats(uint32_t slots = 1u, uint32_t key = 1u) : off_(std::max(1u, slots)), key_(key) {}

    void set(uint32_t slot, bool on) noexcept {
        if (slot < off_.size()) off_[slot].store(on ? 0u : 1u, std::memory_order_release);
    }
    bool on(uint32_t slot) const noexcept {
        return slot < off_.size() && off_[slot].load(std::memory_order_acquire) == 0u;
    }

    // The ids a chat's rows are cached and matched by: a steered chat's differ from its first id on, a chat that is
    // off keeps the plain ids (its rows are the bytes an engine without steering writes).
    void key_prefix(std::vector<int32_t>& ids, bool chat_on) const noexcept {
        if (chat_on && !ids.empty()) ids.front() = -1 - int32_t((uint32_t(ids.front()) * 0x9E3779B1u ^ key_) & 0x7FFFFFFEu);
    }

private:
    std::vector<std::atomic<uint8_t>> off_;
    uint32_t                          key_;
};

}  // namespace banz::core::steer
