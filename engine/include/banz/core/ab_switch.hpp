// Switches that may change while the engine runs (core, any model). A switch declares itself here once, next to the
// code that reads it; banz/core/ab_turns.hpp lets two of its values take turns inside one start (BANZ_CORE_AB).
//
//   inline ab::Live<uint32_t> g_min_rows{kMinRowsEnv, ab::parse_u32};
//   uint32_t min_rows() { static const uint32_t own = read_env(); return g_min_rows.pick(own); }
//
// Not named in BANZ_CORE_AB, pick() returns the caller's own value: today's behaviour. A switch whose two forms both
// need something made at the start asks any() there. A switch that cannot change is declared Fixed with the reason, so
// a start that asks for it is refused with that reason.
//
// Threads: values are set before the workers start; the side is written by the thread that hands out the steps, only
// while every worker is idle, and the hand over (a lock) makes it seen. pick() is one relaxed load.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::ab {

class Entry;
inline std::vector<Entry*>& registry() {
    static std::vector<Entry*> all;
    return all;
}

class Entry {
public:
    explicit Entry(const char* name) : name_(name) { registry().push_back(this); }
    virtual ~Entry() {
        std::erase(registry(), this);
    }
    Entry(const Entry&)            = delete;
    Entry& operator=(const Entry&) = delete;

    const char* name() const noexcept { return name_; }
    // Takes the two values; false with `why` when the switch cannot change or a value is not one of its own.
    virtual bool open(const std::string& a, const std::string& b, std::string& why) = 0;
    void         close() noexcept { live_ = false, side_.store(0u, std::memory_order_relaxed); }
    bool         live() const noexcept { return live_; }
    void         turn(uint32_t side) noexcept { side_.store(side & 1u, std::memory_order_relaxed); }

protected:
    uint32_t side() const noexcept { return side_.load(std::memory_order_relaxed); }
    bool     live_ = false;

private:
    const char*           name_;
    std::atomic<uint32_t> side_{0u};
};

inline Entry* find(const std::string& name) {
    for (Entry* e : registry()) {
        if (name == e->name()) return e;
    }
    return nullptr;
}

// A switch read again in every step: both values are kept parsed.
template <class T>
class Live final : public Entry {
public:
    using Parse = bool (*)(const std::string& text, T& out);
    Live(const char* name, Parse parse) : Entry(name), parse_(parse) {}

    bool open(const std::string& a, const std::string& b, std::string& why) override {
        T va{}, vb{};
        for (const auto& [text, out] : {std::pair<const std::string&, T&>{a, va}, {b, vb}}) {
            if (!parse_(text, out)) return (why = "takes no value \"" + text + "\"", false);
        }
        v_[0] = va, v_[1] = vb;
        return live_ = true;
    }

    T pick(T own) const noexcept { return live_ ? v_[side()] : own; }

    // Whether the caller's own value, or either value that takes turns, satisfies `pred`: what a start has to prepare.
    template <class Pred>
    bool any(T own, Pred&& pred) const {
        return live_ ? pred(v_[0]) || pred(v_[1]) : pred(own);
    }

private:
    Parse parse_;
    T     v_[2]{};
};

// A switch that cannot change while the engine runs, and why.
class Fixed final : public Entry {
public:
    Fixed(const char* name, const char* reason) : Entry(name), reason_(reason) {}
    bool open(const std::string&, const std::string&, std::string& why) override {
        return (why = std::string("cannot change while running: ") + reason_, false);
    }

private:
    const char* reason_;
};

inline bool parse_u32(const std::string& text, uint32_t& out) {
    if (text.empty() || text.size() > 9u || text.find_first_not_of("0123456789") != std::string::npos) return false;
    return (out = static_cast<uint32_t>(std::strtoul(text.c_str(), nullptr, 10))), true;
}

inline bool parse_01(const std::string& text, bool& out) {
    if (text != "0" && text != "1") return false;
    return (out = text == "1"), true;
}

// The form bits of a step's prepared chains (banz/core/chain_segment_key.hpp), one a switch that changes chains.
inline constexpr uint32_t kFormSplitSums     = 1u;
inline constexpr uint32_t kFormLateMix       = 2u;
inline constexpr uint32_t kFormSharedInRoute = 4u;
inline constexpr uint32_t kFormListSqueeze   = 8u;

inline void set_form(uint32_t& form, uint32_t bit, bool taken) noexcept { form = taken ? form | bit : form & ~bit; }

}  // namespace banz::core::ab
