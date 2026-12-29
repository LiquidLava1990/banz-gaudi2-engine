// Core step chain: launch without waiting (BANZ_CORE_LINKS). A run of card local steps between two host stops goes to
// the card as ordered asynchronous chains, and the host waits once, at the stop (a host read, a host write into a card
// buffer a pending step may still read, an exchange whose data a pending step makes, the end of the work). The card
// runs the same op lists in the same order on its ordered queue, so the bytes are those of the synchronous form, where
// the host waits after every chain. Each kind is switched alone so each can be measured alone:
//   chains    multi op chains built anew per call;
//   launches  single launches and on card copies, each as a one op chain;
//   gathers   several gathers of one exchange point as one exchange set (the caller merges them; this only says so);
//   attn      the attention pick read once a layer for every head shard (the caller's form; this only says so).
// Values: unset or "0" off (every step waits as before); "1" every kind; or a comma list of kinds. A card without
// ordered asynchronous chains runs every step synchronously. Model free, header only.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

inline constexpr const char* kLinksEnv = "BANZ_CORE_LINKS";

enum class LinkKind : uint8_t { kChain = 0u, kLaunch = 1u };

struct LinkSwitch {
    bool        chains   = false;
    bool        launches = false;
    bool        gathers  = false;
    bool        attn     = false;
    std::string why;  // a kind it could not read (the whole value then switches nothing)

    bool any() const noexcept { return chains || launches || gathers || attn; }
    bool on(LinkKind k) const noexcept { return k == LinkKind::kChain ? chains : launches; }
};

namespace link_detail {

inline bool set_kind(LinkSwitch& s, const std::string& kind) {
    if (kind == "chains") return s.chains = true;
    if (kind == "launches") return s.launches = true;
    if (kind == "gathers") return s.gathers = true;
    if (kind == "attn") return s.attn = true;
    return false;
}

}  // namespace link_detail

inline LinkSwitch parse_links(const char* v) {
    LinkSwitch s;
    if (v == nullptr || v[0] == '\0' || std::string(v) == "0") return s;
    if (std::string(v) == "1") return LinkSwitch{true, true, true, true, {}};
    const std::string all(v);
    size_t            beg = 0;
    while (true) {
        const size_t      comma = all.find(',', beg);
        const std::string kind  = all.substr(beg, comma == std::string::npos ? std::string::npos : comma - beg);
        if (!link_detail::set_kind(s, kind)) {
            return LinkSwitch{false, false, false, false,
                              std::string(kLinksEnv) + ": unknown kind \"" + kind +
                                  "\" (want chains, launches, gathers, attn or 1); every step waits"};
        }
        if (comma == std::string::npos) return s;
        beg = comma + 1;
    }
}

// The card calls a run needs; `ordered_async` false (or no async call) keeps every step synchronous.
struct LinkCard {
    using RunFn  = std::function<bool(const std::vector<::ge::ChainOpSpec>& ops, std::string* err)>;
    using WaitFn = std::function<bool(std::string* err)>;
    RunFn  run_sync;
    RunFn  run_async;
    WaitFn wait;
    bool   ordered_async = false;
};

struct LinkCounts {
    uint64_t async_links = 0u;  // steps sent with no host wait
    uint64_t sync_links  = 0u;  // steps the host waited for
    uint64_t stops       = 0u;  // host stops asked
    uint64_t waits       = 0u;  // host stops that waited for pending steps
};

// One worker's run of steps on one card (not shared between threads).
class LinkRun {
public:
    LinkRun(LinkCard card, LinkSwitch sw) : card_(std::move(card)), sw_(std::move(sw)) {}

    const LinkSwitch& links() const noexcept { return sw_; }
    const LinkCounts& counts() const noexcept { return counts_; }
    bool              pending() const noexcept { return pending_; }
    bool              faulted() const noexcept { return faulted_; }

    // Sends one step: without a host wait when its kind is on and the card orders async chains, else waiting for it.
    // After a failed wait or send nothing runs any more (steps may still run on the card): a card fault.
    bool run(LinkKind kind, const std::vector<::ge::ChainOpSpec>& ops, std::string* err) {
        if (faulted_) return fault(err);
        if (ops.empty()) return true;
        if (sw_.on(kind) && card_.ordered_async && card_.run_async && card_.wait) {
            if (!card_.run_async(ops, err)) {
                faulted_ = true;  // what the card holds of the step is not known
                return false;
            }
            pending_ = true;
            ++counts_.async_links;
            return true;
        }
        if (!drain(err)) return false;  // a synchronous step after async ones keeps the order on any card
        ++counts_.sync_links;
        return card_.run_sync(ops, err);
    }

    // A host stop: every step sent so far has finished when it returns true.
    bool stop(std::string* err) {
        ++counts_.stops;
        return drain(err);
    }

private:
    // The pending steps are known finished only after a wait that returned true.
    bool drain(std::string* err) {
        if (faulted_) return fault(err);
        if (!pending_) return true;
        ++counts_.waits;
        if (!card_.wait(err)) {
            faulted_ = true;
            return false;
        }
        pending_ = false;
        return true;
    }

    static bool fault(std::string* err) {
        if (err != nullptr && err->empty()) {
            *err = std::string(kLinksEnv) + ": an earlier wait or send failed and steps may still run on the card; "
                                            "nothing runs after it (card fault)";
        }
        return false;
    }

    LinkCard   card_;
    LinkSwitch sw_;
    LinkCounts counts_{};
    bool       pending_ = false;
    bool       faulted_ = false;
};

// One TPC launch as a one op chain (a copy or a single kernel), waiting for nothing inside its chain: the ordered
// queue (or the synchronous form) has finished every earlier step when it starts.
inline std::vector<::ge::ChainOpSpec> one_tpc_link(const ::ge::TpcLaunchParams& p) {
    ::ge::ChainOpSpec op{};
    op.engine_group = ::ge::kScalGroupTpc;
    op.wait_before  = ::ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.tpc          = p;
    return {std::move(op)};
}

}  // namespace banz::core::chain
