#pragma once
// Waits at card open (any model, any layout). After a process dies with a chain still running, the driver ends it:
// closing the device resets it (reset upon device release: every engine queue stopped, the ARCs halted), and while
// that release and reset run, an open is refused with EBUSY or EAGAIN. So a card open is tried again while the driver
// says busy, and the card is used only once every engine reports idle. Both waits are bounded and read only: no reset
// and no register write. Only idle opens the card: busy engines, an unanswered, failed or missing idle query refuse it.
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core {

inline constexpr uint32_t kCardWaitMsDefault = 10000u;  // BANZ_CARD_IDLE_WAIT_MS unset
inline constexpr uint32_t kCardWaitMsMax     = 600000u;
inline constexpr uint32_t kCardWaitStepMs    = 100u;

// One open try: its result (a descriptor, or negative) and the errno it left.
struct CardOpenTry {
    int fd  = -1;
    int err = 0;
};

// A wait setting's text in ms, at most kCardWaitMsMax; unset, empty or bad: `unset_ms`.
inline uint32_t card_wait_ms_from(const char* v, uint32_t unset_ms) {
    if (v == nullptr || *v == '\0') return unset_ms;
    char*               end = nullptr;
    const unsigned long ms  = std::strtoul(v, &end, 10);
    if (end == nullptr || *end != '\0' || ms > kCardWaitMsMax) return unset_ms;
    return static_cast<uint32_t>(ms);
}

// BANZ_CARD_IDLE_WAIT_MS: how long a card open waits for the driver and for idle engines (default 10000 ms, at most
// 600000; 0: one open try and no idle check). A bad value keeps the default.
inline uint32_t card_idle_wait_ms() {
    return card_wait_ms_from(std::getenv("BANZ_CARD_IDLE_WAIT_MS"), kCardWaitMsDefault);
}

// The errno of a failed try: a negative result below -1 carries it, else the errno it left.
inline int card_open_errno(const CardOpenTry& t) { return t.fd < -1 ? -t.fd : t.err; }

// The driver refuses for now (an earlier process still holds or releases the card, or it resets it after a release).
inline bool card_open_busy(const CardOpenTry& t) {
    const int e = card_open_errno(t);
    return e == EBUSY || e == EAGAIN;
}

// The driver found no whole 2 MiB host block for the card's context (kernel log: "Failed to create context -12").
inline bool card_open_no_block(const CardOpenTry& t) { return t.fd < 0 && card_open_errno(t) == ENOMEM; }

// The same, read from the text wait_card_open leaves, for a caller that holds only that.
inline bool card_open_no_block(const std::string& err) {
    return err.find("(errno " + std::to_string(ENOMEM) + ")") != std::string::npos;
}

// Tries `open` until it gives a descriptor, fails for good, or `wait_ms` passed (one try every kCardWaitStepMs).
// Returns the descriptor, or -1 with `err` naming the card, the errno and, when busy, how long it waited.
template <class OpenFn, class SleepFn>
int wait_card_open(OpenFn&& open, SleepFn&& sleep_ms, uint32_t wait_ms, const std::string& card, std::string* err) {
    for (uint32_t waited = 0u;; waited += kCardWaitStepMs) {
        const CardOpenTry t = open();
        if (t.fd >= 0) return t.fd;
        const bool busy = card_open_busy(t);
        if (!busy || waited >= wait_ms) {
            if (err != nullptr) {
                *err = card + ": the driver refused the open (errno " + std::to_string(card_open_errno(t)) + ")" +
                       (busy ? " for " + std::to_string(waited) + " ms: an earlier process still holds or releases the card"
                             : std::string());
            }
            return -1;
        }
        sleep_ms(kCardWaitStepMs);
    }
}

// The busy engines bitmask has four words of 64 engines (Gaudi 2 has more than 64 engines), word 0 first.
inline constexpr size_t kCardMaskWords = 4u;

// The libhl-thunk entry point that answers the engine idle query.
inline constexpr const char* kCardIdleQuerySymbol = "hlthunk_get_busy_engines_mask";

// One read of the engines: idle, busy (the query answered: not idle), the query itself failed (with its errno), or the
// library has no such query at all (kQueryMissing, which refuses like a failed query).
enum class CardIdleState : uint8_t { kIdle, kBusy, kQueryFailed, kQueryMissing };

struct CardIdleRead {
    CardIdleState state                     = CardIdleState::kBusy;
    int           err                       = 0;
    uint64_t      busy_mask[kCardMaskWords] = {};  // the driver's busy engines bitmask, every word, when it answered busy
};

// The driver's HW_IDLE answer as libhl-thunk hands it: struct hlthunk_engines_idle_info (hlthunk.h:180), is_idle and
// the busy engines bitmask (the driver's struct hl_info_hw_idle, habanalabs_accel.h:1421).
struct CardEnginesIdleInfo {
    uint32_t is_idle                = 0u;
    uint32_t pad                    = 0u;
    uint64_t mask[kCardMaskWords]   = {};
};
static_assert(sizeof(CardEnginesIdleInfo) == 40u, "hlthunk_engines_idle_info is 40 bytes");

// One read through hlthunk_get_busy_engines_mask(fd, &info), judged by the call's own result only: 0 means the driver
// answered (is_idle: idle or busy), a negative value is the errno of its own INFO ioctl (libhl-thunk.so 0x7de0 returns
// -errno taken right after the ioctl; the driver refuses HW_IDLE with -EBUSY while the device is in a reset or not
// operational, habanalabs_ioctl.c:1469 to 1473). errno is never read: it may hold an old value (the thunk retries EINTR
// and EAGAIN and leaves them set after an answer).
inline CardIdleRead card_idle_read(int rc, const CardEnginesIdleInfo& info) {
    if (rc < 0) return {CardIdleState::kQueryFailed, -rc, {}};
    if (rc > 0) return {CardIdleState::kQueryFailed, EPROTO, {}};
    if (info.is_idle != 0u) return {CardIdleState::kIdle, 0, {}};
    CardIdleRead busy{CardIdleState::kBusy, 0, {}};
    for (size_t w = 0u; w < kCardMaskWords; ++w) busy.busy_mask[w] = info.mask[w];
    return busy;
}

// The library has no idle query (an old libhl-thunk): nothing to read, and the open is refused, naming the symbol.
inline CardIdleRead card_idle_query_missing() { return {CardIdleState::kQueryMissing, ENOSYS, {}}; }

// The driver did not answer yet: the device is in its reset after a release or not operational (EBUSY), or the call was
// interrupted. Read again within the bound, as busy engines are.
inline bool card_idle_query_unanswered(int err) { return err == EBUSY || err == EAGAIN || err == EINTR; }

// Every outcome but kIdle refuses the open: busy engines or an unanswered query for the whole bound (kRefused), or a
// query that failed (kQueryFailed). A failed query never counts as idle.
enum class CardIdleOutcome : uint8_t { kIdle, kRefused, kQueryFailed };

inline const char* card_idle_refused_tail() {
    return "refused, nothing was reset (check the card, then start again; BANZ_CARD_IDLE_WAIT_MS=0 opens without the "
           "check)";
}

inline std::string card_errno_text(int err) { return "errno " + std::to_string(err) + ", " + std::strerror(err); }

inline std::string card_query_failed_text(const std::string& card, int err) {
    return card + ": the engine idle query failed (" + card_errno_text(err) + "); a failed query never counts as idle: " +
           card_idle_refused_tail();
}

inline std::string card_query_missing_text(const std::string& card) {
    return card + ": libhl-thunk has no " + kCardIdleQuerySymbol +
           ", so the engine idle check cannot run; a missing query never counts as idle: refused, nothing was reset "
           "(update libhl-thunk to a build that has it, or set BANZ_CARD_IDLE_WAIT_MS=0 to open without the check)";
}

inline std::string card_query_unanswered_text(const std::string& card, uint64_t waited, int err) {
    return card + ": the engine idle query was not answered for " + std::to_string(waited) + " ms (" +
           card_errno_text(err) + ": the driver refuses it while the device resets or is not operational); " +
           card_idle_refused_tail();
}

// Every word of the busy mask in hex, word 0 first: "0x5,0x0,0x10,0x0".
inline std::string card_busy_mask_text(const uint64_t (&mask)[kCardMaskWords]) {
    std::string text;
    for (size_t w = 0u; w < kCardMaskWords; ++w) {
        char word[24];
        std::snprintf(word, sizeof(word), "0x%llx", static_cast<unsigned long long>(mask[w]));
        if (w != 0u) text += ',';
        text += word;
    }
    return text;
}

inline std::string card_busy_text(const std::string& card, uint64_t waited,
                                  const uint64_t (&busy_mask)[kCardMaskWords]) {
    return card + ": engines still busy after " + std::to_string(waited) +
           " ms at open (the idle query answered: not idle, busy engines mask " + card_busy_mask_text(busy_mask) +
           ", 64 engines per word, word 0 first): a chain of an earlier process may still run; " +
           card_idle_refused_tail();
}

// Monotonic milliseconds, the clock of a wait: the naps and the time a slow read takes both count, and a step of the
// wall clock never does.
struct CardSteadyMs {
    uint64_t operator()() const {
        const auto since_start = std::chrono::steady_clock::now().time_since_epoch();
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(since_start).count());
    }
};

// Reads `idle() -> CardIdleRead` until every engine reports idle or `wait_ms` passed on `now_ms` (a read at least every
// kCardWaitStepMs; the bound and the time in the refusal are the clock's, not a count of naps). kIdle when idle, or at
// once when `wait_ms` is 0 (no check). Busy engines and an unanswered query are read again; kRefused when either lasts
// the whole bound. kQueryFailed at once when a read failed otherwise or the library has no query (no further reads).
// `msg` gets the refusal for both.
template <class IdleFn, class SleepFn, class NowFn = CardSteadyMs>
CardIdleOutcome wait_card_idle(IdleFn&& idle, SleepFn&& sleep_ms, uint32_t wait_ms, const std::string& card,
                               std::string* msg, NowFn&& now_ms = NowFn{}) {
    if (wait_ms == 0u) return CardIdleOutcome::kIdle;
    const uint64_t began = now_ms();
    for (;;) {
        const CardIdleRead read = idle();
        if (read.state == CardIdleState::kIdle) return CardIdleOutcome::kIdle;
        if (read.state == CardIdleState::kQueryMissing) {
            if (msg != nullptr) *msg = card_query_missing_text(card);
            return CardIdleOutcome::kQueryFailed;
        }
        const bool failed = read.state == CardIdleState::kQueryFailed;
        if (failed && !card_idle_query_unanswered(read.err)) {
            if (msg != nullptr) *msg = card_query_failed_text(card, read.err);
            return CardIdleOutcome::kQueryFailed;
        }
        const uint64_t waited = now_ms() - began;
        if (waited >= wait_ms) {
            if (msg != nullptr) {
                *msg = failed ? card_query_unanswered_text(card, waited, read.err)
                              : card_busy_text(card, waited, read.busy_mask);
            }
            return CardIdleOutcome::kRefused;
        }
        sleep_ms(kCardWaitStepMs);
    }
}

}  // namespace banz::core
