// Core network watch (nic_watch.hpp): a fixed table of NIC endpoints, filled at setup, read only after a timeout. The
// table lock is taken at setup, at teardown and, for one copy of the table, by the timeout line.
#include "banz/core/nic_watch.hpp"

#include <algorithm>
#include <mutex>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace banz::core::nic_watch {

namespace {

constexpr size_t kPerCard = 6u;  // differing endpoints named for one card
constexpr size_t kNamed   = 4u;  // endpoints named by the reading

struct Slot {
    const void* owner = nullptr;  // nullptr: free
    Endpoint    ep{};
};

constinit std::mutex g_lock;
constinit Slot       g_slots[kSlots]{};

// Reads 32 bit words of server memory without ever faulting: the kernel copies the word into a pipe and answers an
// address that is not mapped with an error, never a signal. No pipe (or a pipe that broke) reads nothing.
class WordReader {
public:
    WordReader() noexcept {
#if defined(__linux__)
        int fds[2] = {-1, -1};
        if (::pipe2(fds, O_CLOEXEC | O_NONBLOCK) == 0) {
            rd_ = fds[0];
            wr_ = fds[1];
        }
#endif
    }
    ~WordReader() { shut(); }
    WordReader(const WordReader&)            = delete;
    WordReader& operator=(const WordReader&) = delete;

    bool load(const volatile uint32_t* p, uint32_t& out) noexcept {
        if (p == nullptr) return false;
#if defined(__linux__)
        uint32_t     v    = 0u;
        const size_t want = sizeof v;
        if (wr_ < 0 || ::write(wr_, const_cast<const uint32_t*>(p), want) != static_cast<ssize_t>(want)) return false;
        if (::read(rd_, &v, want) != static_cast<ssize_t>(want)) {
            shut();  // a word left in the pipe would be read as the next one
            return false;
        }
        out = v;
        return true;
#else
        out = *p;
        return true;
#endif
    }

private:
    void shut() noexcept {
#if defined(__linux__)
        if (rd_ >= 0) ::close(rd_);
        if (wr_ >= 0) ::close(wr_);
#endif
        rd_ = -1;
        wr_ = -1;
    }
    int rd_ = -1;
    int wr_ = -1;
};

struct Reading {
    Endpoint ep{};
    bool     read   = false;
    uint32_t pi     = 0u;
    uint32_t ci     = 0u;
    uint32_t behind = 0u;  // doorbells rung and not yet taken by the NIC
};

bool power_of_two(uint32_t n) noexcept { return n >= 2u && (n & (n - 1u)) == 0u; }

Reading read_one(WordReader& words, const Endpoint& ep) noexcept {
    Reading  out{};
    out.ep      = ep;
    uint32_t pi = 0u;
    uint32_t ci = 0u;
    if (!power_of_two(ep.entries) || !words.load(ep.produced, pi) || !words.load(ep.consumed, ci)) return out;
    const uint32_t mask = ep.entries - 1u;
    out.read            = true;
    out.pi              = pi & mask;
    out.ci              = ci & mask;
    out.behind          = (out.pi - out.ci) & mask;
    return out;
}

bool differs(const Reading& r) noexcept { return !r.read || r.behind != 0u; }

std::string endpoint_text(const Reading& r) {
    std::string out = "port" + std::to_string(r.ep.port) + " peer" + std::to_string(r.ep.peer) + " link" +
                      std::to_string(r.ep.link);
    if (!r.read) return out + " unread";
    return out + " pi=" + std::to_string(r.pi) + " ci=" + std::to_string(r.ci) + " behind=" + std::to_string(r.behind);
}

// "mod2 even", or "mod2 " and the differing endpoints (the first kPerCard) of the rows [first, last) of one card.
std::string card_text(const std::vector<Reading>& rows, size_t first, size_t last) {
    std::string out = "mod" + std::to_string(rows[first].ep.module);
    size_t      n   = 0u;
    for (size_t i = first; i < last; ++i) {
        if (!differs(rows[i])) continue;
        if (n++ < kPerCard) out += (n == 1u ? " " : ", ") + endpoint_text(rows[i]);
    }
    if (n == 0u) return out + " even";
    return n > kPerCard ? out + " and " + std::to_string(n - kPerCard) + " more" : out;
}

// Every card of the sorted rows, one after the other.
std::string cards_text(const std::vector<Reading>& rows) {
    std::string out;
    for (size_t first = 0u; first < rows.size();) {
        size_t last = first;
        while (last < rows.size() && rows[last].ep.module == rows[first].ep.module) ++last;
        out += (out.empty() ? "" : "; ") + card_text(rows, first, last);
        first = last;
    }
    return out;
}

// "card 1 port 6, card 2 port 4 and 3 more": the first kNamed of `rows`.
std::string named_text(const std::vector<const Reading*>& rows) {
    std::string out;
    for (size_t i = 0u; i < rows.size() && i < kNamed; ++i) {
        out += (i == 0u ? "card " : ", card ") + std::to_string(rows[i]->ep.module) + " port " +
               std::to_string(rows[i]->ep.port);
    }
    return rows.size() > kNamed ? out + " and " + std::to_string(rows.size() - kNamed) + " more" : out;
}

// The one reading, from the numbers only: a readable endpoint behind anywhere, else an unreadable one on this card,
// else this card's endpoints all equal, else this card has none.
std::string reading(uint32_t module, const std::vector<Reading>& rows) {
    std::vector<const Reading*> behind;
    std::vector<const Reading*> own_unread;
    size_t                      own = 0u;
    for (const Reading& r : rows) {
        if (r.read && r.behind != 0u) behind.push_back(&r);
        if (r.ep.module != module) continue;
        ++own;
        if (!r.read) own_unread.push_back(&r);
    }
    if (!behind.empty()) return "network behind on " + named_text(behind);
    if (!own_unread.empty()) return "network unread on " + named_text(own_unread);
    return own != 0u ? "network done on this card" : "no network endpoint watched on this card";
}

// A copy of the table: the lock is held for kSlots plain copies only (the room is reserved before it is taken), and no
// code holds it while it calls anything else, so a reader never waits on a stalled thread.
std::vector<Endpoint> snapshot() {
    std::vector<Endpoint> out;
    out.reserve(kSlots);
    std::lock_guard<std::mutex> lock(g_lock);
    for (const Slot& s : g_slots) {
        if (s.owner != nullptr) out.push_back(s.ep);
    }
    return out;
}

bool before(const Reading& a, const Reading& b) noexcept {
    return a.ep.module != b.ep.module ? a.ep.module < b.ep.module : a.ep.port < b.ep.port;
}

}  // namespace

uint32_t add(const void* owner, const std::vector<Endpoint>& endpoints) {
    if (owner == nullptr) return 0u;
    std::lock_guard<std::mutex> lock(g_lock);
    uint32_t                    stored  = 0u;
    size_t                      free_at = 0u;
    for (const Endpoint& ep : endpoints) {
        while (free_at < kSlots && g_slots[free_at].owner != nullptr) ++free_at;
        if (free_at == kSlots) break;
        g_slots[free_at] = Slot{owner, ep};
        ++stored;
    }
    return stored;
}

void remove(const void* owner) noexcept {
    std::lock_guard<std::mutex> lock(g_lock);
    for (Slot& s : g_slots) {
        if (s.owner == owner) s = Slot{};
    }
}

std::string text(uint32_t module) {
    const std::vector<Endpoint> eps = snapshot();
    WordReader                  words;
    std::vector<Reading> rows;
    rows.reserve(eps.size());
    for (const Endpoint& ep : eps) rows.push_back(read_one(words, ep));
    std::stable_sort(rows.begin(), rows.end(), before);
    std::string body = rows.empty() ? std::string("none watched") : cards_text(rows);
    if (rows.size() == kSlots) body += "; table full";
    return body + "; reading: " + reading(module, rows);
}

void reset_for_test() noexcept {
    std::lock_guard<std::mutex> lock(g_lock);
    for (Slot& s : g_slots) s = Slot{};
}

}  // namespace banz::core::nic_watch
