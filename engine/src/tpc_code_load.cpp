#include "banz/tpc_code_load.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <mutex>
#include <new>
#include <utility>

namespace ge {
namespace {

constexpr const char* kEnvName = "BANZ_TPC_CODE_LOAD";

// The values BANZ_TPC_CODE_LOAD takes. 32wait and 64wait equal 32 and 64; a runner from before the wait form refuses
// them (the load stays off there), so an arm naming them can never run the first form by mistake.
struct CodeLoadValue {
    const char*        text;
    TpcCodeLoadSetting setting;
};

constexpr CodeLoadValue kCodeLoadValues[] = {
    {"0", {TpcCodeLoad::kOff, TpcCodeLoadOrder::kWait}},
    {"32", {TpcCodeLoad::kAuto, TpcCodeLoadOrder::kWait}},
    {"64", {TpcCodeLoad::kAll64, TpcCodeLoadOrder::kWait}},
    {"32wait", {TpcCodeLoad::kAuto, TpcCodeLoadOrder::kWait}},
    {"64wait", {TpcCodeLoad::kAll64, TpcCodeLoadOrder::kWait}},
    {"32nowait", {TpcCodeLoad::kAuto, TpcCodeLoadOrder::kNoWait}},
    {"64nowait", {TpcCodeLoad::kAll64, TpcCodeLoadOrder::kNoWait}},
};

uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1ull) / a * a; }

struct Placed {
    const void* owner      = nullptr;
    uint64_t    text_va    = 0ull;
    uint64_t    text_bytes = 0ull;
    bool        listed     = true;  // false: noted, but left out by the kernel filter (never loads)
};

using OwnerList = std::pair<const void*, std::vector<TpcCodeRegion>>;

// One published state: the texts every owner placed alike, and each owner's own texts (sorted by owner, then VA).
struct RegionLists {
    std::vector<TpcCodeRegion> agreed;
    std::vector<OwnerList>     by_owner;
    std::vector<TpcCodeRegion> none;  // a bound thread whose card listed nothing
};

struct RegionTable {
    std::mutex                         mu;
    std::atomic<bool>                  any{false};  // set at the first text: until then free_hbm never takes the lock
    std::vector<Placed>                placed;      // every owner's texts
    std::shared_ptr<const RegionLists> empty = std::make_shared<const RegionLists>();
    std::shared_ptr<const RegionLists> lists = empty;
};

RegionTable& region_table() {
    static RegionTable table;
    return table;
}

thread_local const void* t_bound_owner = nullptr;  // TpcCodeOwnerScope

// Texts every owner placed at the same VA with the same length; `placed` sorted by VA.
std::vector<TpcCodeRegion> agreed_regions(const std::vector<Placed>& placed, size_t owners) {
    std::vector<TpcCodeRegion> out;
    for (size_t i = 0; i < placed.size();) {
        size_t j    = i;
        bool   same = true;
        for (; j < placed.size() && placed[j].text_va == placed[i].text_va; ++j) {
            same = same && placed[j].text_bytes == placed[i].text_bytes;
        }
        if (same && j - i == owners) out.push_back(TpcCodeRegion{placed[i].text_va, placed[i].text_bytes});
        i = j;
    }
    return out;
}

// Each owner's texts by VA; `placed` sorted by owner, then VA.
std::vector<OwnerList> owner_regions(const std::vector<Placed>& placed) {
    std::vector<OwnerList> out;
    for (const Placed& p : placed) {
        if (out.empty() || out.back().first != p.owner) out.emplace_back(p.owner, std::vector<TpcCodeRegion>{});
        out.back().second.push_back(TpcCodeRegion{p.text_va, p.text_bytes});
    }
    return out;
}

// The lists of the listed texts (a text left out by the kernel filter is only noted).
std::shared_ptr<const RegionLists> build_lists(const std::vector<Placed>& noted) {
    std::vector<Placed> placed;
    std::copy_if(noted.begin(), noted.end(), std::back_inserter(placed), [](const Placed& p) { return p.listed; });
    auto out = std::make_shared<RegionLists>();
    std::sort(placed.begin(), placed.end(), [](const Placed& a, const Placed& b) {
        return std::less<const void*>{}(a.owner, b.owner) || (a.owner == b.owner && a.text_va < b.text_va);
    });
    out->by_owner = owner_regions(placed);
    std::stable_sort(placed.begin(), placed.end(),
                     [](const Placed& a, const Placed& b) { return a.text_va < b.text_va; });
    out->agreed = agreed_regions(placed, out->by_owner.size());
    return out;
}

// Publishes the lists. If that cannot allocate, no text loads until the next change: a stale list could name a VA a
// newer owner uses for something else.
void publish(RegionTable& t) noexcept {
    try {
        t.lists = build_lists(t.placed);
    } catch (const std::bad_alloc&) {
        t.lists = t.empty;
        std::fprintf(stderr, "[TPC-CODE-LOAD] out of memory listing the code regions; no text loads\n");
    }
}

// The list a thread bound to `owner` (or no owner) compiles with, sharing the lists' lifetime.
TpcCodeRegions list_for(const std::shared_ptr<const RegionLists>& lists, const void* owner) {
    if (owner == nullptr) return TpcCodeRegions(lists, &lists->agreed);
    const auto before = [](const OwnerList& l, const void* o) { return std::less<const void*>{}(l.first, o); };
    const auto at     = std::lower_bound(lists->by_owner.begin(), lists->by_owner.end(), owner, before);
    const bool listed = at != lists->by_owner.end() && at->first == owner;
    return TpcCodeRegions(lists, listed ? &at->second : &lists->none);
}

// Why the text at `text_va` cannot be noted for `owner`, or nullptr when it can.
const char* refusal_reason(const void* owner, uint64_t text_va, uint64_t text_bytes) noexcept {
    if (owner == nullptr) return "no card owns it";
    if (text_bytes == 0ull) return "it is empty";
    if (text_va == 0ull || text_va % kTpcCodeRegionBytes != 0ull) return "it does not start a 64 KB region";
    return nullptr;
}

std::string region_refusal(uint64_t text_va, uint64_t text_bytes, const char* reason) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "TPC code region refused: text 0x%llx (%llu B): %s",
                  static_cast<unsigned long long>(text_va), static_cast<unsigned long long>(text_bytes), reason);
    return buf;
}

// Notes one text of `owner`, listed or (`listed` false) left out; a text noted again takes the newer length and state.
bool place_text(const void* owner, uint64_t text_va, uint64_t text_bytes, bool listed, std::string* err) {
    if (const char* reason = refusal_reason(owner, text_va, text_bytes)) {
        if (err != nullptr) *err = region_refusal(text_va, text_bytes, reason);
        return false;
    }
    RegionTable& t = region_table();
    std::lock_guard<std::mutex> lock(t.mu);
    const auto same = std::find_if(t.placed.begin(), t.placed.end(),
                                   [&](const Placed& p) { return p.owner == owner && p.text_va == text_va; });
    try {
        if (same != t.placed.end()) {
            same->text_bytes = text_bytes;
            same->listed     = listed;
        } else {
            t.placed.push_back(Placed{owner, text_va, text_bytes, listed});
        }
    } catch (const std::bad_alloc&) {
        if (err != nullptr) *err = "TPC code region table: out of memory";
        return false;
    }
    t.any.store(true, std::memory_order_release);
    publish(t);
    return true;
}

}  // namespace

bool parse_tpc_code_load(const char* text, TpcCodeLoadSetting& out, std::string* err) {
    out = TpcCodeLoadSetting{};
    if (text == nullptr || text[0] == '\0') return true;
    for (const CodeLoadValue& v : kCodeLoadValues) {
        if (std::strcmp(text, v.text) == 0) {
            out = v.setting;
            return true;
        }
    }
    if (err != nullptr) {
        *err = std::string(kEnvName) + " must be 0, 32 or 64 (KB of the TPC code load; 32wait and 64wait alike), or " +
               "32nowait or 64nowait (the control without the NOP before TPC_EXECUTE), not '" + text + "'";
    }
    return false;
}

TpcCodeLoadSetting tpc_code_load_setting_from_env() noexcept {
    static const TpcCodeLoadSetting setting = []() noexcept {
        TpcCodeLoadSetting s{};
        std::string why;
        if (!parse_tpc_code_load(std::getenv(kEnvName), s, &why)) {
            std::fprintf(stderr, "[TPC-CODE-LOAD] %s; the load stays off\n", why.c_str());
            return TpcCodeLoadSetting{};
        }
        if (s.mode == TpcCodeLoad::kOff) return s;
        const bool wait = s.order == TpcCodeLoadOrder::kWait;
        std::fprintf(stderr, "[TPC-CODE-LOAD] %s=%u%s: %s\n", kEnvName, unsigned(s.mode), wait ? "" : "nowait",
                     wait ? "engine-barrier NOP between each load and TPC_EXECUTE"
                          : "CONTROL, TPC_EXECUTE right behind each load (no NOP)");
        return s;
    }();
    return setting;
}

TpcCodeLoad tpc_code_load_from_env() noexcept { return tpc_code_load_setting_from_env().mode; }

bool tpc_code_load_waits(uint8_t code_load_kb) noexcept {
    return code_load_kb != 0u && tpc_code_load_setting_from_env().order == TpcCodeLoadOrder::kWait;
}

uint8_t resolve_tpc_code_load(uint8_t field) noexcept {
    return field == kTpcCodeLoadFollowEnv ? static_cast<uint8_t>(tpc_code_load_from_env()) : field;
}

uint64_t tpc_code_slot_bytes(uint64_t text_bytes, TpcCodeLoad mode) noexcept {
    if (mode == TpcCodeLoad::kOff) return align_up(text_bytes, kTpcCodePackedAlign);
    return align_up(std::max<uint64_t>(text_bytes, 1ull), kTpcCodeRegionBytes);
}

uint64_t tpc_code_arena_slack(TpcCodeLoad mode) noexcept {
    return mode == TpcCodeLoad::kOff ? 0ull : kTpcCodeRegionBytes;
}

uint64_t tpc_code_arena_base(uint64_t alloc_va, TpcCodeLoad mode) noexcept {
    return mode == TpcCodeLoad::kOff ? alloc_va : align_up(alloc_va, kTpcCodeRegionBytes);
}

uint32_t tpc_code_load_kb(TpcCodeLoad mode, uint64_t text_bytes) noexcept {
    if (mode == TpcCodeLoad::kOff || text_bytes < kTpcCodeLoadMinBytes) return 0u;
    if (mode == TpcCodeLoad::kAuto && text_bytes <= kTpcCodeLoad32Bytes) return 32u;
    return 64u;
}

uint64_t tpc_code_upload_bytes(uint64_t text_bytes, TpcCodeLoad mode) noexcept {
    return mode == TpcCodeLoad::kOff ? text_bytes : tpc_code_slot_bytes(text_bytes, mode);
}

void tpc_code_fill_chunk(uint8_t* dst, const uint8_t* text, uint64_t text_bytes, uint64_t off,
                         uint64_t chunk) noexcept {
    const uint64_t from_text = off < text_bytes ? std::min<uint64_t>(chunk, text_bytes - off) : 0ull;
    if (from_text != 0ull) std::memcpy(dst, text + off, static_cast<size_t>(from_text));
    if (from_text < chunk) std::memset(dst + from_text, 0, static_cast<size_t>(chunk - from_text));
}

bool tpc_code_regions_note(const void* owner, TpcCodeLoad mode, uint64_t text_va, uint64_t text_bytes) {
    if (mode == TpcCodeLoad::kOff) return false;
    std::string why;
    if (tpc_code_regions_add(owner, text_va, text_bytes, &why)) return true;
    std::fprintf(stderr, "[TPC-CODE-LOAD] %s; that kernel keeps the demand fetch\n", why.c_str());
    return false;
}

void tpc_code_regions_note_left_out(const void* owner, TpcCodeLoad mode, uint64_t text_va, uint64_t text_bytes) {
    std::string why;
    if (mode != TpcCodeLoad::kOff && !place_text(owner, text_va, text_bytes, /*listed=*/false, &why)) {
        std::fprintf(stderr, "[TPC-CODE-LOAD] %s; that left out kernel is not noted\n", why.c_str());
    }
}

bool tpc_code_regions_add(const void* owner, uint64_t text_va, uint64_t text_bytes, std::string* err) {
    return place_text(owner, text_va, text_bytes, /*listed=*/true, err);
}

bool tpc_code_loader_noted() noexcept {
    RegionTable& t = region_table();
    if (!t.any.load(std::memory_order_acquire)) return false;
    const void*                 owner = t_bound_owner;
    std::lock_guard<std::mutex> lock(t.mu);
    return std::any_of(t.placed.begin(), t.placed.end(),
                       [owner](const Placed& p) { return owner == nullptr || p.owner == owner; });
}

void tpc_code_regions_drop(const void* owner, uint64_t first_va, uint64_t end_va) noexcept {
    RegionTable& t = region_table();
    if (!t.any.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(t.mu);
    const auto gone = std::remove_if(t.placed.begin(), t.placed.end(), [&](const Placed& p) {
        return p.owner == owner && p.text_va >= first_va && p.text_va < end_va;
    });
    if (gone == t.placed.end()) return;
    t.placed.erase(gone, t.placed.end());
    publish(t);
}

TpcCodeRegions tpc_code_regions_snapshot() {
    RegionTable& t = region_table();
    std::shared_ptr<const RegionLists> lists;
    {
        std::lock_guard<std::mutex> lock(t.mu);
        lists = t.lists;
    }
    return list_for(lists, t_bound_owner);
}

TpcCodeOwnerScope::TpcCodeOwnerScope(const void* owner) noexcept : prev_(t_bound_owner) { t_bound_owner = owner; }

TpcCodeOwnerScope::~TpcCodeOwnerScope() { t_bound_owner = prev_; }

uint64_t tpc_code_region_text_bytes(const TpcCodeRegions& regions, uint64_t text_va) noexcept {
    if (!regions || text_va == 0ull) return 0ull;
    const auto at = std::lower_bound(regions->begin(), regions->end(), text_va,
                                     [](const TpcCodeRegion& r, uint64_t va) { return r.text_va < va; });
    return (at != regions->end() && at->text_va == text_va) ? at->text_bytes : 0ull;
}

}  // namespace ge
