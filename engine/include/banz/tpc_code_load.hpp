#pragma once
// TPC I-cache bulk load at a cold kernel switch (BANZ_TPC_CODE_LOAD, default 0 = off).
//
// TPC_CMD bit 5 loads 32 KB and bit 4 loads 64 KB of code from ICACHE_BASE into the I-cache (gaudi2
// dcore0_tpc0_cfg_masks.h:350-361). Card 6, ds8u RESULT P5 (run_pf_20261222_191032): 32.5 KB of straight code costs
// 9.92 us by demand fetch, 0.72 us with the 32 KB load and 1.21 us with the 64 KB load, every byte exact. The load
// reads its whole size from the text start, so a text gets it only when its loader placed it alone at the start of
// a 64 KB aligned, zero padded region (the regions below); every other text keeps the demand fetch.
//
// Values: 0 off (code arenas and chain images byte for byte as before); 32 = the 32 KB load for texts up to 32 KB
// and the 64 KB load above (the executed path of the big multi-mode texts sits past 32 KB, ds8u RESULT P2); 64 = the
// 64 KB load for every text. Texts under 4 KB never load (the bench's break even, about 4 KB with the barrier).
//
// Every load waits: an engine-barrier NOP sits between TPC_CMD and TPC_EXECUTE, Intel's order (habanalabs
// gaudi/gaudi.c:8755 starts the kernel only after the prefetch). 32nowait and 64nowait drop that NOP, so TPC_EXECUTE
// follows TPC_CMD at once: the first form, which lost a completion twice on card 6 (Qwen4 B=8 verify, 12-22, every
// engine idle). They exist only as the control arm of the card test. 32wait and 64wait spell 32 and 64 so that a
// runner from before the wait form refuses them and keeps the load off.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ge {

enum class TpcCodeLoad : uint8_t { kOff = 0u, kAuto = 32u, kAll64 = 64u };
// Whether TPC_EXECUTE waits for the load (the NOP) or follows TPC_CMD at once (the control).
enum class TpcCodeLoadOrder : uint8_t { kWait = 0u, kNoWait = 1u };

struct TpcCodeLoadSetting {
    TpcCodeLoad      mode  = TpcCodeLoad::kOff;
    TpcCodeLoadOrder order = TpcCodeLoadOrder::kWait;
};

inline constexpr uint64_t kTpcCodeRegionBytes  = 64ull * 1024ull;  // a region's size and alignment
inline constexpr uint64_t kTpcCodeLoadMinBytes = 4ull * 1024ull;   // below this the load does not pay
inline constexpr uint64_t kTpcCodeLoad32Bytes  = 32ull * 1024ull;  // the largest text the 32 KB load covers
inline constexpr uint64_t kTpcCodePackedAlign  = 256ull;           // today's arena step (tpc_elf.cpp:73)
// ChainBuildOptions::tpc_code_load default: follow BANZ_TPC_CODE_LOAD, resolved at compile so the options stay a
// literal type (test_pchain_fable_w12 builds them constexpr).
inline constexpr uint8_t kTpcCodeLoadFollowEnv = 0xFFu;

// "0", "32", "64" ("32wait" and "64wait" alike), "32nowait" or "64nowait"; nullptr or "" is off. Anything else fails
// with a message naming the variable and leaves `out` off.
bool parse_tpc_code_load(const char* text, TpcCodeLoadSetting& out, std::string* err);

// BANZ_TPC_CODE_LOAD, read once a process. A bad value prints why on stderr and stays off.
TpcCodeLoadSetting tpc_code_load_setting_from_env() noexcept;
// Its mode (what the loaders and the region table need).
TpcCodeLoad tpc_code_load_from_env() noexcept;
// Whether a compile with the code load at `code_load_kb` (resolve_tpc_code_load) puts the NOP before TPC_EXECUTE
// behind each of its loads: yes unless the variable names a nowait control; never at 0.
bool tpc_code_load_waits(uint8_t code_load_kb) noexcept;

// The KB a chain compiles with: the variable for kTpcCodeLoadFollowEnv, else `field` as set (the compiler refuses
// values other than 0, 32 and 64).
uint8_t resolve_tpc_code_load(uint8_t field) noexcept;

// Bytes a text takes in a code arena: the next 256 B step when off (today's layout), its own 64 KB regions when on.
uint64_t tpc_code_slot_bytes(uint64_t text_bytes, TpcCodeLoad mode) noexcept;
// Extra bytes an arena allocation needs so its first region can start on a 64 KB boundary (0 when off).
uint64_t tpc_code_arena_slack(TpcCodeLoad mode) noexcept;
// Where the first text goes inside an allocation at `alloc_va` (the allocation itself when off).
uint64_t tpc_code_arena_base(uint64_t alloc_va, TpcCodeLoad mode) noexcept;

// KB a cold switch to a text of `text_bytes` loads: 0, 32 or 64.
uint32_t tpc_code_load_kb(TpcCodeLoad mode, uint64_t text_bytes) noexcept;

// Bytes a loader writes for one text: the text when off (as before), its whole slot when on, so the load never
// reads memory nobody wrote.
uint64_t tpc_code_upload_bytes(uint64_t text_bytes, TpcCodeLoad mode) noexcept;
// One staged chunk [off, off + chunk) of a text's upload: the text's bytes in it, zeros past the text's end.
void tpc_code_fill_chunk(uint8_t* dst, const uint8_t* text, uint64_t text_bytes, uint64_t off, uint64_t chunk) noexcept;

// Texts their loaders placed in their own regions. The owner is the card (DirectScalCard::free_hbm drops the texts
// of a freed allocation, close() all of the card's). A chain does not name its card, and the cards of one process
// number their memory alike, so a thread bound to its card (TpcCodeOwnerScope) looks up that card's texts alone, and
// any other thread only texts every card holding texts placed alike: a VA one card uses for its own region and
// another card for anything else never loads there. The chain compiler takes one snapshot a compile.
struct TpcCodeRegion {
    uint64_t text_va    = 0ull;
    uint64_t text_bytes = 0ull;
};
using TpcCodeRegions = std::shared_ptr<const std::vector<TpcCodeRegion>>;  // agreed texts, sorted by text_va

// Refuses a null owner, an empty text, or a text not on a 64 KB boundary (it cannot be in its own region).
bool tpc_code_regions_add(const void* owner, uint64_t text_va, uint64_t text_bytes, std::string* err);
// A loader's call after placing one text: lists it when `mode` is on and returns whether it did; a refusal prints why
// on stderr and that kernel keeps the demand fetch.
bool tpc_code_regions_note(const void* owner, TpcCodeLoad mode, uint64_t text_va, uint64_t text_bytes);
// A loader's call after placing one text its kernel filter leaves out (banz/tpc_code_filter.hpp), `mode` on: the text
// is noted but never listed, so it keeps the demand fetch and its card still counts as one whose loader notes.
void tpc_code_regions_note_left_out(const void* owner, TpcCodeLoad mode, uint64_t text_va, uint64_t text_bytes);
// Forgets the owner's texts in [first_va, end_va), listed or left out.
void tpc_code_regions_drop(const void* owner, uint64_t first_va, uint64_t end_va) noexcept;
// The calling thread's list: its bound card's texts, else the texts every card placed alike.
TpcCodeRegions tpc_code_regions_snapshot();
// Text bytes of the listed region starting at `text_va`, 0 when it is not one.
uint64_t tpc_code_region_text_bytes(const TpcCodeRegions& regions, uint64_t text_va) noexcept;
// Whether a loader noted any text (listed or left out) for the calling thread's bound card, or for any card on a
// thread bound to none. With BANZ_TPC_CODE_LOAD on, a chain that follows the variable is refused while this is false
// (hw_direct_scal.cpp): its texts came from a loader that notes nothing, so no load would happen and nothing would
// say so (12-23: Qwen4's own loader, until it took the common upload of banz/tpc_code_upload.hpp).
bool tpc_code_loader_noted() noexcept;

// Binds the calling thread to one card for its lifetime (a rank thread that compiles chains only for its own card),
// so its chains load that card's texts even where other cards placed theirs at other addresses. Nests; the
// destructor restores the binding before it.
class TpcCodeOwnerScope {
public:
    explicit TpcCodeOwnerScope(const void* owner) noexcept;
    ~TpcCodeOwnerScope();
    TpcCodeOwnerScope(const TpcCodeOwnerScope&)            = delete;
    TpcCodeOwnerScope& operator=(const TpcCodeOwnerScope&) = delete;

private:
    const void* prev_ = nullptr;
};

}  // namespace ge
