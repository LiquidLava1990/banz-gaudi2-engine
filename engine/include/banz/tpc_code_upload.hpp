#pragma once
// The one upload of TPC kernel texts (ds8u lane, speed4 12-23). Every loader places its texts through
// upload_tpc_code_arena: the TPC registry (direct_scal.cpp upload_tpc_registry_to_hbm), an ELF list (the Qwen4
// runner's reload_tpc_elfs, at boot and at its reload_elfs command) and a late load of one kernel
// (engine/include/banz/core/exchange_fp32_sum.hpp). So the code load (BANZ_TPC_CODE_LOAD, banz/tpc_code_load.hpp) and its kernel
// filter (BANZ_TPC_CODE_LOAD_SKIP / _ONLY, banz/tpc_code_filter.hpp) act alike for every loader: with the switch on
// each text sits alone at the start of its own zero padded 64 KB region and is noted (listed, or left out by the
// filter), and the loader prints its lines; with the switch off each loader's arena is byte for byte what it wrote
// before. A loader that places texts another way notes nothing, and a chain that follows the switch refuses its
// texts (tpc_code_loader_noted), so the load can no longer be on and silently do nothing (12-23, card 7: Qwen4 at
// 32wait stepped as fast as without the load, its own loader had listed no text).
#include "banz/hw_direct_scal.hpp"
#include "banz/tpc_code_filter.hpp"
#include "banz/tpc_code_load.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ge {

// The card side of an upload: DirectScalCodeCard for a DirectScalCard, a fake in the host tests.
class TpcCodeCard {
public:
    virtual ~TpcCodeCard() = default;
    // The region table's owner: the card (DirectScalCard::free_hbm and close() drop the texts noted under it).
    virtual const void* owner() const noexcept = 0;
    // The card's module id for the chain recorder's kernel names; -1 when the card has none.
    virtual int module() const noexcept { return -1; }
    virtual HbmAlloc    alloc(uint64_t bytes, std::string* err) = 0;
    // Frees `a` and forgets every text noted in it.
    virtual void release(HbmAlloc& a) noexcept = 0;
    // The host side of the staging buffer; empty when the card has none.
    virtual std::span<uint8_t> stage() noexcept = 0;
    // Copies the first `bytes` of the staging buffer to `dst_va`.
    virtual bool send(uint64_t dst_va, uint64_t bytes, std::string* err) = 0;
};

// A DirectScalCard: its HBM allocator, and its scratch buffer as the stage.
class DirectScalCodeCard final : public TpcCodeCard {
public:
    explicit DirectScalCodeCard(DirectScalCard& card) noexcept : card_(card) {}
    const void*        owner() const noexcept override;
    int                module() const noexcept override;
    HbmAlloc           alloc(uint64_t bytes, std::string* err) override;
    void               release(HbmAlloc& a) noexcept override;
    std::span<uint8_t> stage() noexcept override;
    bool               send(uint64_t dst_va, uint64_t bytes, std::string* err) override;

private:
    DirectScalCard& card_;
};

// One text a loader places: the name its kernel filter matches (the registry's kernel name, Qwen4's spec name, the
// late load's ELF file name without .o) and its bytes.
struct TpcCodeText {
    std::string_view         name;
    std::span<const uint8_t> bytes;
};

// The lines a loader prints with the switch on. A kernel of the never-load table (kTpcCodeNeverLoad) gets its own
// "<name> left out (never bulk loaded: <reason>; web <row>)" line in both.
enum class TpcCodeReport : uint8_t {
    kSet,   // its whole kernel set: the filter summary (BANZ_TPC_CODE_LOAD_SKIP / _ONLY names it lacks are "missing"),
            // a line for each kernel of the table in it, and the count line
    kEach,  // kernels one at a time (a late load): "<name> left out" for a text the filter leaves out, nothing else
};

// One loader's upload; `loader` names it in the [TPC-CODE-*] lines. `pad_steps` and `min_alloc_bytes` keep what that
// loader wrote with the switch off before the common upload, so off stays byte for byte as before: `pad_steps` writes
// each text's whole 256 B step with zeros past its end (an ELF list's one host image), else the text alone (the
// registry); `min_alloc_bytes` is the smallest allocation (a late load's 4 KB). With the switch on every text gets its
// whole zero padded region.
struct TpcCodeUploadRequest {
    std::string_view             loader;
    std::span<const TpcCodeText> texts;
    bool                         pad_steps       = false;
    uint64_t                     min_alloc_bytes = 0ull;
    TpcCodeReport                report          = TpcCodeReport::kSet;
};

// The mode and kernel filter an upload applies.
struct TpcCodeUploadSetting {
    TpcCodeLoad                mode   = TpcCodeLoad::kOff;
    const TpcCodeKernelFilter* filter = nullptr;  // nullptr: every text may load
};
// BANZ_TPC_CODE_LOAD and, when it is on, BANZ_TPC_CODE_LOAD_SKIP / _ONLY (each read once a process).
TpcCodeUploadSetting tpc_code_upload_setting_from_env();

// One placed arena.
struct TpcCodeArena {
    HbmAlloc              alloc;              // owns every text: release or free_hbm it when done
    std::vector<uint64_t> text_va;            // one a text, in the request's order
    uint64_t              span_bytes = 0ull;  // from the first text to the end of the last step or region
    size_t                listed     = 0u;    // texts the code load reads (0 with the switch off)
    std::string           filter_line;        // the [TPC-CODE-FILTER] lines printed (one a line), "" when none
};

// Allocates one arena on `card` and writes every text; with the switch on it notes each text and prints the loader's
// lines (TpcCodeReport). No texts: true, nothing allocated.
// Fails with `err`, the arena released and nothing of it noted, on an empty text, a card without a staging buffer, a
// failed allocation or copy, or (switch on) a text the filter lets load that did not get listed.
bool upload_tpc_code_arena(TpcCodeCard& card, const TpcCodeUploadRequest& req, const TpcCodeUploadSetting& setting,
                           TpcCodeArena& out, std::string* err);

}  // namespace ge
