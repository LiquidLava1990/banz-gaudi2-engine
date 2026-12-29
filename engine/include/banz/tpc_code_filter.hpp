#pragma once
// Per kernel choice of the TPC code load (ds8u lane, speed4 12-23). BANZ_TPC_CODE_LOAD (banz/tpc_code_load.hpp)
// loads every text its loader lists, except the kernels of kTpcCodeNeverLoad below, which never load; these two
// variables narrow that list further by kernel name. Both unset by default: every listed text but the table's loads.
//   BANZ_TPC_CODE_LOAD_SKIP=a,b   kernels a and b keep the demand fetch too, every other kernel loads;
//   BANZ_TPC_CODE_LOAD_ONLY=a,b   only kernels a and b load, every other kernel keeps the demand fetch; naming a
//                                 kernel of the table is refused.
// Names are the loaders' kernel names (the TPC registry name, or the ELF file name without .o for a late load). A kernel
// left out still sits alone in its region, so the code arena and every other launch stay as they were; its text is
// only not listed, so its TPC_CMD carries no load and no NOP. The card 6 arms that split the 12-22 B=8 verify hang
// (core 0 stuck in the dedup pack, ds8u RESULT N and O) use them; a clean arm without a kernel is a hint, not a
// release.
#include "banz/tpc_code_load.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ge {

// A kernel that must never take the bulk code load, whatever the variables say: a property of the kernel, applied
// by every loader through tpc_code_kernel_loads. `web_row` is the finding in the web of record.
struct TpcCodeNeverLoad {
    std::string_view name;
    std::string_view reason;
    std::string_view web_row;
};

// The reason of the kernels left out only for sharing the pack's shape (no other kernel has all its traits).
inline constexpr std::string_view kTpcCodePackLikeReason =
    "one core kernel with stores and a flush like the hanging pack, a precaution";

// The reason of the pack kernel itself, in its plain and its compact experts build.
inline constexpr std::string_view kTpcCodePackHangReason =
    "the load hangs it, in its leader core 0, the only core with scalar stores and cache_flush";

// The kernels that never take the bulk code load (coordinator 12-23). BANZ_TPC_CODE_LOAD_SKIP only adds to them;
// BANZ_TPC_CODE_LOAD_ONLY naming one is refused.
inline constexpr TpcCodeNeverLoad kTpcCodeNeverLoad[] = {
    {"banz_moe_dedup_pack_f8_bf16", kTpcCodePackHangReason, "GW_W32_HANG_PACK_LEADER"},
    {"banz_moe_dedup_pack_compact_v5", kTpcCodePackHangReason, "GW_W32_HANG_PACK_LEADER"},
    {"banz_dsv4_dd_kv_keylist", kTpcCodePackLikeReason, "GW_DSV41_CODE_LOAD_FILTER"},
    {"banz_dsv4_dec_dq_pcie_send_bf16", kTpcCodePackLikeReason, "GW_DSV41_CODE_LOAD_FILTER"},
    {"banz_dsv4_dec_route_rmw_i32", kTpcCodePackLikeReason, "GW_DSV41_CODE_LOAD_FILTER"},
};

// The table's entry for kernel `name` (exact name), or nullptr.
const TpcCodeNeverLoad* tpc_code_never_load(std::string_view name) noexcept;

// What a loader adds to "<name> left out": " (never bulk loaded: <reason>; web <row>)" for a kernel of the table,
// "" for any other.
std::string tpc_code_never_load_note(std::string_view name);

enum class TpcCodeFilterKind : uint8_t { kAll = 0u, kSkip = 1u, kOnly = 2u, kNone = 3u };

struct TpcCodeKernelFilter {
    TpcCodeFilterKind        kind = TpcCodeFilterKind::kAll;
    std::vector<std::string> names;  // sorted, unique
};

// The two variables' values (nullptr or "" is unset). Both set, an empty name ("a,,b"), a name with a character
// outside [A-Za-z0-9_.] or an only list naming a kernel of kTpcCodeNeverLoad fails with a message naming the variable
// and leaves `out` at kNone: no kernel loads.
bool parse_tpc_code_kernel_filter(const char* skip, const char* only, TpcCodeKernelFilter& out, std::string* err);

// The two variables, read once a process; a refusal prints why on stderr and no kernel loads.
const TpcCodeKernelFilter& tpc_code_kernel_filter_from_env();

// Whether kernel `name` gets the code load under `f` (exact names); never for a kernel of kTpcCodeNeverLoad.
bool tpc_code_kernel_loads(const TpcCodeKernelFilter& f, std::string_view name) noexcept;

// The loader's line after it listed `kernels`: "" under kAll when every kernel loads, else the kind (kAll with a
// kernel of the table left out shows as skip), the named kernels that load (only) or stay out (skip), both counts, and
// every kernel the variables name that the loader does not have (a typo would run the wrong arm).
std::string tpc_code_filter_summary(const TpcCodeKernelFilter& f, const std::vector<std::string>& kernels);

// A kernel's name from its ELF path: the file name without directories and without a trailing ".o".
std::string tpc_code_kernel_name(std::string_view elf_path);

// The loader's call after placing kernel `name`'s text: lists it (tpc_code_regions_note) when `f` lets it load, else
// notes it as left out (tpc_code_regions_note_left_out), and returns whether it got listed; a kernel left out keeps
// the demand fetch. banz/tpc_code_upload.hpp calls it for every text a loader places.
bool tpc_code_regions_note_kernel(const void* owner, TpcCodeLoad mode, std::string_view name, uint64_t text_va,
                                  uint64_t text_bytes, const TpcCodeKernelFilter& f);

// The line a loader prints after an upload: "" with the load off or under kAll, else "[TPC-CODE-FILTER] <loader>: "
// and the summary. A named kernel another loader holds shows as missing here and as left out in that loader's line.
std::string tpc_code_filter_line(TpcCodeLoad mode, const TpcCodeKernelFilter& f, const std::vector<std::string>& kernels,
                                 std::string_view loader);

}  // namespace ge
