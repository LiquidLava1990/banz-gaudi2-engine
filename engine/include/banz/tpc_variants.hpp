// BANZ_TPC_VARIANTS: a kernel's .text from another build of the same kernel (off when unset), for every model.
//
//   BANZ_TPC_VARIANTS=<kernel>:<variant>[,<kernel>:<variant>...]
//
// Every ELF load of <kernel>.o (ge::load_tpc_elf_text: the kernel registry and the runners' own loaders) reads
// <variant>.o from the same folder instead. The kernel keeps its name, registry slot, code load choice, arguments and
// launches. Only builds the TPC simulator proved byte equal to the kernel on every form belong here, such as the row
// kernel v2 files (kernels/src/*_v2.c). A missing variant file refuses the load (no silent fallback), and a switch
// that does not parse, names a kernel twice, maps a kernel to itself or names a variant whose generated argument
// layout (kernel_arg_layouts.inc) differs from the kernel's refuses every load, with the reason on stderr.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace banz::binders {
class LayoutRegistry;
}  // namespace banz::binders

namespace ge {

inline constexpr const char* kTpcVariantsEnv = "BANZ_TPC_VARIANTS";

struct TpcVariant {
    std::string kernel;   // ELF stem the loaders ask for
    std::string variant;  // ELF stem read in its place, from the same folder
};

struct TpcVariantTable {
    std::vector<TpcVariant> rows;
    std::string             error;  // set: the switch is refused and every load with it
};

// The table of a switch text; rows empty and error set when any entry is refused.
TpcVariantTable parse_tpc_variants(std::string_view text, const banz::binders::LayoutRegistry& layouts);

// The process's table: BANZ_TPC_VARIANTS read and checked against the built-in layouts once.
const TpcVariantTable& tpc_variants();

// The file a load of `obj_path` reads under `table`: the variant's file in the same folder when the file stem is a
// row's kernel, else `obj_path` itself.
std::string tpc_variant_path(const std::string& obj_path, const TpcVariantTable& table);

// The line a load prints when it took a variant's text: empty when `read_path` is `obj_path` (no variant). Printed
// per file actually read, so it proves a loader opened the variant (the parse line only shows the switch was read).
std::string tpc_variant_read_note(const std::string& obj_path, const std::string& read_path, uint32_t raw_size);

// A switch that acts only through a kernel variant (BANZ_ROPE_TAIL_SKIP_PREFIX with rope_tail_bf16_v2): empty when the
// switch value and the variant load agree; else the line naming which half has no effect without the other.
std::string switch_variant_note(std::string_view env, bool switch_on, std::string_view kernel,
                                std::string_view variant, const TpcVariantTable& table);

}  // namespace ge
