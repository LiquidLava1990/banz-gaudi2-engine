// SPDX-License-Identifier: Apache-2.0
#pragma once
// A step part's own copy of a kernel on the card: the text of one ELF, its card address and its hash. part_kernel.hpp
// borrows the registry's kernel or loads this one.
#include "banz/core/boot_kernels.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_code_upload.hpp"
#include "banz/tpc_elf.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace banz::core {

// A kernel by its registry name and its ELF file: the caller names both, a part knows no kernel by name.
struct KernelFile {
    const char* name = "";
    const char* file = "";
};

struct KernelText {
    ::ge::HbmAlloc text_alloc{};
    uint64_t       text_va   = 0ULL;  // the text's start: its own 64 KB region under BANZ_TPC_CODE_LOAD
    uint64_t       code_hash = 0ULL;
    uint32_t       raw_size  = 0u;
    bool           small_vlm = false;

    bool     valid() const noexcept { return text_alloc.valid() && raw_size > 0u; }
    uint64_t dev_va() const noexcept { return text_va != 0ULL ? text_va : text_alloc.dev_va; }
};

namespace detail {

inline uint64_t fnv1a64(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::string join_elf_path(const std::string& dir, const char* file) {
    if (dir.empty()) return std::string(file);
    if (dir.back() == '/') return dir + file;
    return dir + "/" + file;
}

}  // namespace detail

// Loads banz_fp32_sum4_ordered.o from tpc_dir, validates ELF invariants, and uploads .text to HBM.
inline bool load_roce_kernel_file(::ge::DirectScalCard& card,
                                  const std::string& tpc_dir,
                                  const char* kernel_file,
                                  KernelText& out_kernel,
                                  std::string& err) {
    out_kernel = KernelText{};
    if (!card.is_open() || card.poisoned()) {
        err = "DirectScalCard is not open or is poisoned";
        return false;
    }
    const std::string path = detail::join_elf_path(tpc_dir, kernel_file);
    const auto img = ::ge::load_tpc_elf_text(path, kernel_file, /*reject_rodata=*/true);
    if (!img.has_value()) {
        err = "failed to load " + path;
        return false;
    }
    if (img->has_unsupported_rodata || img->small_vlm || img->raw_size == 0u ||
        img->text_bytes.empty()) {  // the loader refuses a text of ge::kTpcMaxTextBytes or more
        err = "invalid TPC ELF " + path + " (raw_size=" + std::to_string(img->raw_size) +
              ", meta4=" + std::to_string(static_cast<unsigned>(img->special_function_used)) +
              ", rodata=" + std::to_string(img->rodata_size) + ")";
        return false;
    }
    // The common code upload (banz/tpc_code_upload.hpp): its own 64 KB region with BANZ_TPC_CODE_LOAD, noted under its
    // ELF name, "late load: <name> left out" when the kernel filter leaves it out; off, the text alone in at least
    // 4 KB, as before.
    const std::string                kname = ::ge::tpc_code_kernel_name(path);
    const ::ge::TpcCodeText          text{kname, img->text_bytes};
    const ::ge::TpcCodeUploadRequest late{"late load", {&text, 1u}, false, 4096ULL, ::ge::TpcCodeReport::kEach};
    ::ge::DirectScalCodeCard         code_card(card);
    ::ge::TpcCodeArena               arena;
    if (!::ge::upload_tpc_code_arena(code_card, late, ::ge::tpc_code_upload_setting_from_env(), arena, &err)) {
        if (err.empty()) err = "the code upload failed for " + path;
        return false;
    }

    card.invalidate_tpc_icache();
    (void)boot_kernels::late_load::note(card.module_id(), path.c_str());
    const uint64_t text_va = arena.text_va[0];
    out_kernel.text_alloc  = arena.alloc;
    out_kernel.text_va     = text_va;
    out_kernel.code_hash   = detail::fnv1a64(img->text_bytes.data(), img->text_bytes.size());
    out_kernel.raw_size    = img->raw_size;
    out_kernel.small_vlm   = img->small_vlm;
#ifdef BANZ_DEVICE_TIMELINE
    if (std::getenv("BANZ_DEVICE_PROBE") != nullptr) {
        std::fprintf(stderr, "DEVICE_SYMBOL,%u,TPC_%llx,%s\n", card.module_id(),
                     static_cast<unsigned long long>(text_va), kernel_file);
    }
#endif
    return true;
}

}  // namespace banz::core
