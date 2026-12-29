// SPDX-License-Identifier: Apache-2.0
#pragma once
// The routed experts' FP8 matrix jobs, any model: which build of the FP4 unpack a rank runs, what it falls back to when a
// file does not load, and the column scale table (banz/core/experts/expert_scales.hpp) with the two kernels it picks.
// `Model` of ChanScaleTableOf says:
//   Driver                                    its executor() holds the kernel registry
//   kUnpack                                   the unpack builds (UnpackBuilds)
//   kRow, kPermutedRow                        the row quant and its K permuted build
//   kWho, kLogName, kTag, kWarnPart           words of its messages
//   kPermutedNeeds                            why the K permuted unpack refuses a slot that is not the swizzled one
//   lut_on(), code_vector_on(), permuted_on() the switches
//   note_code_vector()                        says once that the vector code read build runs
// Header only. BANZ_CORE_MXFP4_UNPACK_FAST_F8=1 (off by default): the compact loop's one matrix launches run
// core_mxfp4_unpack_fast_f8 where the table's unpack is the linear one (fast_f8 below).
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/experts/expert_mme.hpp"
#include "banz/core/experts/expert_scales.hpp"
#include "banz/core/experts/unpack_kernel.hpp"
#include "banz/core/experts/unpack_params.hpp"
#include "banz/core/ffn/fp8_gemm_launch.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/native_mme_desc.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::ffn {

struct UnpackKernelChoice {
    const char* name;
    const char* file;
};

// One unpack in all its builds. Same launch and modes; `linear` reads the stored nibble order, the others the swizzled one.
struct UnpackBuilds {
    UnpackKernelChoice plain, linear, swizzled;
    UnpackKernelChoice lut;          // the scaled table build of `swizzled`
    UnpackKernelChoice code_vector;  // `lut` reading the column codes as a vector
    UnpackKernelChoice permuted;     // writes the K permuted order
};

// The fast linear unpack of one matrix, channel codes ready (banz/core/experts/unpack_params.hpp).
inline constexpr UnpackKernelChoice kMxfp4UnpackFastF8{"core_mxfp4_unpack_fast_f8", "core_mxfp4_unpack_fast_f8.o"};

inline bool mxfp4_unpack_fast_f8_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_CORE_MXFP4_UNPACK_FAST_F8");
    return on;
}

// The fast swizzled unpack for K=4096 (T=16), same 9-tensor/3-SRF ABI as stock_lu.
inline constexpr UnpackKernelChoice kMxfp4UnpackFastF8Swz{"core_mxfp4_unpack_fast_f8_swz", "core_mxfp4_unpack_fast_f8_swz.o"};

inline bool mxfp4_unpack_fast_f8_swz_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_CORE_MXFP4_UNPACK_FAST_F8_SWZ");
    return on;
}

constexpr bool same_unpack_file(const char* a, const char* b) noexcept {
    return a != nullptr && b != nullptr && std::string_view(a) == std::string_view(b);
}

constexpr UnpackKernelChoice choose_unpack(const UnpackBuilds& b, bool linear, bool swizzled, bool lut) noexcept {
    if (linear) return b.linear;
    if (!swizzled) return b.plain;
    return lut ? b.lut : b.swizzled;
}

// The vector code read form of the scaled table build when `on`; every other choice comes back as it is.
constexpr UnpackKernelChoice with_code_vector(const UnpackBuilds& b, UnpackKernelChoice choice, bool on) noexcept {
    return on && same_unpack_file(choice.file, b.lut.file) ? b.code_vector : choice;
}

// The template of one expert job, its weight in SRAM: FP8 or BF16, on both engines together or on one of them alone.
inline std::optional<::ge::MmeDescriptorTemplate> compile_sram_expert_template(const ::ge::MmeShapeKey& key, bool fp8,
                                                                               bool        single_engine_independent = false,
                                                                               std::string* err = nullptr) {
    if (fp8) return compile_fp8_mme_template(key, single_engine_independent, ::ge::MmeMemorySpace::SRAM, err);
    ::ge::NativeMmeOptions opts{};
    opts.mem_b                     = ::ge::MmeMemorySpace::SRAM;
    opts.single_engine_independent = single_engine_independent;
    return ::banz::core::experts::compile_expert_mme({key, opts, /*need_engine_descs=*/true, "bf16_mme"}, err);
}

// Who reads a table's kernels. The compact loop pairs the unpack with writers of the rows its jobs read, so both follow the
// K permuted switch. The direct step and the drafter's direct path read only the scales (mode 0, no weight bytes): the
// switch leaves their kernels as they are.
enum class ChanScaleReader : uint8_t { kScalesOnly, kCompactMoe };

template <class Model>
struct ChanScaleTableOf : ::banz::core::experts::ExpertScaleTable {
    using Driver = typename Model::Driver;
    using Kernel = decltype(::banz::core::experts::ExpertScaleTable::unpack_kernel);

    bool            prefer_fast_linear_unpack = false;
    bool            prefer_fast_swz_unpack    = false;
    bool            unpack_is_fast_linear     = false;
    bool            unpack_is_fast_swz        = false;
    bool            unpack_is_slut_lu         = false;  // the K permuted unpack
    bool            unpack_is_ccv             = false;  // the vector code read build
    uint64_t        slut_lu_va                = 0ULL;   // the K permuted unpack's address (a later swap of unpack_va is refused)
    bool            row_is_kperm              = false;  // the K permuted row quant
    ChanScaleReader reader                    = ChanScaleReader::kScalesOnly;  // kept over clear()
    Kernel          fast_f8_kernel{};             // kMxfp4UnpackFastF8 beside the unpack, when it is on and loaded
    bool            fast_f8_borrowed          = false;
    ::banz::core::experts::UnpackKernelRef fast_f8{0ULL, 0ULL, false, true};
    Kernel          fast_f8_swz_kernel{};         // kMxfp4UnpackFastF8Swz for swizzled K=4096
    bool            fast_f8_swz_borrowed      = false;
    ::banz::core::experts::UnpackKernelRef fast_f8_swz{0ULL, 0ULL, false, false};

    ChanScaleTableOf() : ExpertScaleTable(Model::kWho, Model::kLogName) {}
    explicit ChanScaleTableOf(ChanScaleReader who_reads) : ChanScaleTableOf() { reader = who_reads; }

    // The K permuted switch picks this table's kernels.
    bool slut_lu_applies() const noexcept { return reader == ChanScaleReader::kCompactMoe && Model::permuted_on(); }

    bool ensure_kernels(::ge::DirectScalCard& dev, Driver& d, const std::string& elfs_dir, std::string* err) {
        if (kernels_ready) return true;
        if (kernels_tried) return false;
        kernels_tried = true;
        const std::string pre = std::string(Model::kWho) + ": ";
        auto load_or_borrow = [&](const char* reg_name, const char* file_name, Kernel& dst, bool& borrowed, uint64_t& va,
                                  uint64_t& hash, bool& small_vlm) -> bool {
            return ::banz::core::borrow_or_load_kernel(d.executor().tpc_registry(), dev,
                                                       {reg_name, file_name, elfs_dir, ::banz::core::SlotRule::kKnown},
                                                       ::banz::core::PartKernel<Kernel>{dst, borrowed, {va, hash, small_vlm}},
                                                       pre.c_str(), err);
        };
        if (!load_unpack_kernel(load_or_borrow, err)) return false;
        const UnpackKernelChoice row = wanted_row_kernel();
        if (!load_or_borrow(row.name, row.file, row_kernel, row_borrowed, row_va, row_hash, row_small_vlm)) {
            if (!unpack_borrowed && unpack_kernel.text_alloc.valid() && dev.is_open()) dev.free_hbm(unpack_kernel.text_alloc);
            unpack_kernel = Kernel{};
            unpack_va     = 0ULL;
            return false;
        }
        row_is_kperm  = slut_lu_applies();
        if (mxfp4_unpack_fast_f8_on()) load_fast_f8(load_or_borrow, err);
        if (mxfp4_unpack_fast_f8_swz_on()) load_fast_f8_swz(load_or_borrow, err);
        kernels_ready = true;
        return true;
    }

    UnpackKernelChoice wanted_row_kernel() const noexcept { return slut_lu_applies() ? Model::kPermutedRow : Model::kRow; }

    // Loads the unpack the switches pick. The K permuted one has no fallback (another would write the natural order beside
    // K permuted rows) and needs the swizzled slot. Any other choice that does not load falls back, with a warning, to the
    // next one down: the vector code read build, the scaled table build, today's kernel.
    template <class LoadFn>
    bool load_unpack_kernel(LoadFn& load_or_borrow, std::string* err) {
        const bool linear = prefer_fast_linear_unpack, swizzled = prefer_fast_swz_unpack, permuted = slut_lu_applies();
        if (permuted && (linear || !swizzled)) {
            if (err != nullptr) *err = Model::kPermutedNeeds;
            return false;
        }
        const auto load = [&](const UnpackKernelChoice& k) {
            return load_or_borrow(k.name, k.file, unpack_kernel, unpack_borrowed, unpack_va, unpack_hash, unpack_small_vlm);
        };
        const UnpackKernelChoice base  = choose_unpack(Model::kUnpack, linear, swizzled, false);
        const UnpackKernelChoice lut   = choose_unpack(Model::kUnpack, linear, swizzled, Model::lut_on());
        UnpackKernelChoice       tried = permuted ? Model::kUnpack.permuted
                                                  : with_code_vector(Model::kUnpack, lut, Model::code_vector_on());
        bool loaded = load(tried);
        for (const UnpackKernelChoice& next : {lut, base}) {
            if (loaded || permuted) break;
            if (same_unpack_file(next.file, tried.file)) continue;
            std::fprintf(stderr, "[WARN] %s %s: %s did not load (%s); using %s\n", Model::kTag, Model::kWarnPart, tried.file,
                         err != nullptr ? err->c_str() : "", next.file);
            if (err != nullptr) err->clear();
            loaded = load(next);
            tried  = next;
        }
        if (!loaded) return false;
        unpack_is_ccv = same_unpack_file(tried.file, Model::kUnpack.code_vector.file);
        if (unpack_is_ccv) Model::note_code_vector();
        unpack_is_fast_linear = linear;
        unpack_is_fast_swz    = !linear && swizzled;
        unpack_is_slut_lu     = permuted;
        slut_lu_va            = permuted ? unpack_va : 0ULL;
        return true;
    }

    // The compact loop's extra kernel for one linear matrix. What it cannot take, or a file that does not load, leaves the
    // unpack above as it is and says why once.
    template <class LoadFn>
    void load_fast_f8(LoadFn& load_or_borrow, std::string* err) {
        if (reader != ChanScaleReader::kCompactMoe) return;
        const auto stays = [](const std::string& why) {
            static std::atomic<bool> said{false};
            if (said.exchange(true)) return;
            std::fprintf(stderr, "[WARN] BANZ_CORE_MXFP4_UNPACK_FAST_F8: %s; the expert unpack stays as it was\n", why.c_str());
        };
        if (unpack_is_slut_lu) return stays("this table's unpack writes the K permuted order, the kernel writes the natural one");
        if (!unpack_is_fast_linear) return stays("this table's weights are stored swizzled, the kernel reads linear codes");
        if (!load_or_borrow(kMxfp4UnpackFastF8.name, kMxfp4UnpackFastF8.file, fast_f8_kernel, fast_f8_borrowed, fast_f8.va,
                            fast_f8.hash, fast_f8.small_vlm)) {
            fast_f8.va = 0ULL;
            stays(std::string(kMxfp4UnpackFastF8.file) + " did not load (" + (err != nullptr ? *err : std::string()) + ")");
            if (err != nullptr) err->clear();
            return;
        }
        static std::atomic<bool> said{false};
        if (said.exchange(true)) return;
        std::fprintf(stderr, "[INFO] BANZ_CORE_MXFP4_UNPACK_FAST_F8: expert unpack runs %s, one matrix a launch; a swizzled "
                             "matrix or a K that is not whole 256 wide tiles stays on %s\n",
                     kMxfp4UnpackFastF8.name, Model::kUnpack.linear.name);
    }

    template <class LoadFn>
    void load_fast_f8_swz(LoadFn& load_or_borrow, std::string* err) {
        if (reader != ChanScaleReader::kCompactMoe) return;
        const auto stays = [](const std::string& why) {
            static std::atomic<bool> said{false};
            if (said.exchange(true)) return;
            std::fprintf(stderr, "[WARN] BANZ_CORE_MXFP4_UNPACK_FAST_F8_SWZ: %s; the expert unpack stays as it was\n", why.c_str());
        };
        if (unpack_is_fast_linear || (!unpack_is_fast_swz && !unpack_is_slut_lu))
            return stays("this table does not use swizzled weights");
        if (!load_or_borrow(kMxfp4UnpackFastF8Swz.name, kMxfp4UnpackFastF8Swz.file, fast_f8_swz_kernel,
                            fast_f8_swz_borrowed, fast_f8_swz.va, fast_f8_swz.hash, fast_f8_swz.small_vlm)) {
            fast_f8_swz.va = 0ULL;
            stays(std::string(kMxfp4UnpackFastF8Swz.file) + " did not load (" + (err != nullptr ? *err : std::string()) + ")");
            if (err != nullptr) err->clear();
            return;
        }
        static std::atomic<bool> said{false};
        if (said.exchange(true)) return;
        std::fprintf(stderr, "[INFO] BANZ_CORE_MXFP4_UNPACK_FAST_F8_SWZ: swizzled K=4096 unpack runs %s; "
                             "K=2304 stays on %s\n",
                     kMxfp4UnpackFastF8Swz.name, Model::kUnpack.permuted.name);
    }

    // True when the one matrix launches of such a matrix run the fast kernel (its pair launches are then not built: the
    // kernel takes one matrix).
    bool fast_f8_takes(bool is_swz, uint32_t k_dim) const noexcept {
        return fast_f8.va != 0ULL && ::banz::core::experts::fp8_unpack_fast_takes(is_swz, k_dim);
    }

    // True when swizzled K=4096 single or paired gate+up launches run core_mxfp4_unpack_fast_f8_swz.
    bool fast_f8_swz_takes(bool is_swz, uint32_t k_dim) const noexcept {
        return fast_f8_swz.va != 0ULL && ::banz::core::experts::fp8_unpack_fast_swz_takes(is_swz, k_dim);
    }

    ::banz::core::experts::UnpackKernelRef unpack_ref() const noexcept { return {unpack_va, unpack_hash, unpack_small_vlm}; }
    ::banz::core::experts::UnpackKernelRef one_matrix_ref(bool is_swz, uint32_t k_dim) const noexcept {
        if (fast_f8_swz_takes(is_swz, k_dim)) return fast_f8_swz;
        return fast_f8_takes(is_swz, k_dim) ? fast_f8 : unpack_ref();
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        ExpertScaleTable::clear(dev);
        if (!fast_f8_borrowed && fast_f8_kernel.text_alloc.valid() && dev.is_open()) dev.free_hbm(fast_f8_kernel.text_alloc);
        fast_f8_kernel        = Kernel{};
        fast_f8_borrowed      = false;
        fast_f8.va            = 0ULL;
        if (!fast_f8_swz_borrowed && fast_f8_swz_kernel.text_alloc.valid() && dev.is_open()) dev.free_hbm(fast_f8_swz_kernel.text_alloc);
        fast_f8_swz_kernel    = Kernel{};
        fast_f8_swz_borrowed  = false;
        fast_f8_swz.va        = 0ULL;
        unpack_is_fast_linear = false;
        unpack_is_fast_swz    = false;
        unpack_is_slut_lu     = false;
        unpack_is_ccv         = false;
        slut_lu_va            = 0ULL;
        row_is_kperm          = false;
    }

    bool ensure_initialized(::ge::DirectScalCard& dev, Driver& d, const std::string& elfs_dir, uint32_t in_n_local,
                            uint32_t in_hidden, uint32_t in_inter, const std::vector<LayerScaleSource>& sources, uint32_t rank,
                            std::string* err) {
        return ensure_table(dev, in_n_local, in_hidden, in_inter, sources, rank,
                            [&](std::string* e) { return ensure_kernels(dev, d, elfs_dir, e); }, err);
    }
};

}  // namespace banz::core::ffn
