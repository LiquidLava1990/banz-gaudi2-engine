#pragma once
// Core dry launch lines, any model (sheet core/sheets/core_launch_interface.md): a runner's --dry-launches mode builds
// its launches on a dry engine with fixed fake addresses (no card) and prints one line a launch with its fingerprint
// (part_launch.hpp), plus a total, so a diff against the last landed round's lines shows any changed byte. The model
// file keeps only its list of launches; the layout rule, the row counts and the line format live here.
#include "banz/core/part_launch.hpp"
#include "banz/mme_cache.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace banz::core::dry_launch {

// The row counts a dry launch list walks.
inline constexpr std::array<uint32_t, 7> kRows = {1u, 2u, 4u, 8u, 16u, 24u, 32u};

// Fixed fake addresses: the i-th target gets base + i * step.
inline void fake_addresses(std::initializer_list<uint64_t*> targets, uint64_t base, uint64_t step) noexcept {
    uint64_t i = 0u;
    for (uint64_t* t : targets) *t = base + (i++) * step;
}

// Fixed fake kernels (any type with va and code_hash): the i-th gets base + i * step and code hash hash_base + i.
template <typename Kernel>
void fake_kernels(std::initializer_list<Kernel*> kernels, uint64_t base, uint64_t step, uint64_t hash_base) noexcept {
    uint64_t i = 0u;
    for (Kernel* k : kernels) {
        k->va        = base + i * step;
        k->code_hash = hash_base + i;
        ++i;
    }
}

// One dry run's lines and their running total.
class Log {
public:
    explicit Log(std::FILE* out = stdout) noexcept : out_(out) {}

    void launch(const char* part, uint32_t rows, const ::ge::TpcLaunchParams& p) {
        const uint64_t fp = part_launch::fingerprint(p);
        std::fprintf(out_, "[DRYLAUNCH] %s rows=%u kernel=%llx tensors=%zu srfs=%zu grid=%ux%u box=%ux%u fp=%016llx\n",
                     part, rows, static_cast<unsigned long long>(p.kernel_text_hbm_va), p.tensors.size(),
                     p.srfs.size(), p.grid_size[0], p.grid_size[1], p.box_size[0], p.box_size[1],
                     static_cast<unsigned long long>(fp));
        all_ = (all_ ^ fp) * 1099511628211ull;
        ++lines_;
    }

    // One matrix job of the model's plan (an MME descriptor template): its shape and a fingerprint of every word of
    // the descriptor and its engine descriptors, the patch indices and the deltas.
    void mme_job(const char* part, uint32_t rows, const ::ge::MmeDescriptorTemplate& t) {
        uint64_t fp = 1469598103934665603ull;
        const auto mix = [&fp](const void* data, size_t n) noexcept {
            const auto* b = static_cast<const unsigned char*>(data);
            for (size_t i = 0u; i < n; ++i) fp = (fp ^ b[i]) * 1099511628211ull;
        };
        mix(t.dwords.data(), sizeof(t.dwords));
        for (const ::ge::MmeEngineDesc& d : t.descs) {
            const int64_t deltas[4] = {d.delta_a, d.delta_b, d.delta_c, d.delta_cout1};
            mix(&d.activation, sizeof(d.activation));
            mix(&d.engine_id, sizeof(d.engine_id));
            mix(d.dwords.data(), sizeof(d.dwords));
            mix(deltas, sizeof(deltas));
        }
        const uint16_t idx[5] = {t.a_addr_lo_idx, t.b_addr_lo_idx, t.c_addr_lo_idx, t.sob_addr_idx,
                                 t.cout1_addr_lo_idx};
        const int64_t deltas[4] = {t.delta_a, t.delta_b, t.delta_c, t.delta_cout1};
        mix(idx, sizeof(idx));
        mix(deltas, sizeof(deltas));
        std::fprintf(out_, "[DRYLAUNCH] %s rows=%u mme m=%u k=%u n=%u in=%u out=%u descs=%zu fp=%016llx\n", part, rows,
                     t.key.m, t.key.k, t.key.n, static_cast<unsigned>(t.key.dtype),
                     static_cast<unsigned>(t.key.out_dtype), t.descs.size(), static_cast<unsigned long long>(fp));
        all_ = (all_ ^ fp) * 1099511628211ull;
        ++lines_;
    }

    // A launch the model's plan does not take at this row count.
    void not_planned(const char* part, uint32_t rows) {
        std::fprintf(out_, "[DRYLAUNCH] %s rows=%u not planned\n", part, rows);
    }

    // A launch the model's own checks refused at this row count.
    void refused(const char* part, uint32_t rows) {
        std::fprintf(out_, "[DRYLAUNCH] %s rows=%u refused\n", part, rows);
    }

    // The total line; 0 when at least one launch printed, else 1 (a dry list that printed nothing is a failure).
    int finish() {
        std::fprintf(out_, "[DRYLAUNCH] launches=%u all=%016llx\n", lines_, static_cast<unsigned long long>(all_));
        return lines_ == 0u ? 1 : 0;
    }

    uint32_t lines() const noexcept { return lines_; }

private:
    std::FILE* out_;
    uint64_t   all_   = 1469598103934665603ull;
    uint32_t   lines_ = 0u;
};

}  // namespace banz::core::dry_launch
