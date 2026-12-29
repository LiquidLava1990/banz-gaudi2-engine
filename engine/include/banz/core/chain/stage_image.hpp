// SPDX-License-Identifier: Apache-2.0
#pragma once
// A prepared image of a short lived chain. A chain the host builds anew for every launch (its operator list differs
// only in the addresses of the tensors its TPC kernels read and write) is compiled once; later launches of the same
// shape copy the compiled image and write the new addresses into it, instead of compiling again.
//
// Nothing here trusts a caller's key. An image answers for an operator list only when matches() finds every field the
// compiler reads equal to the list it was built from, all but the TPC tensor base addresses, which are its inputs.
// Matrix engine addresses and ranges are part of the shape (the compiler drops engine barriers from them), and so is
// the content of every matrix template.
//
// Where an input sits in the image is found by compiling, not by knowing the packet layout: the list is compiled twice
// more with made up addresses, two sets whose 32 bit halves are all different. A word that differs between the two
// must be the same half of the same input in both, a word that does not differ must be the word of the real image, the
// matrix engine image and the chunk counts must not change at all, and every half of every input must have a place.
// Last, the image patched back to the real addresses must be the real image byte for byte. Any other outcome refuses
// the list: no image, the caller compiles as before.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "banz/hw_direct_scal.hpp"

namespace banz::core::chain {

namespace stage_detail {

inline constexpr size_t kAddrBytes = 2u * sizeof(uint32_t);
static_assert(offsetof(::ge::BlockTpcTensor, base_addr_low) == 0u &&
              offsetof(::ge::BlockTpcTensor, base_addr_high) == sizeof(uint32_t));

// Only plain TPC and matrix jobs: the other kinds carry callbacks or images of their own.
inline bool plain_op(const ::ge::ChainOpSpec& op) noexcept {
    if (op.kind != ::ge::ChainOpKind::kNormal || op.wave_op9 != nullptr || op.roce_inchain_ar != nullptr) return false;
    if ((op.flags & ::ge::kChainOpDynHbmTpcTrigger) != 0u) return false;
    return op.engine_group == ::ge::kScalGroupTpc || (op.engine_group == ::ge::kScalGroupMme && op.mme_tmpl != nullptr);
}

inline bool same_tensor_shape(const ::ge::BlockTpcTensor& a, const ::ge::BlockTpcTensor& b) noexcept {
    return std::memcmp(reinterpret_cast<const uint8_t*>(&a) + kAddrBytes,
                       reinterpret_cast<const uint8_t*>(&b) + kAddrBytes, sizeof(a) - kAddrBytes) == 0;
}

inline bool same_tpc(const ::ge::TpcLaunchParams& a, const ::ge::TpcLaunchParams& b) noexcept {
    if (a.kernel_text_hbm_va != b.kernel_text_hbm_va || a.code_hash != b.code_hash || a.small_vlm != b.small_vlm ||
        a.wr_rate_limit_rst_token != b.wr_rate_limit_rst_token ||
        a.rd_rate_limit_rst_token != b.rd_rate_limit_rst_token || a.tensors.size() != b.tensors.size() ||
        a.srfs != b.srfs || std::memcmp(a.base_cord, b.base_cord, sizeof(a.base_cord)) != 0 ||
        std::memcmp(a.grid_size, b.grid_size, sizeof(a.grid_size)) != 0 ||
        std::memcmp(a.box_size, b.box_size, sizeof(a.box_size)) != 0) {
        return false;
    }
    for (size_t i = 0u; i < a.tensors.size(); ++i) {
        if (!same_tensor_shape(a.tensors[i], b.tensors[i])) return false;
    }
    return true;
}

template <size_t N>
bool same_ranges(const std::array<::ge::ChainOpSpec::MmeVaRange, N>& a,
                 const std::array<::ge::ChainOpSpec::MmeVaRange, N>& b) noexcept {
    for (size_t i = 0u; i < N; ++i) {
        if (a[i].lo != b[i].lo || a[i].hi != b[i].hi) return false;
    }
    return true;
}

inline bool same_mme(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) noexcept {
    return a.mme_tmpl == b.mme_tmpl && a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b &&
           a.mme_addr_c == b.mme_addr_c && a.mme_addr_cout1 == b.mme_addr_cout1 &&
           a.mme_b2b_read_count == b.mme_b2b_read_count && a.mme_b2b_write_count == b.mme_b2b_write_count &&
           a.mme_b2b_footprint_valid == b.mme_b2b_footprint_valid && same_ranges(a.mme_b2b_reads, b.mme_b2b_reads) &&
           same_ranges(a.mme_b2b_writes, b.mme_b2b_writes);
}

// Everything the compiler reads of a plain job, but for the TPC tensor base addresses.
inline bool same_shape(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) noexcept {
    if (a.engine_group != b.engine_group || a.wait_before != b.wait_before || a.signal_after != b.signal_after ||
        a.tpc_start_engine != b.tpc_start_engine || a.flags != b.flags || a.kind != b.kind ||
        a.signal_sob_slot != b.signal_sob_slot || a.wait_sob_mask != b.wait_sob_mask ||
        a.row_balance.lane != b.row_balance.lane || a.row_balance.peer_rows != b.row_balance.peer_rows ||
        a.row_balance.mode != b.row_balance.mode) {
        return false;
    }
    return a.engine_group == ::ge::kScalGroupTpc ? same_tpc(a.tpc, b.tpc) : same_mme(a, b);
}

// The halves of every input in list order: low, high, low, high.
inline void read_inputs(const std::vector<::ge::ChainOpSpec>& ops, std::vector<uint32_t>& halves) {
    halves.clear();
    for (const auto& op : ops) {
        if (op.engine_group != ::ge::kScalGroupTpc) continue;
        for (const auto& t : op.tpc.tensors) {
            halves.push_back(t.base_addr_low);
            halves.push_back(t.base_addr_high);
        }
    }
}

// Made up addresses: 256 byte aligned, every half different from every other half of both sets.
inline std::vector<uint32_t> write_probe(std::vector<::ge::ChainOpSpec>& ops, uint32_t set) {
    std::vector<uint32_t> halves;
    uint32_t              k = 0u;
    for (auto& op : ops) {
        if (op.engine_group != ::ge::kScalGroupTpc) continue;
        for (auto& t : op.tpc.tensors) {
            t.base_addr_low  = 0xA5000000u + (set << 23u) + (k << 8u);
            t.base_addr_high = 0x5A100000u + (set << 16u) + k;
            halves.push_back(t.base_addr_low);
            halves.push_back(t.base_addr_high);
            ++k;
        }
    }
    return halves;
}

inline uint32_t word_at(const std::vector<uint8_t>& img, size_t off) noexcept {
    uint32_t w = 0u;
    std::memcpy(&w, img.data() + off, sizeof(w));
    return w;
}

inline bool same_frame(const ::ge::CompiledChainImages& a, const ::ge::CompiledChainImages& b) noexcept {
    return a.tpc_img.size() == b.tpc_img.size() && a.mme_img == b.mme_img && a.tpc_stat_chunks == b.tpc_stat_chunks &&
           a.tpc_eng_off_chunks == b.tpc_eng_off_chunks && a.tpc_single_static == b.tpc_single_static &&
           a.mme_stat_chunks == b.mme_stat_chunks && a.mme_eng_off_chunks == b.mme_eng_off_chunks &&
           a.mme_single_static == b.mme_single_static && a.op_count == b.op_count &&
           a.tpc_op_count == b.tpc_op_count && a.mme_op_count == b.mme_op_count &&
           a.barrier_count == b.barrier_count && a.tpc_sob_rollovers == b.tpc_sob_rollovers &&
           a.in_chain_sob_reset == b.in_chain_sob_reset && a.used_sobs == b.used_sobs;
}

}  // namespace stage_detail

class StageImage {
public:
    struct Site {
        uint32_t off  = 0u;  // byte offset in the TPC image
        uint32_t half = 0u;  // index in read_inputs()
    };

    // compile(ops, out, err) is the compiler of the launch this image stands in for. False: refused, *why says which
    // rule, and the image answers for nothing.
    template <class Compile>
    bool build(const std::vector<::ge::ChainOpSpec>& ops, Compile&& compile, std::string* why) {
        clear();
        std::string err;
        if (!keep_shape(ops)) return refuse(why, "an operator is not a plain job");
        if (!compile(ops_, image_, &err)) return refuse(why, "compile: " + err);
        if (image_.tpc_img.size() % sizeof(uint32_t) != 0u) return refuse(why, "image is not whole words");
        thread_local std::vector<::ge::ChainOpSpec> probe;  // kept: a build runs while the host waits for the card
        thread_local ::ge::CompiledChainImages      a, b;
        probe = ops_;
        const std::vector<uint32_t>    ha = stage_detail::write_probe(probe, 0u);
        if (!compile(probe, a, &err)) return refuse(why, "probe compile: " + err);
        const std::vector<uint32_t> hb = stage_detail::write_probe(probe, 1u);
        if (!compile(probe, b, &err)) return refuse(why, "probe compile: " + err);
        if (!stage_detail::same_frame(image_, a) || !stage_detail::same_frame(image_, b)) {
            return refuse(why, "an address changes the chain's frame");
        }
        if (!find_sites(a, b, ha, hb)) return refuse(why, "a word is no plain half of one input");
        patch_at(ops_, a.tpc_img.data());
        if (image_.tpc_img != a.tpc_img) return refuse(why, "the patched image is not the compiled one");
        ready_ = true;
        return true;
    }

    bool ready() const noexcept { return ready_; }

    // True when a compile of `ops` can only differ from this image in the input addresses.
    bool matches(const std::vector<::ge::ChainOpSpec>& ops) const noexcept {
        if (!ready_ || ops.size() != ops_.size()) return false;
        for (size_t i = 0u; i < ops.size(); ++i) {
            if (!stage_detail::plain_op(ops[i]) || !stage_detail::same_shape(ops[i], ops_[i])) return false;
        }
        for (const auto& [tmpl, content] : templates_) {
            if (!(*tmpl == content)) return false;
        }
        return true;
    }

    // Writes the addresses of `ops` (a list matches() accepted) into the TPC image at `tpc_img`, a copy of compiled():
    // the changing words only, in place.
    void patch_at(const std::vector<::ge::ChainOpSpec>& ops, uint8_t* tpc_img) {
        stage_detail::read_inputs(ops, halves_);
        for (const Site& s : sites_) std::memcpy(tpc_img + s.off, &halves_[s.half], sizeof(uint32_t));
    }

    // The same on the image's own copy.
    const ::ge::CompiledChainImages& patch(const std::vector<::ge::ChainOpSpec>& ops) {
        patch_at(ops, image_.tpc_img.data());
        return image_;
    }

    const ::ge::CompiledChainImages& compiled() const noexcept { return image_; }
    // Frees the image's own bytes once a copy lies elsewhere: from then on only patch_at() may write.
    void drop_bytes() {
        std::vector<uint8_t>().swap(image_.tpc_img);
        std::vector<uint8_t>().swap(image_.mme_img);
    }

    const std::vector<Site>& sites() const noexcept { return sites_; }
    size_t bytes() const noexcept { return image_.tpc_img.size() + image_.mme_img.size(); }
    // Test hook: moves one patch place, so a check of patched images can prove that it catches a wrong patch.
    void plant_wrong_site(size_t i) { sites_.at(i).half ^= 2u; }

private:
    void clear() {
        ready_ = false;
        ops_.clear();
        templates_.clear();
        sites_.clear();
    }

    bool refuse(std::string* why, std::string text) {
        clear();
        if (why != nullptr) *why = std::move(text);
        return false;
    }

    bool keep_shape(const std::vector<::ge::ChainOpSpec>& ops) {
        if (ops.empty()) return false;
        for (const auto& op : ops) {
            if (!stage_detail::plain_op(op)) return false;
            if (op.engine_group != ::ge::kScalGroupMme) continue;
            bool known = false;
            for (const auto& t : templates_) known = known || t.first == op.mme_tmpl;
            if (!known) templates_.emplace_back(op.mme_tmpl, *op.mme_tmpl);
        }
        ops_ = ops;
        return true;
    }

    // Most of an image is the same in all three: whole blocks are passed over at once.
    static constexpr size_t kEqualBlock = 256u;
    bool equal_block(const ::ge::CompiledChainImages& a, const ::ge::CompiledChainImages& b, size_t off) const {
        return std::memcmp(a.tpc_img.data() + off, b.tpc_img.data() + off, kEqualBlock) == 0 &&
               std::memcmp(a.tpc_img.data() + off, image_.tpc_img.data() + off, kEqualBlock) == 0;
    }

    bool find_sites(const ::ge::CompiledChainImages& a, const ::ge::CompiledChainImages& b,
                    const std::vector<uint32_t>& ha, const std::vector<uint32_t>& hb) {
        std::unordered_map<uint32_t, uint32_t> half_of;
        half_of.reserve(ha.size());
        for (uint32_t i = 0u; i < ha.size(); ++i) half_of.emplace(ha[i], i);
        std::vector<uint8_t> seen(ha.size(), 0u);
        for (size_t off = 0u; off < a.tpc_img.size(); off += sizeof(uint32_t)) {
            while (off + kEqualBlock <= a.tpc_img.size() && equal_block(a, b, off)) off += kEqualBlock;
            if (off == a.tpc_img.size()) break;
            const uint32_t wa = stage_detail::word_at(a.tpc_img, off), wb = stage_detail::word_at(b.tpc_img, off);
            if (wa == wb) {
                if (wa != stage_detail::word_at(image_.tpc_img, off)) return false;
                continue;
            }
            const auto it = half_of.find(wa);
            if (it == half_of.end() || hb[it->second] != wb) return false;
            sites_.push_back(Site{static_cast<uint32_t>(off), it->second});
            seen[it->second] = 1u;
        }
        for (uint8_t s : seen) {
            if (s == 0u) return false;
        }
        return true;
    }

    bool                                                                                   ready_ = false;
    std::vector<::ge::ChainOpSpec>                                                         ops_;
    std::vector<std::pair<const ::ge::MmeDescriptorTemplate*, ::ge::MmeDescriptorTemplate>> templates_;
    std::vector<Site>                                                                      sites_;
    std::vector<uint32_t>                                                                  halves_;
    ::ge::CompiledChainImages                                                              image_;
};

}  // namespace banz::core::chain
