// Core step chain: the patch site scanner of a compiled chain image. A model writes sentinel addresses and SRF words
// into the ops it builds; after compile, this walks the image's static command lists and every QMAN payload block
// once and hands each TPC tensor address, TPC SRF word and MME base address to the model's sentinel codec, which says
// whether it is a patch site and which. The codec is the model's part:
//   using Site = ...;
//   bool srf(uint32_t word, uint32_t off, Site& out) const;                      // a TPC SRF word at `off`
//   bool va(uint64_t va, uint32_t off_lo, uint32_t off_hi, Site& out) const;     // a 64 bit address in two words
// Header only.
#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kChainInvalidOffset = 0xFFFFFFFFu;

namespace chain_scan {

inline constexpr uint16_t kRegTpcSrf0   = static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 60u); // 0xBB20
inline constexpr uint16_t kRegTpcSrfEnd = static_cast<uint16_t>(kRegTpcSrf0 + 32u * 4u);           // 0xBBA0

inline bool is_tpc_tensor_lo_reg(uint16_t reg) noexcept {
    if (reg < ::ge::kRegTpcTensor0Base) return false;
    const uint32_t rel = static_cast<uint32_t>(reg - ::ge::kRegTpcTensor0Base);
    if (rel >= 16u * sizeof(::ge::BlockTpcTensor)) return false;
    return (rel % sizeof(::ge::BlockTpcTensor)) == 0u;
}

inline bool is_mme_base_lo_reg(uint16_t reg) noexcept {
    return reg == ::ge::kRegMmeBaseAddrCout1Lo ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x08u) ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x10u) ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x18u);
}

inline bool is_tpc_srf_reg(uint16_t reg) noexcept {
    return reg >= kRegTpcSrf0 && reg < kRegTpcSrfEnd && (((reg - kRegTpcSrf0) & 3u) == 0u);
}

inline bool is_address_lo_reg(uint16_t reg, bool is_mme) noexcept {
    return (!is_mme && is_tpc_tensor_lo_reg(reg)) || (is_mme && is_mme_base_lo_reg(reg));
}

inline uint32_t read_u32(const uint8_t* img, uint32_t off) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, img + off, 4u);
    return v;
}

inline uint64_t make_va(uint32_t lo, uint32_t hi) noexcept {
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
}

// The low word of an address written alone by a WREG32, waiting for its high word.
struct PendingLo {
    uint16_t reg = 0u;
    uint32_t off = kChainInvalidOffset;
    uint32_t val = 0u;
    bool     set() const noexcept { return off != kChainInvalidOffset; }
    void     clear() noexcept { off = kChainInvalidOffset; }
};

template <typename Codec>
void add_srf_site(const Codec& codec, uint32_t word, uint32_t off, std::vector<typename Codec::Site>& out) {
    typename Codec::Site site{};
    if (codec.srf(word, off, site)) out.push_back(site);
}

template <typename Codec>
void add_va_site(const Codec& codec, uint64_t va, uint32_t off_lo, uint32_t off_hi,
                 std::vector<typename Codec::Site>& out) {
    typename Codec::Site site{};
    if (codec.va(va, off_lo, off_hi, site)) out.push_back(site);
}

template <typename Codec>
void scan_wreg32(const Codec& codec, uint32_t w0, uint32_t w1, uint32_t abs_pos, bool is_mme, PendingLo& lo,
                 std::vector<typename Codec::Site>& out) {
    const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
    if (!is_mme && is_tpc_srf_reg(reg)) {
        add_srf_site(codec, w0, abs_pos, out);
    } else if (is_address_lo_reg(reg, is_mme)) {
        lo = PendingLo{reg, abs_pos, w0};
    } else if (lo.set() && reg == static_cast<uint16_t>(lo.reg + 4u)) {
        add_va_site(codec, make_va(lo.val, w0), lo.off, abs_pos, out);
        lo.clear();
    } else {
        lo.clear();
    }
}

// The registers of one WREG_BULK packet: SRF words and address pairs inside it, and the high word of an address whose
// low word came alone just before.
template <typename Codec>
void scan_wreg_bulk(const Codec& codec, const uint8_t* img, uint16_t start_reg, uint32_t data_abs, uint32_t num_dw,
                    bool is_mme, PendingLo& lo, std::vector<typename Codec::Site>& out) {
    if (lo.set() && num_dw >= 1u && start_reg == static_cast<uint16_t>(lo.reg + 4u)) {
        add_va_site(codec, make_va(lo.val, read_u32(img, data_abs)), lo.off, data_abs, out);
    }
    lo.clear();
    for (uint32_t d = 0u; d < num_dw; ++d) {
        const uint16_t reg = static_cast<uint16_t>(start_reg + d * 4u);
        const uint32_t off = data_abs + d * 4u;
        if (!is_mme && is_tpc_srf_reg(reg)) {
            add_srf_site(codec, read_u32(img, off), off, out);
        } else if (d + 1u < num_dw && is_address_lo_reg(reg, is_mme)) {
            add_va_site(codec, make_va(read_u32(img, off), read_u32(img, off + 4u)), off, off + 4u, out);
        }
    }
}

}  // namespace chain_scan

// Walks a QMAN payload buffer at `[base_off, base_off + payload_bytes)` inside `img`, recording every TPC tensor
// address, TPC SRF word and MME base address the codec takes as a patch site.
template <typename Codec>
bool scan_qman_payload_block(const uint8_t* img, size_t img_size, uint32_t base_off, uint32_t payload_bytes,
                             bool is_mme, const Codec& codec, std::vector<typename Codec::Site>& out_sites,
                             std::string* err = nullptr) {
    if (static_cast<size_t>(base_off) + static_cast<size_t>(payload_bytes) > img_size) {
        if (err != nullptr) *err = "QMAN payload block extends beyond ECB image";
        return false;
    }
    chain_scan::PendingLo lo{};
    uint32_t pos = 0u;
    while (pos + 8u <= payload_bytes) {
        const uint32_t abs_pos = base_off + pos;
        const uint32_t w0      = chain_scan::read_u32(img, abs_pos);
        const uint32_t w1      = chain_scan::read_u32(img, abs_pos + 4u);
        const uint32_t opcode  = (w1 >> 24u) & 0x1Fu;
        if (opcode == ::ge::kQmanWreg32) {
            chain_scan::scan_wreg32(codec, w0, w1, abs_pos, is_mme, lo, out_sites);
            pos += 8u;
        } else if (opcode == ::ge::kQmanWregBulk) {
            const uint32_t size64    = w0 & 0xFFFFu;
            const uint32_t pkt_bytes = 8u + size64 * 8u;
            if (pos + pkt_bytes > payload_bytes) {
                if (err != nullptr) *err = "WREG_BULK packet overflows QMAN payload block";
                return false;
            }
            const uint16_t start_reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            chain_scan::scan_wreg_bulk(codec, img, start_reg, abs_pos + 8u, size64 * 2u, is_mme, lo, out_sites);
            pos += pkt_bytes;
        } else if (opcode == ::ge::kQmanMsgLong) {
            lo.clear();
            if (pos + 16u > payload_bytes) break;
            pos += 16u;
        } else if (opcode == ::ge::kQmanMsgShort || opcode == ::ge::kQmanFence || opcode == ::ge::kQmanNop) {
            lo.clear();
            pos += 8u;
        } else {
            break;  // padding or the end of the stream
        }
    }
    return true;
}

namespace chain_scan {

// The bytes a static command takes past its first word (other than a static descriptor).
inline uint32_t static_cmd_bytes(const std::vector<uint8_t>& img, uint32_t p, uint32_t cmd_type) noexcept {
    if (cmd_type == ::ge::kEcbNop) {
        ::ge::EngCmdNop np{};
        std::memcpy(&np, img.data() + p, sizeof(np));
        return 4u + np.padding * 4u;
    }
    if (cmd_type == ::ge::kEcbSchedDma || cmd_type == ::ge::kEcbSchedDmaV2 || cmd_type == ::ge::kEcbCmdBanzMoeExec ||
        cmd_type == ::ge::kEcbCmdListExec) {
        return 8u;
    }
    return 4u;
}

// One engine's static command list: every QMAN block not scanned before (same offset and size) is scanned once.
template <typename Codec>
bool scan_static_list(const std::vector<uint8_t>& img, uint32_t list_off, bool is_mme, bool skip_dyn_hbm_qman,
                      const Codec& codec, std::vector<std::pair<uint32_t, uint32_t>>& seen,
                      std::vector<typename Codec::Site>& out_sites, std::string* err) {
    ::ge::EngCmdListSize hdr{};
    std::memcpy(&hdr, img.data() + list_off, sizeof(hdr));
    if (hdr.cmd_type != ::ge::kEcbListSize || hdr.list_size < 4u ||
        static_cast<size_t>(list_off) + hdr.list_size > img.size()) {
        if (err != nullptr) *err = "Malformed EngCmdListSize header in Static ECB";
        return false;
    }
    uint32_t       p   = list_off + 4u;
    const uint32_t end = list_off + hdr.list_size;
    while (p + 4u <= end) {
        const uint32_t cmd_type = read_u32(img.data(), p) & 0xFu;
        if (cmd_type != ::ge::kEcbStaticDescV2) {
            p += static_cmd_bytes(img, p, cmd_type);
            continue;
        }
        if (p + sizeof(::ge::EngCmdStaticDescV2) > end) break;
        ::ge::EngCmdStaticDescV2 sd{};
        std::memcpy(&sd, img.data() + p, sizeof(sd));
        p += sizeof(::ge::EngCmdStaticDescV2);
        if (skip_dyn_hbm_qman && sd.addr_index == ::ge::kDynHbmQmanRecipeBaseIndex) continue;  // stage not in img
        const std::pair<uint32_t, uint32_t> span{sd.addr_offset, static_cast<uint32_t>(sd.size)};
        if (sd.size < 8u || std::find(seen.begin(), seen.end(), span) != seen.end()) continue;
        seen.push_back(span);
        if (!scan_qman_payload_block(img.data(), img.size(), sd.addr_offset, sd.size, is_mme, codec, out_sites, err)) {
            return false;
        }
    }
    return true;
}

}  // namespace chain_scan

// Scans a whole static plus dynamic chain image (`tpc_img` or `mme_img`) from `ge::compile_chain_images` or the
// synthetic builder: each engine's static list, each QMAN block once, every patch site the codec takes, in order.
// `skip_dyn_hbm_qman`: blocks in recipe base 1 are made on the card, not in the image, and are skipped.
template <typename Codec>
bool scan_ecb_image_for_patches(const std::vector<uint8_t>& img, uint16_t stat_chunks, uint16_t eng_off_chunks,
                                uint32_t num_engines, bool is_mme, const Codec& codec,
                                std::vector<typename Codec::Site>& out_sites, std::string* err = nullptr,
                                bool skip_dyn_hbm_qman = false) {
    out_sites.clear();
    if (img.empty()) return true;
    const uint32_t stat_base = static_cast<uint32_t>(stat_chunks) * ::ge::kEcbChunkBytes;
    if (stat_base >= img.size()) {
        if (err != nullptr) *err = "Static ECB base exceeds image size";
        return false;
    }
    std::vector<std::pair<uint32_t, uint32_t>> seen;
    const uint32_t n_lists = std::max(1u, num_engines);
    for (uint32_t e = 0u; e < n_lists; ++e) {
        const uint32_t list_off = stat_base + e * static_cast<uint32_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
        if (list_off + sizeof(::ge::EngCmdListSize) > img.size()) continue;
        if (!chain_scan::scan_static_list(img, list_off, is_mme, skip_dyn_hbm_qman, codec, seen, out_sites, err)) {
            return false;
        }
    }
    return true;
}

}  // namespace banz::core
