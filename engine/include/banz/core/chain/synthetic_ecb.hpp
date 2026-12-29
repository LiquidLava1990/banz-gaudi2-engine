// Core step chain: the synthetic chain image builder of the host backends (tests and dry runs, never a card image).
// It lays an op list out as a real Gaudi 2 image: a dynamic list (one NOP that switches the queue), one static list of
// descriptors and the QMAN payload after it (TPC tensors and non tensor block as WREG_BULK, MME base addresses and
// template), so the core scanner and the patch tables of every model run on it as on a compiled image.
// Kinds a model may use: dynamic HBM QMAN stages (TPC trigger flag, MME kDynHbmQmanMme; their recipe base 1 VAs come
// with the call) and, when `wave_op9` is set, wave MME op 9 records (8 bytes in the static list). Header only.
#pragma once

#include "banz/core/chain/chain_math.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core {

struct SyntheticEcbOptions {
    uint64_t mme_rw_qman_hbm_va = 0ULL;  // recipe base 1 of the MME image (dynamic HBM QMAN stages)
    uint64_t tpc_rw_qman_hbm_va = 0ULL;  // recipe base 1 of the TPC image
    bool     wave_op9           = false; // kWaveMmeOp9 ops are op 9 records (else they are plain MME ops)
};

namespace chain_synth {

// One static list entry: a payload block (offset in the payload, or absolute in recipe base `addr_index`) or an
// op 9 record naming its control core address.
struct Item {
    uint32_t off        = 0u;
    uint32_t sz         = 0u;
    uint8_t  addr_index = 0u;
    bool     abs_off    = false;
    bool     is_op9     = false;
    uint32_t ctrl_ca    = 0u;
};

struct Lists {
    std::vector<uint8_t> tpc_payload;
    std::vector<uint8_t> mme_payload;
    std::vector<Item>    tpc_items;
    std::vector<Item>    mme_items;
};

inline bool fail(std::string* err, const char* why) {
    if (err != nullptr) *err = why;
    return false;
}

inline void append_wreg_bulk(std::vector<uint8_t>& buf, uint16_t reg, const uint32_t* dws, uint32_t num_dws) {
    const uint32_t              qwords = (num_dws + 1u) / 2u;
    ::ge::QmanPacketWregBulkHdr hdr{};
    hdr.size64        = static_cast<uint16_t>(qwords);
    hdr.reg_offset    = reg;
    hdr.opcode        = ::ge::kQmanWregBulk;
    const size_t base = buf.size();
    buf.resize(base + 8u + static_cast<size_t>(qwords) * 8u, 0u);
    std::memcpy(buf.data() + base, &hdr, sizeof(hdr));
    std::memcpy(buf.data() + base + 8u, dws, static_cast<size_t>(num_dws) * 4u);
}

inline bool add_dyn_tpc(const ::ge::ChainOpSpec& op, uint64_t tpc_rw_qman_hbm_va, ::ge::CompiledChainImages& out,
                        Lists& l, std::string* err) {
    if (!::ge::is_valid_g2_hbm_qman_va(tpc_rw_qman_hbm_va)) {
        return fail(err, "Synthetic kChainOpDynHbmTpcTrigger requires valid HBM tpc_rw_qman_hbm_va");
    }
    if (op.dyn_tpc_qman_size == 0u || op.dyn_tpc_qman_size > ::ge::kDynHbmQmanMaxStageBytes ||
        (op.dyn_tpc_qman_size & 7u) != 0u || (op.dyn_tpc_qman_off & 255u) != 0u) {
        return fail(err, "Synthetic kChainOpDynHbmTpcTrigger invalid dyn_tpc_qman_off/size");
    }
    ++out.dyn_hbm_tpc_count;
    l.tpc_items.push_back(Item{op.dyn_tpc_qman_off, op.dyn_tpc_qman_size, ::ge::kDynHbmQmanRecipeBaseIndex, true});
    return true;
}

inline bool add_tpc(const ::ge::ChainOpSpec& op, const SyntheticEcbOptions& o, ::ge::CompiledChainImages& out,
                    Lists& l, std::string* err) {
    ++out.tpc_op_count;
    const uint32_t start = static_cast<uint32_t>(l.tpc_payload.size());
    for (size_t ti = 0u; ti < op.tpc.tensors.size(); ++ti) {
        const uint16_t reg = static_cast<uint16_t>(::ge::kRegTpcTensor0Base + ti * sizeof(::ge::BlockTpcTensor));
        uint32_t       raw[20];
        std::memcpy(raw, &op.tpc.tensors[ti], sizeof(raw));
        append_wreg_bulk(l.tpc_payload, reg, raw, 20u);
    }
    ::ge::BlockTpcNonTensorDesc ntd{};
    ntd.kernel_base_address_low  = static_cast<uint32_t>(op.tpc.kernel_text_hbm_va & 0xFFFFFFFFULL);
    ntd.kernel_base_address_high = static_cast<uint32_t>(op.tpc.kernel_text_hbm_va >> 32u);
    const size_t nsrf            = std::min<size_t>(op.tpc.srfs.size(), 32u);
    for (size_t s = 0u; s < nsrf; ++s) ntd.srf[s] = op.tpc.srfs[s];
    uint32_t ntd_raw[53];
    std::memcpy(ntd_raw, &ntd, sizeof(ntd_raw));
    append_wreg_bulk(l.tpc_payload, ::ge::kRegTpcNonTensorBase, ntd_raw, 52u);
    const uint32_t sz = static_cast<uint32_t>(l.tpc_payload.size()) - start;
    if (sz > ::ge::kMaxEngStaticDescBytes) return fail(err, "Synthetic TPC descriptor exceeds 8191 B");
    l.tpc_items.push_back(Item{start, sz, 0u, false});
    if ((op.flags & ::ge::kChainOpDynHbmTpcTrigger) == 0u) return true;
    return add_dyn_tpc(op, o.tpc_rw_qman_hbm_va, out, l, err);
}

inline bool add_op9(const ::ge::ChainOpSpec& op, ::ge::CompiledChainImages& out, Lists& l, std::string* err) {
    ++out.mme_op_count;
    ++out.wave_op9_count;
    if (op.wave_op9 == nullptr) return fail(err, "Synthetic kWaveMmeOp9 missing wave_op9 spec");
    uint32_t tpc_bits = 0u;
    for (uint32_t m = op.wait_sob_mask & 0xFFFFu; m != 0u; m >>= 1u) tpc_bits += (m & 1u);
    if (tpc_bits > 1u) return fail(err, "Synthetic kWaveMmeOp9 exceeds 1 pending TPC SOB slot");
    if (op.wave_op9->patch_ctrl_sob && !op.wave_op9->patch_ctrl_sob(0u, 100u, 1u, tpc_bits != 0u)) {
        return fail(err, "Synthetic kWaveMmeOp9 patch_ctrl_sob failed");
    }
    const uint32_t ctrl_ca =
        op.wave_op9->ctrl_core_addr ? op.wave_op9->ctrl_core_addr : op.wave_op9->eng_ctrl_core_addrs[0];
    l.mme_items.push_back(Item{0u, 0u, 0u, false, true, ctrl_ca});
    return true;
}

inline bool add_dyn_mme(const ::ge::ChainOpSpec& op, uint64_t mme_rw_qman_hbm_va, ::ge::CompiledChainImages& out,
                        Lists& l, std::string* err) {
    if (!::ge::is_valid_g2_hbm_qman_va(mme_rw_qman_hbm_va)) {
        return fail(err, "Synthetic kDynHbmQmanMme requires valid HBM mme_rw_qman_hbm_va");
    }
    ++out.dyn_hbm_qman_count;
    const uint32_t sz = (op.mme_engine_mask & 1u) ? op.dyn_qman_size[0] : op.dyn_qman_size[1];
    const uint32_t of = (op.mme_engine_mask & 1u) ? op.dyn_qman_off[0] : op.dyn_qman_off[1];
    if (sz == 0u || sz > ::ge::kDynHbmQmanMaxStageBytes || (sz & 7u) != 0u || (of & 255u) != 0u) {
        return fail(err, "Synthetic kDynHbmQmanMme invalid dyn_qman_off/size");
    }
    l.mme_items.push_back(Item{of, sz, ::ge::kDynHbmQmanRecipeBaseIndex, true});
    return true;
}

inline void stamp64(std::array<uint32_t, 182>& dws, size_t dw_idx, uint64_t va) noexcept {
    dws[dw_idx]      = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    dws[dw_idx + 1u] = static_cast<uint32_t>(va >> 32u);
}

inline void add_mme_block(const ::ge::ChainOpSpec& op, Lists& l) {
    const uint32_t            start = static_cast<uint32_t>(l.mme_payload.size());
    std::array<uint32_t, 182> dws{};
    if (op.mme_tmpl != nullptr && !op.mme_tmpl->dwords.empty()) {
        const size_t n = std::min(dws.size(), op.mme_tmpl->dwords.size());
        std::memcpy(dws.data(), op.mme_tmpl->dwords.data(), n * sizeof(uint32_t));
    }
    const int64_t da = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_a : 0LL;
    const int64_t db = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_b : 0LL;
    const int64_t dc = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_c : 0LL;
    stamp64(dws, 0u, op.mme_addr_cout1);
    stamp64(dws, 2u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_c) + dc));
    stamp64(dws, 4u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_a) + da));
    stamp64(dws, 6u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_b) + db));
    append_wreg_bulk(l.mme_payload, ::ge::kRegMmeBaseAddrCout1Lo, dws.data(), 182u);
    const uint32_t sz = static_cast<uint32_t>(l.mme_payload.size()) - start;
    l.mme_items.push_back(Item{start, sz, 0u, false});
}

inline bool add_op(const ::ge::ChainOpSpec& op, const SyntheticEcbOptions& o, ::ge::CompiledChainImages& out,
                   Lists& l, std::string* err) {
    ++out.op_count;
    if (op.wait_sob_mask != 0u) ++out.barrier_count;
    if (op.engine_group == ::ge::kScalGroupTpc) return add_tpc(op, o, out, l, err);
    if (op.engine_group != ::ge::kScalGroupMme) return true;
    if (o.wave_op9 && op.kind == ::ge::ChainOpKind::kWaveMmeOp9) return add_op9(op, out, l, err);
    if (op.kind == ::ge::ChainOpKind::kDynHbmQmanMme) {
        ++out.mme_op_count;
        return add_dyn_mme(op, o.mme_rw_qman_hbm_va, out, l, err);
    }
    ++out.mme_op_count;
    add_mme_block(op, l);
    return true;
}

// The static list after chunk 0: list size, one entry an item, a NOP to the end of its last chunk.
inline void write_static_list(const std::vector<Item>& items, uint32_t stat_bytes, uint32_t payload_base,
                              std::vector<uint8_t>& img) {
    ::ge::EngCmdListSize stat_ls{};
    stat_ls.cmd_type  = ::ge::kEcbListSize;
    stat_ls.list_size = stat_bytes;
    std::memcpy(img.data() + ::ge::kEcbChunkBytes, &stat_ls, sizeof(stat_ls));
    uint32_t cur = ::ge::kEcbChunkBytes + 4u;
    for (const Item& it : items) {
        if (it.is_op9) {
            const uint32_t dw[2] = {static_cast<uint32_t>(::ge::kEcbCmdBanzMoeExec), it.ctrl_ca};
            std::memcpy(img.data() + cur, dw, sizeof(dw));
            cur += 8u;
            continue;
        }
        ::ge::EngCmdStaticDescV2 sd{};
        sd.cmd_type    = ::ge::kEcbStaticDescV2;
        sd.cpu_index   = ::ge::kCpuIndexAll;
        sd.size        = static_cast<uint16_t>(it.sz);
        sd.addr_index  = it.addr_index;
        sd.addr_offset = it.abs_off ? it.off : (payload_base + it.off);
        std::memcpy(img.data() + cur, &sd, sizeof(sd));
        cur += sizeof(sd);
    }
    if (cur < ::ge::kEcbChunkBytes + stat_bytes) {
        ::ge::EngCmdNop pad{};
        pad.cmd_type = ::ge::kEcbNop;
        pad.padding  = (::ge::kEcbChunkBytes + stat_bytes - cur - 4u) / 4u;
        std::memcpy(img.data() + cur, &pad, sizeof(pad));
    }
}

// Chunk 0: the dynamic list (one NOP, switch_cq); chunks 1 to S: the static list; the payload right after it.
inline void assemble(const std::vector<uint8_t>& payload, const std::vector<Item>& items, std::vector<uint8_t>& img,
                     uint16_t& stat_chunks) {
    if (items.empty()) return;
    stat_chunks             = 1u;
    uint32_t raw_stat_bytes = 4u;
    for (const Item& it : items) {
        raw_stat_bytes += it.is_op9 ? 8u : static_cast<uint32_t>(sizeof(::ge::EngCmdStaticDescV2));
    }
    const uint32_t stat_bytes   = static_cast<uint32_t>(chain_align_up(raw_stat_bytes, ::ge::kEcbChunkBytes));
    const uint32_t payload_base = ::ge::kEcbChunkBytes + stat_bytes;
    const uint32_t total_bytes  = static_cast<uint32_t>(
        chain_align_up(payload_base + static_cast<uint32_t>(payload.size()), ::ge::kEcbChunkBytes));
    img.assign(total_bytes, 0u);
    ::ge::EngCmdListSize dyn_ls{};
    dyn_ls.cmd_type  = ::ge::kEcbListSize;
    dyn_ls.list_size = ::ge::kEcbChunkBytes;
    std::memcpy(img.data(), &dyn_ls, sizeof(dyn_ls));
    ::ge::EngCmdNop dyn_nop{};
    dyn_nop.cmd_type  = ::ge::kEcbNop;
    dyn_nop.switch_cq = 1u;
    dyn_nop.padding   = (::ge::kEcbChunkBytes - 8u) / 4u;
    std::memcpy(img.data() + 4u, &dyn_nop, sizeof(dyn_nop));
    write_static_list(items, stat_bytes, payload_base, img);
    std::memcpy(img.data() + payload_base, payload.data(), payload.size());
}

}  // namespace chain_synth

inline bool build_synthetic_chain_ecb(const std::vector<::ge::ChainOpSpec>& ops, ::ge::CompiledChainImages& out,
                                      const SyntheticEcbOptions& o, std::string* err = nullptr) {
    out = ::ge::CompiledChainImages{};
    chain_synth::Lists l;
    l.tpc_payload.reserve(ops.size() * 1024u);
    l.mme_payload.reserve(ops.size() * 768u);
    for (const ::ge::ChainOpSpec& op : ops) {
        if (!chain_synth::add_op(op, o, out, l, err)) return false;
    }
    if (out.dyn_hbm_qman_count > 0u || o.mme_rw_qman_hbm_va != 0ULL) out.mme_rw_qman_hbm_va = o.mme_rw_qman_hbm_va;
    if (out.dyn_hbm_tpc_count > 0u || o.tpc_rw_qman_hbm_va != 0ULL) out.tpc_rw_qman_hbm_va = o.tpc_rw_qman_hbm_va;
    chain_synth::assemble(l.tpc_payload, l.tpc_items, out.tpc_img, out.tpc_stat_chunks);
    chain_synth::assemble(l.mme_payload, l.mme_items, out.mme_img, out.mme_stat_chunks);
    out.tpc_single_static = true;
    out.mme_single_static = true;
    return true;
}

}  // namespace banz::core
