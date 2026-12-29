// Two copy streams of the runner's own beside the engine's: one to the card, one to the host, each a ring of commands
// with its completion group. A transfer's packet can be built once and submitted again and again; the host waits on the
// group's value. Knows rings, packets and transfers, nothing of a model.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "banz/core/scal_abi.hpp"
#include "banz/core/scalar.hpp"
#include "banz/hw_direct_scal.hpp"

namespace banz::core::chain {

class OwnPdmaStream {
public:
    struct Ring {
        void*    stream    = nullptr;
        void*    cg        = nullptr;
        void*    ccb_buf   = nullptr;
        uint8_t* ccb_host  = nullptr;
        uint32_t ccb_size  = 65536u;
        uint32_t ccb_pi    = 0u;
        uint32_t sub_align = 256u;
        uint32_t cmd_align = 256u;
        uint32_t cg_index  = 0u;
        uint64_t cg_target = 0u;
        bool     ready     = false;
    };

    ge::ScalApiTable         api{};
    scal_abi::FnScalSubmit   fn_submit = nullptr;
    scal_abi::FnScalCgInfoV3 fn_cinfo  = nullptr;
    Ring                     tx{};  // to the card
    Ring                     rx{};  // to the host
    std::string              tx_name;
    std::string              rx_name;
    bool                     ready = false;

    OwnPdmaStream()                                = default;
    OwnPdmaStream(const OwnPdmaStream&)            = delete;
    OwnPdmaStream& operator=(const OwnPdmaStream&) = delete;
    ~OwnPdmaStream() { close(); }

    void close() noexcept {
        free_ccb(tx);
        free_ccb(rx);
        if (api.handle) ge::unload_scal_api(api);
        tx = Ring{};
        rx = Ring{};
        ready = false;
    }

    // Takes the first free stream of each way; the engine's own (pdma_tx0, pdma_rx0) are never asked for.
    bool init(ge::DirectScalCard& card) {
        std::string err;
        if (!ge::load_scal_api(api, &err)) return false;
        bind_calls();
        void* host_pool = nullptr;
        const auto fn_get = reinterpret_cast<scal_abi::FnScalGetByName>(api.scal_get_pool_handle_by_name);
        if (fn_get(card.scal_handle(), "host_shared", &host_pool) != 0 || !host_pool) return false;
        return attach(card.scal_handle(), host_pool);
    }

    void bind_calls() {
        fn_submit = reinterpret_cast<scal_abi::FnScalSubmit>(api.scal_stream_submit);
        fn_cinfo  = reinterpret_cast<scal_abi::FnScalCgInfoV3>(api.scal_completion_group_get_infoV3);
    }

    bool attach(void* scal, void* host_pool) {
        attach_first(scal, host_pool, "pdma_tx", tx, tx_name);
        attach_first(scal, host_pool, "pdma_rx", rx, rx_name);
        ready = tx.ready && rx.ready;
        return ready;
    }

    std::vector<uint8_t> build_xfer_pkt(ge::SchedPdmaDir dir, uint64_t dst, uint64_t src, uint32_t bytes,
                                        uint8_t workload_type = 1u, ge::PdmaReductionOpt red = {}) const {
        const ge::SchedPdmaTransferParams xp{bytes, src, dst};
        return packet(dir, &xp, 1u, workload_type, red);
    }

    bool submit_pkt(Ring& r, const uint8_t* pkt, uint32_t len, uint64_t& out_tgt) noexcept {
        const uint32_t off = r.ccb_pi % r.ccb_size, first = std::min(len, r.ccb_size - off);
        std::memcpy(r.ccb_host + off, pkt, first);
        std::memcpy(r.ccb_host, pkt + first, len - first);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        const uint32_t next_pi = r.ccb_pi + len;
        if (fn_submit(r.stream, next_pi, r.sub_align) != 0) return false;
        r.ccb_pi = next_pi;
        out_tgt  = ++r.cg_target;
        return true;
    }

    bool wait_tgt(Ring& r, uint64_t tgt, double timeout_ms = 5000.0) noexcept {
        scal_abi::ScalCgInfoV3Abi ci{};
        uint64_t                  spins    = 0;
        const auto                deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds(static_cast<int64_t>(timeout_ms * 1000.0));
        for (;;) {
            if (fn_cinfo(r.cg, &ci) != 0) return false;
            if (ci.current_value >= tgt) return true;
            scalar::cpu_relax();
            if ((++spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "[ERROR] own copy stream timeout: cur=%llu tgt=%llu\n",
                             static_cast<unsigned long long>(ci.current_value), static_cast<unsigned long long>(tgt));
                return false;
            }
        }
    }

    // Many transfers to the card, four a packet; waits after every 64 packets, so the ring is never more than a quarter full.
    bool submit_batch4_h2d(const ge::SchedPdmaTransferParams* xfers, uint32_t count, uint64_t& last_tgt) noexcept {
        if (!tx.ready || count == 0u) return false;
        for (uint32_t i = 0; i < count; i += 4u) {
            const std::vector<uint8_t> pkt = packet(ge::kPdmaHost2Dev, xfers + i, std::min(4u, count - i), 1u, {});
            if (pkt.empty() || !submit_pkt(tx, pkt.data(), uint32_t(pkt.size()), last_tgt)) return false;
            if (((i / 4u) & 63u) == 63u && !wait_tgt(tx, last_tgt)) return false;
        }
        return true;
    }

private:
    void free_ccb(Ring& r) noexcept {
        if (!api.scal_free_buffer || !r.ccb_buf) return;
        reinterpret_cast<scal_abi::FnScalFreeBuf>(api.scal_free_buffer)(r.ccb_buf);
        r.ccb_buf = nullptr;
    }

    std::vector<uint8_t> packet(ge::SchedPdmaDir dir, const ge::SchedPdmaTransferParams* xfers, uint32_t n,
                                uint8_t workload_type, ge::PdmaReductionOpt red) const {
        const bool               to_card = dir == ge::kPdmaHost2Dev;
        const Ring&              r       = to_card ? tx : rx;
        ge::CommandStreamBuilder b;
        b.set_command_alignment(r.cmd_align);
        b.emit_pdma_batch(to_card ? ge::kScalGroupPdmaTxData : ge::kScalGroupPdmaRx, dir, xfers, n, true, r.cg_index, 0u,
                          workload_type, red);
        b.pad_to_256();
        return b.has_error() ? std::vector<uint8_t>{} : b.bytes();
    }

    // Streams 1 to 3 of one way, the first that takes a ring.
    void attach_first(void* scal, void* host_pool, const std::string& way, Ring& r, std::string& name) {
        for (const char* n : {"1", "2", "3"}) {
            if (!attach_ring(scal, host_pool, (way + n).c_str(), (way + "_completion_queue" + n).c_str(), r)) continue;
            name = way + n;
            return;
        }
    }

    bool attach_ring(void* scal, void* host_pool, const char* sname, const char* cname, Ring& r) {
        const auto by_name = [](void* fn) { return reinterpret_cast<scal_abi::FnScalGetByName>(fn); };
        if (by_name(api.scal_get_stream_handle_by_name)(scal, sname, &r.stream) != 0 || !r.stream) return false;
        if (by_name(api.scal_get_completion_group_handle_by_name)(scal, cname, &r.cg) != 0 || !r.cg) return false;
        const auto fn_alloc = reinterpret_cast<scal_abi::FnScalAllocBuf>(api.scal_allocate_buffer);
        if (fn_alloc(host_pool, r.ccb_size, &r.ccb_buf) != 0 || !r.ccb_buf) return false;
        if (start_ring(r)) return true;
        free_ccb(r);
        return false;
    }

    bool start_ring(Ring& r) {
        scal_abi::ScalBufInfoAbi bi{};
        if (reinterpret_cast<scal_abi::FnScalBufInfo>(api.scal_buffer_get_info)(r.ccb_buf, &bi) != 0 || !bi.host_address)
            return false;
        r.ccb_host = static_cast<uint8_t*>(bi.host_address);
        std::memset(r.ccb_host, 0, r.ccb_size);
        if (reinterpret_cast<scal_abi::FnScalSetCcb>(api.scal_stream_set_commands_buffer)(r.stream, r.ccb_buf) != 0) return false;
        if (api.scal_stream_set_priority) {
            const auto fn_prio = reinterpret_cast<scal_abi::FnScalSetPrio>(api.scal_stream_set_priority);
            if (fn_prio(r.stream, 1u) != 0) (void)fn_prio(r.stream, 2u);
        }
        scal_abi::ScalStrmInfoAbi si{};
        if (reinterpret_cast<scal_abi::FnScalStrmInfo>(api.scal_stream_get_info)(r.stream, &si) != 0) return false;
        r.sub_align = si.submission_alignment ? si.submission_alignment : 256u;
        r.cmd_align = si.command_alignment ? si.command_alignment : 256u;
        r.ccb_pi    = si.current_pi;
        scal_abi::ScalCgInfoV3Abi ci{};
        if (fn_cinfo(r.cg, &ci) != 0) return false;
        r.cg_index  = ci.index_in_scheduler;
        r.cg_target = ci.current_value;
        r.ready     = true;
        return true;
    }
};

}  // namespace banz::core::chain
