// The runner's own two copy streams (core/chain/own_pdma_stream.hpp) against the class they replace, taken from 962ab868
// without its start and stop: packets, ring bytes, submits, waits and the order of the card library's calls.
#include "banz/core/chain/own_pdma_stream.hpp"

#include <cstdio>
#include <map>
#include <random>

namespace old_one {
using namespace ::banz::core::scal_abi;
void cpu_relax_spin() {}
class FastPdmaStream {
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

    ge::ScalApiTable api{};
    FnScalSubmit   fn_submit = nullptr;
    FnScalCgInfoV3 fn_cinfo  = nullptr;
    Ring tx{};
    Ring rx{};
    std::string tx_name;
    std::string rx_name;
    bool ready = false;

    bool attach_ring(void* scal, void* host_pool, const char* sname, const char* cname, Ring& r) {
        auto fn_strm  = reinterpret_cast<FnScalGetByName>(api.scal_get_stream_handle_by_name);
        auto fn_cg    = reinterpret_cast<FnScalGetByName>(api.scal_get_completion_group_handle_by_name);
        auto fn_alloc = reinterpret_cast<FnScalAllocBuf>(api.scal_allocate_buffer);
        auto fn_binfo = reinterpret_cast<FnScalBufInfo>(api.scal_buffer_get_info);
        auto fn_sccb  = reinterpret_cast<FnScalSetCcb>(api.scal_stream_set_commands_buffer);
        auto fn_sinfo = reinterpret_cast<FnScalStrmInfo>(api.scal_stream_get_info);
        auto fn_free  = reinterpret_cast<FnScalFreeBuf>(api.scal_free_buffer);
        if (fn_strm(scal, sname, &r.stream) != 0 || !r.stream) return false;
        if (fn_cg(scal, cname, &r.cg) != 0 || !r.cg) return false;
        if (fn_alloc(host_pool, r.ccb_size, &r.ccb_buf) != 0 || !r.ccb_buf) return false;
        ScalBufInfoAbi bi{};
        if (fn_binfo(r.ccb_buf, &bi) != 0 || !bi.host_address) {
            fn_free(r.ccb_buf); r.ccb_buf = nullptr; return false;
        }
        r.ccb_host = static_cast<uint8_t*>(bi.host_address);
        std::memset(r.ccb_host, 0, r.ccb_size);
        if (fn_sccb(r.stream, r.ccb_buf) != 0) {
            fn_free(r.ccb_buf); r.ccb_buf = nullptr; return false;
        }
        if (api.scal_stream_set_priority) {
            auto fn_prio = reinterpret_cast<FnScalSetPrio>(api.scal_stream_set_priority);
            if (fn_prio(r.stream, 1u) != 0) (void)fn_prio(r.stream, 2u);
        }
        ScalStrmInfoAbi si{};
        if (fn_sinfo(r.stream, &si) != 0) {
            fn_free(r.ccb_buf); r.ccb_buf = nullptr; return false;
        }
        r.sub_align = si.submission_alignment ? si.submission_alignment : 256u;
        r.cmd_align = si.command_alignment ? si.command_alignment : 256u;
        r.ccb_pi    = si.current_pi;
        ScalCgInfoV3Abi ci{};
        if (fn_cinfo(r.cg, &ci) != 0) {
            fn_free(r.ccb_buf); r.ccb_buf = nullptr; return false;
        }
        r.cg_index  = ci.index_in_scheduler;
        r.cg_target = ci.current_value;
        r.ready     = true;
        return true;
    }

    std::vector<uint8_t> build_xfer_pkt(ge::SchedPdmaDir dir, uint64_t dst, uint64_t src,
                                        uint32_t bytes, uint8_t workload_type = 1u,
                                        ge::PdmaReductionOpt red = {}) const {
        const Ring& r = (dir == ge::kPdmaHost2Dev) ? tx : rx;
        const uint8_t grp = (dir == ge::kPdmaHost2Dev) ? ge::kScalGroupPdmaTxData : ge::kScalGroupPdmaRx;
        ge::CommandStreamBuilder b;
        b.set_command_alignment(r.cmd_align);
        ge::SchedPdmaTransferParams xp{bytes, src, dst};
        b.emit_pdma_batch(grp, dir, &xp, 1u, true, r.cg_index, 0u, workload_type, red);
        b.pad_to_256();
        if (b.has_error()) return {};
        return b.bytes();
    }

    inline bool submit_pkt(Ring& r, const uint8_t* pkt, uint32_t len, uint64_t& out_tgt) noexcept {
        const uint32_t off = r.ccb_pi % r.ccb_size;
        if (off + len <= r.ccb_size) {
            std::memcpy(r.ccb_host + off, pkt, len);
        } else {
            const uint32_t first = r.ccb_size - off;
            std::memcpy(r.ccb_host + off, pkt, first);
            std::memcpy(r.ccb_host, pkt + first, len - first);
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);
        const uint32_t next_pi = r.ccb_pi + len;
        if (fn_submit(r.stream, next_pi, r.sub_align) != 0) return false;
        r.ccb_pi = next_pi;
        out_tgt = ++r.cg_target;
        return true;
    }

    inline bool wait_tgt(Ring& r, uint64_t tgt, double timeout_ms = 5000.0) noexcept {
        ScalCgInfoV3Abi ci{};
        uint64_t spins = 0;
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds(static_cast<int64_t>(timeout_ms * 1000.0));
        for (;;) {
            if (fn_cinfo(r.cg, &ci) != 0) return false;
            if (ci.current_value >= tgt) return true;
            cpu_relax_spin();
            if ((++spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "[ERROR] FastPdmaStream CG timeout: cur=%llu tgt=%llu\n",
                             (unsigned long long)ci.current_value, (unsigned long long)tgt);
                return false;
            }
        }
    }

    bool submit_batch4_h2d(const ge::SchedPdmaTransferParams* xfers, uint32_t count,
                           uint64_t& last_tgt) noexcept {
        if (!tx.ready || count == 0u) return false;
        for (uint32_t i = 0; i < count; i += 4u) {
            const uint32_t n = std::min(4u, count - i);
            ge::CommandStreamBuilder b;
            b.set_command_alignment(tx.cmd_align);
            b.emit_pdma_batch(ge::kScalGroupPdmaTxData, ge::kPdmaHost2Dev,
                              xfers + i, n, true, tx.cg_index, 0u, 1u, {});
            b.pad_to_256();
            if (b.has_error()) return false;
            if (!submit_pkt(tx, b.bytes().data(), uint32_t(b.bytes().size()), last_tgt)) return false;
            // Keep ring occupancy safely below half (ccb_size=65536 -> 256 pkts of 256B)
            if (((i / 4u) & 63u) == 63u) {
                if (!wait_tgt(tx, last_tgt, 5000.0)) return false;
            }
        }
        return true;
    }
};
}  // namespace old_one

namespace {

namespace abi = banz::core::scal_abi;
using New     = banz::core::chain::OwnPdmaStream;
using Old     = old_one::FastPdmaStream;

int g_failed = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

// A made up card library: notes every call, fails where told, its completion value moves on by itself.
struct FakeCard {
    std::string                 calls;
    std::map<std::string, void*> handles;  // a name's handle: its place in names
    std::vector<uint8_t>        ring = std::vector<uint8_t>(65536u, 0xAAu);
    std::string                 fail;  // "<call> <name or number of the call>"
    uint64_t                    value = 0u, step = 1u, value_seen = 0u;
    int                         number = 0;
    uint32_t                    start  = 0u;
};
FakeCard g_card;

int note(const std::string& what) {
    g_card.calls += what + ";";
    return g_card.fail == what || g_card.fail == what + " #" + std::to_string(++g_card.number) ? 1 : 0;
}
int by_name(void*, const char* name, void** out) {
    *out = &g_card.handles.try_emplace(name, nullptr).first->second;
    return note(std::string("name ") + name);
}
int alloc_buf(void*, uint64_t bytes, void** out) {
    *out = g_card.ring.data();
    return note("alloc " + std::to_string(bytes));
}
int free_buf(void*) { return note("free"); }
int buf_info(void* buf, abi::ScalBufInfoAbi* i) {
    i->host_address = buf;
    return note("buffer");
}
int set_ccb(void*, void*) { return note("commands"); }
int set_prio(void*, unsigned p) { return note("priority " + std::to_string(p)); }
int stream_info(void*, abi::ScalStrmInfoAbi* i) {
    i->submission_alignment = 512u;
    i->command_alignment    = 256u;
    i->current_pi           = g_card.start;
    return note("stream");
}
int group_info(void*, abi::ScalCgInfoV3Abi* i) {
    i->index_in_scheduler = 5u;
    i->current_value      = g_card.value;
    g_card.value += g_card.step;
    return g_card.step == 0u && g_card.value_seen++ ? 0 : note("group");  // a wait that times out: its reads hang on time
}
int submit(void*, unsigned next, unsigned align) {
    return note("submit " + std::to_string(next) + " " + std::to_string(align));
}

template <class Stream>
void bind(Stream& s) {
    s.api.scal_get_stream_handle_by_name           = reinterpret_cast<void*>(&by_name);
    s.api.scal_get_completion_group_handle_by_name = reinterpret_cast<void*>(&by_name);
    s.api.scal_allocate_buffer                     = reinterpret_cast<void*>(&alloc_buf);
    s.api.scal_free_buffer                         = reinterpret_cast<void*>(&free_buf);
    s.api.scal_buffer_get_info                     = reinterpret_cast<void*>(&buf_info);
    s.api.scal_stream_set_commands_buffer          = reinterpret_cast<void*>(&set_ccb);
    s.api.scal_stream_set_priority                 = reinterpret_cast<void*>(&set_prio);
    s.api.scal_stream_get_info                     = reinterpret_cast<void*>(&stream_info);
    s.api.scal_stream_submit                       = reinterpret_cast<void*>(&submit);
    s.api.scal_completion_group_get_infoV3         = reinterpret_cast<void*>(&group_info);
    s.fn_submit                                    = &submit;
    s.fn_cinfo                                     = &group_info;
}

bool attach(New& s) { return s.attach(&g_card, &g_card); }

// The old class's own loop over the streams (its init without the load of the library).
bool attach(Old& s) {
    const std::string n[3] = {"1", "2", "3"};
    for (const auto& k : n) {
        if (s.attach_ring(&g_card, &g_card, ("pdma_tx" + k).c_str(), ("pdma_tx_completion_queue" + k).c_str(), s.tx)) {
            s.tx_name = "pdma_tx" + k;
            break;
        }
    }
    for (const auto& k : n) {
        if (s.attach_ring(&g_card, &g_card, ("pdma_rx" + k).c_str(), ("pdma_rx_completion_queue" + k).c_str(), s.rx)) {
            s.rx_name = "pdma_rx" + k;
            break;
        }
    }
    return s.ready = s.tx.ready && s.rx.ready;
}

struct Case {
    std::string fail;
    uint32_t    start = 0u, transfers = 9u, seed = 1u;
    uint64_t    step = 1u;
};

template <class Stream>
std::string session(const Case& c) {
    g_card       = FakeCard{};
    g_card.fail  = c.fail;
    g_card.start = c.start;
    g_card.step  = c.step;
    Stream s;
    bind(s);
    std::string  t = attach(s) ? "ready " : "not ready ";
    std::mt19937 r(c.seed);
    t += s.tx_name + " " + s.rx_name + " ";
    uint64_t last = 0u;
    if (s.ready) {
        for (int k = 0; k < 6; ++k) {
            const auto dir = k % 2 ? ge::kPdmaHost2Dev : ge::kPdmaDev2Host;
            auto&      way = k % 2 ? s.tx : s.rx;
            const auto pkt = s.build_xfer_pkt(dir, 0x1000ULL * r(), 0x1000ULL * r(), 4096u + (r() % 9u) * 256u,
                                              uint8_t(1 + k % 3), {});
            t += s.submit_pkt(way, pkt.data(), uint32_t(pkt.size()), last) ? "s" : "-";
            t += s.wait_tgt(way, last, 1.0) ? "w" : "-";
        }
    }
    std::vector<ge::SchedPdmaTransferParams> many;
    for (uint32_t i = 0; i < c.transfers; ++i) many.push_back({uint32_t(256u * (1u + r() % 64u)), 0x100ULL * r(), 0x100ULL * r()});
    t += s.submit_batch4_h2d(many.data(), c.transfers, last) ? "b" : "-";
    t += " " + std::to_string(last) + " " + std::to_string(s.tx.ccb_pi) + " " + std::to_string(s.rx.ccb_pi) + " ";
    return t + g_card.calls + std::string(g_card.ring.begin(), g_card.ring.end());
}

void test_sessions() {
    std::vector<Case> cases(24u);
    const char* fails[] = {"name pdma_tx1", "name pdma_tx_completion_queue1", "name pdma_rx1", "name pdma_rx_completion_queue2",
                           "alloc 65536", "buffer", "commands", "priority 1", "stream", "group", "submit 256 512",
                           "submit 512 512", "alloc 65536 #3", "buffer #4", "commands #5", "stream #7", "group #8", "group #20"};
    for (size_t i = 0; i < std::size(fails); ++i) cases[i].fail = fails[i];
    cases[18].start     = 65536u - 128u;  // a packet lies across the ring's end
    cases[19].start     = 4096u + 65536u * 3u;
    cases[20].transfers = 1100u;  // more than the ring holds
    cases[21].transfers = 0u;
    cases[22].step      = 0u;  // the group never moves on: the wait times out
    cases[23].transfers = 256u;
    for (size_t i = 0; i < cases.size(); ++i) {
        cases[i].seed         = uint32_t(i) + 7u;
        const std::string was = session<Old>(cases[i]), is = session<New>(cases[i]);
        check(!was.empty() && was == is, "session " + std::to_string(i) + " '" + cases[i].fail + "'");
    }
}

}  // namespace

int main() {
    test_sessions();
    std::printf("core_own_pdma_stream: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
