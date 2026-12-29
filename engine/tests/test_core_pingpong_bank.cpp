// The one SRAM bank pair and workspace layout of the ping-pong MoE chains (banz/core/chain/pingpong_bank.hpp) under
// its live shape: every offset and address hashes to the values the former copy gave (recorded from it before the
// move), and it refuses the same windows with the same words.
#include "banz_dsv41_direct_decode.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace banz::dsv41;

namespace {

struct Hash {
    uint64_t v = 14695981039346656037ULL;
    void add(uint64_t x) { v = (v ^ x) * 1099511628211ULL, v ^= v >> 29u; }
    void add(const std::string& s) {
        for (unsigned char c : s) add(uint64_t(c));
    }
};

template <typename Vas>
void add_vas(Hash& h, const Vas& v) {
    for (uint64_t x : {v.slab_base_va, v.slab_bytes, v.moe_x_exp_va, v.moe_y_w13_va, v.moe_act_exp_va, v.moe_y_w2_va,
                       v.exp_cnt_va, v.exp_tw_va, v.exp_sx_va, v.exp_as_va, v.tok_em_va, v.exp_meta_va,
                       v.tok_active_va, v.cfg_u32_va, v.qman_hbm_va, v.qman_hbm_bytes})
        h.add(x);
}

template <typename Vas>
void add_check(Hash& h, const Vas& v) {
    std::string err;
    h.add(uint64_t(v.valid_hbm_only(&err)));
    h.add(err);
}

template <typename Layout>
uint64_t workspace_hash() {
    Hash h;
    for (uint32_t rows = 0u; rows <= 9u; ++rows) {
        for (uint32_t f = 0u; f < 8u; ++f) {
            const auto l = Layout::compute(rows, (f & 1u) != 0u);
            h.add(l.total_bytes), h.add(l.qman_hbm_bytes), h.add(l.off_qman_hbm);
            auto v = l.bind(0x1001000000ULL + 0x100ULL * rows, (f & 2u) != 0u, (f & 4u) != 0u ? 0x1005000000ULL : 0ULL);
            add_vas(h, v);
            add_check(h, v);
            v.exp_tw_va += 4ULL;
            add_check(h, v);
            v.exp_tw_va -= 4ULL, v.tok_active_va = 8ULL;
            add_check(h, v);
            v.qman_hbm_bytes = 4097ULL;
            add_check(h, v);
        }
    }
    return h.v;
}

template <typename Layout>
uint64_t bank_hash() {
    Hash           h;
    const uint64_t base = 0x1000FFF0000000ULL;
    for (uint64_t mib : {0ULL, 1ULL, 40ULL, 45ULL, 46ULL, 48ULL}) {
        for (uint64_t attn_off : {0ULL, 0x100000ULL, 0x200040ULL}) {
            for (uint64_t attn_bytes : {0ULL, 0x1234ULL, 0x100000ULL, 0x2000000ULL}) {
                DirectDecodeAttnSramLayout attn{};
                attn.base = base + attn_off, attn.total_bytes = attn_bytes;
                Layout      out{};
                std::string err;
                h.add(uint64_t(Layout::build(base, mib << 20u, attn, out, &err)));
                h.add(err);
                h.add(out.bank[0]), h.add(out.bank[1]), h.add(out.total_bytes);
                h.add(uint64_t(out.disjoint_from_attn)), h.add(uint64_t(out.valid()));
            }
        }
    }
    return h.v;
}

template <typename Make>
uint64_t op_hash(const Make& make) {
    Hash h;
    for (int32_t signal : {-1, 0, 5}) {
        const ::ge::ChainOpSpec op = make({0x100u, 0x300u}, {0x40u, 0x48u}, 0x50003u, signal);
        h.add(uint64_t(op.engine_group)), h.add(uint64_t(op.kind)), h.add(uint64_t(op.wait_before));
        h.add(uint64_t(op.flags)), h.add(uint64_t(op.wait_sob_mask)), h.add(uint64_t(op.mme_engine_mask));
        h.add(uint64_t(op.dyn_qman_off[0])), h.add(uint64_t(op.dyn_qman_off[1]));
        h.add(uint64_t(op.dyn_qman_size[0])), h.add(uint64_t(op.dyn_qman_size[1]));
        h.add(uint64_t(op.signal_after)), h.add(uint64_t(op.signal_sob_slot));
    }
    return h.v;
}

int g_bad = 0;

void expect(const char* what, uint64_t got, uint64_t want) {
    if (got != want) ++g_bad;
    std::printf("%s %s got 0x%016llXULL want 0x%016llXULL\n", got == want ? "ok  " : "FAIL", what,
                static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
}

// A card that hands out one slab and one queue and refuses the call `refuse`.
struct RoomCard {
    int  refuse = 0, calls = 0, slabs = 0, queues = 0;
    bool open   = true;
    bool is_open() const { return open; }
    ::ge::HbmAlloc alloc_hbm(uint64_t bytes, std::string* err) {
        ::ge::HbmAlloc a{};
        if (++calls == refuse) return *err = "no slab", a;
        return ++slabs, a.dev_va = 0x7000ULL, a.bytes = bytes, a.handle = 1u, a;
    }
    bool alloc_hbm_shared_qman(size_t, void*& buf, ::ge::ChainSlabAllocator::Block&, uint64_t& va, uint32_t& core, std::string* err) {
        if (++calls == refuse) return *err = "no queue", false;
        return ++queues, buf = this, va = 0x9000ULL, core = 5u, true;
    }
    void free_hbm(::ge::HbmAlloc& a) noexcept { --slabs, a = {}; }
    void free_hbm_shared_qman(void*& buf, ::ge::ChainSlabAllocator::Block&) noexcept { --queues, buf = nullptr; }
};

// A tier's card memory: both or a refusal, and give_back leaves the card and the room as before, once.
int room_faults() {
    int bad = 0;
    for (int refuse = 0; refuse <= 2; ++refuse) {
        RoomCard                               card{refuse};
        ::banz::core::chain::PingPongRoom      room{};
        std::string                            err;
        const bool ok = room.take(card, 4096ULL, 256u, &err);
        bad += ok != (refuse == 0) || err != (refuse == 1 ? "no slab" : refuse == 2 ? "no queue" : "");
        bad += card.slabs != (refuse == 1 ? 0 : 1) || card.queues != (refuse == 0 ? 1 : 0) || (ok && (room.queue_va != 0x9000ULL || room.queue_core_addr != 5u));
        room.give_back(card), room.give_back(card);
        bad += card.slabs != 0 || card.queues != 0 || room.slab.valid() || room.queue_buf != nullptr || room.queue_va != 0ULL;
    }
    RoomCard                          gone{};
    ::banz::core::chain::PingPongRoom room{};
    std::string                       err;
    bad += !room.take(gone, 4096ULL, 256u, &err);
    gone.open = false, room.give_back(gone);  // a closed card took its memory with it
    return bad + (gone.slabs != 1 || gone.queues != 1 || room.slab.valid() || room.queue_buf != nullptr);
}

}  // namespace

int main() {
    using Pair = std::array<uint32_t, 2>;
    expect("whole experts, workspace", workspace_hash<Ep4PingPongWorkspaceLayout>(), 0x93666411131FCB36ULL);
    expect("whole experts, banks", bank_hash<Ep4PingPongSramLayout>(), 0x19A859AC3F169963ULL);
    expect("stage op", op_hash([](const Pair& off, const Pair& size, uint32_t wait, int32_t signal) {
               return ::banz::core::chain::qman_stage_op(off, size, wait, signal);
           }), 0xC8B4652624B998A7ULL);
    expect("a tier's card memory", uint64_t(room_faults()), 0ULL);
    return g_bad == 0 ? 0 : 1;
}
