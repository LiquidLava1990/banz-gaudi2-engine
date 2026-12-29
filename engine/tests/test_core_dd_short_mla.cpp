// SPDX-License-Identifier: Apache-2.0
// C++20 host test. Only the six unstaged dependency headers are replaced. The shape planner, SRAM
// layout, list writer, chain emitter, patch recorder and reference math come from dd_mme_attn.hpp.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + " " #x); } while (false)

namespace ge {
enum class MmeDType { BF16, FP32 };
struct MmeShapeKey {
    uint32_t m, k, n;
    MmeDType in;
    uint32_t ta, tb;
    MmeDType out;
    uint32_t batch;
    bool operator==(const MmeShapeKey&) const = default;
};
struct MmeDescriptorTemplate { MmeShapeKey key{}; bool ready = true, both = true; };
enum : uint32_t { kTpcDtInt32 = 1, kTpcDtUint32, kTpcDtBf16, kTpcDtFp32 };
struct BlockTpcTensor {
    uint32_t base_addr_low, base_addr_high, tensor_config, dim_0_size, dim_1_size, dim_3_size;
};
struct TpcLaunchParams {
    std::vector<BlockTpcTensor> tensors;
    std::vector<uint32_t> srfs;
    uint32_t box_size[1]{};
};
struct ChainOpSpec {
    TpcLaunchParams tpc{};
    uint32_t kernel{}, grid{}, cores{}, wait{};
    int32_t signal{};
    const MmeDescriptorTemplate* mme_tmpl{};
    uint64_t a{}, b{}, c{};
};
}
namespace banz::core {
struct MmeAttnShape { uint32_t heads, head_dim; bool shared_kv; bool valid() const { return heads && head_dim; } };
namespace scalar {
inline uint16_t f32_to_bf16_keep_nan(float f) {
    const auto x = std::bit_cast<uint32_t>(f);
    return uint16_t((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}
inline float bf16_to_f32(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }
}
namespace chain {
struct SignalWindow { uint32_t first, end, limit; };
SignalWindow ending_at(SignalWindow s, uint32_t end) { s.end = end; return s; }
int32_t producer_slot(SignalWindow s) { return int32_t(s.end) - 1; }
std::vector<uint8_t> block_slots(SignalWindow s, uint32_t n) {
    std::vector<uint8_t> v;
    for (auto i = s.first; i < s.end - n; ++i) v.push_back(uint8_t(i));
    return v;
}
}
namespace attention {
uint32_t gather_grid(uint32_t n, uint32_t v) { return n * v; }
uint32_t gather_box(uint32_t n, uint32_t v, uint32_t c) { return (n + c - 1) / c * v; }
}
namespace direct {
constexpr uint32_t kDirectDecodeDefaultTpcCores = 24, kDirectDecodeMaxSramBytes = 47u << 20;
constexpr uint32_t dd_ceil_div(uint32_t n, uint32_t d) { return (n + d - 1) / d; }
constexpr uint64_t dd_align_up(uint64_t n, uint64_t a) { return (n + a - 1) & ~(a - 1); }
constexpr bool grid_covers_all_cores(uint32_t n) { return n && dd_ceil_div(n, dd_ceil_div(n, 24)) == 24; }
uint32_t dd_active_tpcs(uint32_t n) { return std::min(n, 24u); }
struct DirectDecodeAttnSramLayout { uint64_t base, total_bytes; uint32_t rows; };
struct SramRegion { uint64_t addr, bytes; };
struct SramArenaBuilder {
    uint64_t start, capacity, used = 0;
    std::vector<SramRegion> spans;
    SramArenaBuilder(uint64_t b, uint64_t n) : start(b), capacity(n) {}
    uint64_t base() const { return start; }
    uint64_t alloc(const char*, uint64_t n) {
        const auto va = start + used;
        spans.push_back({va, n});
        used += dd_align_up(n, 256);
        return va;
    }
    bool validate(std::string*) const { return used <= capacity; }
    uint64_t used_bytes() const { return used; }
    const auto& regions() const { return spans; }
};
struct DirectDecodeKernelEntry { uint32_t id{}; bool valid() const { return id != 0; } };
struct DirectDecodeMmeBank { static bool tmpl_ready(const ge::MmeDescriptorTemplate& t) { return t.ready; } };
bool runs_on_both_engines(const ge::MmeDescriptorTemplate& t) { return t.both; }
enum class EcbPatchTag { kNone, kCompKvAddr, kWinKvAddr, kDdAttnGatherPbAddr, kDdAttnGatherSlAddr, kDdAttnMaskAddr };
uint64_t make_ecb_sentinel_va(EcbPatchTag t) { return 0xf000000000ull + uint32_t(t); }
uint64_t tpc_tensor_va(const ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32) | t.base_addr_low; }
ge::BlockTpcTensor tpc_tensor_2d(uint64_t va, uint32_t dt, uint32_t x, uint32_t y) {
    return {uint32_t(va), uint32_t(va >> 32), dt, x, y, 1};
}
namespace launches {
uint32_t tpc_sob_bit(uint32_t s) { return 1u << s; }
ge::ChainOpSpec make_tpc_op(DirectDecodeKernelEntry k, std::vector<ge::BlockTpcTensor> t,
                            std::vector<uint32_t> s, uint32_t n, uint32_t cores, uint32_t w, int32_t sig) {
    return {{std::move(t), std::move(s)}, k.id, n, cores, w, sig};
}
ge::ChainOpSpec make_mme_op(const ge::MmeDescriptorTemplate* t, uint64_t a, uint64_t b, uint64_t c,
                            uint32_t w, int32_t sig) {
    return {{}, 0, 0, 0, w, sig, t, a, b, c};
}
}
// Follow the last cross-engine conflict, including bank reuse. This fixture does not implement
// the production allocator's completion proof. Count wait-bearing ops, never hardware packets.
struct SlotWaitPlanner {
    struct Launch {
        bool is_mme{};
        uint64_t reads{}, writes{}, lane_local{};
        uint32_t extra_wait_mask{};
        int32_t forced_signal_slot = -1;
    };
    struct Slots { uint32_t wait_mask{}; int32_t signal_slot{}; };
    std::vector<uint8_t> pool[2];
    size_t next[2]{};
    struct Access { Launch launch; uint32_t signal; };
    std::vector<Access> history;
    SlotWaitPlanner(const std::vector<uint8_t>& t, const std::vector<uint8_t>& m) : pool{t, m} {}
    bool add(Launch l, bool, Slots& s, std::string*) {
        const int e = l.is_mme;
        s.signal_slot = l.forced_signal_slot >= 0 ? l.forced_signal_slot : pool[e][next[e]++ % pool[e].size()];
        s.wait_mask = l.extra_wait_mask;
        for (auto it = history.rbegin(); it != history.rend(); ++it) {
            const auto& a = it->launch;
            if (a.is_mme == l.is_mme) continue;
            if ((a.writes & (l.reads | l.writes)) || (a.reads & l.writes)) {
                s.wait_mask |= it->signal;
                break;
            }
        }
        history.push_back({l, 1u << (16 * e + s.signal_slot)});
        return true;
    }
};
}
}
#define BANZ_DD_MME_ATTN_HOST_FIXTURE
#include "engine/include/banz/core/attention/dd_mme_attn.hpp"

using namespace banz::core::direct;

void set_switch(const char* value) {
#ifdef _WIN32
    CHECK(_putenv_s("BANZ_CORE_DD_SHORT_MLA", value ? value : "") == 0);
#else
    CHECK((value ? setenv("BANZ_CORE_DD_SHORT_MLA", value, 1) : unsetenv("BANZ_CORE_DD_SHORT_MLA")) == 0);
#endif
}

// Serialize fields, never vector internals, pointer padding or uninitialized struct padding.
std::vector<uint8_t> bytes(const DdMmeAttnChain& chain) {
    std::vector<uint8_t> b;
    auto put = [&](const auto& x) {
        const auto* p = reinterpret_cast<const uint8_t*>(&x);
        b.insert(b.end(), p, p + sizeof(x));
    };
    put(chain.ops.size());
    for (const auto& o : chain.ops) {
        put(o.kernel); put(o.grid); put(o.cores); put(o.wait); put(o.signal);
        put(o.mme_tmpl); put(o.a); put(o.b); put(o.c); put(o.tpc.box_size);
        put(o.tpc.tensors.size());
        for (const auto& t : o.tpc.tensors) put(t);
        put(o.tpc.srfs.size());
        for (auto v : o.tpc.srfs) put(v);
    }
    for (const auto& s : chain.steps) { put(s.kind); put(s.group); put(s.wait_mask); put(s.signal_slot); }
    for (const auto& p : chain.patch_sites) { put(p.op_index); put(p.index); put(p.role); put(p.tag); put(p.offset); }
    return b;
}

struct Fixture {
    static constexpr uint32_t rows = 6;
    DdMmeAttnPlan plan{};
    DdMmeAttnBindings bind{};
    DdMmeAttnChainSlots slots = DdMmeAttnChainSlots::paged(false);
    ge::MmeDescriptorTemplate qk, pv, narrow_qk, narrow_pv;
    std::vector<int32_t> pb, sl;
    std::vector<uint32_t> mask;
    DdMmeAttnKeyLists lists;
    DdShortMlaStep step;

    Fixture(uint32_t active, uint32_t keys, bool split = false, uint32_t pitch = 256)
        : pb(rows * pitch), sl(rows * pitch), mask(rows * pitch / 32),
          lists{rows, pitch, pb.data(), sl.data(), mask.data()}, step{lists} {
        const uint32_t heads = split ? 24 : 16;
        const DdMmeAttnShape small{rows, 128, rows, 1, heads, 512};
        const DdMmeAttnShape two_rows{rows, pitch, 2, 2, heads, 512};
        const auto budget = split ? 2 * two_rows.bank_bytes() : kDirectDecodeMaxSramBytes;
        CHECK(DdMmeAttnShape::plan({heads, 512, true}, rows, pitch, budget, plan.shape));
        CHECK(plan.shape.groups() == (split ? 3u : 1u));
        CHECK(DdMmeAttnSramLayout::build_at(0x100000000ull, budget, plan.shape, plan.sram));
        plan.kernels = {{1}, {2}, {3}, 1};
        qk.key = plan.shape.qk_key(); pv.key = plan.shape.pv_key();
        narrow_qk.key = small.qk_key(); narrow_pv.key = small.pv_key();
        plan.qk_tmpl = &qk; plan.pv_tmpl = &pv;
        bind.q_va = 0x200000000ull;
        bind.k_cache = tpc_tensor_2d(0x300000000ull, ge::kTpcDtBf16, 512, 128);
        bind.win_cache = tpc_tensor_2d(0x400000000ull, ge::kTpcDtBf16, 512, 128);
        bind.k_cache.dim_3_size = bind.win_cache.dim_3_size = 16;
        bind.attn_sink = tpc_tensor_2d(0x500000000ull, ge::kTpcDtFp32, heads, 1);
        bind.out = tpc_tensor_2d(0x600000000ull, ge::kTpcDtBf16, 512, heads);
        bind.scale_log2e_bits = std::bit_cast<uint32_t>(0.125f * kDdMmeAttnLog2e);
        bind.gather_pb_va = plan.gather_pb_va = 0x700000000ull;
        bind.gather_sl_va = plan.gather_sl_va = 0x800000000ull;
        bind.mask_va = plan.mask_va = 0x900000000ull;
        step.live_mask = (1u << active) - 1;
        step.plain_dense_sink = step.producers_ready = step.exact_image_verified = true;
        step.list_generation = step.page_generation = 7;
        step.k_cache_va = tpc_tensor_va(bind.k_cache); step.win_cache_va = tpc_tensor_va(bind.win_cache);
        step.sink_va = tpc_tensor_va(bind.attn_sink); step.scale_log2e_bits = bind.scale_log2e_bits;
        step.qk128 = &narrow_qk; step.pv128 = &narrow_pv;
        for (uint32_t r = 0; r < rows; ++r) fill(r, r < active ? keys : 0);
    }
    void fill(uint32_t row, uint32_t n, uint32_t first = 0) {
        std::vector<int32_t> blocks(n), slots_in_block(n);
        for (uint32_t i = 0; i < n; ++i) {
            blocks[i] = int32_t((first + i) / 128);
            slots_in_block[i] = int32_t((first + i) % 128);
        }
        CHECK(lists.set_row(row, blocks.data(), slots_in_block.data(), n));
    }
    DdMmeAttnChain emit(bool pass = true) {
        DdMmeAttnChain c;
        std::string err;
        CHECK(DdBatchedMmeAttn::emit_batched_mme_attn(plan, bind, slots, c, &err, pass ? &step : nullptr));
        CHECK(err.empty());
        return c;
    }
    void fallback() {
        const auto old_pb = pb, old_sl = sl;
        const auto old_mask = mask;
        const auto expected = bytes(emit(false));
        CHECK(bytes(emit()) == expected);
        CHECK(lists.keys_per_row == plan.shape.keys_per_row && pb == old_pb && sl == old_sl && mask == old_mask);
    }
    DdMmeAttnChain select() {
        const auto old_pb = pb, old_sl = sl;
        const auto old_mask = mask;
        const auto pitch = lists.keys_per_row;
        auto c = emit();
        CHECK(c.ops.size() == 5 && c.steps.size() == 5 && c.patch_sites.size() == 8);
        CHECK(lists.keys_per_row == 128 && plan.shape.keys_per_row == pitch);
        for (uint32_t r = 0; r < rows; ++r) {
            CHECK(std::equal(pb.begin()+128*r, pb.begin()+128*(r+1), old_pb.begin()+pitch*r));
            CHECK(std::equal(sl.begin()+128*r, sl.begin()+128*(r+1), old_sl.begin()+pitch*r));
            CHECK(std::equal(mask.begin()+4*r, mask.begin()+4*(r+1), old_mask.begin()+pitch*r/32));
        }
        const auto& g = c.ops[0]; const auto& q = c.ops[1]; const auto& x = c.ops[2];
        const auto& p = c.ops[3]; const auto& m = c.ops[4];
        CHECK(g.kernel == 1 && g.grid == 768 && g.tpc.srfs[0] == 768 && g.wait == slots.gather_entry_wait_mask);
        CHECK(q.mme_tmpl == &narrow_qk && q.a == bind.q_va && q.b == tpc_tensor_va(g.tpc.tensors[4]));
        CHECK((q.wait & slots.entry_wait_mask) == slots.entry_wait_mask);
        CHECK(x.kernel == 2 && x.tpc.srfs[0] == 128 && x.tpc.srfs[4] == 128);
        CHECK(x.tpc.srfs[8] == bind.scale_log2e_bits && x.tpc.tensors[1].dim_0_size == 4);
        CHECK(tpc_tensor_va(x.tpc.tensors[1]) == bind.mask_va && tpc_tensor_va(x.tpc.tensors[0]) == q.c);
        CHECK(p.mme_tmpl == &narrow_pv && p.a == tpc_tensor_va(x.tpc.tensors[2]) && p.b == q.b);
        CHECK(m.kernel == 3 && tpc_tensor_va(m.tpc.tensors[0]) == p.c && m.signal == slots.exit_signal_slot);
        CHECK(m.tpc.srfs[1] == (kDdMmeAttnFlagReset | kDdMmeAttnFlagFinal | kDdMmeAttnFlagSink));
        CHECK(tpc_tensor_va(m.tpc.tensors[6]) == step.sink_va && tpc_tensor_va(m.tpc.tensors[4]) == tpc_tensor_va(bind.out));
        for (size_t i = 1; i < c.ops.size(); ++i) {
            const auto& prev = c.ops[i-1];
            CHECK(c.ops[i].wait & (1u << (prev.signal + (prev.mme_tmpl ? 16 : 0))));
        }
        return c;
    }
};

size_t waiting(const DdMmeAttnChain& c) {
    return std::count_if(c.ops.begin(), c.ops.end(), [](const auto& op) { return op.wait != 0; });
}

// Model the actual gathered values, mask holes, unequal causal lengths and duplicate locations.
std::vector<float> reference(const Fixture& f, bool poly) {
    const auto k = f.lists.keys_per_row;
    constexpr uint32_t h = 2, d = 8;
    std::vector<float> q(6*h*d), kv(6*k*d), out;
    const float sink[h] = {-0.75f, 1.25f};
    for (size_t i = 0; i < q.size(); ++i) q[i] = float(int(i % 13)-6) / 8;
    for (size_t i = 0; i < 6*k; ++i) {
        if (f.sl[i] < 0) continue;
        for (uint32_t j = 0; j < d; ++j)
            kv[i*d+j] = float((f.pb[i]*37 + f.sl[i]*7 + int(j)) % 31 - 15) / 16;
    }
    const DdMmeAttnRefInput in{6, k, q.data(), kv.data(), f.mask.data(), sink, 0.125f, h, d};
    dd_mme_attn_reference_batched(in, {6, k, 6, 1, h, d}, {true, poly}, out);
    return out;
}

int main() try {
    for (auto value : {static_cast<const char*>(nullptr), "0", "true", "01", "1 ", "2"}) {
        set_switch(value);
        Fixture(6, 128, true).fallback();
    }
    set_switch("1");
    for (uint32_t r = 1; r <= 6; ++r) {
        for (uint32_t n : {0u, 1u, 127u, 128u, 129u}) {
            Fixture f(r, n);
            if (n && n <= 128) f.select(); else f.fallback();
        }
    }
    Fixture(0, 0).fallback();
    Fixture(7, 128).fallback();
    DdMmeAttnShape rejected{};
    CHECK(!DdMmeAttnShape::plan({16, 512, true}, 7, 256, 1u << 24, rejected));
    { Fixture f(2, 65); f.fill(1, 65, 64); f.fallback(); } // 129 across rows
    { Fixture f(2, 65); f.fill(1, 65, 63); f.select(); }   // 128 across rows
    { Fixture f(2, 128); f.pb[256] = ~0; f.fallback(); } // ring and page are distinct
    { Fixture f(1, 1); f.fill(0, 0); f.fill(5, 1); f.step.live_mask = 32; f.select(); }
    { Fixture f(6, 128, false, 640);
      for (unsigned r = 0; r < 6; ++r) f.fill(r, 123+r);
      f.sl[17] = -1; f.mask[0] &= ~(1u << 17); f.sl[1] = 2;
      for (unsigned r = 0; r < 6; ++r) f.pb[r*640] = ~2;
      const auto a = reference(f, false), b = reference(f, true);
      f.select();
      CHECK(a == reference(f, false) && b == reference(f, true)); }
    { Fixture f(6, 128); const auto before = f.emit(false), after = f.select();
      CHECK(before.ops.size() == after.ops.size() && waiting(before) == waiting(after));
      std::cout << "6x16 single group: ops " << before.ops.size() << " -> " << after.ops.size()
                << ", gather " << before.ops[0].grid << " -> " << after.ops[0].grid
                << ", wait-bearing ops " << waiting(before) << " -> " << waiting(after) << '\n'; }
    { Fixture f(6, 128, true); const auto before = f.emit(false), after = f.select();
      CHECK(before.ops.size() == 15 && after.ops.size() == 5 && waiting(before) == 13 && waiting(after) == 4);
      std::cout << "6x24 constrained SRAM: ops " << before.ops.size() << " -> " << after.ops.size()
                << ", wait-bearing ops " << waiting(before) << " -> " << waiting(after) << '\n'; }
    { Fixture f(3, 128);
      ge::TpcLaunchParams paged;
      paged.tensors.resize(11);
      paged.tensors[0] = f.bind.out;
      paged.tensors[1] = f.bind.k_cache;
      paged.tensors[6] = f.bind.out;
      paged.tensors[8] = f.bind.attn_sink;
      paged.tensors[9] = f.bind.win_cache;
      paged.srfs = {std::bit_cast<uint32_t>(0.125f), 3, 0, 0, 1, 0, 0, 0};
      DdMmeAttnChain c;
      auto run = [&]() {
          return DdBatchedMmeAttn::emit_batched_mme_attn(f.plan, paged, f.bind.q_va,
              tpc_tensor_va(f.bind.out), f.slots, c, nullptr, &f.step);
      };
      paged.srfs[5] = 1;
      CHECK(!run() && c.ops.empty() && f.lists.keys_per_row == 256);
      paged.srfs[5] = 0;
      paged.tensors[0].tensor_config = ge::kTpcDtFp32;
      CHECK(run() && bytes(c) == bytes(f.emit(false)) && f.lists.keys_per_row == 256);
      paged.tensors[0].tensor_config = ge::kTpcDtBf16;
      CHECK(run() && f.lists.keys_per_row == 128 && c.ops.at(1).mme_tmpl == &f.narrow_qk);
      CHECK(c.ops.at(2).tpc.srfs[8] == f.bind.scale_log2e_bits); }
    { Fixture f(6, 1); f.step.list_generation++; f.fallback(); }
    { Fixture f(6, 1); f.step.plain_dense_sink = false; f.fallback(); }
    { Fixture f(6, 1); f.step.producers_ready = false; f.fallback(); }
    { Fixture f(6, 1); f.step.exact_image_verified = false; f.fallback(); }
    { Fixture f(6, 1); f.step.k_cache_va++; f.fallback(); }
    { Fixture f(6, 1); f.step.win_cache_va++; f.fallback(); }
    { Fixture f(6, 1); f.step.sink_va++; f.fallback(); }
    { Fixture f(6, 1); f.step.scale_log2e_bits++; f.fallback(); }
    { Fixture f(6, 1); f.bind.k_cache.dim_0_size = 256; f.fallback(); }
    { Fixture f(6, 1); f.bind.mask_va++; f.fallback(); }
    { Fixture f(6, 1); f.sl[0] = 128; f.fallback(); }
    { Fixture f(6, 1); f.pb[0] = 16; f.fallback(); }
    { Fixture f(6, 1); f.mask[0] ^= 1; f.fallback(); }
    { Fixture f(6, 1); f.fill(5, 0); f.fallback(); }
    { Fixture f(6, 1); f.sl[128] = 7; f.mask[4] = 1; f.fallback(); }
    { Fixture f(6, 1); f.plan.keylist_source = {0}; f.fallback(); }
    { Fixture f(6, 1); f.slots = DdMmeAttnChainSlots::paged_with_keylist(false); f.fallback(); }
    { Fixture f(6, 1); f.step.qk128 = nullptr; f.fallback(); }
    { Fixture f(6, 1); f.narrow_pv.both = false; f.fallback(); }
    { Fixture f(6, 1); f.narrow_qk.key.n = 256; f.fallback(); }
    { Fixture f(6, 1); f.plan.sram.total_bytes = 256; f.fallback(); }
    { Fixture f(6, 1, false, 128); f.fallback(); }
    {
        set_switch(nullptr); CHECK(!dd_short_mla_enabled());
        set_switch("0"); CHECK(!dd_short_mla_enabled());
        set_switch("true"); CHECK(!dd_short_mla_enabled());
        set_switch(" 1"); CHECK(!dd_short_mla_enabled());
        set_switch("1"); CHECK(dd_short_mla_enabled());
        const DdMmeAttnShape s = dd_short_mla_shape(16, 512);
        CHECK(s.rows == 6 && s.keys_per_row == 128 && s.group_rows == 6 && s.banks == 1 && s.heads == 16 && s.head_dim == 512);
        struct MockCache {
            std::optional<ge::MmeDescriptorTemplate> qk, pv;
            std::optional<ge::MmeDescriptorTemplate> lookup(const ge::MmeShapeKey& k) const {
                if (qk && qk->key == k) return qk;
                if (pv && pv->key == k) return pv;
                return std::nullopt;
            }
        };
        MockCache cache;
        DdShortMlaTemplates tmpls{};
        CHECK(!dd_short_mla_lookup_templates(cache, 16, 512, tmpls));
        cache.qk = ge::MmeDescriptorTemplate{s.qk_key(), true, true};
        CHECK(!dd_short_mla_lookup_templates(cache, 16, 512, tmpls));
        cache.pv = ge::MmeDescriptorTemplate{s.pv_key(), true, true};
        CHECK(dd_short_mla_lookup_templates(cache, 16, 512, tmpls));
        CHECK(!tmpls.exact_image_verified && tmpls.ready(16, 512));
        CHECK(dd_short_mla_lookup_templates(cache, 16, 512, tmpls, true));
        CHECK(tmpls.exact_image_verified && tmpls.ready(16, 512));
        DdShortMlaTemplates bad{}; CHECK(!dd_short_mla_lookup_templates(cache, 24, 512, bad));
        Fixture f(6, 128);
        f.step.qk128 = tmpls.qk_ptr();
        f.step.pv128 = tmpls.pv_ptr();
        const DdMmeAttnChain short_c = f.emit(true);
        CHECK(dd_short_mla_chain_selected(f.plan, short_c));
        const DdMmeAttnChain norm_c = f.emit(false);
        CHECK(!dd_short_mla_chain_selected(f.plan, norm_c));
    }
    std::cout << "PASS host emission, list boundaries, fallback bytes, CPU reference and dependency fixture\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
