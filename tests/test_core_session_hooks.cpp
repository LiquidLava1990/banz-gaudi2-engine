// SPDX-License-Identifier: Apache-2.0
// The parts a step hangs on the executor's hooks (banz/core/session/step_hooks.hpp, position_redirect.hpp and the late
// rows of row_feed.hpp) on a made up model: a head of 32 names over 64 wide rows, kernels "turn" and "turn_and_keep",
// late layers 2 and 5, two copies of a 4 wide row. The card writes down what it is asked to launch.
#include "core_session_toy.hpp"

#include "banz/core/session/position_redirect.hpp"
#include "banz/core/session/row_feed.hpp"
#include "banz/core/session/step_hooks.hpp"

// The made up model's names for the switches of the logits read (the step hooks share its header).
inline const banz::core::LogitsReadSwitches& banz::core::logits_read_switches() noexcept {
    static const LogitsReadSwitches k{"TOY_PIPE", "TOY_CHUNK", "TOY_TEAM"};
    return k;
}

namespace cs = banz::core::session;
using banz::OpDispatchRecord;
using banz::StepOpKind;
using toy::check;

namespace {

struct Dev {
    struct Mme { uint64_t a, b, c; uint32_t rows; };
    std::vector<::ge::TpcLaunchParams> tpc;
    std::vector<Mme>                   mme;
    uint32_t                           allocs = 0u, frees = 0u;
    bool                               chains = true, room = true;
    bool has_qman_chain_sync() const { return chains; }
    bool launch_tpc_sync(const ::ge::TpcLaunchParams& p, std::nullptr_t, std::string*) { return tpc.push_back(p), true; }
    bool launch_mme_sync(const ::ge::MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c, std::nullptr_t, std::string*) {
        return mme.push_back({a, b, c, uint32_t(t.descs.size())}), true;
    }
    ::ge::HbmAlloc alloc_hbm(uint64_t bytes, std::string*) {
        ::ge::HbmAlloc a{};
        if (room) a.dev_va = 0x900000u + 0x10000u * ++allocs, a.bytes = bytes;
        return a;
    }
    void free_hbm(::ge::HbmAlloc&) { ++frees; }
};

struct Card {
    struct PutSlice { uint64_t dst_va; const void* src; uint64_t bytes; uint64_t src_dev_va; };
    struct Copy { uint64_t va; std::vector<uint8_t> data; };
    Dev               d;
    std::vector<Copy> copies;
    bool              works = true;
    Dev& dev() { return d; }
    bool put(uint64_t va, const void* p, uint64_t n, std::string& err) {
        if (!works) return err = "no card", false;
        const auto* b = static_cast<const uint8_t*>(p);
        return copies.push_back({va, {b, b + n}}), true;
    }
    bool put_batch(const std::vector<PutSlice>& s, std::string& err) {
        for (const auto& x : s) if (!put(x.dst_va, x.src, x.bytes, err)) return false;
        return true;
    }
};

struct Registry {
    std::map<std::string, ::ge::TpcKernelSlot> slots;
    void add(const char* name, uint64_t va) {
        ::ge::TpcKernelSlot s{};
        s.name = name, s.hbm_va = va, s.code_hash = va + 1u, s.loaded = true;
        slots[name] = s;
    }
    const ::ge::TpcKernelSlot* find(const std::string& n) const {
        const auto it = slots.find(n);
        return it == slots.end() ? nullptr : &it->second;
    }
};

OpDispatchRecord op(int32_t layer, const char* name, StepOpKind kind, const char* kernel = "") {
    OpDispatchRecord r{};
    r.layer_idx = layer, r.op_name = name, r.op_kind = kind, r.tpc_kernel_name = kernel, r.dispatch_idx = 7u;
    return r;
}

::ge::TpcLaunchParams tensors(uint64_t kernel, std::initializer_list<uint64_t> vas) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel;
    for (uint64_t va : vas) p.tensors.push_back(::ge::make_tpc_tensor_2d(va, ::ge::kTpcDtUint8, 8u, 1u));
    return p;
}
uint64_t va_of(const ::ge::TpcLaunchParams& p, size_t i) { return banz::core::chain::tpc_tensor_va(p.tensors[i]); }

void test_rows_in_use() {
    std::map<std::string, std::vector<uint8_t>> in;
    const auto set = [&in](std::vector<int32_t> v) {
        in["at"].resize(v.size() * 4u);
        if (!v.empty()) std::memcpy(in["at"].data(), v.data(), v.size() * 4u);
    };
    check(cs::rows_in_use(cs::step_ints(in, "at"), 8u) == 8u, "no positions: every row");
    set({3, 4, -1, 9, -1, -1});
    check(cs::rows_in_use(cs::step_ints(in, "at"), 8u) == 4u, "up to the last row with a position, a hole counts");
    check(cs::rows_in_use(cs::step_ints(in, "at"), 3u) == 3u, "never more than the plan's rows");
    set({-1, -1});
    check(cs::rows_in_use(cs::step_ints(in, "at"), 8u) == 0u, "no row has a position: none");
    in.erase("at"), in["at"];  // no memory behind it either
    check(cs::rows_in_use(cs::step_ints(in, "at"), 8u) == 0u, "positions of no row: none");
    in["at"].resize(5u);
    check(!cs::step_ints(in, "at").there && cs::rows_in_use(cs::step_ints(in, "at"), 8u) == 8u, "5 bytes are no positions");
}

constexpr cs::HeadSpec kHead{-2, "last_norm", "names"};

void test_skip_head() {
    banz::LiveStepBuffers bufs;
    banz::StepOpHooks     saved;
    bool                  wrapped = false;
    bufs.op_hooks.skip      = [](const OpDispatchRecord& r) { return r.op_name == "mine"; };
    bufs.op_hooks.lead_pred = [](const OpDispatchRecord& r) { return r.op_name == "last_norm" || r.op_name == "mix"; };
    cs::skip_head(bufs, kHead, true, saved, wrapped);
    const auto& h = bufs.op_hooks;
    check(wrapped && h.skip(op(-2, "last_norm", StepOpKind::TPC)) && h.skip(op(-2, "names", StepOpKind::MME)), "norm and head go");
    check(h.skip(op(1, "mine", StepOpKind::TPC)) && !h.skip(op(1, "last_norm", StepOpKind::TPC)), "the old skip stays, other layers run");
    check(!h.lead_pred(op(-2, "last_norm", StepOpKind::TPC)) && h.lead_pred(op(3, "mix", StepOpKind::TPC)), "the lead op goes with the norm");
    cs::put_hooks_back(bufs, saved, wrapped);
    check(!bufs.op_hooks.skip(op(-2, "names", StepOpKind::MME)) && bufs.op_hooks.lead_pred(op(-2, "last_norm", StepOpKind::TPC)), "back as they were");
}

void test_slice_head() {
    Dev                   dev;
    banz::LiveStepBuffers bufs;
    banz::StepOpHooks     saved;
    cs::HeadTemplates     kept;
    bool                  wrapped = false;
    auto                  head    = op(-2, "names", StepOpKind::MME);
    head.mme_shape = banz::core::mme::bf16_shape(64u, 64u, 32u, ::ge::MmeDType::FP32);
    bufs.op_weight_vas["names"] = 0x7000u;
    bufs.mme_addrs_cb = [](const OpDispatchRecord&, uint64_t& a, uint64_t& c, std::string*) { return a = 0x1000u, c = 0x20000u, true; };
    cs::LmHeadHint hint;
    hint.active = true, hint.runs = {{40u, 2u}};
    cs::slice_head(dev, bufs, {op(1, "names", StepOpKind::MME), head}, 96u, kHead, hint, kept, saved, wrapped);
    check(!wrapped && !bufs.op_hooks.replace_pred, "a head of other rows than the step's stays whole");
    cs::slice_head(dev, bufs, {op(1, "names", StepOpKind::MME), head}, 64u, kHead, hint, kept, saved, wrapped);
    check(wrapped && kept.size() == 1u && bufs.op_hooks.replace_pred && bufs.op_hooks.replace_pred(head), "two rows of 64: one slice");
    if (!bufs.op_hooks.replace_fn) return;
    std::string err;
    check(bufs.op_hooks.replace_fn(head, &err) && dev.mme.size() == 1u, "one matrix op: " + err);
    check(!dev.mme.empty() && dev.mme[0].a == 0x1000u + 40u * 128u && dev.mme[0].b == 0x7000u && dev.mme[0].c == 0x20000u + 40u * 128u, "at row 40");
    check(!bufs.op_hooks.replace_fn(op(1, "other", StepOpKind::MME), &err) && err.find("other") != std::string::npos, "another op is refused by name");
}

void test_late_rows() {
    banz::StepOpHooks hooks;
    std::vector<int>  ran;
    std::array<std::function<bool(uint64_t, std::string*)>, cs::kLateParts> armed;
    armed[1] = [&ran](uint64_t arena, std::string*) { return ran.push_back(int(arena)), true; };
    bool old_ok = true;
    hooks.after = [&](const OpDispatchRecord&, std::string*) { return ran.push_back(1), old_ok; };
    cs::install_late_hooks(hooks, cs::FeedSpec{8u, {2u, 5u}, "sum"}, 77u, armed);
    check(!armed[0] && !armed[1], "the armed hooks are taken");
    check(hooks.async_after(op(4, "sum", StepOpKind::TPC)) && !hooks.async_after(op(1, "sum", StepOpKind::TPC)) &&
          !hooks.async_after(op(4, "mix", StepOpKind::TPC)), "only behind the sum before an armed layer");
    check(hooks.after(op(4, "sum", StepOpKind::TPC), nullptr) && ran == std::vector<int>({1, 77}), "the old hook first, then the rows");
    check(hooks.after(op(1, "sum", StepOpKind::TPC), nullptr) && ran.size() == 3u, "the layer without an armed hook copies nothing");
    old_ok = false;
    check(!hooks.after(op(4, "sum", StepOpKind::TPC), nullptr) && ran.size() == 4u, "a failed old hook ends it");
}

void test_splice() {
    Card                  card;
    Registry              reg;
    banz::LiveStepBuffers bufs;
    banz::StepOpHooks     saved;
    bool                  wrapped = false;
    reg.add("look", 0x50u);
    bufs.tpc_params_cb = [](const OpDispatchRecord&, ::ge::TpcLaunchParams& p, std::string*) { return p.srfs = {9u}, true; };
    const std::vector<uint16_t> row{1u, 2u, 3u, 4u};
    const std::vector<std::pair<uint32_t, const uint16_t*>> rows{{3u, row.data()}, {5u, nullptr}};
    cs::splice_rows(card, reg, bufs, {"start", 0x4000u, 4u, 2u, &rows}, saved, wrapped);
    std::string err;
    check(bufs.op_hooks.replace_pred(op(-1, "start", StepOpKind::TPC, "look")) && !bufs.op_hooks.replace_pred(op(0, "start", StepOpKind::TPC, "look")), "the prologue's record alone");
    check(bufs.op_hooks.replace_fn(op(-1, "start", StepOpKind::TPC, "look"), &err) && card.d.tpc.size() == 1u && card.d.tpc[0].kernel_text_hbm_va == 0x50u, "the record runs first");
    check(card.copies.size() == 1u && card.copies[0].va == 0x4000u + 3u * 16u && card.copies[0].data.size() == 16u &&
          std::memcmp(card.copies[0].data.data(), row.data(), 8u) == 0 && std::memcmp(card.copies[0].data.data() + 8u, row.data(), 8u) == 0, "row 3 in both copies, no row 5");
    check(!bufs.op_hooks.replace_fn(op(-1, "start", StepOpKind::TPC, "gone"), &err) && err.find("gone") != std::string::npos, "a kernel not loaded is named");
}

constexpr cs::RedirectSpec kTurn{{{{"turn", 1u}, {"turn_and_keep", 2u}}}, 0x11u, 0x22u};

struct Step {
    Card                  card;
    Registry              reg;
    banz::LiveStepBuffers bufs;
    banz::StepOpHooks     saved;
    cs::PositionRows      kept;
    bool                  wrapped = false;
    std::string           err;
    Step() {
        reg.add("turn", 0x50u), reg.add("turn_and_keep", 0x60u);
        bufs.tpc_params_cb = [](const OpDispatchRecord&, ::ge::TpcLaunchParams& p, std::string*) { return p.tensors = tensors(0u, {1u, 0x3000u, 3u}).tensors, true; };
    }
    bool redirect(std::vector<int32_t> rows) {
        return cs::redirect_positions(card, reg, bufs, kTurn, kept, rows, 0x3000u, saved, wrapped, err);
    }
};

void test_redirect_chains() {
    Step s;
    s.bufs.op_hooks.expand_pred = [](const OpDispatchRecord& r) { return r.op_name == "fused"; };
    s.bufs.op_hooks.expand_fn   = [](const OpDispatchRecord&, uint8_t, auto&, std::vector<::ge::ChainOpSpec>& ops, uint64_t& key, uint8_t& last, std::string*) {
        ::ge::ChainOpSpec a{};
        a.engine_group = ::ge::kScalGroupTpc, a.tpc = tensors(0x60u, {1u, 0x3000u, 0x3000u});
        return ops.push_back(a), key += 1u, last = ::ge::kScalGroupTpc, true;
    };
    check(s.redirect({5, 6, 6}) && s.card.copies.size() == 1u && s.card.copies[0].data.size() == 12u, "the second positions go to the card");
    const uint64_t                           to = s.kept.buf.dev_va, prime = 1099511628211ULL;
    std::vector<::ge::MmeDescriptorTemplate> owned;
    std::vector<::ge::ChainOpSpec>           ops;
    uint64_t                                 key  = 40u;
    uint8_t                                  last = 0xFFu;
    const auto& fn = s.bufs.op_hooks.expand_fn;
    check(fn(op(0, "fused", StepOpKind::TPC), last, owned, ops, key, last, &s.err) && ops.size() == 1u && va_of(ops[0].tpc, 1u) == 0x3000u && va_of(ops[0].tpc, 2u) == to, "in a fused op only the named tensor moves");
    check(key == (41u ^ to ^ 0x11u) * prime, "and the chain's key with it");
    const uint64_t before = key;
    check(s.bufs.op_hooks.expand_pred(op(0, "x", StepOpKind::TPC, "turn")) && fn(op(0, "x", StepOpKind::TPC, "turn"), last, owned, ops, key, last, &s.err) && ops.size() == 2u, "the lone kernel joins the chain");
    check(ops.back().wait_before == ::ge::ChainBarrierMode::kWaitTpc && ops.back().signal_after && ops.back().tpc.kernel_text_hbm_va == 0x50u && va_of(ops.back().tpc, 1u) == to, "after the op before it, on the second positions");
    check(key == (before ^ to ^ 7u ^ 0x22u) * prime, "with its own key");
    check(!fn(op(0, "odd", StepOpKind::TPC, "other"), last, owned, ops, key, last, &s.err) && s.err.find("odd") != std::string::npos, "another op is refused by name");
}

void test_redirect_rest() {
    Step s;
    s.card.d.chains = false;
    check(s.redirect({5}) && s.bufs.op_hooks.replace_fn(op(0, "x", StepOpKind::TPC, "turn"), &s.err) && s.card.d.tpc.size() == 1u && va_of(s.card.d.tpc[0], 1u) == s.kept.buf.dev_va, "chains off: launched by itself");
    check(s.kept.cap == 1024u && s.redirect({5, 6}) && s.card.d.allocs == 1u, "a page holds 1024 rows, kept");
    check(s.redirect(std::vector<int32_t>(1025u, 1)) && s.card.d.allocs == 2u && s.card.d.frees == 1u, "more rows: a larger one");
    Step none;
    none.reg.slots.clear();
    check(none.redirect({5}) && !none.wrapped, "no such kernel loaded: no hook");
    Step full;
    full.card.d.room = false;
    check(!full.redirect({5}) && full.err == "rope_positions: HBM alloc failed" && !full.wrapped, "no room is said");
}

}  // namespace

int main() {
    test_rows_in_use();
    test_skip_head();
    test_slice_head();
    test_late_rows();
    test_splice();
    test_redirect_chains();
    test_redirect_rest();
    return toy::done("core_session_hooks");
}
