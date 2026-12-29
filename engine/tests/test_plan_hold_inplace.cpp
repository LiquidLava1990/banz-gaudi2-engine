// CTest test_plan_hold_inplace (common plan rule, any model): an in place all-reduce sends its own buffer to the peers
// and may return before those sends end, so its bytes stay reserved until the next all-reduce record of the plan,
// whose fence proves every peer received them; after the last all-reduce, to the plan's end. The record says whether
// it may return early (OpDispatchRecord::returns_before_sent, true when unknown); one that waits for its own sends is
// not held. Checked on the DeepSeek V4.1 Flash 1214 two layer step at TP1, TP2, TP4 and TP8 (the plan code itself has
// no model name), with kSob's fact per payload (banz/core/exchange_ksob_hold.hpp), the arena of every TP4 bucket before and
// after at 163,840 and 262,144 tokens of context, and the rule that the plan's last all-reduce defers only on a
// staging copy. No card.
#include "banz/activation_plan.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/step_executor.hpp"
#include "banz/core/exchange_ksob_hold.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace act = banz::act;
namespace bd  = banz::binders;
namespace dw  = banz::dsv41;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

struct Step {
    ge::LayerGraph      graph;
    banz::StepExecTrace trace;
    uint32_t            seqs = 1u;
};

bool compile_step(const std::string& root, uint32_t decode, uint32_t prefill, uint32_t context, Step& s,
                  uint32_t world = 4u) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    if (!ge::ModelGraphSpec::load_file(root + "/models/deepseek_v4_1_flash_1214.json", spec, &err)) return false;
    if (world < 4u) spec.sharding.supported_tp.clear();  // the 1214 ships for TP4 and TP8; TP1 and TP2 test the plan
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(world, 0u);
    opts.mode               = ge::TurboMode::Tier1Synthetic2Layer;
    opts.batch_rows         = decode > 32u ? decode : 32u;
    opts.context_len        = context;
    ge::CompileVerificationReport rep{};
    if (!ge::LayerGraph::compile(spec, opts, s.graph, &rep) || !rep.ok) return false;
    ge::MmeDescriptorCache mme;
    ge::TpcKernelRegistry  reg;
    ge::SramArena          sram(0x0000001000000000ULL);
    banz::StepExecConfig   cfg{};
    cfg.world_size = world;
    banz::StepExecutor planner(s.graph, mme, reg, sram, cfg);
    banz::StepRequest  req{};
    req.decode_rows          = decode;
    req.prefill_chunk_tokens = prefill;
    s.trace                  = planner.compile_step_plan(req);
    s.seqs                   = decode > 0u ? decode : 1u;
    return s.trace.ok;
}

bd::TensorProvider external() {
    return [](const banz::OpDispatchRecord& rec, const ge::LayerOpNode&, bd::OpBindInput& in, bd::TensorTable& t,
              std::string*) {
        if (rec.tpc_kernel_name == "rope_tail_bf16") {
            t.view("table", bd::tensor_2d(0x0000007000000000ull, ge::kTpcDtFp32, 64u, 4096u));
        }
        if (rec.tpc_kernel_name == ge::kDsv41KvWriteKernel) {
            t.view("dst", bd::tensor_4d(0x0000007600000000ull, ge::kTpcDtBf16, 512u, 128u, 1u, 1u));
        }
        if (rec.tpc_kernel_name != "mla_dsa_attn_decode_sink_bf16") return true;
        const uint32_t rows = rec.rows > 0u ? rec.rows : 1u;
        in.seqs             = rows;
        t.view("k_cache", bd::tensor_3d(0x0000007100000000ull, ge::kTpcDtBf16, 512u, 256u, rows));
        t.view("v_cache", bd::tensor_3d(0x0000007200000000ull, ge::kTpcDtBf16, 512u, 256u, rows));
        t.view("block_tables", bd::tensor_2d(0x0000007300000000ull, ge::kTpcDtInt32, 1u, rows));
        t.va("seq_meta", 0x0000007400000000ull);
        t.va("mask_or_indices", 0x0000007500000000ull);
        return true;
    };
}

bool build(const Step& s, bool hold, act::ActivationPlan& p, std::string& err) {
    act::PlanInput in;
    in.graph              = &s.graph;
    in.trace              = &s.trace;
    in.routes             = &act::dsv41_routes();
    in.external           = external();
    in.seqs               = s.seqs;
    in.hidden             = 5120u;
    in.hold_inplace_sends = hold;
    return act::build_activation_plan(in, p, &err);
}

bool is_allreduce(const banz::OpDispatchRecord& rec) {
    return rec.op_kind == banz::StepOpKind::ALLREDUCE_NIC || rec.op_kind == banz::StepOpKind::ALLREDUCE_SHM;
}

void mark_all(Step& s, bool early) {
    for (banz::OpDispatchRecord& op : s.trace.ops) {
        if (is_allreduce(op)) op.returns_before_sent = early;
    }
}

void mark_ksob(Step& s) {
    act::mark_returns_before_sent(s.trace, s.graph.spec().hidden_size, dw::ksob_returns_before_sent());
}

// For every in place all-reduce buffer of an op that may return before its sends end: the bytes that a buffer first
// written after the all-reduce shares with it, and where; empty when nothing shares them before the next all-reduce
// (or before the end after the last one).
std::vector<std::string> reuses(const Step& s, const act::ActivationPlan& p) {
    std::vector<uint32_t> ars;
    for (uint32_t i = 0u; i < s.trace.ops.size(); ++i) {
        if (is_allreduce(s.trace.ops[i])) ars.push_back(i);
    }
    std::vector<std::string> out;
    for (size_t k = 0u; k < ars.size(); ++k) {
        if (!s.trace.ops[ars[k]].returns_before_sent) continue;
        const uint32_t hold_to = k + 1u < ars.size() ? ars[k + 1u] : static_cast<uint32_t>(s.trace.ops.size() - 1u);
        for (const act::ParamBinding& pb : p.records[ars[k]].params) {
            if (pb.role != act::Role::InOut || pb.buffer >= p.buffers.size()) continue;
            const act::PlannedBuffer& x = p.buffers[pb.buffer];
            for (const act::PlannedBuffer& o : p.buffers) {
                const bool meets = o.offset < x.offset + x.bytes && x.offset < o.offset + o.bytes;
                if (meets && o.first > ars[k] && o.first <= hold_to) {
                    out.push_back(x.name + " (all-reduce at " + std::to_string(ars[k]) + ") taken by " + o.name +
                                  " at " + std::to_string(o.first) + (k + 1u == ars.size() ? " after the last" : ""));
                }
            }
        }
    }
    return out;
}

bool same_offsets(const act::ActivationPlan& a, const act::ActivationPlan& b) {
    if (a.arena_bytes != b.arena_bytes || a.buffers.size() != b.buffers.size()) return false;
    for (size_t i = 0u; i < a.buffers.size(); ++i) {
        if (a.buffers[i].offset != b.buffers[i].offset) return false;
    }
    return true;
}

// The three cases of one decode step: an all-reduce that returns early is held, one that waits is not (the plan is
// today's), one that says nothing is held.
void check_cases(const std::string& root) {
    for (const uint32_t rows : {6u, 24u}) {
        const std::string tag = "decode " + std::to_string(rows);
        Step              s;
        check(compile_step(root, rows, 0u, 4096u, s), tag + " compiles");
        act::ActivationPlan before, unknown, early, waits;
        std::string         err;
        check(build(s, false, before, err), tag + " plan without the rule builds: " + err);
        check(build(s, true, unknown, err), tag + " plan with every all-reduce unknown builds: " + err);
        const auto old_hits = reuses(s, before);
        check(!old_hits.empty(), tag + ": today's placement reuses in place bytes");
        for (const std::string& h : reuses(s, unknown)) check(false, tag + " unknown is held: " + h);
        mark_all(s, true);
        check(build(s, true, early, err), tag + " plan with early returns builds: " + err);
        for (const std::string& h : reuses(s, early)) check(false, tag + " early return is held: " + h);
        check(same_offsets(early, unknown), tag + ": early return places as unknown does");
        mark_all(s, false);
        check(build(s, true, waits, err), tag + " plan with waiting all-reduces builds: " + err);
        check(same_offsets(waits, before), tag + ": a waiting all-reduce is not held (today's placement)");
        std::printf("%s: %zu reuses before the rule (first: %s); unknown and early held, waiting as today\n",
                    tag.c_str(), old_hits.size(), old_hits.empty() ? "none" : old_hits.front().c_str());
    }
}

// kSob's fact by payload (at least 2 wire bytes an element, fused reduce ceiling 524,288 B by default, hidden from the
// spec): a RoCE all-reduce up to 51 rows may defer (held), from 64 rows on it always waits; a shared memory one has no
// fact of its own and stays held. The plan's payload estimate (rows x hidden) never exceeds the buffer kSob sends, so
// the estimate can only hold more, never less.
void check_ksob_fact(const std::string& root) {
    Step first;
    check(compile_step(root, 6u, 0u, 4096u, first), "decode 6 compiles");
    const uint64_t               hidden = first.graph.spec().hidden_size;
    const act::ReturnsBeforeSent fact   = dw::ksob_returns_before_sent();
    banz::OpDispatchRecord       nic{}, shm{};
    nic.op_kind = banz::StepOpKind::ALLREDUCE_NIC;
    shm.op_kind = banz::StepOpKind::ALLREDUCE_SHM;
    for (const uint32_t rows : {1u, 6u, 8u, 24u, 32u, 48u}) {
        check(fact(nic, rows * hidden), std::to_string(rows) + " rows may defer");
    }
    for (const uint32_t rows : {64u, 96u, 128u, 2048u}) {
        check(!fact(nic, rows * hidden), std::to_string(rows) + " rows wait");
        check(fact(shm, rows * hidden), std::to_string(rows) + " rows shared memory: no fact of its own, held");
    }
    for (const uint32_t rows : {6u, 24u}) {
        Step s;
        check(compile_step(root, rows, 0u, 4096u, s), "decode " + std::to_string(rows) + " compiles");
        mark_ksob(s);
        act::ActivationPlan p;
        std::string         err;
        check(build(s, true, p, err), "decode " + std::to_string(rows) + " kSob plan builds: " + err);
        for (uint32_t i = 0u; i < s.trace.ops.size(); ++i) {
            const banz::OpDispatchRecord& op = s.trace.ops[i];
            if (!is_allreduce(op)) continue;
            check(op.returns_before_sent, "decode " + std::to_string(rows) + " " + op.op_name + " held");
            for (const act::ParamBinding& pb : p.records[i].params) {
                if (pb.role != act::Role::InOut) continue;
                check(p.buffers[pb.buffer].bytes >= op.rows * hidden * 2u,
                      op.op_name + ": the payload estimate is at most the buffer");
            }
        }
        for (const std::string& h : reuses(s, p)) check(false, "decode " + std::to_string(rows) + " kSob: " + h);
    }
}

// The plan's last all-reduce defers only when its wire is a staging copy; otherwise it takes the in place path,
// which waits for its own sends (the next run of a plan on the rank may start before the peers read it). Its index
// and layer at TP1 (none), TP2, TP4 and TP8, each found as the last all-reduce record of the trace.
void check_last_allreduce(const std::string& root) {
    check(dw::ksob_may_defer(false, false) && dw::ksob_may_defer(false, true), "not the last: may defer");
    check(dw::ksob_may_defer(true, true), "the last on a staging copy: may defer");
    check(!dw::ksob_may_defer(true, false), "the last on the caller's bytes: waits for its own sends");
    banz::OpDispatchRecord nic{};
    nic.op_kind = banz::StepOpKind::ALLREDUCE_NIC;
    check(dw::ksob_returns_before_sent()(nic, 24u * 5120u), "a 24 row chunk is small enough to defer");
    dw::LastArCount count;
    count.note(true, true);
    count.note(false, false);
    count.note(false, true);
    check(count.early == 1u && count.early_staged == 1u && count.waited == 2u, "last all-reduce count per step");
    for (const uint32_t world : {1u, 2u, 4u, 8u}) {
        const std::string tag = "TP" + std::to_string(world) + " decode 6";
        Step              s;
        check(compile_step(root, 6u, 0u, 4096u, s, world), tag + " compiles");
        uint32_t want = UINT32_MAX;
        for (uint32_t i = 0u; i < s.trace.ops.size(); ++i) want = is_allreduce(s.trace.ops[i]) ? i : want;
        const dw::LastAllreduce last = dw::last_allreduce(s.trace);
        check(last.idx == want, tag + ": the last all-reduce record");
        const bool ffn = want != UINT32_MAX && s.trace.ops[want].op_name == "ffn_allreduce";
        check(last.ffn_layer == (ffn ? s.trace.ops[want].layer_idx : INT32_MIN), tag + ": its FFN layer");
        check(world > 1u || want == UINT32_MAX, tag + ": one card has no all-reduce");
        std::printf("%s: last all-reduce %s at %u, layer %d\n", tag.c_str(),
                    want == UINT32_MAX ? "none" : s.trace.ops[want].op_name.c_str(), want, last.ffn_layer);
    }
}

// What the rule may change: buffer offsets, live ends and the arena size. Names, kinds, sizes, first writers and every
// record's bindings (param, role, buffer, span) stay as today, so a launch differs only in its addresses.
std::string addresses_only(const act::ActivationPlan& a, const act::ActivationPlan& b) {
    if (a.buffers.size() != b.buffers.size() || a.records.size() != b.records.size()) return "plan sizes differ";
    for (size_t i = 0u; i < a.buffers.size(); ++i) {
        const act::PlannedBuffer& x = a.buffers[i];
        const act::PlannedBuffer& y = b.buffers[i];
        if (x.name != y.name || x.kind != y.kind || x.bytes != y.bytes || x.first != y.first || x.dtype != y.dtype) {
            return "buffer " + x.name + " differs beyond its offset";
        }
    }
    for (size_t r = 0u; r < a.records.size(); ++r) {
        const auto& pa = a.records[r].params;
        const auto& pb = b.records[r].params;
        if (pa.size() != pb.size()) return "record " + std::to_string(r) + " has other bindings";
        for (size_t k = 0u; k < pa.size(); ++k) {
            if (pa[k].param != pb[k].param || pa[k].role != pb[k].role || pa[k].buffer != pb[k].buffer ||
                pa[k].span != pb[k].span) {
                return "record " + std::to_string(r) + " param " + pa[k].param + " differs beyond its address";
            }
        }
    }
    return "";
}

size_t moved(const act::ActivationPlan& a, const act::ActivationPlan& b) {
    size_t n = 0u;
    for (size_t i = 0u; i < a.buffers.size() && i < b.buffers.size(); ++i) n += a.buffers[i].offset != b.buffers[i].offset;
    return n;
}

// The rule at TP1, TP2, TP4 and TP8 with kSob's fact: no in place bytes reused, only addresses change, every shared
// memory all-reduce held; one card has nothing to hold.
void check_worlds(const std::string& root) {
    for (const uint32_t world : {1u, 2u, 4u, 8u}) {
        const std::string tag = "TP" + std::to_string(world) + " decode 6";
        Step              s;
        check(compile_step(root, 6u, 0u, 4096u, s, world), tag + " compiles");
        mark_ksob(s);
        uint32_t nic = 0u, shm = 0u, held = 0u;
        for (const banz::OpDispatchRecord& op : s.trace.ops) {
            nic += op.op_kind == banz::StepOpKind::ALLREDUCE_NIC;
            shm += op.op_kind == banz::StepOpKind::ALLREDUCE_SHM;
            held += is_allreduce(op) && op.returns_before_sent;
            if (op.op_kind != banz::StepOpKind::ALLREDUCE_SHM) continue;
            check(op.returns_before_sent, tag + ": shared memory held");
        }
        act::ActivationPlan before, after;
        std::string         e1, e2;
        check(build(s, false, before, e1) && build(s, true, after, e2), tag + " plans build: " + e1 + e2);
        check(reuses(s, after).empty(), tag + ": no in place bytes reused with the rule");
        check(addresses_only(before, after).empty(), tag + ": only addresses change");
        if (world == 1u) check(same_offsets(before, after) && nic + shm == 0u, tag + ": nothing to hold");
        std::printf("%s: %u RoCE and %u shared memory all-reduces, %u held; arena %llu before, %llu after\n",
                    tag.c_str(), nic, shm, held, static_cast<unsigned long long>(before.arena_bytes),
                    static_cast<unsigned long long>(after.arena_bytes));
    }
}

// One bucket before and after the rule with kSob's fact; prefill (every all-reduce waits) keeps today's arena.
void print_arena(const std::string& root, uint32_t decode, uint32_t prefill, uint32_t ctx) {
    const std::string tag =
        (decode > 0u ? "decode " + std::to_string(decode) : "prefill " + std::to_string(prefill)) + " at " +
        std::to_string(ctx);
    Step s;
    if (!compile_step(root, decode, prefill, ctx, s)) {
        std::printf("arena %s: step does not compile, skipped\n", tag.c_str());
        return;
    }
    mark_ksob(s);
    act::ActivationPlan before, after;
    std::string         e1, e2;
    const bool          ok1 = build(s, false, before, e1), ok2 = build(s, true, after, e2);
    if (!ok1 || !ok2) {
        std::printf("arena %s: plan refused (%s), skipped\n", tag.c_str(), (ok1 ? e2 : e1).c_str());
        return;
    }
    check(after.arena_bytes >= before.arena_bytes, tag + ": the rule never shrinks the arena");
    check(reuses(s, after).empty(), tag + ": no in place bytes reused with the rule");
    const std::string why = addresses_only(before, after);
    check(why.empty(), tag + ": only addresses change: " + why);
    if (prefill > 0u) check(same_offsets(after, before), tag + ": waiting all-reduces, today's arena");
    std::printf("addresses %s: %zu of %zu buffers moved, nothing else changed\n", tag.c_str(), moved(before, after),
                after.buffers.size());
    std::printf("arena %s: %llu before, %llu after (+%llu bytes)\n", tag.c_str(),
                static_cast<unsigned long long>(before.arena_bytes), static_cast<unsigned long long>(after.arena_bytes),
                static_cast<unsigned long long>(after.arena_bytes - before.arena_bytes));
}

// Whether record `i` writes a byte of buffer `x`.
bool writes_over(const act::ActivationPlan& p, uint32_t i, const act::PlannedBuffer& x) {
    for (const act::ParamBinding& pb : p.records[i].params) {
        if (pb.role != act::Role::Out && pb.role != act::Role::InOut) continue;
        const act::PlannedBuffer& o = p.buffers[pb.buffer];
        if (o.offset < x.offset + x.bytes && x.offset < o.offset + o.bytes) return true;
    }
    return false;
}

// The split expert sum sends right after the routed sum's kernel and waits where the one piece form stood: from the
// send to that place no record writes a byte of the sum's buffer and no other all-reduce starts, and the record after
// it is the reader. So the sent bytes and the reader's inputs are those of the one piece form.
void check_split_window(const std::string& root, uint32_t rows) {
    const std::string tag = "decode " + std::to_string(rows) + " split window";
    Step              s;
    check(compile_step(root, rows, 0u, 4096u, s), tag + " compiles");
    mark_ksob(s);
    act::ActivationPlan p;
    std::string         err;
    check(build(s, true, p, err), tag + " plan builds: " + err);
    const auto& ops = s.trace.ops;
    uint32_t    sums = 0u, between = 0u;
    for (uint32_t k = 0u; k < ops.size(); ++k) {
        if (ops[k].op_name != "moe_combine") continue;
        uint32_t a = k + 1u;
        while (a < ops.size() && ops[a].op_name != "ffn_allreduce") ++a;
        check(a + 1u < ops.size() && ops[a].layer_idx == ops[k].layer_idx, tag + ": the layer's sum follows");
        if (a + 1u >= ops.size()) return;
        check(ops[a + 1u].op_name == "moe_combine_shared", tag + ": the reader is next");
        const act::PlannedBuffer& x = p.buffers[p.records[a].params.front().buffer];
        check(writes_over(p, k, x), tag + ": the send follows the buffer's writer");
        for (uint32_t i = k + 1u; i < a; ++i, ++between) {
            check(!is_allreduce(ops[i]), tag + ": no other all-reduce at " + ops[i].op_name);
            check(!writes_over(p, i, x), tag + ": " + ops[i].op_name + " writes over " + x.name);
        }
        ++sums;
    }
    check(sums > 0u && between > 0u, tag + ": sums with work beside them");
    std::printf("%s: %u sums, %u records beside them\n", tag.c_str(), sums, between);
}

void print_arenas(const std::string& root) {
    struct Bucket { uint32_t decode, prefill; };
    const Bucket buckets[] = {{6u, 0u}, {8u, 0u}, {24u, 0u}, {48u, 0u}, {96u, 0u}, {128u, 0u}, {0u, 2048u}};
    for (const uint32_t ctx : {163840u, 262144u}) {
        for (const Bucket& b : buckets) print_arena(root, b.decode, b.prefill, ctx);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : ".";
    check_cases(root);
    check_ksob_fact(root);
    check_last_allreduce(root);
    check_worlds(root);
    for (const uint32_t rows : {16u, 24u}) check_split_window(root, rows);
    print_arenas(root);
    std::printf("test_plan_hold_inplace: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
