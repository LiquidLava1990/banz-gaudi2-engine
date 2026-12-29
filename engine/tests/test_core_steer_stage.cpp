// Steering inside the launch that ends a layer (engine/include/banz/core/steer/steer_stage.hpp) and the calls a step
// made of prepared chains makes on a card (steer_session.hpp send_rows, steer_stage, add_ops). No card. Checked: the
// steered launch is the plain one plus the direction, the gate row, the flags and the strength, with or without peer
// rows; what the stage kernel cannot carry is refused with the reason and leaves the launch alone; gates go up only
// when a row of the step is steered and only when they changed; a launch of its own waits on the one before it.
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/steer/steer_session.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

namespace st = banz::core::steer;
namespace cc = banz::core::chain;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

constexpr uint32_t kH = 256u, kLayers = 4u, kGroups = 96u;
constexpr uint64_t kTables = 0x1001600100000000ull, kStageText = 0x1001600200000000ull, kPlainText = 0x1001600300000000ull;

std::string rule(const char* id, const char* layers, const char* rest) {
    return std::string(R"({"id": ")") + id + R"(", "layers": ")" + layers + R"(", "vector": "d", "strength": 0.5, )" + rest + "}";
}

std::shared_ptr<const st::Plan> plan_of(const std::string& rules, uint32_t streams = 4u) {
    std::string v = "[1";
    for (uint32_t i = 1u; i < kH; ++i) v += ",0";
    v += "]";
    const std::string text = R"({"format": "banz-patch-1", "vectors": {"d": {"values": )" + v + R"(, "normalize": true}, "p": {"values": )" +
                             v + R"(}}, "dynamic_rules": [)" + rules + "]}";
    std::string err;
    std::shared_ptr<const st::Plan> p = st::Plan::from_text(text, "test", {kH, kLayers, streams, kGroups}, {}, &err);
    check(p != nullptr, "plan: reads " + err);
    return p;
}

struct Bench {
    std::map<uint64_t, std::vector<float>> puts;
    uint64_t                               put_count = 0u;
    st::Card                               card;
    std::string                            err;

    explicit Bench(const std::shared_ptr<const st::Plan>& plan, bool stage = true) {
        st::CardPort port;
        port.alloc = [](uint64_t, uint64_t& va, std::string*) { return (va = kTables, true); };
        port.put   = [this](uint64_t va, const void* p, uint64_t bytes, std::string*) {
            const float* f = static_cast<const float*>(p);
            puts[va].assign(f, f + bytes / 4u);
            return (++put_count, true);
        };
        check(card.open(plan, {st::kKernelName, 0x7000u, false, 0u}, 24u, port, &err), "card: opens " + err);
        if (stage) card.set_stage_kernel({st::kStageKernelName, kStageText, false, 77u});
        put_count = 0u;
    }
};

::ge::TpcLaunchParams plain_stage(uint32_t rows, bool peers) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kPlainText;
    p.code_hash          = 5u;
    p.small_vlm          = true;
    for (uint32_t i = 0u; i < st::kStageTensors + (peers ? 1u : 0u); ++i)
        p.tensors.push_back(cc::tpc_tensor_2d(0x1001600400000000ull + i * 0x100000ull, ::ge::kTpcDtBf16, kH, rows));
    p.srfs         = {0x5E720000u, 0x3727C5ACu, rows};
    p.grid_size[0] = rows;
    p.box_size[0]  = (rows + 23u) / 24u;
    return p;
}

bool same_tensor(const ::ge::BlockTpcTensor& a, const ::ge::BlockTpcTensor& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

bool same_launch(const ::ge::TpcLaunchParams& a, const ::ge::TpcLaunchParams& b) {
    bool ok = a.kernel_text_hbm_va == b.kernel_text_hbm_va && a.code_hash == b.code_hash && a.small_vlm == b.small_vlm &&
              a.srfs == b.srfs && a.tensors.size() == b.tensors.size();
    for (size_t i = 0; ok && i < a.tensors.size(); ++i) ok = same_tensor(a.tensors[i], b.tensors[i]);
    return ok;
}

void test_launch() {
    const auto plan = plan_of(rule("a", "1", R"("op": "project_out", "preserve_norm": true)") + "," + rule("b", "3", R"("op": "add")"));
    Bench      b(plan);
    const st::Rule& r = plan->rules(3u).front();
    size_t good = 0u, all = 0u;
    for (const bool peers : {false, true}) {
        for (const uint32_t rows : {6u, 8u, 12u, 16u, 24u, 48u, 64u, 72u, 96u}) {
            const ::ge::TpcLaunchParams was = plain_stage(rows, peers);
            ::ge::TpcLaunchParams       now = was;
            ++all;
            bool ok = b.card.steer_stage(3u, rows, now, &b.err) && now.tensors.size() == 13u && now.srfs.size() == 5u;
            for (size_t i = 0; ok && i < was.tensors.size(); ++i) ok = same_tensor(was.tensors[i], now.tensors[i]);
            ok = ok && now.kernel_text_hbm_va == kStageText && now.code_hash == 77u && !now.small_vlm &&
                 cc::tpc_tensor_va(now.tensors[11]) == kTables + uint64_t(r.vec_row) * kH * 2u &&
                 now.tensors[11].dim_0_size == kH && now.tensors[12].dim_0_size == rows &&
                 now.srfs[0] == was.srfs[0] && now.srfs[2] == rows && now.srfs[3] == r.k.flags &&
                 now.srfs[4] == st::f32_bits(0.5f) && now.grid_size[0] == rows && now.box_size[0] == was.box_size[0];
            good += ok ? 1u : 0u;
        }
    }
    check(good == all, "stage: plain launch plus direction, gates, flags, strength, 6 to 96 rows, with and without peers " + b.err);
    ::ge::TpcLaunchParams p1 = plain_stage(6u, false), p3 = p1, p0 = p1;
    check(b.card.steer_stage(1u, 6u, p1, &b.err) && b.card.steer_stage(3u, 6u, p3, &b.err) &&
              cc::tpc_tensor_va(p3.tensors[12]) - cc::tpc_tensor_va(p1.tensors[12]) == uint64_t(kGroups) * 4u && p1.srfs[3] == st::kFlagPreserveNorm && p3.srfs[3] == st::kFlagAdd,
          "stage: each layer reads its own rule's gate row and flags");
    check(b.card.steer_stage(0u, 6u, p0, &b.err) && same_launch(p0, plain_stage(6u, false)), "stage: a layer without a rule keeps its launch");
}

void refused(const st::Card& card, uint32_t rows, ::ge::TpcLaunchParams p, const char* part, const std::string& what) {
    const ::ge::TpcLaunchParams was = p;
    std::string why;
    const bool no = !card.steer_stage(1u, rows, p, &why);
    check(no && why.find(part) != std::string::npos && same_launch(p, was), what + ": " + why);
}

void test_refusals() {
    const std::string add = rule("a", "1", R"("op": "add")");
    const Bench ok(plan_of(add)), none(plan_of(add), false), two(plan_of(add + "," + rule("b", "1", R"("op": "add")")));
    const Bench ramp(plan_of(rule("a", "1", R"("op": "add", "when": {"probe": "p", "gt": 0.5})")));
    const Bench one_stream(plan_of(add, 1u));
    refused(none.card, 6u, plain_stage(6u, false), st::kStageKernelName, "refused: no steered stage kernel");
    refused(two.card, 6u, plain_stage(6u, false), "2 rules", "refused: two rules on a layer");
    refused(ramp.card, 6u, plain_stage(6u, false), "probe", "refused: a probe");
    refused(one_stream.card, 6u, plain_stage(6u, false), "streams", "refused: one stream a token");
    refused(ok.card, kGroups + 1u, plain_stage(6u, false), "row groups", "refused: more rows than the gate table");
    ::ge::TpcLaunchParams other = plain_stage(6u, false);
    other.srfs.push_back(0u);
    refused(ok.card, 6u, other, "stage launch", "refused: a launch that is not the stage");
}

void test_rows() {
    Bench b(plan_of(rule("a", "1,3", R"("op": "add")")));
    st::Chats chats(4u);
    chats.set(1u, false);
    bool any = true;
    check(b.card.send_rows({1, 1, -1}, chats, any, &b.err) && !any && b.put_count == 0u, "rows: none steered sends nothing");
    // A chat with a decode row and two draft rows under check, a chat that is off, padding.
    check(b.card.send_rows({0, 0, 0, 1, -1}, chats, any, &b.err) && any && b.put_count == 2u, "rows: a steered row sends each rule's gates");
    size_t seen = 0u;
    for (const auto& [va, f] : b.puts) seen += f == std::vector<float>{1.0f, 1.0f, 1.0f, 0.0f, 0.0f} ? 1u : 0u;
    check(seen == 2u, "rows: decode and draft rows alike 1, the off chat and padding 0");
    check(b.card.send_rows({0, 0, 0, 1, -1}, chats, any, &b.err) && any && b.put_count == 2u, "rows: the same rows send nothing");
    check(b.card.send_rows({1, -1}, chats, any, &b.err) && !any && b.put_count == 2u, "rows: a plain step in between sends nothing");
    check(b.card.send_rows({0, 0, 0, 1, -1}, chats, any, &b.err) && any && b.put_count == 2u, "rows: and the steered step after it finds its gates");
    chats.set(1u, true);
    check(b.card.send_rows({0, 0, 0, 1, -1}, chats, any, &b.err) && b.put_count == 4u, "rows: a chat switched on sends its gates");
    const st::Card off;
    check(!off.steers(1u) && !off.on(), "off: a card without a plan steers no layer");
    st::Card none;
    check(none.send_rows({0, 1}, chats, any, &b.err) && !any, "off: no row is steered");
}

void test_ops() {
    const Bench b(plan_of(rule("a", "1", R"("op": "add")")));
    std::vector<::ge::ChainOpSpec> ops;
    uint8_t     last = ::ge::kScalGroupTpc;
    std::string err;
    check(b.card.add_ops(0u, {0x900000u, 6u}, ops, last, &err) && ops.empty(), "ops: a layer without a rule adds none");
    check(b.card.add_ops(1u, {0x900000u, 6u}, ops, last, &err) && ops.size() == 1u && last == ::ge::kScalGroupTpc &&
              ops[0].wait_before == ::ge::ChainBarrierMode::kWaitTpc && ops[0].signal_after &&
              cc::tpc_tensor_va(ops[0].tpc.tensors[0]) == 0x900000u && ops[0].tpc.grid_size[0] == 24u,
          "ops: one launch over 6 rows of 4 streams, waiting on the scatter " + err);
    check(!b.card.add_ops(1u, {0u, 6u}, ops, last, &err), "ops: rows without an address fail");
}

}  // namespace

int main() {
    test_launch();
    test_refusals();
    test_rows();
    test_ops();
    std::printf("pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
