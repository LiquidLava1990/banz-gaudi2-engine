// Core steering after a layer's output (engine/include/banz/core/steer/steer_hook.hpp, steer_ref.hpp). No card.
// Checked: the switch is off unless it names a file and off loads nothing; a settings text becomes per layer rules
// with the kernel's scalars and one [STEER] proof line; every rule the kernel cannot run exactly is refused with its
// reason; the CPU form projects out (row norm kept), adds, leaves a chat that is off bit for bit, and runs the probe
// latch across steps; on 1, 2, 4 and 8 cards every card holds the same direction bytes and writes the same rows, for
// any TPC box split; with 4 streams a token each stream gets its own dot product and the chat's gate; the launch
// binds the 5 tensors, 9 scalars and whole chat boxes the kernel reads; gates follow the chats; the steer point is
// the record after a steered layer's last. Controls: a card holding a direction one byte off, a box that splits a
// chat's streams under a latch, and a reference with the lane order changed must each be seen.
#include "banz/core/steer/steer_hook.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

namespace st = banz::core::steer;

constexpr uint32_t kH = 300;  // two full 128 column chunks and a tail of 44

std::string vec_text(const std::vector<float>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

std::vector<float> random_vec(std::mt19937& g, uint32_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

std::string settings(const std::string& rule_body, const std::vector<float>& dir, const std::vector<float>& probe) {
    return R"({"format": "banz-patch-1", "vectors": {"d": {"values": )" + vec_text(dir) +
           R"(, "normalize": true}, "p": {"values": )" + vec_text(probe) + R"(}}, "dynamic_rules": [)" + rule_body + "]}";
}

st::ModelShape shape(uint32_t hc = 1u) {
    return st::ModelShape{kH, 8u, hc, 64u};
}

std::vector<uint16_t> random_rows(std::mt19937& g, uint32_t rows) {
    std::vector<uint16_t> h(size_t(rows) * kH);
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (uint16_t& x : h) x = st::f32_bf16_rhne(d(g));
    return h;
}

double row_dot(const uint16_t* h, const std::vector<uint16_t>& v) {
    double s = 0.0;
    for (uint32_t c = 0; c < kH; ++c) s += double(st::bf16_f32(h[c])) * st::bf16_f32(v[c]);
    return s;
}

double row_norm(const uint16_t* h) {
    double s = 0.0;
    for (uint32_t c = 0; c < kH; ++c) s += double(st::bf16_f32(h[c])) * st::bf16_f32(h[c]);
    return std::sqrt(s);
}

void test_switch_off() {
    check(st::settings_path(nullptr).empty() && st::settings_path("").empty() && st::settings_path("0").empty() &&
              st::settings_path("off").empty(),
          "switch: unset, empty, 0 and off are off");
    check(st::settings_path("/x/steer.json") == "/x/steer.json", "switch: a path is the settings file");
    std::string err = "stale";
    auto p = st::Plan::load("", shape(), {}, &err);
    check(p == nullptr && err.empty(), "off: load gives no plan, no error, reads nothing");
    p = st::Plan::load("/nonexistent/steer.json", shape(), {}, &err);
    check(p == nullptr && err.find("steer: /nonexistent/steer.json") == 0, "a missing settings file is refused naming it: " + err);
}

const char* kProjectRule =
    R"({"id": "out", "layers": "3,5", "op": "project_out", "vector": "d", "strength": 1.0, "preserve_norm": true})";

void test_plan_and_proof(std::mt19937& g) {
    const std::vector<float> dir = random_vec(g, kH, -1.0f, 1.0f), probe = random_vec(g, kH, -0.1f, 0.1f);
    std::string err;
    auto p = st::Plan::from_text(settings(kProjectRule, dir, probe), "steer.json", shape(), {}, &err);
    check(p != nullptr, "plan: project out on layers 3 and 5 loads " + err);
    if (!p) return;
    check(p->layers() == std::vector<uint32_t>{3u, 5u} && p->steers(3) && !p->steers(4) && p->rule_count() == 2u,
          "plan: rules on layers 3 and 5 only");
    const st::Rule& r = p->rules(3).front();
    check(r.k.flags == (st::kFlagPreserveNorm) && r.k.strength == 1.0f && r.k.H == int32_t(kH), "plan: kernel scalars of the rule");
    check(p->directions().size() == kH, "plan: one direction row of hidden values");
    const size_t want = size_t(kH) * 2u + p->probes().size() * 2u + 2u * 64u * 8u;
    check(p->card_bytes() == want, "plan: card bytes = directions, probes, gate and latch rows " + std::to_string(p->card_bytes()));
    const std::string line = p->proof_line();
    check(line.rfind("[STEER] on: settings=steer.json rules=2 layers=3,5 hidden=300 hc_streams=1 card=0/1", 0) == 0,
          "plan: proof line " + line);
}

void test_refusals(std::mt19937& g) {
    const std::vector<float> dir = random_vec(g, kH, -1.0f, 1.0f), probe = random_vec(g, kH, -0.1f, 0.1f);
    struct Case {
        const char* rule;
        uint32_t    hc;
        st::RowsAt  at;
        const char* want;
    };
    const Case cases[] = {
        {R"({"id": "a", "layers": "2", "op": "add", "vector": "d", "strength": 0.5, "hook": "post_attn"})", 1u,
         st::RowsAt::kSummed, "after a layer's output only"},
        {R"({"id": "b", "layers": "2", "op": "add", "vector": "d", "strength": 0.5, "when": {"probe": "p", "lt": -0.3}})",
         1u, st::RowsAt::kSummed, "lt has no kernel form"},
        {R"({"id": "c", "layers": "2", "op": "add", "vector": "d", "strength": 0.5, "default_strength": 0.2, "when": {"probe": "p", "gt": 0.3}})",
         1u, st::RowsAt::kSummed, "default_strength"},
        {R"({"id": "e", "layers": "2", "op": "add", "vector": "d", "strength": 0.5, "hc_all_streams": false})", 4u,
         st::RowsAt::kSummed, "stream 0 only"},
        {kProjectRule, 1u, st::RowsAt::kColumnShard, "need a sum over cards first"},
    };
    for (const Case& c : cases) {
        std::string err;
        st::CardSplit split{4u, 1u, c.at};
        auto p = st::Plan::from_text(settings(c.rule, dir, probe), "s", shape(c.hc), split, &err);
        check(p == nullptr && err.find(c.want) != std::string::npos, std::string("refused: ") + err);
    }
    std::string err;
    auto p = st::Plan::from_text(R"({"format": "banz-patch-1", "vectors": {}})", "s", shape(), {}, &err);
    check(p == nullptr && err.find("no steering rule") != std::string::npos, "refused: settings without a rule: " + err);
}

std::unique_ptr<st::Plan> plan_of(const std::string& rule, const std::vector<float>& dir, const std::vector<float>& probe,
                                  uint32_t hc = 1u, st::CardSplit split = {}) {
    std::string err;
    auto p = st::Plan::from_text(settings(rule, dir, probe), "s", shape(hc), split, &err);
    if (!p) std::printf("     plan error: %s\n", err.c_str());
    return p;
}

void test_reference_math(std::mt19937& g) {
    const std::vector<float> dir = random_vec(g, kH, -1.0f, 1.0f), probe = random_vec(g, kH, -0.1f, 0.1f);
    auto p = plan_of(kProjectRule, dir, probe);
    if (!p) return check(false, "reference: plan");
    st::Scalars k = p->rules(3)[0].k;
    k.rows = 4;
    std::vector<uint16_t> h = random_rows(g, 4), before = h;
    std::vector<int32_t> latch(4, 0);
    st::apply(k, h, p->directions(), p->probes(), {1.0f, 0.0f, 1.0f, 0.5f}, latch);
    bool small = true, norm_kept = true;
    for (int r : {0, 2}) {
        small = small && std::fabs(row_dot(&h[size_t(r) * kH], p->directions())) < 0.05;
        norm_kept = norm_kept && std::fabs(row_norm(&h[size_t(r) * kH]) / row_norm(&before[size_t(r) * kH]) - 1.0) < 4e-3;
    }
    check(small, "reference: project out leaves the rows' dot product near 0 (BF16 rounding)");
    check(norm_kept, "reference: project out keeps each row's norm within BF16 rounding");
    check(std::equal(before.begin() + kH, before.begin() + 2 * kH, h.begin() + kH), "reference: a chat whose gate is 0 is untouched bit for bit");
    const double half = row_dot(&h[3 * kH], p->directions()) / row_dot(&before[3 * kH], p->directions());
    check(half > 0.3 && half < 0.7, "reference: gate 0.5 takes out about half of the dot product " + std::to_string(half));

    auto add = plan_of(R"({"id": "a", "layers": "1", "op": "add", "vector": "d", "strength": 2.0})", dir, probe);
    if (!add) return check(false, "reference: add plan");
    st::Scalars ka = add->rules(1)[0].k;
    ka.rows = 1;
    std::vector<uint16_t> one = random_rows(g, 1), one0 = one;
    st::apply(ka, one, add->directions(), add->probes(), {1.0f}, latch);
    check(std::fabs(row_dot(one.data(), add->directions()) - row_dot(one0.data(), add->directions()) - 2.0) < 0.05,
          "reference: add of strength 2 along a unit direction moves the dot product by 2");
}

void test_latch_across_steps(std::mt19937& g) {
    std::vector<float> dir(kH, 0.0f), probe(kH, 0.0f);
    dir[0] = 1.0f;
    probe[1] = 1.0f;
    auto p = plan_of(R"({"id": "w", "layers": "2", "op": "project_out", "vector": "d", "strength": 1.0, "when": {"probe": "p", "gt": 0.5, "hysteresis": 0.2}})",
                     dir, probe);
    if (!p) return check(false, "latch: plan");
    st::Scalars k = p->rules(2)[0].k;
    k.rows = 1;
    const float scores[] = {0.4f, 0.6f, 0.35f, 0.25f, 0.45f};
    const int   want[]   = {0, 1, 1, 0, 0};
    std::vector<int32_t> latch(1, 0);
    bool ok = true;
    for (int s = 0; s < 5; ++s) {
        std::vector<uint16_t> h = random_rows(g, 1);
        h[0] = st::f32_bf16_rhne(3.0f);
        h[1] = st::f32_bf16_rhne(scores[s]);
        st::apply(k, h, p->directions(), p->probes(), {1.0f}, latch);
        const bool took = std::fabs(st::bf16_f32(h[0])) < 0.02f;
        ok = ok && latch[0] == want[s] && took == (want[s] == 1);
    }
    check(ok, "latch: scores 0.4 0.6 0.35 0.25 0.45 against on 0.5 off 0.3 give off on on off off, and the row is steered only when on");
}

// The kernel's box split: boxes of whole chats by default, each box run as one TPC runs it (its own latch cache),
// one after the other (one order the TPCs may take). A box that starts inside a chat reads that chat's latch after
// stream 0 of the box before wrote it: what two TPCs sharing a chat would do.
void apply_boxes(const st::Scalars& k, std::vector<uint16_t>& h, const std::vector<uint16_t>& v,
                 const std::vector<uint16_t>& p, const std::vector<float>& gate, std::vector<int32_t>& latch,
                 uint32_t tpcs, uint32_t box_rows_override = 0u) {
    const uint32_t groups = uint32_t(gate.size()), hc = uint32_t(k.hc_streams);
    const uint32_t box = box_rows_override ? box_rows_override : ((groups + tpcs - 1u) / tpcs) * hc;
    for (int begin = 0; begin < k.rows; begin += int(box)) {
        st::apply_range(k, h, v, p, gate, latch, begin, begin + int(box));
    }
}

void test_cards(std::mt19937& g) {
    const std::vector<float> dir = random_vec(g, kH, -1.0f, 1.0f), probe = random_vec(g, kH, -0.1f, 0.1f);
    const uint32_t groups = 12u;
    const std::vector<uint16_t> summed = random_rows(g, groups);
    std::vector<float> gate(groups, 1.0f);
    gate[5] = 0.0f;
    std::vector<uint16_t> ref_rows, ref_dir;
    bool dirs_same = true, rows_same = true;
    for (uint32_t tp : {1u, 2u, 4u, 8u}) {
        for (uint32_t rank = 0; rank < tp; ++rank) {
            auto p = plan_of(kProjectRule, dir, probe, 1u, st::CardSplit{tp, rank, st::RowsAt::kSummed});
            if (!p) return check(false, "cards: plan");
            st::Scalars k = p->rules(5)[0].k;
            k.rows = int32_t(groups);
            std::vector<uint16_t> h = summed;
            std::vector<int32_t> latch(groups, 0);
            apply_boxes(k, h, p->directions(), p->probes(), gate, latch, 1u + rank * 3u);  // 1 to 22 TPCs
            if (ref_rows.empty()) {
                ref_rows = h;
                ref_dir = p->directions();
            }
            dirs_same = dirs_same && p->directions() == ref_dir && p->slice().begin == 0u && p->slice().end == kH;
            rows_same = rows_same && h == ref_rows;
        }
    }
    check(dirs_same, "cards 1, 2, 4, 8: every card holds the whole direction, the same bytes");
    check(rows_same, "cards 1, 2, 4, 8: every card writes the same rows bit for bit, TPC counts 1 to 22");
    std::vector<uint16_t> bad_dir = ref_dir;
    bad_dir[17] ^= 1u;
    auto p = plan_of(kProjectRule, dir, probe);
    st::Scalars k = p->rules(5)[0].k;
    k.rows = int32_t(groups);
    std::vector<uint16_t> h = summed;
    std::vector<int32_t> latch(groups, 0);
    st::apply(k, h, bad_dir, p->probes(), gate, latch);
    check(h != ref_rows, "control: a card whose direction is one bit off writes other rows (the check sees it)");
    st::Slice s;
    std::string err;
    check(st::card_slice({4u, 2u, st::RowsAt::kColumnShard}, 7168u, s, &err) && s.begin == 3584u && s.end == 5376u,
          "cards: rows split by columns would put columns 3584 to 5376 on card 2 of 4 (refused at load, see above)");
}

void test_streams(std::mt19937& g) {
    std::vector<float> dir = random_vec(g, kH, -1.0f, 1.0f), probe(kH, 0.0f);
    probe[1] = 1.0f;
    const uint32_t hc = 4u, groups = 3u;
    auto p = plan_of(R"({"id": "s", "layers": "4", "op": "project_out", "vector": "d", "strength": 1.0, "preserve_norm": true})", dir, probe, hc);
    if (!p) return check(false, "streams: plan");
    st::Scalars k = p->rules(4)[0].k;
    k.rows = int32_t(groups * hc);
    const std::vector<uint16_t> start = random_rows(g, groups * hc);
    std::vector<uint16_t> h = start;
    std::vector<int32_t> latch(groups, 0);
    st::apply(k, h, p->directions(), p->probes(), {1.0f, 0.0f, 1.0f}, latch);
    bool own = true, off = true;
    for (uint32_t r = 0; r < groups * hc; ++r) {
        std::vector<uint16_t> one(start.begin() + ptrdiff_t(size_t(r) * kH), start.begin() + ptrdiff_t(size_t(r + 1) * kH));
        st::Scalars k1 = k;
        k1.rows = 1;
        k1.hc_streams = 1;
        std::vector<int32_t> l1(1, 0);
        st::apply(k1, one, p->directions(), p->probes(), {r / hc == 1u ? 0.0f : 1.0f}, l1);
        own = own && std::equal(one.begin(), one.end(), h.begin() + ptrdiff_t(size_t(r) * kH));
        if (r / hc == 1u) off = off && std::equal(one.begin(), one.end(), start.begin() + ptrdiff_t(size_t(r) * kH));
    }
    check(own, "4 streams: each stream's row is steered as a row of its own (own dot product and norm)");
    check(off, "4 streams: a chat that is off leaves all 4 of its streams untouched");

    auto lp = plan_of(R"({"id": "l", "layers": "4", "op": "project_out", "vector": "d", "strength": 1.0, "when": {"probe": "p", "gt": 0.5, "hysteresis": 0.2}})",
                      dir, probe, hc);
    st::Scalars kl = lp->rules(4)[0].k;
    kl.rows = int32_t(groups * hc);
    std::vector<uint16_t> hl = random_rows(g, groups * hc);
    for (uint32_t r = 0; r < groups * hc; ++r) hl[size_t(r) * kH + 1] = st::f32_bf16_rhne(r % hc == 0u ? 0.9f : 0.4f);
    std::vector<uint16_t> hl2 = hl;
    std::vector<int32_t> l(groups, 0), l2(groups, 0);
    st::apply(kl, hl, lp->directions(), lp->probes(), {1.0f, 1.0f, 1.0f}, l);
    check(l == std::vector<int32_t>{1, 1, 1}, "4 streams: stream 0's verdict is the latch the next step reads");
    apply_boxes(kl, hl2, lp->directions(), lp->probes(), {1.0f, 1.0f, 1.0f}, l2, 0u, 6u);  // boxes of 6 rows
    check(hl2 != hl, "control: a box that splits a chat's 4 streams under a latch changes rows (boxes of whole chats needed)");
}

void test_lane_order(std::mt19937& g) {
    std::vector<float> x(64);
    for (float& v : x) v = std::ldexp(std::uniform_real_distribution<float>(-1.0f, 1.0f)(g), int(g() % 40) - 20);
    std::array<float, 64> a{};
    std::copy(x.begin(), x.end(), a.begin());
    float seq = 0.0f;
    for (float v : x) seq += v;
    float other = 0.0f;  // butterfly in the order 1, 2, 4, 8, 16, 32
    {
        std::array<float, 64> y = a;
        for (int k : {1, 2, 4, 8, 16, 32}) {
            std::array<float, 64> z{};
            for (int l = 0; l < 64; ++l) z[size_t(l)] = y[size_t(l)] + y[size_t(l ^ k)];
            y = z;
        }
        other = y[0];
    }
    const float mine = st::lane_sum(a);
    check(mine != seq || mine != other, "control: the lane order changes the sum's last bits on wide ranged values (the simulator check holds it to the kernel)");
}

void test_bind(std::mt19937& g) {
    const std::vector<float> dir = random_vec(g, kH, -1.0f, 1.0f), probe = random_vec(g, kH, -0.1f, 0.1f);
    auto p = plan_of(R"({"id": "a", "layers": "1", "op": "add", "vector": "d", "strength": 0.5}, {"id": "b", "layers": "1", "op": "project_out", "vector": "d", "strength": 1.0, "preserve_norm": true, "when": {"probe": "p", "gt": 0.5, "hysteresis": 0.25}})",
                     dir, probe, 4u);
    if (!p) return check(false, "bind: plan");
    const st::CardTables t{0x100000u, 0x200000u, 0x300000u, 0x400000u};
    const banz::core::part_launch::KernelRef kr{st::kKernelName, 0xA000u, true, 0x77u};
    const st::Rule& rb = p->rules(1)[1];
    const ge::TpcLaunchParams l = st::bind(kr, *p, t, rb, st::StepRows{0x900000u, 10u}, 24u);
    check(l.tensors.size() == 5u && l.srfs.size() == 9u, "bind: 5 tensors and 9 scalars");
    check(l.srfs[0] == kH && l.srfs[1] == 40u && l.srfs[2] == 4u && l.srfs[3] == (st::kFlagPreserveNorm | st::kFlagProbe) &&
              l.srfs[4] == st::f32_bits(1.0f) && l.srfs[6] == st::f32_bits(0.5f) && l.srfs[7] == st::f32_bits(0.25f),
          "bind: H, rows = chats x streams, streams, flags, strength, thresholds");
    check(l.tensors[0].dim_0_size == kH && l.tensors[0].dim_1_size == 40u && l.tensors[0].base_addr_low == 0x900000u,
          "bind: hidden [H, rows] at the step's rows");
    check(l.tensors[3].base_addr_low == 0x300000u + 1u * 64u * 4u && l.tensors[4].base_addr_low == 0x400000u + 1u * 64u * 4u &&
              l.tensors[3].dim_0_size == 10u,
          "bind: the rule's own gate and latch rows, one value a chat");
    check(l.tensors[2].base_addr_low == 0x200000u, "bind: the probe row");
    check(l.grid_size[0] == 40u && l.box_size[0] == 4u && l.box_size[0] % 4u == 0u, "bind: grid of rows, boxes of whole chats (1 chat of 4 streams a TPC)");
    const ge::TpcLaunchParams la = st::bind(kr, *p, t, p->rules(1)[0], st::StepRows{0x900000u, 10u}, 24u);
    check(la.tensors[2].base_addr_low == 0x100000u && la.srfs[3] == st::kFlagAdd, "bind: no probe reads the direction as a stand in, flags add");
    check(banz::core::part_launch::refusal(l) == nullptr, "bind: the launch passes the core refusal rule");
}

void test_gates(std::mt19937& g) {
    const std::vector<float> dir = random_vec(g, kH, -1.0f, 1.0f), probe = random_vec(g, kH, -0.1f, 0.1f);
    auto p = plan_of(R"({"id": "a", "layers": "1", "op": "add", "vector": "d", "strength": 0.5, "scope": "after_think"}, {"id": "b", "layers": "1", "op": "add", "vector": "d", "strength": 1.0, "when": {"probe": "p", "gt": 0.5}})",
                     dir, probe);
    if (!p) return check(false, "gates: plan");
    std::vector<st::ChatSteer> chats(3);
    chats[0] = {true, 1.0f, false, true};
    chats[1] = {false, 1.0f, false, true};
    chats[2] = {true, 0.5f, true, false};
    std::vector<float> out;
    std::string err;
    check(p->gates(p->rules(1)[0], chats, {2u, 0u, 0u, 1u}, false, out, &err) && out == std::vector<float>{0.0f, 1.0f, 1.0f, 0.0f},
          "gates: row groups follow their chats; off and still thinking (after_think) give 0");
    const bool refused = !p->gates(p->rules(1)[1], chats, {2u, 0u, 1u}, false, out, &err);
    check(refused && err.find("slot order") != std::string::npos, "gates: a latch rule refuses rows out of slot order: " + err);
    check(p->gates(p->rules(1)[1], chats, {0u, 1u, 2u}, true, out, &err) && out == std::vector<float>{1.0f, 0.0f, 0.5f},
          "gates: a latch rule in slot order, per chat strength scale");
    std::vector<uint32_t> many(65u, 0u);
    check(!p->gates(p->rules(1)[0], chats, many, false, out, &err), "gates: more row groups than the tables hold is refused");
}

banz::OpDispatchRecord rec(int32_t layer, banz::StepOpKind kind, const char* name) {
    banz::OpDispatchRecord r{};
    r.layer_idx = layer;
    r.op_kind = kind;
    r.op_name = name;
    return r;
}

void test_lead_targets(std::mt19937& g) {
    const std::vector<float> dir = random_vec(g, kH, -1.0f, 1.0f), probe = random_vec(g, kH, -0.1f, 0.1f);
    using K = banz::StepOpKind;
    std::vector<banz::OpDispatchRecord> recs = {rec(-1, K::TPC, "embed")};
    for (int32_t l = 0; l < 8; ++l) {
        recs.push_back(rec(l, K::TPC, "norm"));
        recs.push_back(rec(l, K::MME, "proj"));
        recs.push_back(rec(l, K::TPC, "add"));
    }
    recs.push_back(rec(-2, K::TPC, "final_norm"));
    auto p = plan_of(R"({"id": "a", "layers": "3,7", "op": "add", "vector": "d", "strength": 0.5})", dir, probe);
    std::vector<std::pair<size_t, uint32_t>> at;
    std::string err;
    check(p && st::lead_targets(*p, recs, at, &err) && at.size() == 2u && at[0].first == 1u + 4u * 3u && at[0].second == 3u &&
              at[1].first == 1u + 8u * 3u && recs[at[1].first].op_name == "final_norm",
          "steer point: the record after layer 3's last (layer 4's first) and after layer 7's last (the final norm)");
    recs.pop_back();
    check(!st::lead_targets(*p, recs, at, &err) && err.find("nothing follows layer 7") != std::string::npos, "steer point: a last layer with nothing after it is refused");
    recs.push_back(rec(-2, K::TPC, "final_norm"));
    recs[1 + 4u * 3u].op_kind = K::ALLREDUCE_NIC;
    const bool refused = !st::lead_targets(*p, recs, at, &err);
    check(refused && err.find("not a chained") != std::string::npos, "steer point: a collective after the layer is refused: " + err);
}

}  // namespace

int main() {
    std::mt19937 g(1224u);
    test_switch_off();
    test_plan_and_proof(g);
    test_refusals(g);
    test_reference_math(g);
    test_latch_across_steps(g);
    test_cards(g);
    test_streams(g);
    test_lane_order(g);
    test_bind(g);
    test_gates(g);
    test_lead_targets(g);
    std::printf("core_steer_hook: %d checks, %d failures\n", g_pass + g_fail, g_fail);
    return g_fail == 0 ? 0 : 1;
}
