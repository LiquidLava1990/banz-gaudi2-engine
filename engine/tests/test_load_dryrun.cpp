// Layout dry runs (banz/load/dry_run.hpp) on small reference tables made in memory: every tensor kind, both expert
// layouts, the refusals, and the coverage check catching a hole. No files.
#include "banz/load/dry_run.hpp"
#include "banz/load/plan_card.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace bl = banz::load;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// A reference entry as a pack cut over `ref_world` cards stores it (2 bytes an element).
bl::RefTensor ref(const std::string& name, const std::string& mode, int32_t axis, std::vector<int64_t> global, uint32_t ref_world = 4u,
                  int64_t expert = -1) {
    bl::RefTensor t;
    t.name   = name;
    t.mode   = mode;
    t.axis   = axis;
    t.global = global;
    t.expert = expert;
    std::vector<int64_t> entry = global;
    if (axis >= 0 && (mode == "shard" || mode == "fused3")) entry[static_cast<size_t>(axis)] /= ref_world;
    if (mode == "kv_rep_shard") entry[static_cast<size_t>(axis)] = global[static_cast<size_t>(axis)] / 2; // two KV groups
    t.unit = axis >= 0 ? static_cast<uint64_t>(entry[static_cast<size_t>(axis)]) : 0u;
    t.entry_numel = 1u;
    for (int64_t d : entry) t.entry_numel *= static_cast<uint64_t>(d);
    t.numel   = 1u;
    for (int64_t d : global) t.numel *= static_cast<uint64_t>(d);
    t.nbytes  = t.entry_numel * 2u;
    return t;
}

bl::LoadSpec spec_of(const std::string& id, std::vector<uint32_t> tp, const std::string& ep_mode, uint32_t experts) {
    bl::LoadSpec s;
    s.model_id     = id;
    s.supported_tp = tp;
    s.ep_mode      = ep_mode;
    s.experts      = experts;
    return s;
}

std::vector<bl::RefTensor> dense_table() {
    std::vector<bl::RefTensor> t = {
        ref("embed", "rep", -1, {100, 16}),     ref("lm_head", "shard", 0, {96, 16}), ref("q", "shard", 0, {64, 16}),
        ref("o", "shard", 1, {16, 64}),         ref("k", "kv_rep_shard", 0, {16, 16}),   ref("qkv", "fused3", 0, {48, 16}),
        ref("norm", "rep", -1, {16}),
    };
    for (int64_t e = 0; e < 8; ++e) t.push_back(ref("experts." + std::to_string(e) + ".gate", "shard", 1, {16, 32}, 4u, e));
    return t;
}

bl::Layout layout(const std::string& name) {
    bl::Layout l;
    std::string err;
    check(bl::parse_layout(name, l, &err), "layout " + name + " parses: " + err);
    return l;
}

uint64_t sum_of(const bl::DryRun& r) {
    uint64_t s = 0u;
    for (uint64_t b : r.card_bytes) s += b;
    return s;
}

void test_tensor_kinds() {
    const std::vector<bl::RefTensor> ref_t = dense_table();
    const bl::LoadSpec               spec  = spec_of("mini-qwen", {1, 2, 4}, "tp_sharded_experts", 8u);
    bl::DryRun                       r;
    std::string                      err;
    check(bl::dry_run(ref_t, spec, layout("TP2"), true, r, &err), "TP2 cuts: " + err);
    check(bl::check_coverage(ref_t, r, &err), "TP2 covers every tensor: " + err);
    check(r.held.size() == 2u && r.held[0].at("embed") == std::vector<int64_t>({100, 16}), "TP2 keeps the embedding whole on every card");
    check(r.held[1].at("lm_head") == std::vector<int64_t>({48, 16}), "TP2 halves the head");
    check(r.held[0].at("o") == std::vector<int64_t>({16, 32}), "TP2 cuts the output projection along axis 1");
    check(r.held[1].at("k") == std::vector<int64_t>({8, 16}), "TP2 gives one KV group to each card");
    check(r.held[0].at("experts.5.gate") == std::vector<int64_t>({16, 16}), "TP2 slices every expert");
    check(r.on_purpose == 2u, "two tensors are whole on every card on purpose: " + std::to_string(r.on_purpose));
    check(r.card_bytes[0] == r.card_bytes[1], "the two cards hold the same bytes");

    check(bl::dry_run(ref_t, spec, layout("TP4"), true, r, &err) && bl::check_coverage(ref_t, r, &err), "TP4 cuts and covers: " + err);
    check(r.held[3].at("k") == std::vector<int64_t>({8, 16}), "TP4 repeats each KV group on two cards");
    check(r.held[2].at("qkv") == std::vector<int64_t>({12, 16}), "TP4 cuts the fused tensor");

    check(bl::dry_run(ref_t, spec, layout("TP1"), true, r, &err) && bl::check_coverage(ref_t, r, &err), "TP1 cuts and covers: " + err);
    check(r.held[0].at("q") == std::vector<int64_t>({64, 16}) && r.held[0].at("k") == std::vector<int64_t>({16, 16}), "TP1 holds everything whole");
}

void test_expert_layouts() {
    const std::vector<bl::RefTensor> ref_t = dense_table();
    const bl::LoadSpec               spec  = spec_of("mini-qwen", {1, 2, 4}, "tp_sharded_experts", 8u);
    bl::DryRun                       r;
    std::string                      err;
    check(bl::dry_run(ref_t, spec, layout("EP4"), true, r, &err) && bl::check_coverage(ref_t, r, &err), "EP4 cuts and covers: " + err);
    check(r.held[1].count("experts.5.gate") == 1u && r.held[0].count("experts.5.gate") == 0u, "EP4 puts expert 5 on card 1");
    check(r.held[1].at("experts.5.gate") == std::vector<int64_t>({16, 32}), "EP4 holds the expert whole");
    check(r.held[2].at("q") == std::vector<int64_t>({16, 16}), "EP4 cuts the dense tensors like TP4");

    bl::LoadSpec fixed = spec_of("mini-ds", {4, 8}, "ep_local_experts", 8u);
    std::vector<bl::RefTensor> ds = dense_table();
    for (bl::RefTensor& t : ds) {
        if (t.expert >= 0) t = ref(t.name, "ep", 0, {16, 32}, 4u, t.expert);
    }
    check(bl::dry_run(ds, fixed, layout("TP8"), true, r, &err) && bl::check_coverage(ds, r, &err), "TP8 of an ep_local_experts model: " + err);
    check(r.held[7].count("experts.7.gate") == 1u, "TP8 puts expert 7 on card 7");
    check(bl::dry_run(ds, fixed, layout("EP4"), true, r, &err) && r.held[3].count("experts.7.gate") == 1u, "EP4 puts expert 7 on card 3: " + err);
    check(sum_of(r) > 0u, "the cards hold bytes");
    check(!bl::dry_run(ds, fixed, layout("TP2"), true, r, &err) && has(err, "TP2"), "an unsupported layout is named: " + err);
    check(!bl::dry_run(ref_t, spec, layout("TP8"), true, r, &err) && has(err, "TP8"), "Qwen-like TP8 is refused: " + err);
    check(bl::dry_run(ref_t, spec, layout("TP8"), false, r, &err) && bl::check_coverage(ref_t, r, &err), "the geometry alone allows TP8: " + err);
    check(r.held[7].at("experts.3.gate") == std::vector<int64_t>({16, 4}), "TP8 slices an expert eight ways");
}

void test_refusals() {
    std::vector<bl::RefTensor> ref_t = dense_table();
    const bl::LoadSpec         spec  = spec_of("mini-qwen", {1, 2, 4}, "tp_sharded_experts", 8u);
    bl::DryRun                 r;
    std::string                err;
    ref_t.push_back(ref("odd", "shard", 0, {6, 4}, 1u));
    check(!bl::dry_run(ref_t, spec, layout("TP4"), true, r, &err) && has(err, "odd") && has(err, "does not divide"), "an axis that does not divide is named: " + err);
    check(bl::dry_run(ref_t, spec, layout("TP2"), true, r, &err), "the same tensor cuts over two cards: " + err);

    const bl::LoadSpec six = spec_of("mini-ds", {4}, "ep_local_experts", 6u);
    check(!bl::dry_run(dense_table(), six, layout("TP4"), true, r, &err) && has(err, "6 routed experts"), "experts that do not divide are refused: " + err);

    std::vector<bl::RefTensor> whole = dense_table();
    whole.push_back(ref("experts.9.x", "ep", 0, {4, 4}, 4u, 9));
    bl::LoadSpec sliced = spec_of("mini", {2}, "tp_sharded_experts", 8u);
    check(!bl::dry_run(whole, sliced, layout("TP2"), true, r, &err) && has(err, "stored whole per expert"), "slicing a whole-expert reference is refused: " + err);

    std::vector<bl::RefTensor> mode = dense_table();
    mode.push_back(ref("weird", "shard", -1, {8, 8}));
    check(!bl::dry_run(mode, spec, layout("TP2"), true, r, &err) && has(err, "names no axis"), "a shard tensor without an axis is refused: " + err);
}

void test_coverage_catches_holes() {
    const std::vector<bl::RefTensor> ref_t = dense_table();
    const bl::LoadSpec               spec  = spec_of("mini-qwen", {1, 2, 4}, "tp_sharded_experts", 8u);
    bl::DryRun                       r;
    std::string                      err;
    check(bl::dry_run(ref_t, spec, layout("TP4"), true, r, &err), "TP4 cuts: " + err);
    bl::DryRun missing = r;
    missing.held[2].erase("lm_head");
    check(!bl::check_coverage(ref_t, missing, &err) && has(err, "lm_head") && has(err, "3 of 4"), "a missing slice is found: " + err);
    bl::DryRun short_slice = r;
    short_slice.held[1]["q"] = {8, 16};
    check(!bl::check_coverage(ref_t, short_slice, &err) && has(err, "add up to"), "slices that do not tile are found: " + err);
    bl::DryRun nowhere = r;
    for (auto& card : nowhere.held) card.erase("norm");
    check(!bl::check_coverage(ref_t, nowhere, &err) && has(err, "norm") && has(err, "no card"), "a tensor on no card is found: " + err);
    bl::DryRun partial = r;
    partial.held[0]["norm"] = {8};
    check(!bl::check_coverage(ref_t, partial, &err), "a replicated tensor that is not whole is found: " + err);
}

} // namespace

int main() {
    test_tensor_kinds();
    test_expert_layouts();
    test_refusals();
    test_coverage_catches_holes();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
