// Skeletons of prompt attention on one test card: what a METHOD costs before anything of it is in an engine. The launches
// are real (kernels, matrix shapes, waits, banks) and so are the key lists, recorded from a prompt; keys, queries and the
// ring hold random numbers. No model, no chats, no speed claim for a server.
//   A piece is played as its layers run: per key group the layers that share the group's stored keys, one after another.
//   control   a block of 128 rows a launch, softmax of the recorded release: its pace is known from recordings
//   today     the same with today's dealt softmax
//   once      stored keys gathered once a key group, blocks of 128
//   bundles   the same with small blocks: 8 x 16 rows a launch
//   sorted    the same with the rows in an order in which a block's rows share many keys (row_order.hpp). The rows are put in
//             order once a key group: two moves of 32 MiB stand in for the move of the hidden rows
//   piece     sorted 8 x 16, but in one order for the whole piece, made from the first key group's list
// Every form's result is held against today's, row by row and head by head.
//   banz_core_method_bench --dry --lists DIR [--depth KEYS]
//   banz_core_method_bench --jobs KEYS --lists DIR --form NAME    the first key group's gather and one layer, as a job list
//   banz_core_method_bench --module 4..7 --lists DIR --elf DIR [--runs 21] [--seconds 150]
// Exit: 0 done, 1 setup, 2 usage or refusal, 3 stuck launch, 5 a result away from today's, 6 time was up.
#include "banz_core_method_jobs.hpp"
#include "banz_row_reads_play.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

using namespace banz::row_reads;

constexpr const char* kGather = "banz_dsv4_kv_gather_bf16", *kMerge = "banz_mme_prefill_flash_sink_v16_bf16";
constexpr const char* kQuad = "banz_mme_dsa_softmax_quad_bf16", *kDealt = "banz_mme_dsa_softmax_deal_vmask_bf16";

const Form kForms[] = {
    {"today", {128u, 1u, false}, false, true},  // first: the others are held against it
    {"control", {128u, 1u, false}, false, false},
    {"once 1x128", {128u, 1u, true}, true, true},
    {"once 8x16", {16u, 8u, true}, true, true},
    {"sorted 4x32", {32u, 4u, true}, true, true, Order::kGroup},
    {"sorted 8x16", {16u, 8u, true}, true, true, Order::kGroup},
    {"sorted 16x8", {8u, 16u, true}, true, true, Order::kGroup},
    {"piece 8x16", {16u, 8u, true}, true, true, Order::kPiece},
};
constexpr size_t kNumForms = std::size(kForms);

// A key group: the layer whose list it reads and how many layers of a lower prompt piece read it.
struct LayerGroup {
    uint32_t list, layers;
};
constexpr LayerGroup kGroups[] = {{2u, 6u}, {8u, 6u}, {14u, 6u}, {20u, 1u}};
std::string list_file(const std::string& dir, uint32_t list, uint32_t depth) { return dir + "/L" + std::to_string(list) + "_P" + std::to_string(depth); }
constexpr uint32_t kDepths[] = {4096u, 40960u, 108544u};

// ---- without a card ----

int dry_run(const std::string& lists, uint32_t only) {
    World w = make_world(0x1001000000000000ull, ge::kGaudi2SramBaseAddr, ge::kSramTotalBytes);
    const uint64_t code = w.take(4u * 65536u), list_at = w.take(kListBytes);
    w.gather = {code, 1u, false}, w.merge = {code + 65536u, 2u, false}, w.quad = {code + 131072u, 3u, false}, w.dealt = {code + 196608u, 4u, false};
    int bad = 0;
    for (const uint32_t depth : kDepths) {
        Rows rows;
        if (only != 0u && only != depth) continue;
        if (!read_rows(list_file(lists, kGroups[0].list, depth), rows.first)) return std::fprintf(stderr, "no lists of %u keys in %s\n", depth, lists.c_str()), 1;
        for (const LayerGroup& g : kGroups) {
            if (!read_rows(list_file(lists, g.list, depth), rows.here)) return std::fprintf(stderr, "no list L%u_P%u in %s\n", g.list, depth, lists.c_str()), 1;
            for (const Form& f : kForms) {
                Uploads     up{list_at, list_at + kListBytes, {}};
                Played      p;
                std::string err;
                if (build(w, f, g.layers, g.list == kGroups[0].list, rows, up, p, err)) err = banz::bench::bad_range(w.regions, p.layer);
                if (err.empty() && !p.store.empty()) err = banz::bench::bad_range(w.regions, p.store);
                if (err.empty() && !at::bundle_plan_exact(p.rows, p.plan)) err = "the plan loses or adds a key";
                ge::CompiledChainImages img;
                if (err.empty() && !ge::compile_chain_images(p.layer, ge::ChainSyncConfig{}, chain_options(), img, &err) && err.empty()) err = "chain refused";
                bad += err.empty() ? 0 : 1;
                std::printf("DRY %-12s keys %6u list L%-2u tiles %4zu launches %5zu stored %7zu keys %4zu MiB lists %4llu MiB chain %5zu KiB order %5.1f plan %5.1f ms %s\n", f.name.c_str(), depth, g.list, p.plan.tiles.size(),
                            p.layer.size(), p.plan.store.size(), p.plan.store.size() * kDim * 2u >> 20u, static_cast<unsigned long long>((up.at - list_at) >> 20u),
                            (img.tpc_img.size() + img.mme_img.size()) / 1024u, p.order_ms, p.plan_ms, err.empty() ? "ok" : err.c_str());
                if (&f == &kForms[4] && depth == 4096u && g.list == 2u) {  // planted: one mask bit gone must be found
                    p.plan.mask[0] &= p.plan.mask[0] - 1u;
                    const bool found = !at::bundle_plan_exact(p.rows, p.plan);
                    bad += found ? 0 : 1;
                    std::printf("DRY planted lost key %s\n", found ? "found" : "MISSED");
                }
            }
        }
    }
    std::printf("card memory %.2f GB\n%s\n", double(w.used) / 1e9, bad == 0 ? "DRY PASS" : "DRY FAIL");
    return bad == 0 ? 0 : 1;
}

// ---- job lists ----

using banz::bench::NamedKernel;
using banz::bench::NamedRegion;

std::map<uint64_t, NamedKernel> kernel_names(const World& w) {
    const std::vector<std::string> soft_t = {"t0", "t1", "t2", "t3", "t4"}, soft_s = {"tile_len", "k_start", "q_start", "t_q", "t_kv", "q_offset", "q_per_kv", "flags", "scale_log2e"};
    return {{w.gather.va, {kGather, {"k_cache", "win_cache", "u_pb", "u_sl", "k_out"}, {"count", "mode"}}},
            {w.quad.va, {kQuad, soft_t, soft_s, 8}},
            {w.dealt.va, {kDealt, soft_t, soft_s, 8}},
            {w.merge.va,
             {kMerge,
              {"t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"},
              {"mode", "flags", "scale_log2e", "tile_len", "q_per_kv", "q_start", "k_start", "t_q", "t_kv", "q_offset", "kv_h", "window_size", "softcap"},
              -1}}};
}

int write_jobs(const std::string& lists, uint32_t depth, const std::string& form) {
    World          w       = make_world(0x1001000000000000ull, ge::kGaudi2SramBaseAddr, ge::kSramTotalBytes);
    const uint64_t list_at = w.take(kListBytes);
    w.gather = {1u, 1u, false}, w.merge = {2u, 2u, false}, w.quad = {3u, 3u, false}, w.dealt = {4u, 4u, false};
    Rows rows;
    if (!read_rows(list_file(lists, kGroups[0].list, depth), rows.here)) return std::fprintf(stderr, "no list in %s\n", lists.c_str()), 1;
    rows.first = rows.here;
    for (const Form& f : kForms) {
        if (form != f.name) continue;
        Uploads     up{list_at, list_at + kListBytes, {}};
        Played      p;
        std::string err;
        if (!build(w, f, kGroups[0].layers, true, rows, up, p, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
        std::vector<NamedRegion> regions = {{"chip", w.sram, w.sram_bytes, true}, {"pages", w.pages, kPagesBytes}, {"ring", w.ring, kRingBytes}, {"q", w.q, kQBytes}, {"out", w.out, kQBytes}, {"moved", w.moved, kQBytes},
                                            {"sink", w.sink, 4096u}, {"none", w.dummy, 4096u}, {"store", w.store, p.plan.store.size() * kDim * 2u}, {"window", w.window, p.plan.window.size() * kDim * 2u},
                                            {"lists", list_at, up.at - list_at}};
        std::ostringstream text;
        banz::bench::JobList(std::move(regions), kernel_names(w))
            .write(text, form + ", " + std::to_string(depth) + " keys: " + (p.store.empty() ? "" : "the group's one gather, then ") + "one of the " + std::to_string(p.layers) + " layers of key group L" + std::to_string(kGroups[0].list),
                   {p.store, p.layer});
        return std::fputs(text.str().c_str(), stdout) < 0 ? 1 : 0;
    }
    return std::fprintf(stderr, "no form %s\n", form.c_str()), 2;
}

// ---- on a card ----

// Each layer chain alone: us a layer, the store's us, the distance to today's result. False: stop.
int measure_parts(Bench& b, uint32_t depth, std::vector<Set>& sets) {
    int rc = 0;
    for (size_t g = 0u; g < std::size(kGroups); ++g) {
        std::vector<uint16_t> want(kQBytes / 2u), got(kQBytes / 2u);
        for (size_t f = 0u; f < kNumForms; ++f) {
            const Played& p = *sets[f].parts[g];
            const bool    has_store = !p.store.empty();
            std::vector<double> layer, store;
            const std::vector<uint16_t> nothing(kQBytes / 2u, 0x7FFFu);
            if (!b.put(b.w.out, nothing.data(), kQBytes)) return 1;
            for (int r = 0; r < 7; ++r) {
                if (has_store) store.push_back(run(b, {sets[f].store[g].get()}));
                layer.push_back(run(b, std::vector<const ge::PreparedChain*>(4u, sets[f].layer[g].get())) / 4.0);
                if (layer.back() < 0.0 || (has_store && store.back() < 0.0)) return 3;
            }
            if (!b.get(f == 0u ? want : got, b.w.out)) return 1;
            const double far = f == 0u ? apart(want, want, {}) : apart(got, want, p.order);
            const bool   ok  = far < kBar;
            rc               = ok ? rc : 5;
            std::printf("{\"part\":\"%s\",\"keys\":%u,\"list\":%u,\"tiles\":%zu,\"stored\":%zu,\"layer_us\":%.1f,\"store_us\":%.1f,\"us_a_tile\":%.2f,\"order_ms\":%.1f,\"plan_ms\":%.1f,\"worst\":%.2e,\"ok\":%s}\n",
                        p.form->name.c_str(), depth, kGroups[g].list, p.plan.tiles.size(), p.plan.store.size(), 1e3 * quantile(layer, 0.5), has_store ? 1e3 * quantile(store, 0.5) : 0.0,
                        1e3 * quantile(layer, 0.5) / double(p.plan.tiles.size()), p.order_ms, p.plan_ms, far, ok ? "true" : "false");
        }
    }
    return rc;
}

// Whole pieces in turns, the order moved on by one each round.
int measure_pieces(Bench& b, uint32_t depth, std::vector<Set>& sets, uint32_t runs) {
    for (uint32_t r = 0u; r < runs + 2u; ++r)
        for (size_t i = 0u; i < kNumForms; ++i) {
            Set&         s  = sets[(i + r) % kNumForms];
            const double ms = run(b, s.piece);
            if (ms < 0.0) return 3;
            if (r >= 2u) s.ms.push_back(ms);
        }
    for (size_t f = 0u; f < kNumForms; ++f)
        std::printf("{\"piece\":\"%s\",\"keys\":%u,\"runs\":%zu,\"ms\":%.3f,\"ms10\":%.3f,\"ms90\":%.3f}\n", kForms[f].name.c_str(), depth, sets[f].ms.size(), quantile(sets[f].ms, 0.5),
                    quantile(sets[f].ms, 0.1), quantile(sets[f].ms, 0.9));
    return 0;
}

int one_depth(Bench& b, const std::string& lists, uint32_t depth, uint64_t list_at, uint32_t runs) {
    std::vector<Set> sets(kNumForms);
    Uploads          up{list_at, list_at + kListBytes * 4u, [&](uint64_t va, const void* s, uint64_t n) { return b.put(va, s, n); }};
    int              rc = 0;
    Rows             rows;
    if (!read_rows(list_file(lists, kGroups[0].list, depth), rows.first)) return b.err = "lists missing", 1;
    for (const LayerGroup& g : kGroups) {
        if (!read_rows(list_file(lists, g.list, depth), rows.here)) return b.err = "lists missing", 1;
        for (size_t f = 0u; f < kNumForms && rc == 0; ++f) {
            auto p = std::make_unique<Played>();
            if (!build(b.w, kForms[f], g.layers, g.list == kGroups[0].list, rows, up, *p, b.err) || !prepare(b, sets[f], std::move(p))) rc = 1;
        }
    }
    if (rc == 0) rc = measure_parts(b, depth, sets);
    if (rc == 0 || rc == 5) {
        const int r = measure_pieces(b, depth, sets, runs);
        rc          = r != 0 ? r : rc;
    }
    if (rc != 3)
        for (Set& s : sets) drop(b, s);
    std::fflush(stdout);
    return rc;
}

int card_run(uint32_t module, const std::string& elf, const std::string& lists, uint32_t runs, double seconds) {
    Bench        b;
    const double start = banz::bench::now_us();
    if (!b.d.card.open(module, &b.d.err) || !b.d.card.init_chain_sync(&b.d.err)) return std::fprintf(stderr, "open: %s\n", b.d.err.c_str()), 1;
    const uint64_t need  = make_world(0u, 0u, ge::kSramTotalBytes).used + kListBytes * 4u + 65536u;
    ge::HbmAlloc   arena = b.d.card.alloc_hbm(need, &b.d.err);
    if (!arena.valid()) return std::fprintf(stderr, "card memory: %s\n", b.d.err.c_str()), 1;
    b.w = make_world((arena.dev_va + 65535u) / 65536u * 65536u, b.d.card.sram_base_addr(), b.d.card.sram_size_bytes());
    b.w.q_rows       = random_rows(kQBytes / 2u, 3u);
    const auto pages = random_rows(kPagesBytes / 2u, 1u), ring = random_rows(kRingBytes / 2u, 2u);
    const std::vector<uint8_t> zero(4096u, 0u);
    if (!b.load(elf, kGather, b.w.gather) || !b.load(elf, kMerge, b.w.merge) || !b.load(elf, kQuad, b.w.quad) || !b.load(elf, kDealt, b.w.dealt) || !b.put(b.w.pages, pages.data(), kPagesBytes) ||
        !b.put(b.w.ring, ring.data(), kRingBytes) || !b.put(b.w.q, b.w.q_rows.data(), kQBytes) || !b.put(b.w.sink, zero.data(), 4096u) || !b.put(b.w.dummy, zero.data(), 4096u))
        return std::fprintf(stderr, "setup: %s\n", b.err.c_str()), 1;
    b.d.card.invalidate_tpc_icache();
    std::printf("{\"module\":%u,\"runs\":%u,\"async\":%s}\n", module, runs, b.d.card.has_async_chain() ? "true" : "false");
    if (!b.d.card.has_async_chain()) return std::fprintf(stderr, "refuse: no async chains on this card\n"), 2;
    int rc = 0;
    for (const uint32_t depth : kDepths) {
        if ((banz::bench::now_us() - start) / 1e6 > seconds) { rc = rc == 0 ? 6 : rc; break; }
        const int r = one_depth(b, lists, depth, b.w.base + b.w.used, runs);
        if (r == 1 || r == 3) return std::fprintf(stderr, "%s: %s\n", r == 3 ? "ENGINE_STUCK" : "stopped", b.err.c_str()), r;
        rc = r != 0 ? r : rc;
    }
    std::printf("{\"verdict\":\"%s\",\"seconds\":%.1f}\n", rc == 0 ? "done" : rc == 5 ? "a result away from today's" : "time was up", (banz::bench::now_us() - start) / 1e6);
    b.d.card.free_hbm(arena), b.d.card.close();
    return rc;
}

}  // namespace

int main(int argc, char** argv) {
    std::string elf, lists, form;
    bool        dry = false;
    uint32_t    module = 0u, runs = 21u, seconds = 150u, depth = 0u, jobs = 0u;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--dry") { dry = true; continue; }
        if (++i >= argc) return 2;
        if (k == "--elf" || k == "--lists" || k == "--form") { (k == "--elf" ? elf : k == "--lists" ? lists : form) = argv[i]; continue; }
        uint32_t* to = k == "--module" ? &module : k == "--runs" ? &runs : k == "--seconds" ? &seconds : k == "--depth" ? &depth : k == "--jobs" ? &jobs : nullptr;
        if (to == nullptr) return std::fprintf(stderr, "usage: [--dry [--depth KEYS] | --module 4..7] --lists DIR --elf DIR [--runs R] [--seconds S]\n"), 2;
        *to = uint32_t(std::strtoul(argv[i], nullptr, 10));
    }
    if (lists.empty()) return 2;
    if (jobs != 0u) return write_jobs(lists, jobs, form);
    if (dry) return dry_run(lists, depth);
    if (module < 4u || module > 7u) return std::fprintf(stderr, "refuse: module %u: test modules 4 to 7 only (0 to 3 are live)\n", module), 2;
    return runs == 0u || elf.empty() ? 2 : card_run(module, elf, lists, runs, seconds);
}
