// Attention of a prompt piece alone on one test card, no model, no chats: grouped heads of 128 over 4 bit pages of keys and
// values, the form that takes the piece whole (banz/core/attention/piece_mme_attn.hpp) beside the form of 16 rows a reader
// (banz/core/attention/grouped_mme_attn.hpp), the same memory, over depth. Some rows of each result are held against the
// host's own sums, all rows of the two forms against each other. Then the whole form's launches kind by kind, which give
// the rates its plan needs (PieceAttnRates).
// Keys and values are 61 pages of random codes, repeated over the pool; the chat's blocks lie scattered.
//   banz_core_piece_attn_bench --dry --elf DIR        no card: every chain compiled, every range checked
//   banz_core_piece_attn_bench --rehearse             no card: the short cells in plain C++ (functional_port.hpp), judged
//   banz_core_piece_attn_bench --module 4..7 --elf DIR [--reps 10] [--seconds 120]
// Exit: 0 all inside the bar, 1 setup, 2 usage or refusal, 3 stuck launch, 5 a result outside the bar, 6 time was up.
#include "../engine/tests/functional_port.hpp"
#include "banz/attn_softmax4.hpp"
#include "banz/core/attention/piece_mme_attn.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_chain_bench.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>

namespace {

namespace at = banz::core::attention;
using namespace banz::bench;

constexpr uint32_t kD = 128u, kHeads = 32u, kKv = 2u, kRows = 256u, kCols = 1024u, kPool = 1024u, kContents = 61u;
constexpr uint32_t kPageBytes = at::kKvqLine * at::kvq_key_lines(kD), kGroupLaunches = 480u;
constexpr float    kScale = 0.08838834764831845f;
constexpr double   kBar   = 6.0e-3;
constexpr const char* kKernels[] = {"banz_grouped_mme_tile_fp4_bf16", "", "banz_grouped_mme_pairs_fp4_bf16", "banz_piece_attn_bf16"};

enum class Part { kWhole, kGather, kMatrix, kWeigh, kJoin };
constexpr const char* kPartName[] = {"whole", "gather", "matrix", "weigh", "join"};

struct Cell {
    uint32_t rows = kRows, keys = 0u, window = 0u;  // keys: the last row's position + 1
    bool     piece = false;
    Part     part  = Part::kWhole;
};

std::vector<Cell> cells() {
    std::vector<Cell> c;
    for (const uint32_t keys : {2304u, 14336u, 40960u, 102400u}) c.push_back({kRows, keys, 0u, false}), c.push_back({kRows, keys, 0u, true});
    for (const uint32_t keys : {2155u, 102400u}) c.push_back({kRows, keys, 2048u, false}), c.push_back({kRows, keys, 2048u, true});
    for (const uint32_t rows : {64u, 128u}) c.push_back({rows, 102400u, 0u, true});
    for (const Part p : {Part::kGather, Part::kMatrix, Part::kWeigh, Part::kJoin}) c.push_back({kRows, 102400u, 0u, true, p});
    return c;
}

std::string name_of(const Cell& c) {
    return std::string(c.piece ? "piece " : "groups ") + kPartName[size_t(c.part)] + (c.window > 0u ? " window" : "");
}

// ---- data ----

uint32_t physical(uint32_t col) { return col * 2731u % kPool; }
int32_t  position(const Cell& c, uint32_t row) { return int32_t(c.keys - c.rows + row); }
at::WindowRing ring_of(const Cell& c) { return at::make_window_ring(c.window, 272u, kD); }

struct Side {
    std::vector<uint8_t> pages = std::vector<uint8_t>(size_t(kContents) * kPageBytes);
    std::vector<float>   value = std::vector<float>(size_t(kContents) * kD * kD);
};

Side random_side(std::mt19937& g) {  // key rows as kv_page_fp4.hpp lays them out
    Side s;
    for (uint32_t row = 0u; row < kContents * kD; ++row) {
        uint8_t*       page = &s.pages[size_t(row / kD) * kPageBytes];
        const uint32_t r    = row % kD;
        for (uint32_t i = 0u; i < kD; ++i) {
            const uint32_t group = i / 32u, line = kD / 4u + r / 64u, lane = i % 32u;
            uint8_t&       scale = page[line * at::kKvqLine + 4u * (r % 64u) + group];
            if (lane == 0u) scale = uint8_t(136u + g() % 16u);  // 1/4 to 1
            const uint8_t magnitude = uint8_t(g() % 8u), code = uint8_t(magnitude | (magnitude > 0u ? g() & 8u : 0u));
            page[r / 4u * at::kKvqLine + 64u * (r % 4u) + 2u * lane + group / 2u] |= uint8_t(code << (group % 2u * 4u));
            s.value[size_t(row) * kD + i] = banz::testing::Fp4Group::value(code, scale);
        }
    }
    return s;
}

struct Host {
    std::mt19937           g{7u};
    Side                   k = random_side(g), v = random_side(g);
    std::vector<uint16_t>  q_bits;
    std::vector<float>     q;
    ge::TpcKernelImage     text[4];
    Host() {
        std::normal_distribution<float> n;
        for (uint32_t i = 0u; i < kD * kHeads * kRows; ++i) {
            q_bits.push_back(banz::patch::f32_to_bf16_rtne(n(g)));
            q.push_back(banz::patch::bf16_to_f32(q_bits.back()));
        }
    }
    bool load(const std::string& dir) {
        for (size_t i = 0u; i < 4u; ++i) {
            const std::string name = i == 1u ? banz::attn_softmax_kernel() : kKernels[i];
            auto              x    = ge::load_tpc_elf_text(dir + "/" + name + ".o");
            if (!x) return std::fprintf(stderr, "kernel object %s missing in %s\n", name.c_str(), dir.c_str()), false;
            text[i] = std::move(*x);
        }
        return true;
    }
};

struct World {
    uint64_t base = 0u, used = 0u, sram = 0u, sram_bytes = 0u;
    std::vector<Region> regions;
    uint64_t code[4] = {}, q = 0u, k = 0u, v = 0u, table = 0u, meta = 0u, out = 0u, plan = 0u;
    uint64_t take(uint64_t bytes) {
        const uint64_t va = base + used;
        used += (bytes + 65535u) / 65536u * 65536u;
        regions.push_back({va, bytes});
        return va;
    }
};
constexpr uint64_t kPlanBytes = 1u << 20u, kOutBytes = uint64_t(2u) * kD * kHeads * kRows;

World make_world(uint64_t base, uint64_t sram, uint64_t sram_bytes) {
    World w;
    w.base = base, w.sram = sram + ge::kSramReservedBottom, w.sram_bytes = sram_bytes - ge::kSramReservedBottom;
    w.regions.push_back({w.sram, w.sram_bytes});
    for (uint64_t& c : w.code) c = w.take(65536u);
    w.q = w.take(kOutBytes), w.out = w.take(kOutBytes);
    w.k = w.take(uint64_t(kPool) * kKv * kPageBytes), w.v = w.take(uint64_t(kPool) * kKv * kPageBytes);
    w.table = w.take(4u * kCols * kRows), w.meta = w.take(16u * kRows), w.plan = w.take(kPlanBytes);
    return w;
}

// ---- launches ----

struct Built {
    std::vector<Ops>        chains;
    at::GroupedMmeTemplates t;
    std::vector<int32_t>    lists;  // the plan's item and unit rows, at World::plan
    std::string             shape;
    uint32_t                launches = 0u;
};

at::GroupedMmeStep step_of(const World& w, const Cell& c) {
    at::GroupedMmeStep s{};
    s.heads = kHeads, s.kv_heads = kKv, s.head_dim = kD, s.scale = kScale, s.sram_bytes = w.sram_bytes, s.ring = ring_of(c);
    s.share = c.piece ? c.rows : 16u, s.window_tile = true, s.merge_spread = true;
    s.row_keys.assign(c.rows, c.window > 0u ? std::min(c.window, c.keys) : c.keys);
    return s;
}

at::GroupedMmeBuffers buffers_of(const World& w) {
    at::GroupedMmeBuffers u{};
    u.q = w.q, u.k = w.k, u.v = w.v, u.table = w.table, u.meta = w.meta, u.out = w.out, u.items = w.plan;
    u.blocks = kPool, u.cols = kCols, u.pages = true, u.sram = w.sram, u.code = w.code[0], u.softmax_code = w.code[1];
    return u;
}

Part part_of(const ge::ChainOpSpec& op, const World& w) {
    if (op.engine_group == ge::kScalGroupMme) return Part::kMatrix;
    if (op.tpc.kernel_text_hbm_va != w.code[3]) return Part::kGather;
    return op.tpc.srfs[0] == 1u ? Part::kWeigh : Part::kJoin;
}

// Groups one after the other as the row decoder's step list chains them: a group waits once for all before it.
void chain_groups(std::vector<Ops> groups, Built& b) {
    for (Ops& group : groups) {
        if (group.empty()) continue;
        if (b.chains.empty() || b.chains.back().size() + group.size() > kGroupLaunches) b.chains.emplace_back();
        const bool entry = b.chains.back().empty();
        for (size_t i = 0u; i < group.size(); ++i, ++b.launches) {
            group[i].wait_before  = entry ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitAll;
            group[i].flags        = uint8_t(group[i].flags | (i > 0u ? ge::kChainOpSameGroupAsPrev : 0u));
            group[i].signal_after = true;
            b.chains.back().push_back(std::move(group[i]));
        }
    }
}

bool build_piece(const World& w, const Cell& c, Built& b, std::string& err) {
    const auto s = step_of(w, c);
    const auto p = at::piece_mme_plan(s);
    if (!at::piece_mme_templates(p, b.t, err)) return err = "no plan or template: " + err, false;
    b.lists = p.item_rows;
    b.shape = std::to_string(p.tiles) + " tiles of " + std::to_string(p.tile_keys) + ", " + std::to_string(p.blocks) + " blocks of rows";
    auto groups = at::piece_mme_ops(p, s, buffers_of(w), b.t, {w.code[2], w.code[3]});
    if (c.part != Part::kWhole)
        for (Ops& g : groups) std::erase_if(g, [&](const auto& op) { return part_of(op, w) != c.part; });
    return chain_groups(std::move(groups), b), true;
}

bool build_groups(const World& w, const Cell& c, Built& b, std::string& err) {
    const auto s = step_of(w, c);
    const auto p = at::grouped_mme_plan(s, at::kGroupedRatesPages);
    if (!at::grouped_mme_templates(p, b.t, err)) return err = "no plan or template: " + err, false;
    auto u  = buffers_of(w);
    b.lists = p.item_rows;
    b.lists.insert(b.lists.end(), p.unit_rows.begin(), p.unit_rows.end());
    u.units = w.plan + p.item_rows.size() * 4u;
    b.shape = std::to_string(p.waves) + " waves of tiles of " + std::to_string(p.tile_keys);
    for (Ops& chain : at::grouped_mme_ops(p, s, u, b.t)) chain_groups(banz::core::decoder::barrier_groups(std::move(chain)), b);
    return true;
}

bool build(const World& w, const Cell& c, Built& b, std::string& err) {
    if (!(c.piece ? build_piece(w, c, b, err) : build_groups(w, c, b, err))) return false;
    return b.lists.size() * 4u <= kPlanBytes || (err = "the plan's lists are longer than their buffer", false);
}

// ---- the host's own sums ----

std::vector<double> expected(const Host& h, const Cell& c, uint32_t row, uint32_t head) {
    const int32_t  last = position(c, row), first = c.window > 0u ? std::max(0, last + 1 - int32_t(c.window)) : 0;
    const uint32_t ring = ring_of(c).ring_rows / kD, kv = head * kKv / kHeads;
    const float*   q    = &h.q[(size_t(row) * kHeads + head) * kD];
    std::vector<double> count(size_t(kContents) * kD, 0.0), score(count.size(), 0.0), out(kD, 0.0);  // by row of the contents
    for (int32_t p = first; p <= last; ++p) {
        const uint32_t col = uint32_t(p) / kD, page = physical(ring > 0u ? col % ring : col) * kKv + kv;
        count[size_t(page % kContents) * kD + uint32_t(p) % kD] += 1.0;
    }
    double top = -1e30, sum = 0.0;
    for (size_t r = 0u; r < score.size(); ++r) {
        for (uint32_t i = 0u; i < kD; ++i) score[r] += double(q[i]) * h.k.value[r * kD + i] * kScale;
        if (count[r] > 0.0) top = std::max(top, score[r]);
    }
    for (size_t r = 0u; r < score.size(); ++r) {
        const double p = count[r] > 0.0 ? count[r] * std::exp(score[r] - top) : 0.0;
        sum += p;
        for (uint32_t i = 0u; p > 0.0 && i < kD; ++i) out[i] += p * h.v.value[r * kD + i];
    }
    for (double& x : out) x /= sum;
    return out;
}

// The worst error of the rows' heads against their own size; NaN anywhere gives 1.
double worst_error(const Host& h, const Cell& c, const std::vector<uint16_t>& got) {
    std::vector<double>      worst(c.rows, 0.0);
    std::vector<std::thread> pool;
    for (const uint32_t row : {0u, 1u, c.rows / 2u - 1u, c.rows / 2u, c.rows - 2u, c.rows - 1u})
        pool.emplace_back([&, row] {
            for (uint32_t head = 0u; head < kHeads; ++head) {
                const auto want = expected(h, c, row, head);
                double     d = 0.0, n = 0.0;
                for (uint32_t i = 0u; i < kD; ++i) {
                    const double x = banz::patch::bf16_to_f32(got[(size_t(row) * kHeads + head) * kD + i]);
                    d += (x - want[i]) * (x - want[i]), n += want[i] * want[i];
                }
                const double e = std::sqrt(d / n);
                worst[row]     = std::isfinite(e) ? std::max(worst[row], e) : 1.0;
            }
        });
    for (auto& t : pool) t.join();
    return *std::max_element(worst.begin(), worst.end());
}

double apart(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {  // the worst head of two results
    double worst = 0.0;
    for (size_t at = 0u; at < a.size(); at += kD) {
        double d = 0.0, n = 0.0;
        for (size_t i = at; i < at + kD; ++i) {
            const double x = banz::patch::bf16_to_f32(a[i]), y = banz::patch::bf16_to_f32(b[i]);
            d += (x - y) * (x - y), n += y * y;
        }
        const double e = std::sqrt(d / n);
        worst          = std::isfinite(e) ? std::max(worst, e) : 1.0;
    }
    return worst;
}

// ---- where the launches run ----

struct Place {
    virtual ~Place() = default;
    virtual bool put(uint64_t va, const void* src, uint64_t bytes) = 0;
    virtual bool get(void* to, uint64_t va, uint64_t bytes) = 0;
    virtual double run(const std::vector<Ops>& chains, uint32_t reps) = 0;  // us; below 0: stuck; 0: refused
    std::string err;
};

struct CardPlace final : Place {
    Dev d;
    bool put(uint64_t va, const void* src, uint64_t bytes) override { return upload(d, va, src, bytes) || (err = d.err, false); }
    bool get(void* to, uint64_t va, uint64_t bytes) override {
        if (bytes > d.card.scratch_bytes() || !d.card.memcpy_d2h(d.card.scratch_dev_va(), va, bytes, nullptr, &d.err)) return err = d.err, false;
        return std::memcpy(to, d.card.scratch_host_ptr(), bytes), true;
    }
    double run(const std::vector<Ops>& chains, uint32_t reps) override {
        Chains c(d);
        if (!c.prepare(chains)) return err = d.err, 0.0;
        const double us = c.p50(reps);
        return us < 0.0 ? (err = d.err, us) : us;
    }
};

struct HostPlace final : Place {  // the launches in plain C++, one after the other
    std::vector<std::pair<Region, std::vector<uint8_t>>> memory;
    banz::testing::FunctionalPort port{[this](uint64_t va, uint64_t bytes) { return at(va, bytes); }};
    explicit HostPlace(const World& w) {
        for (const Region& r : w.regions) memory.emplace_back(r, std::vector<uint8_t>(r.bytes, 0xFFu));
        for (size_t i = 0u; i < 4u; ++i) port.name_kernel(w.code[i], i == 1u ? banz::attn_softmax_kernel() : kKernels[i]);
    }
    uint8_t* at(uint64_t va, uint64_t bytes) {
        for (auto& [r, m] : memory)
            if (va >= r.va && va + bytes <= r.va + r.bytes) return m.data() + (va - r.va);
        return nullptr;
    }
    bool put(uint64_t va, const void* src, uint64_t bytes) override { return at(va, bytes) != nullptr && std::memcpy(at(va, bytes), src, bytes) != nullptr; }
    bool get(void* to, uint64_t va, uint64_t bytes) override { return at(va, bytes) != nullptr && std::memcpy(to, at(va, bytes), bytes) != nullptr; }
    double run(const std::vector<Ops>& chains, uint32_t) override {
        const double start = now_us();
        for (const Ops& ops : chains)
            for (const auto& op : ops)
                if (!(op.engine_group == ge::kScalGroupMme ? port.launch_mme_sync(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, nullptr, &err)
                                                           : port.launch_tpc_sync(op.tpc, nullptr, &err))) return 0.0;
        return now_us() - start;
    }
};

bool put_pages(Place& p, uint64_t va, const Side& s) {
    for (uint32_t page = 0u; page < kPool * kKv; page += kContents) {
        const uint64_t bytes = std::min<uint64_t>(kContents, kPool * kKv - page) * kPageBytes;
        if (!p.put(va + uint64_t(page) * kPageBytes, s.pages.data(), bytes)) return false;
    }
    return true;
}

bool put_all(Place& p, const World& w, const Host& h) {
    std::vector<int32_t> table;
    for (uint32_t i = 0u; i < kRows * kCols; ++i) table.push_back(int32_t(physical(i % kCols)));
    return p.put(w.q, h.q_bits.data(), kOutBytes) && p.put(w.table, table.data(), table.size() * 4u) && put_pages(p, w.k, h.k) && put_pages(p, w.v, h.v);
}

int run_cell(Place& p, const World& w, const Host& h, const Cell& c, uint32_t reps, std::vector<uint16_t>& before) {
    Built b;
    if (!build(w, c, b, p.err)) return std::fprintf(stderr, "%s: %s\n", name_of(c).c_str(), p.err.c_str()), 1;
    std::vector<int32_t> meta;
    for (uint32_t r = 0u; r < c.rows; ++r) meta.insert(meta.end(), {position(c, r) + 1, position(c, r), 0, 0});
    std::vector<uint16_t> out(size_t(kD) * kHeads * c.rows, 0x7FFFu);
    const uint64_t        bytes = out.size() * 2u;
    if (!p.put(w.meta, meta.data(), meta.size() * 4u) || !p.put(w.plan, b.lists.data(), b.lists.size() * 4u) || !p.put(w.out, out.data(), bytes))
        return std::fprintf(stderr, "%s: upload: %s\n", name_of(c).c_str(), p.err.c_str()), 1;
    const double us = p.run(b.chains, reps);
    if (us <= 0.0) return std::fprintf(stderr, "%s %s: %s\n", us < 0.0 ? "ENGINE_STUCK" : "refused", name_of(c).c_str(), p.err.c_str()), us < 0.0 ? 3 : 1;
    double worst = 0.0, other = 0.0;
    if (c.part == Part::kWhole) {
        if (!p.get(out.data(), w.out, bytes)) return 1;
        worst = worst_error(h, c, out);
        other = c.piece && c.rows == kRows ? apart(out, before) : 0.0;
        before = out;
    }
    const bool ok = worst < kBar && other < 2.0 * kBar;
    std::printf("{\"form\":\"%s\",\"rows\":%u,\"keys\":%u,\"window\":%u,\"shape\":\"%s\",\"launches\":%u,\"chains\":%zu,\"us\":%.1f,"
                "\"worst_error\":%.2e,\"between_forms\":%.2e,\"ok\":%s}\n",
                name_of(c).c_str(), c.rows, c.keys, c.window, b.shape.c_str(), b.launches, b.chains.size(), us, worst, other, ok ? "true" : "false");
    std::fflush(stdout);
    return ok ? 0 : 5;
}

int run_cells(Place& p, const World& w, const Host& h, const std::vector<Cell>& list, uint32_t reps, double seconds) {
    const double          start = now_us();
    std::vector<uint16_t> before;
    int                   rc = 0;
    size_t                done = 0u;
    for (const Cell& c : list) {
        if ((now_us() - start) / 1e6 > seconds) { rc = rc == 0 ? 6 : rc; break; }
        const int r = run_cell(p, w, h, c, reps, before);
        if (r == 1 || r == 3) return std::printf("{\"verdict\":\"stopped\",\"cells_done\":%zu}\n", done), r;
        ++done, rc = r != 0 ? r : rc;
    }
    std::printf("{\"verdict\":\"%s\",\"cells_done\":%zu,\"cells\":%zu,\"seconds\":%.1f}\n",
                rc == 0 ? "inside the bar" : rc == 5 ? "a result outside the bar" : "time was up", done, list.size(), (now_us() - start) / 1e6);
    return rc;
}

// ---- without a card ----

World dry_world() { return make_world(0x1001000000000000ull, ge::kGaudi2SramBaseAddr, ge::kSramTotalBytes); }

int dry_run(const World& w) {
    int bad = 0;
    for (const Cell& c : cells()) {
        Built       b;
        std::string err;
        size_t      bytes = 0u;
        if (!build(w, c, b, err) && err.empty()) err = "no launches";
        for (const Ops& ops : b.chains) {
            ge::CompiledChainImages img;
            if (err.empty()) err = bad_range(w.regions, ops);
            if (err.empty() && !ge::compile_chain_images(ops, ge::ChainSyncConfig{}, options(), img, &err) && err.empty()) err = "chain refused";
            bytes += img.tpc_img.size() + img.mme_img.size();
        }
        bad += err.empty() ? 0 : 1;
        std::printf("DRY %-20s rows %3u keys %6u: %s, %s, %u launches in %zu chains, %zu KiB %s\n", name_of(c).c_str(), c.rows, c.keys, err.empty() ? "ok" : "BAD",
                    b.shape.c_str(), b.launches, b.chains.size(), bytes / 1024u, err.c_str());
    }
    World       small = w;  // planted: a scratch too short for the plan must be found
    Built       b;
    std::string err;
    small.regions[0].bytes = 1u << 20u;
    const bool found = build(w, {kRows, 14336u, 0u, true}, b, err) && !bad_range(small.regions, b.chains[0]).empty();
    std::printf("DRY planted short scratch %s; card memory %.2f GB\n%s\n", found ? "found" : "MISSED", double(w.used) / 1e9, bad == 0 && found ? "DRY PASS" : "DRY FAIL");
    return bad == 0 && found ? 0 : 1;
}

int rehearse(const World& w) {
    const Host        h;
    HostPlace         p(w);
    std::vector<Cell> list = cells();
    std::erase_if(list, [](const Cell& c) { return c.keys > 2304u || c.part != Part::kWhole; });
    return put_all(p, w, h) ? run_cells(p, w, h, list, 1u, 600.0) : 1;
}

int card_run(uint32_t module, const Host& h, uint32_t reps, double seconds) {
    const World plan = make_world(0u, 0u, ge::kSramTotalBytes);
    CardPlace   p;
    if (!p.d.card.open(module, &p.d.err) || !p.d.card.init_chain_sync(&p.d.err)) return std::fprintf(stderr, "open: %s\n", p.d.err.c_str()), 1;
    ge::HbmAlloc arena = p.d.card.alloc_hbm(plan.used + 65536u, &p.d.err);
    if (!arena.valid()) return std::fprintf(stderr, "card memory: %s\n", p.d.err.c_str()), 1;
    const World w  = make_world((arena.dev_va + 65535u) / 65536u * 65536u, p.d.card.sram_base_addr(), p.d.card.sram_size_bytes());
    bool        ok = put_all(p, w, h);
    for (size_t i = 0u; ok && i < 4u; ++i) ok = p.put(w.code[i], h.text[i].text_bytes.data(), h.text[i].text_bytes.size());
    p.d.card.invalidate_tpc_icache();
    if (!ok) return std::fprintf(stderr, "upload: %s\n", p.err.c_str()), 1;
    std::printf("{\"module\":%u,\"reps\":%u}\n", module, reps);
    const int rc = run_cells(p, w, h, cells(), reps, seconds);
    if (rc != 1 && rc != 3) p.d.card.free_hbm(arena), p.d.card.close();
    return rc;
}

}  // namespace

int main(int argc, char** argv) {
    std::string elf, mode;
    uint32_t    module = 0u, reps = 10u, seconds = 120u;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--dry" || k == "--rehearse") { mode = k; continue; }
        if (++i >= argc) return 2;
        if (k == "--elf") { elf = argv[i]; continue; }
        uint32_t* to = k == "--module" ? &module : k == "--reps" ? &reps : k == "--seconds" ? &seconds : nullptr;
        if (to == nullptr) return std::fprintf(stderr, "usage: --rehearse | --dry --elf DIR | --module 4..7 --elf DIR [--reps R] [--seconds S]\n"), 2;
        *to = uint32_t(std::strtoul(argv[i], nullptr, 10));
    }
    if (mode == "--rehearse") return rehearse(dry_world());
    Host h;
    if (!h.load(elf)) return 1;
    if (mode == "--dry") return dry_run(dry_world());
    if (module < 4u || module > 7u) return std::fprintf(stderr, "refuse: module %u: test modules 4 to 7 only (0 to 3 are live)\n", module), 2;
    if (reps == 0u || seconds == 0u) return 2;
    return card_run(module, h, reps, seconds);
}
