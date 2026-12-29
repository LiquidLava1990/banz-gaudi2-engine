// Decode attention of grouped heads of 128 with FP8 K and V alone on one test card, no model, no chats: the vector form
// (banz/core/attention/ring_attn_plan.hpp) beside the matrix form (banz/core/attention/grouped_mme_attn.hpp) over
// context and rows, each result read back against the host's own sums, and the matrix form's parts one by one, which
// give the rates its choice needs (GroupedAttnRates).
// K and V are 61 blocks of random rows, repeated over the pool; a chat's blocks lie scattered.
//   banz_core_grouped_attn_probe --dry --elf DIR              no card: every chain compiled, every range checked
//   banz_core_grouped_attn_probe --dump DIR --elf DIR [--window 2048] [--matrix 1]   no card: writes one cell's inputs as
//       kernels/tests/ring_attn wants them; with out.bin there (the simulator's result) it judges that instead
//   banz_core_grouped_attn_probe --module 4..7 --elf DIR [--reps 40] [--seconds 200]
// Exit: 0 all inside the bar, 1 setup, 2 usage or refusal, 3 stuck launch, 5 a result outside the bar, 6 time was up.
#include "banz/attn_softmax4.hpp"
#include "banz/core/attention/grouped_mme_attn.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_chain_bench.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>

namespace {

namespace at = banz::core::attention;
namespace ch = banz::core::chain;
using namespace banz::bench;

constexpr uint32_t kD = 128u, kChats = 8u, kCols = 1024u, kPool = kChats * kCols, kRowsMax = 16u, kKvMax = 2u, kHeadsMax = 32u;
constexpr uint32_t kContents = 61u;  // different blocks; the slot (block, key head) holds content (block x key heads + key head) % 61
constexpr float    kScale = 0.08838834764831845f;
constexpr double   kBar   = 6.0e-3;

struct Args {
    uint32_t    module = 0u, reps = 40u, seconds = 200u;
    uint32_t    window = 0u, matrix = 0u;  // --dump only
    std::string elf, dump;
    bool        dry = false;
};

enum class Part { kWhole, kGather, kMatrix, kSoftmax, kMerge };
constexpr const char* kPartName[] = {"whole", "gather", "matrix", "softmax", "merge"};

struct Cell {
    uint32_t heads = 32u, kv = 2u, rows = 1u, keys = 0u, window = 0u;
    bool     matrix = false, lost = false;
    Part     part   = Part::kWhole;
};

std::vector<Cell> cells() {
    std::vector<Cell> c;
    const auto both = [&](Cell x) {
        for (const bool m : {false, true}) x.matrix = m, c.push_back(x);
    };
    for (const uint32_t keys : {2048u, 14336u, 40960u, 131072u})
        for (const uint32_t rows : {1u, 4u, 8u}) both({32u, 2u, rows, keys});
    for (const uint32_t keys : {2048u, 14336u, 131072u})
        for (const uint32_t rows : {1u, 8u}) both({8u, 1u, rows, keys});
    for (const uint32_t rows : {1u, 8u, 16u}) both({32u, 2u, rows, 5000u, 2048u});
    both({32u, 2u, 4u, 14336u, 0u, false, true});
    for (const Part p : {Part::kGather, Part::kMatrix, Part::kSoftmax, Part::kMerge}) {
        c.push_back({32u, 2u, 8u, 14336u, 0u, true, false, p});
        c.push_back({8u, 1u, 8u, 14336u, 0u, true, false, p});
    }
    return c;
}

// ---- data ----

uint32_t physical(uint32_t row, uint32_t col) { return ((row % kChats) * kCols + col) * 2731u % kPool; }
int32_t  position(const Cell& c, uint32_t row) { return int32_t(c.keys) - 1 - int32_t(13u * row); }

float bf16_value(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16u); }
uint16_t bf16_bits(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

struct Side {  // kContents blocks of 128 rows
    std::vector<uint8_t> codes = std::vector<uint8_t>(size_t(kContents) * kD * kD);
    std::vector<float>   scales = std::vector<float>(size_t(kContents) * kD);
    std::vector<float>   exact, rounded;  // code x scale, and that rounded once to BF16 (what the matrix form reads)
};

float fp8_magnitude(uint32_t code) {
    const int e = int(code >> 3u), m = int(code & 7u);
    return e == 0 ? std::ldexp(float(m), -9) : std::ldexp(float(8 + m), e - 10);
}

Side random_side(std::mt19937& g) {
    Side s;
    std::normal_distribution<float>       n;
    std::uniform_real_distribution<float> loud(0.2f, 3.0f);
    std::uniform_int_distribution<uint32_t> code(0u, 0x77u);
    s.exact.resize(s.codes.size()), s.rounded.resize(s.codes.size());
    for (size_t r = 0u; r < s.scales.size(); ++r) {
        s.scales[r] = bf16_value(bf16_bits(loud(g) * 3.0f / 240.0f));
        for (size_t i = r * kD; i < (r + 1u) * kD; ++i) {
            const float x = std::min(std::fabs(n(g)) * 80.0f, 240.0f);  // near code values: only the code matters
            uint32_t    lo = 0u, hi = 0x77u;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) / 2u;
                fp8_magnitude(mid) < x ? lo = mid + 1u : hi = mid;
            }
            const bool minus = (g() & 1u) != 0u;
            s.codes[i]   = uint8_t(lo | (minus ? 0x80u : 0u));
            s.exact[i]   = (minus ? -1.0f : 1.0f) * fp8_magnitude(lo) * s.scales[r];
            s.rounded[i] = bf16_value(bf16_bits(s.exact[i]));
        }
    }
    return s;
}

struct Host {
    Side                  k, v;
    std::vector<uint16_t> q_bits;
    std::vector<float>    q;
    ge::TpcKernelImage        ring, tile, softmax;
};

bool load(const std::string& dir, Host& h) {
    const auto get = [&](const char* name, ge::TpcKernelImage& t) {
        auto x = ge::load_tpc_elf_text(dir + "/" + name + ".o");
        if (!x) return std::fprintf(stderr, "kernel object %s missing in %s\n", name, dir.c_str()), false;
        t = std::move(*x);
        return true;
    };
    std::mt19937 g(7u);
    h.k = random_side(g), h.v = random_side(g);
    std::normal_distribution<float> n;
    for (uint32_t i = 0u; i < kD * kHeadsMax * kRowsMax; ++i) {
        h.q_bits.push_back(bf16_bits(n(g)));
        h.q.push_back(bf16_value(h.q_bits.back()));
    }
    return get("banz_ring_attn_f8_bf16", h.ring) && get("banz_grouped_mme_tile_bf16", h.tile) && get(banz::attn_softmax_kernel(), h.softmax);
}

// ---- places ----

struct World {
    uint64_t base = 0u, used = 0u, sram = 0u, sram_bytes = 0u;
    std::vector<Region> regions;
    uint64_t code[3] = {}, q = 0u, k = 0u, ks = 0u, v = 0u, vs = 0u, table = 0u, lost_table = 0u, meta = 0u, out = 0u, plan = 0u;
    uint64_t take(uint64_t bytes) {
        const uint64_t va = base + used;
        used += (bytes + 65535u) / 65536u * 65536u;
        regions.push_back({va, bytes});
        return va;
    }
};
constexpr uint64_t kPlanBytes = 1u << 20u;

World make_world(uint64_t base, uint64_t sram, uint64_t sram_bytes) {
    World w;
    w.base = base, w.sram = sram + ge::kSramReservedBottom;
    w.sram_bytes = std::min<uint64_t>(sram_bytes - ge::kSramReservedBottom, 40u << 20u);
    w.regions.push_back({w.sram, w.sram_bytes});
    for (uint64_t& c : w.code) c = w.take(65536u);
    const uint64_t rows = uint64_t(kPool) * kKvMax * kD;
    w.q = w.take(2u * kD * kHeadsMax * kRowsMax);
    w.k = w.take(rows * kD), w.ks = w.take(rows * 4u), w.v = w.take(rows * kD), w.vs = w.take(rows * 4u);
    w.table = w.take(4u * kCols * kRowsMax), w.lost_table = w.take(4u * kCols * kRowsMax), w.meta = w.take(16u * kRowsMax);
    w.out = w.take(2u * kD * kHeadsMax * kRowsMax), w.plan = w.take(kPlanBytes);
    return w;
}

// ---- launches ----

struct Built {
    std::vector<Ops>        chains;
    at::GroupedMmePlan      plan{};
    at::GroupedMmeTemplates t;
    std::vector<int32_t>    lists;     // the plan's item and unit rows, at World::plan
    uint32_t                splits = 0u, launches = 0u;
};

at::GroupedMmeStep step_of(const World& w, const Cell& c) {
    at::GroupedMmeStep s{};
    s.heads = c.heads, s.kv_heads = c.kv, s.head_dim = kD, s.scale = kScale, s.sram_bytes = w.sram_bytes;
    s.ring = at::make_window_ring(c.window, 1u, kD);
    for (uint32_t r = 0u; r < c.rows; ++r) s.row_keys.push_back(uint32_t(position(c, r)) + 1u);
    for (uint32_t& k : s.row_keys) k = c.window > 0u ? std::min(k, c.window) : k;
    return s;
}

bool vector_chain(const World& w, const Cell& c, Built& b) {
    const auto       s = step_of(w, c);
    at::RingAttnStep r{};
    r.heads = c.heads, r.kv_heads = c.kv, r.head_dim = kD, r.rows = c.rows, r.longest = c.keys, r.ring = s.ring, r.scale = kScale;
    const auto p = at::ring_attn_plan(r);
    if (!p.valid() || p.part_bytes + p.stat_bytes > w.sram_bytes) return false;
    const auto f32 = ge::kTpcDtFp32, i32 = ge::kTpcDtInt32, f8 = ge::kTpcDtFp8_143, b16 = ge::kTpcDtBf16;
    const uint32_t blocks = kPool * kKvMax / c.kv;
    Ops ops;
    for (const at::RingAttnPass* pass : {&p.keys, &p.merge}) {
        if (pass == &p.merge && p.splits == 1u) break;
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.wait_before  = ops.empty() ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitTpc;
        op.tpc.kernel_text_hbm_va = w.code[0];
        for (size_t d = 0u; d < 3u; ++d) op.tpc.grid_size[d] = pass->grid[d], op.tpc.box_size[d] = 1u;
        op.tpc.box_size[0] = pass->box_heads;
        op.tpc.srfs.assign(pass->srfs.begin(), pass->srfs.end());
        op.tpc.tensors = {ch::tpc_tensor_4d(w.q, b16, kD, c.heads, c.rows, 1u), ch::tpc_tensor_4d(w.k, f8, kD, kD, c.kv, blocks),
                          ch::tpc_tensor_4d(w.ks, f32, kD, c.kv, blocks, 1u), ch::tpc_tensor_4d(w.v, f8, kD, kD, c.kv, blocks),
                          ch::tpc_tensor_4d(w.vs, f32, kD, c.kv, blocks, 1u), ch::tpc_tensor_2d(c.lost ? w.lost_table : w.table, i32, kCols, c.rows),
                          ch::tpc_tensor_2d(w.meta, i32, 4u, c.rows), ch::tpc_tensor_4d(w.sram, f32, kD, c.heads, c.rows, p.splits),
                          ch::tpc_tensor_4d(w.sram + p.part_bytes, f32, kD, c.heads / 4u, c.rows, p.splits),
                          ch::tpc_tensor_4d(w.out, b16, kD, c.heads, c.rows, 1u)};
        ops.push_back(std::move(op));
    }
    b.splits = p.splits;
    b.chains.push_back(std::move(ops));
    return true;
}

Part part_of(const ge::ChainOpSpec& op, const World& w) {
    if (op.engine_group == ge::kScalGroupMme) return Part::kMatrix;
    if (op.tpc.kernel_text_hbm_va == w.code[2]) return Part::kSoftmax;
    return op.tpc.srfs[0] == 0u ? Part::kGather : Part::kMerge;
}

bool matrix_chains(const World& w, const Cell& c, Built& b, std::string& err) {
    const auto s = step_of(w, c);
    b.plan       = at::grouped_mme_plan(s);
    if (!at::grouped_mme_templates(b.plan, b.t, err)) return false;
    at::GroupedMmeBuffers u{};
    u.q = w.q, u.k = w.k, u.k_scales = w.ks, u.v = w.v, u.v_scales = w.vs, u.table = c.lost ? w.lost_table : w.table, u.meta = w.meta;
    b.lists = b.plan.item_rows;
    b.lists.insert(b.lists.end(), b.plan.unit_rows.begin(), b.plan.unit_rows.end());
    if (b.lists.size() * 4u > kPlanBytes) return err = "the plan's lists are longer than their buffer", false;
    u.items = w.plan, u.units = w.plan + b.plan.item_rows.size() * 4u, u.blocks = kPool * kKvMax / c.kv, u.cols = kCols;
    u.sram = w.sram, u.out = w.out, u.code = w.code[1], u.softmax_code = w.code[2];
    b.chains = at::grouped_mme_ops(b.plan, s, u, b.t);
    if (c.part == Part::kWhole) return true;
    for (Ops& ops : b.chains) {  // one kind of launch, one after the other
        std::erase_if(ops, [&](const auto& op) { return part_of(op, w) != c.part; });
        for (auto& op : ops) op.wait_before = &op == ops.data() ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitAll;
    }
    return true;
}

// The cell's chains; twice: a chain of one part holds its launches two times over (only for cells of one chain).
bool build(const World& w, const Cell& c, bool twice, Built& b, std::string& err) {
    if (!(c.matrix ? matrix_chains(w, c, b, err) : vector_chain(w, c, b))) return err = err.empty() ? "no plan" : err, false;
    if (twice) {
        Ops again = b.chains[0];
        again[0].wait_before = ge::ChainBarrierMode::kWaitAll;
        b.chains[0].insert(b.chains[0].end(), again.begin(), again.end());
    }
    for (Ops& ops : b.chains)
        for (auto& op : ops) op.signal_after = true, ++b.launches;
    return true;
}

// ---- dry replay ----

std::string name_of(const Cell& c) {
    return std::string(c.matrix ? "matrix" : "vector") + " " + kPartName[size_t(c.part)] + (c.lost ? " lost" : "") + (c.window > 0u ? " window" : "");
}

int dry_run(const World& w) {
    int bad = 0;
    for (const Cell& c : cells()) {
        std::string err;
        size_t      launches = 0u, bytes = 0u, single = 0u;  // single: chains a step
        for (const bool twice : {false, true}) {
            Built b;
            if (!err.empty() || (twice && single > 1u) || !build(w, c, twice, b, err)) break;
            single = b.chains.size(), launches = b.launches, bytes = 0u;
            for (const Ops& ops : b.chains) {
                ge::CompiledChainImages img;
                err = err.empty() ? bad_range(w.regions, ops) : err;
                if (err.empty() && !ge::compile_chain_images(ops, ge::ChainSyncConfig{}, options(), img, &err) && err.empty()) err = "chain refused";
                bytes += img.tpc_img.size() + img.mme_img.size();
            }
        }
        bad += err.empty() ? 0 : 1;
        std::printf("DRY %-22s heads %2u rows %2u keys %6u: %s, %zu launches, %zu KiB %s\n", name_of(c).c_str(), c.heads, c.rows, c.keys,
                    err.empty() ? "ok" : "BAD", launches, bytes / 1024u, err.c_str());
    }
    World       small = w;  // planted: a scratch too short for the plan must be found
    Built       b;
    std::string err;
    small.regions[0].bytes = 1u << 20u;
    const bool found = build(w, {32u, 2u, 8u, 14336u, 0u, true}, false, b, err) && !bad_range(small.regions, b.chains[0]).empty();
    std::printf("DRY planted short scratch %s; card memory %.2f GB\n%s\n", found ? "found" : "MISSED", double(w.used) / 1e9, bad == 0 && found ? "DRY PASS" : "DRY FAIL");
    return bad == 0 && found ? 0 : 1;
}

// ---- the host's own sums ----

// One key head's 4 to 16 query heads of one row. Full blocks of one content give one sum, taken as often as it occurs.
void expect_head(const Host& h, const Cell& c, uint32_t row, uint32_t head, std::vector<double>& out) {
    const uint32_t kvh = head * c.kv / c.heads, last = uint32_t(position(c, row));
    const uint32_t first = c.window > 0u && last + 1u > c.window ? last + 1u - c.window : 0u;
    const auto &   k = c.matrix ? h.k.rounded : h.k.exact, &v = c.matrix ? h.v.rounded : h.v.exact;
    const float*   q = &h.q[(size_t(row) * c.heads + head) * kD];
    std::vector<uint32_t> count(size_t(kContents) * kD, 0u);  // how often the row reads each content row
    for (uint32_t lb = first / kD; lb <= last / kD; ++lb) {
        const uint32_t slot = physical(row, c.window > 0u ? lb % (at::make_window_ring(c.window, 1u, kD).ring_rows / kD) : lb) * c.kv + kvh;
        for (uint32_t j = std::max(first, lb * kD) - lb * kD; j <= std::min(last - lb * kD, kD - 1u); ++j) ++count[size_t(slot % kContents) * kD + j];
    }
    std::vector<double> s(count.size(), 0.0);
    double              top = -1e30, sum = 0.0;
    for (size_t r = 0u; r < s.size(); ++r) {
        if (count[r] == 0u) continue;
        for (uint32_t i = 0u; i < kD; ++i) s[r] += double(q[i]) * k[r * kD + i];
        s[r] *= kScale, top = std::max(top, s[r]);
    }
    out.assign(kD, 0.0);
    for (size_t r = 0u; r < s.size(); ++r) {
        if (count[r] == 0u) continue;
        const double p = count[r] * std::exp(s[r] - top);
        sum += p;
        for (uint32_t i = 0u; i < kD; ++i) out[i] += p * v[r * kD + i];
    }
    for (double& x : out) x /= sum;
}

// The worst error of a head against its own size; a lost row must be all NaN. Below 0: a row broke that rule.
double worst_error(const Host& h, const Cell& c, const std::vector<uint16_t>& got) {
    std::vector<double>      worst(c.rows, 0.0);
    std::vector<std::thread> pool;
    for (uint32_t row = 0u; row < c.rows; ++row)
        pool.emplace_back([&, row] {
            std::vector<double> want;
            for (uint32_t head = 0u; head < c.heads; ++head) {
                const uint16_t* g = &got[(size_t(row) * c.heads + head) * kD];
                uint32_t        nans = 0u;
                for (uint32_t i = 0u; i < kD; ++i) nans += std::isnan(bf16_value(g[i])) ? 1u : 0u;
                if (nans != (c.lost && row == 0u ? kD : 0u)) worst[row] = -1.0;
                if (nans != 0u || worst[row] < 0.0) continue;
                expect_head(h, c, row, head, want);
                double d = 0.0, n = 0.0;
                for (uint32_t i = 0u; i < kD; ++i) d += (bf16_value(g[i]) - want[i]) * (bf16_value(g[i]) - want[i]), n += want[i] * want[i];
                worst[row] = std::max(worst[row], std::sqrt(d / n));
            }
        });
    for (auto& t : pool) t.join();
    const auto [lo, hi] = std::minmax_element(worst.begin(), worst.end());
    return *lo < 0.0 ? *lo : *hi;
}

// ---- the card ----

template <typename T, typename Put>
bool put_side(const std::vector<T>& part, const Put& put) {  // the contents over and over: put(offset, data, bytes)
    const uint64_t slots = uint64_t(kPool) * kKvMax, one = part.size() / kContents * sizeof(T);
    std::vector<T> run;
    for (uint32_t i = 0u; i < 8u; ++i) run.insert(run.end(), part.begin(), part.end());
    for (uint64_t s = 0u; s < slots; s += 8u * kContents)
        if (!put(s * one, run.data(), std::min<uint64_t>(8u * kContents, slots - s) * one)) return false;
    return true;
}

template <typename T>
bool upload_side(Dev& d, uint64_t va, const std::vector<T>& part) {
    return put_side(part, [&](uint64_t at, const void* p, uint64_t n) { return upload(d, va + at, p, n); });
}

std::vector<int32_t> table_rows() {
    std::vector<int32_t> table;
    for (uint32_t r = 0u; r < kRowsMax; ++r)
        for (uint32_t c = 0u; c < kCols; ++c) table.push_back(int32_t(physical(r, c)));
    return table;
}

std::vector<int32_t> meta_rows(const Cell& c) {
    std::vector<int32_t> meta;
    for (uint32_t r = 0u; r < c.rows; ++r) meta.insert(meta.end(), {position(c, r) + 1, position(c, r), 0, 0});
    return meta;
}

bool upload_all(Dev& d, const World& w, const Host& h) {
    const auto table = table_rows();
    auto       lost  = table;
    lost[5]   = -1;
    const ge::TpcKernelImage* text[3] = {&h.ring, &h.tile, &h.softmax};
    bool ok = upload(d, w.q, h.q_bits.data(), h.q_bits.size() * 2u) && upload(d, w.table, table.data(), table.size() * 4u) &&
              upload(d, w.lost_table, lost.data(), lost.size() * 4u) && upload_side(d, w.k, h.k.codes) && upload_side(d, w.ks, h.k.scales) &&
              upload_side(d, w.v, h.v.codes) && upload_side(d, w.vs, h.v.scales);
    for (size_t i = 0u; ok && i < 3u; ++i) ok = upload(d, w.code[i], text[i]->text_bytes.data(), text[i]->text_bytes.size());
    d.card.invalidate_tpc_icache();
    return ok;
}

int run_cell(Dev& d, const World& w, const Host& h, const Cell& c, uint32_t reps) {
    Built one, two;
    if (!build(w, c, false, one, d.err)) return std::fprintf(stderr, "%s: %s\n", name_of(c).c_str(), d.err.c_str()), 1;
    const bool slope = one.chains.size() == 1u;
    if (slope && !build(w, c, true, two, d.err)) return 1;
    const auto            meta = meta_rows(c);
    std::vector<uint16_t> out(size_t(kD) * c.heads * c.rows, 0x5A5Au);
    Chains a(d), b(d);
    if (!upload(d, w.meta, meta.data(), meta.size() * 4u) || (c.matrix && !upload(d, w.plan, one.lists.data(), one.lists.size() * 4u)) ||
        !upload(d, w.out, out.data(), out.size() * 2u) || !a.prepare(one.chains) || (slope && !b.prepare(two.chains)))
        return std::fprintf(stderr, "%s: %s\n", name_of(c).c_str(), d.err.c_str()), 1;
    const double t1 = a.p50(reps), t2 = slope && t1 >= 0.0 ? b.p50(reps) : 0.0;
    if (t1 < 0.0 || t2 < 0.0) return std::fprintf(stderr, "ENGINE_STUCK %s: %s\n", name_of(c).c_str(), d.err.c_str()), 3;
    double worst = 0.0;
    if (c.part == Part::kWhole) {
        if (!d.card.memcpy_d2h(d.card.scratch_dev_va(), w.out, out.size() * 2u, nullptr, &d.err)) return 1;
        std::memcpy(out.data(), d.card.scratch_host_ptr(), out.size() * 2u);
        worst = worst_error(h, c, out);
    }
    const bool ok = worst >= 0.0 && worst < kBar;
    std::printf("{\"form\":\"%s\",\"heads\":%u,\"kv\":%u,\"rows\":%u,\"keys\":%u,\"window\":%u,\"tile\":%u,\"waves\":%u,\"splits\":%u,\"launches\":%u,"
                "\"chains\":%zu,\"us\":%.2f,\"with_entry_us\":%.2f,\"worst_error\":%.2e,\"ok\":%s}\n",
                name_of(c).c_str(), c.heads, c.kv, c.rows, c.keys, c.window, one.plan.tile_keys, one.plan.waves, one.splits, one.launches,
                one.chains.size(), slope ? t2 - t1 : t1, t1, worst, ok ? "true" : "false");
    std::fflush(stdout);
    return ok ? 0 : 5;
}

int card_run(const Args& a) {
    Host h;
    if (!load(a.elf, h)) return 1;
    const World  plan = make_world(0u, 0u, ge::kSramTotalBytes);
    const double start = now_us();
    Dev          d;
    if (!d.card.open(a.module, &d.err) || !d.card.init_chain_sync(&d.err)) return std::fprintf(stderr, "open: %s\n", d.err.c_str()), 1;
    ge::HbmAlloc arena = d.card.alloc_hbm(plan.used + 65536u, &d.err);
    if (!arena.valid()) return std::fprintf(stderr, "card memory: %s\n", d.err.c_str()), 1;
    const World w = make_world((arena.dev_va + 65535u) / 65536u * 65536u, d.card.sram_base_addr(), d.card.sram_size_bytes());
    if (!upload_all(d, w, h)) return std::fprintf(stderr, "upload: %s\n", d.err.c_str()), 1;
    std::printf("{\"module\":%u,\"cells\":%zu,\"reps\":%u,\"upload_s\":%.1f}\n", a.module, cells().size(), a.reps, (now_us() - start) / 1e6);
    int    rc = 0;
    size_t done = 0u;
    for (const Cell& c : cells()) {
        if ((now_us() - start) / 1e6 > a.seconds) { rc = rc == 0 ? 6 : rc; break; }
        const int r = run_cell(d, w, h, c, a.reps);
        ++done;
        if (r == 1 || r == 3) return std::printf("{\"verdict\":\"stopped\",\"cells_done\":%zu}\n", done), r;
        rc = r != 0 ? r : rc;
    }
    std::printf("{\"verdict\":\"%s\",\"cells_done\":%zu,\"card_s\":%.1f}\n", rc == 0 ? "inside the bar" : rc == 5 ? "a result outside the bar" : "time was up", done, (now_us() - start) / 1e6);
    d.card.free_hbm(arena);
    d.card.close();
    return rc;
}

// ---- the bench's data and sums against the simulator ----

int judge(const Host& h, const Cell& c, std::FILE* f) {
    std::vector<uint16_t> out(size_t(kD) * c.heads * c.rows);
    const size_t          n  = std::fread(out.data(), 2u, out.size(), f);
    const double          e  = n == out.size() ? worst_error(h, c, out) : -1.0;
    const bool            ok = e >= 0.0 && e < kBar;
    std::printf("SIM %s: worst_error %.2e %s\n", name_of(c).c_str(), e, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 5;
}

int dump_run(const Args& a) {
    Host h;
    if (!load(a.elf, h)) return 1;
    const Cell c{32u, 2u, 4u, a.window > 0u ? 5000u : 2048u, a.window, a.matrix != 0u};
    if (std::FILE* f = std::fopen((a.dump + "/out.bin").c_str(), "rb")) {
        const int rc = judge(h, c, f);
        std::fclose(f);
        return rc;
    }
    const auto put = [&](const char* name) {
        return [path = a.dump + "/" + name](uint64_t at, const void* p, uint64_t n) {
            std::FILE* f = std::fopen(path.c_str(), at == 0u ? "wb" : "ab");
            const bool ok = f != nullptr && std::fwrite(p, 1u, n, f) == n;
            return f != nullptr && std::fclose(f) == 0 && ok;
        };
    };
    const auto     table = table_rows(), meta = meta_rows(c);
    const uint32_t ring = at::make_window_ring(c.window, 1u, kD).ring_rows / kD;
    char           shape[128];
    const int      n = std::snprintf(shape, sizeof shape, "%u %u %u %u %u %u %u %u\n", c.heads, c.kv, c.rows, kPool, kCols, c.window, ring, c.keys);
    const bool ok = put("q_bits.bin")(0u, h.q_bits.data(), 2u * kD * c.heads * c.rows) && put("table.bin")(0u, table.data(), 4u * kCols * c.rows) &&
                    put("meta.bin")(0u, meta.data(), meta.size() * 4u) && put("shape.txt")(0u, shape, uint64_t(n)) &&
                    put_side(h.k.codes, put("kf.bin")) && put_side(h.k.scales, put("ks.bin")) && put_side(h.v.codes, put("vf.bin")) &&
                    put_side(h.v.scales, put("vs.bin"));
    return ok ? 0 : 1;
}

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--dry") { a.dry = true; continue; }
        if (++i >= argc) return false;
        if (k == "--elf" || k == "--dump") { (k == "--elf" ? a.elf : a.dump) = argv[i]; continue; }
        uint32_t* to = k == "--module" ? &a.module : k == "--reps" ? &a.reps : k == "--seconds" ? &a.seconds : k == "--window" ? &a.window : k == "--matrix" ? &a.matrix : nullptr;
        char*     end = nullptr;
        const unsigned long v = std::strtoul(argv[i], &end, 10);
        if (to == nullptr || end == argv[i] || *end != '\0' || v > 4096u) return false;
        *to = uint32_t(v);
    }
    return !a.elf.empty() && a.reps >= 10u;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) return std::fprintf(stderr, "usage: --dry | --dump DIR | --module 4..7, --elf DIR [--reps R] [--seconds S]\n"), 2;
    if (a.dry) {
        Host h;
        return load(a.elf, h) ? dry_run(make_world(0x1001000000000000ull, ge::kGaudi2SramBaseAddr, ge::kSramTotalBytes)) : 1;
    }
    if (!a.dump.empty()) return dump_run(a);
    if (a.module < 4u || a.module > 7u) return std::fprintf(stderr, "refuse: module %u: test modules 4 to 7 only (0 to 3 are live)\n", a.module), 2;
    return card_run(a);
}
