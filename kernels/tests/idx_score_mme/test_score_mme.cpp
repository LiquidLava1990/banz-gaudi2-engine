// A/B of decode indexer scoring in the vendor TPC simulator: banz_dsv41_idx_score_bf16 (live) against the score ops
// the executor builds (banz/core/key_search/idx_exec.hpp idx_exec_score_ops over banz/core/key_search/idx_score_mme_jobs.hpp's records), run as the
// card runs them: every TPC op (banz_dsv41_idx_k_gather_bf16 into the one SRAM key tile,
// banz_dsv41_idx_mme_reduce_bf16 reading the one SRAM dots buffer at the record's column offset and the job's row
// stride, fills) with the executor's own descriptors, SRFs, index space and box_size slices of 24 TPCs, in op order;
// the matrix jobs on the host (FP32 plain loop, A at the executor's q address, B the key tile, C at its dots address,
// pitch N). Tile and dots start 0x5A and keep the last op's bytes, as SRAM does. The whole scores buffer [S, R] (0x5A
// filled) must be equal byte for byte, rows the live kernel skips and bytes past a row's tiles untouched. Keys BF16
// pages (the live layout; FP4 pages, BANZ_DSV41_KV_QUANT=1, are off in the live env and not covered). Inputs FP4 at
// block spread 2 (order free, the dot order is the host rule's subject). Cycles: live boxes of 4 rows; new TPC boxes.
//   test_score_mme [wide]                                prints the case names (wide: the 24 and 48 row set)
//   test_score_mme <sim .so> <score.o> <gather.o> <reduce.o> <case> <seed> [plant]
// Case <layer>_<tokens>_<rows>_<heads>_<data>: layer r2 (ratio 2), r1 (ratio 1), cl (ratio 1, candidates, MC 2048);
// data one (one chat, one table, one candidate list), chats (chats of 6 rows, own tables, lengths of half the tokens
// up to all, candidate lists a row), pad (one chat, row 1 position -1), mix (chats of 6 rows at the kMix parts of the
// tokens, short beside long, each ending inside a block, own paged tables as long as the chat, lists a row), mixs (mix
// with one list a chat). plant: bounds rounded up to a block of 8 (the control).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../sim_ab.hpp"
#include "banz/core/key_search/idx_exec.hpp"
#include "banz/core/key_search/idx_score_mme_jobs.hpp"

namespace {

constexpr uint32_t kDim = 128u, kMc = 2048u;
constexpr uint64_t kGatherText = 1u, kReduceText = 2u;  // kernel handles the executor carries; the test maps them

struct Case {
    std::string           layer, data;
    uint32_t              tokens = 0u, rows = 0u, heads = 0u, blocks = 0u;
    banz::IdxMmeLaunch    l;
    std::vector<uint16_t> q, w, keys;  // q [128, H, R], w [H, R], keys [128, B, 1, blocks]
    float                 w_scale = 0.0f;
};

uint32_t up(uint32_t v, uint32_t m) { return (v + m - 1u) / m * m; }

float bf(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

void fp4_vector(std::mt19937& g, uint16_t* out, int base) {
    static const float kV[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (uint32_t b = 0u; b < kDim / 32u; ++b) {
        const int e = base + int(g() % 3u);
        for (uint32_t d = 0u; d < 32u; ++d) {
            const float x = kV[g() % 8u] * std::ldexp(1.0f, e);
            out[32u * b + d] = simab::to_bf16((g() & 1u) != 0u ? -x : x);
        }
    }
}

// Ascending candidate blocks below ceil(C / 8): at most MC, the last one kept, -1 after.
void cand_row(std::mt19937& g, uint32_t C, int32_t* out) {
    const uint32_t       nb = (C + 7u) / 8u, take = std::min(nb, kMc);
    std::vector<int32_t> b(nb);
    std::iota(b.begin(), b.end(), 0);
    if (take < nb) {
        std::shuffle(b.begin(), b.end() - 1, g);
        std::swap(b[take - 1u], b[nb - 1u]);
    }
    std::sort(b.begin(), b.begin() + take);
    for (uint32_t j = 0u; j < kMc; ++j) out[j] = j < take ? b[j] : -1;
}

// One chat of a case: its first row, its rows and its length in tokens.
struct Chat {
    uint32_t r0 = 0u, n = 0u, len = 0u;
};

// Lengths of the mixed chats as parts of the case's tokens, short beside long (24 rows take the first four).
constexpr float kMix[8] = {1.0f, 0.0023f, 0.125f, 0.031f, 0.5f, 0.0625f, 0.75f, 0.25f};

bool mixed(const Case& c) { return c.data == "mix" || c.data == "mixs"; }

// Length of chat k: the case's tokens (one, pad), at least half of them (chats), or its kMix part ending inside a
// block of 128 tokens (mix).
uint32_t chat_len(const Case& c, std::mt19937& g, uint32_t k, uint32_t n) {
    if (mixed(c)) return std::max(n + 64u, uint32_t(kMix[k % 8u] * float(c.tokens)) - 1u - uint32_t(g() % 126u));
    return c.data == "chats" ? c.tokens - uint32_t(g() % std::max(1u, c.tokens / 2u)) : c.tokens;
}

// Chats of the case (6 rows each for chats and mix, one chat else); the positions of a chat's rows end at its length.
std::vector<Chat> chat_rows(Case& c, std::mt19937& g) {
    std::vector<Chat>   chats;
    banz::IdxMmeLaunch& l    = c.l;
    const uint32_t      size = c.data == "chats" || mixed(c) ? 6u : c.rows;
    l.positions.assign(c.rows, -1);
    for (uint32_t r0 = 0u; r0 < c.rows; r0 += size) {
        const uint32_t n = std::min(c.rows - r0, size);
        chats.push_back({r0, n, chat_len(c, g, uint32_t(chats.size()), n)});
        for (uint32_t i = 0u; i < n; ++i) l.positions[r0 + i] = int32_t(chats.back().len) - int32_t(n) + int32_t(i);
    }
    if (c.data == "pad" && c.rows > 1u) l.positions[1] = -1;
    return chats;
}

// Candidate lists: a row's own (chats, mix), one a chat from its last row (mixs), one for the launch (one, pad).
void cand_lists(Case& c, std::mt19937& g, const std::vector<Chat>& chats) {
    banz::IdxMmeLaunch& l = c.l;
    l.cand.assign(size_t(c.rows) * kMc, -1);
    for (uint32_t r = 0u; r < c.rows; ++r) cand_row(g, banz::idx_row_compressed(l, r), &l.cand[size_t(r) * kMc]);
    const bool own = c.data == "chats" || c.data == "mix";
    for (const Chat& ch : chats) {
        const uint32_t src = c.data == "mixs" ? ch.r0 + ch.n - 1u : c.rows - 1u;
        for (uint32_t r = ch.r0; r < ch.r0 + ch.n && !own; ++r) {
            if (r != src) std::copy_n(&l.cand[size_t(src) * kMc], kMc, &l.cand[size_t(r) * kMc]);
        }
    }
}

// Own shuffled pool blocks a chat (as many as its length needs, -1 after), keys of every pool row, candidate lists.
void tables(Case& c, std::mt19937& g, const std::vector<Chat>& chats) {
    banz::IdxMmeLaunch& l = c.l;
    l.table_width         = c.tokens / l.ratio / l.block_rows + 2u;
    l.block_tables.assign(size_t(c.rows) * l.table_width, -1);
    for (const Chat& ch : chats) {
        const uint32_t       used = std::min(l.table_width, ch.len / l.ratio / l.block_rows + 2u);
        std::vector<int32_t> perm(used);
        std::iota(perm.begin(), perm.end(), int32_t(c.blocks));
        std::shuffle(perm.begin(), perm.end(), g);
        c.blocks += used;
        for (uint32_t r = ch.r0; r < ch.r0 + ch.n; ++r) std::copy(perm.begin(), perm.end(), &l.block_tables[size_t(r) * l.table_width]);
    }
    c.keys.resize(size_t(c.blocks) * l.block_rows * kDim);
    for (size_t i = 0u; i < size_t(c.blocks) * l.block_rows; ++i) fp4_vector(g, &c.keys[i * kDim], -2);
    if (l.use_cand) cand_lists(c, g, chats);
}

bool parse(const std::string& name, uint32_t seed, Case& c) {
    char layer[8] = {}, data[8] = {};
    if (std::sscanf(name.c_str(), "%7[a-z0-9]_%u_%u_%u_%7s", layer, &c.tokens, &c.rows, &c.heads, data) != 5) return false;
    c.layer = layer;
    c.data  = data;
    std::mt19937        g(seed * 7919u + c.tokens + c.rows * 31u + c.heads);
    banz::IdxMmeLaunch& l = c.l;
    l.world       = 1u;
    l.index_heads = c.heads;
    l.ratio       = c.layer == "r2" ? 2u : 1u;
    l.block_rows  = 128u / l.ratio;
    l.use_cand    = c.layer == "cl";
    l.cand_blocks = l.use_cand ? kMc : 0u;
    tables(c, g, chat_rows(c, g));
    uint32_t nmax = 128u;
    for (uint32_t r = 0u; r < c.rows; ++r) nmax = std::max(nmax, banz::idx_row_reach(l, r));
    l.slots = nmax <= 2048u ? up(nmax, 128u) : up(nmax, 512u);
    c.q.resize(size_t(kDim) * c.heads * c.rows);
    for (size_t i = 0u; i < size_t(c.heads) * c.rows; ++i) fp4_vector(g, &c.q[i * kDim], -4);
    for (uint32_t i = 0u; i < c.heads * c.rows; ++i) c.w.push_back(simab::to_bf16(float(int(g() % 401u) - 100) / 100.0f));
    c.w_scale = 1.0f / std::sqrt(float(c.heads)) / std::sqrt(float(kDim));
    return true;
}

uint32_t f32_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    return u;
}

// The shared inputs of a bench: q, w, positions, block tables, keys, candidates, scores.
struct Inputs {
    tsim::Tensor q, w, pos, bt, keys, cand, scores;
    int          scores_region = -1;
};

Inputs add_inputs(simab::Bench& b, const Case& c) {
    using tsim::Dt;
    const banz::IdxMmeLaunch& l = c.l;
    const std::vector<int32_t> cand = l.use_cand ? l.cand : std::vector<int32_t>(size_t(16u) * c.rows, -1);
    Inputs in;
    in.q    = simab::ten(simab::add_vec(b, c.q, false), Dt::BF16, {kDim, c.heads, c.rows});
    // The reduce reads its BF16 weight as 4 bytes (idx_bf16_load_w_scalar), 2 past the last one: 64 bytes of slack, as
    // the weight buffer has inside its arena on the card.
    std::vector<uint16_t> w = c.w;
    w.resize(w.size() + 32u, 0u);
    in.w    = simab::ten(simab::add_vec(b, w, false), Dt::BF16, {c.heads, c.rows});
    in.pos  = simab::ten(simab::add_vec(b, l.positions, false), Dt::I32, {c.rows});
    in.bt   = simab::ten(simab::add_vec(b, l.block_tables, false), Dt::I32, {l.table_width, c.rows});
    in.keys = simab::ten(simab::add_vec(b, c.keys, false), Dt::BF16, {kDim, l.block_rows, 1u, c.blocks});
    in.cand = simab::ten(simab::add_vec(b, cand, false), Dt::I32, {l.use_cand ? kMc : 16u, c.rows});
    in.scores_region = b.mem.add(size_t(l.slots) * c.rows * 2u, true, 0x5A);
    in.scores        = simab::ten(in.scores_region, Dt::BF16, {l.slots, c.rows});
    return in;
}

// One TPC box of b's launch; the simulator fetches the program through mem.text.
uint64_t box(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, const std::array<int, 5>& off,
             const std::array<int, 5>& size) {
    b.mem.text       = &text;
    const uint64_t n = tsim::run_box(api, b.mem, text, b.launch, off, size, nullptr);
    b.mem.text       = nullptr;
    return n;
}

std::vector<uint8_t> region_bytes(const simab::Bench& b, int r) {
    const auto& reg = b.mem.regions[size_t(r)];
    return std::vector<uint8_t>(reg.data(), reg.data() + reg.bytes);
}

// Live: idx_score_bf16 over {S / 128, R} in boxes of 4 rows.
uint64_t run_live(const tsim::Api& api, const Case& c, const std::vector<uint8_t>& text, std::vector<uint8_t>& out) {
    simab::Bench   b;
    const Inputs   in = add_inputs(b, c);
    const uint32_t st = c.l.slots / 128u;
    b.launch = {{in.q, in.w, in.pos, in.bt, in.keys, in.cand, in.scores},
                {c.l.ratio, c.l.use_cand ? 1u : 0u, f32_bits(c.w_scale)}, {st, c.rows, 1u, 1u, 1u}};
    uint64_t n = 0u;
    for (uint32_t r = 0u; r < c.rows; r += 4u) {
        n += box(api, b, text, {0, int(r), 0, 0, 0}, {int(st), int(std::min(4u, c.rows - r)), 1, 1, 1});
    }
    out = region_bytes(b, in.scores_region);
    return simab::clean(b) ? n : UINT64_MAX;
}

// The card descriptor of a simulator tensor (idx_score's bound tensors as the executor gets them).
::ge::BlockTpcTensor block_of(const simab::Bench& b, const tsim::Tensor& t) {
    const tsim::HwDesc   d = tsim::make_desc(t, b.mem.regions[size_t(t.region)].va + t.offset);
    ::ge::BlockTpcTensor o{};
    o.base_addr_low  = uint32_t(d.base);
    o.base_addr_high = uint32_t(d.base >> 32u);
    o.padding_value  = d.pad_value;
    o.tensor_config  = d.config;
    uint32_t* dims   = &o.dim_0_size;  // size, stride pairs of dims 0 to 4
    for (uint32_t i = 0u; i < 5u; ++i) {
        dims[2u * i]      = d.dim[i].size;
        dims[2u * i + 1u] = d.dim[i].stride;
    }
    return o;
}

// The region holding va and the byte offset of va in it.
std::pair<int, uint64_t> locate(const simab::Bench& b, uint64_t va) {
    for (size_t r = 0u; r < b.mem.regions.size(); ++r) {
        const auto& reg = b.mem.regions[r];
        if (va >= reg.va && va < reg.va + reg.bytes) return {int(r), va - reg.va};
    }
    throw std::runtime_error("address outside every region");
}

// A card descriptor as the simulator tensor it describes: region by address, the offset inside it.
tsim::Tensor sim_of(const simab::Bench& b, const ::ge::BlockTpcTensor& t) {
    tsim::Tensor s;
    std::tie(s.region, s.offset) = locate(b, (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low);
    s.dt              = tsim::Dt(t.tensor_config & 0xFu);
    s.rank            = ((t.tensor_config >> 16u) & 7u) + 1u;
    s.pad             = t.padding_value;
    const uint32_t* d = &t.dim_0_size;
    for (uint32_t i = 0u; i < 5u; ++i) {
        s.size[i]   = d[2u * i];
        s.stride[i] = i < s.rank ? d[2u * i + 1u] : 0u;
    }
    return s;
}

// A TPC op as the card runs it: its tensors, SRFs and index space, one box_size slice of dim 0 a TPC.
uint64_t run_tpc(const tsim::Api& api, simab::Bench& b, const ::ge::TpcLaunchParams& tp,
                 const std::vector<uint8_t>& text) {
    b.launch.tensors.clear();
    for (const auto& t : tp.tensors) b.launch.tensors.push_back(sim_of(b, t));
    b.launch.srfs = tp.srfs;
    for (uint32_t i = 0u; i < 5u; ++i) b.launch.grid[i] = tp.grid_size[i];
    uint64_t       n = 0u;
    const uint32_t items = tp.grid_size[0], step = std::max(1u, tp.box_size[0]);
    for (uint32_t off = 0u; off < items; off += step) {
        n += box(api, b, text, {int(off), 0, 0, 0, 0}, {int(std::min(step, items - off)), 1, 1, 1, 1});
    }
    return n;
}

// A matrix job on the host: C FP32 [M, N] at its address (pitch N) = A BF16 [M, 128] times B BF16 [N, 128]^T.
void run_mme(simab::Bench& b, const ::ge::ChainOpSpec& op, const banz::IdxMmeShape& sh) {
    const auto [ra, oa] = locate(b, op.mme_addr_a);
    const auto [rb, ob] = locate(b, op.mme_addr_b);
    const auto [rc, oc] = locate(b, op.mme_addr_c);
    const uint8_t* a = b.mem.regions[size_t(ra)].data() + oa;
    const uint8_t* k = b.mem.regions[size_t(rb)].data() + ob;
    uint8_t*       c = b.mem.regions[size_t(rc)].data() + oc;
    for (uint32_t i = 0u; i < sh.m; ++i) {
        for (uint32_t j = 0u; j < sh.n; ++j) {
            float acc = 0.0f;
            for (uint32_t d = 0u; d < kDim; ++d) {
                uint16_t x = 0u, y = 0u;
                std::memcpy(&x, a + (size_t(i) * kDim + d) * 2u, 2u);
                std::memcpy(&y, k + (size_t(j) * kDim + d) * 2u, 2u);
                acc += bf(x) * bf(y);
            }
            std::memcpy(c + (size_t(i) * sh.n + j) * 4u, &acc, 4u);
        }
    }
}

// The control: bounds rounded up to a block of 8.
void plant_round8(banz::IdxMmeJobs& j) {
    for (const auto& rr : j.reduces) {
        if (rr.mat == banz::kIdxMmeNoMat) continue;
        for (uint32_t r = 0u; r < j.rows; ++r) {
            int32_t& v = j.bounds[size_t(rr.bounds) * j.rows + r];
            if (v > 0) v = (v + 7) / 8 * 8;
        }
    }
}

// Scratch as the caller makes it: SRAM key tile and dots (0x5A, stale between ops), the bound arrays uploaded.
banz::IdxExecScratch add_scratch(simab::Bench& b, const banz::IdxMmeJobs& j) {
    const banz::IdxExecSizes z = banz::idx_exec_sizes(1024u, j.rows, 1u, uint32_t(j.bounds.size() / j.rows));
    banz::IdxExecScratch     s;
    s.sram_tile = b.mem.regions[size_t(b.mem.add(z.sram_tile, true, 0x5A))].va;
    s.sram_dots = b.mem.regions[size_t(b.mem.add(z.sram_dots, true, 0x5A))].va;
    s.bounds    = b.mem.regions[size_t(simab::add_vec(b, j.bounds, false))].va;
    return s;
}

// The executor's score ops (banz/core/key_search/idx_exec.hpp idx_exec_score_ops) run in order: TPC ops in the simulator with the
// descriptors and SRFs the executor built, matrix jobs on the host at the executor's addresses.
uint64_t run_ops(const tsim::Api& api, simab::Bench& b, const std::vector<::ge::ChainOpSpec>& ops,
                 const banz::IdxMmeJobs& j, const std::vector<::ge::MmeDescriptorTemplate>& tmpls,
                 const std::vector<uint8_t>& gather, const std::vector<uint8_t>& reduce) {
    uint64_t n = 0u;
    for (const auto& op : ops) {
        if (op.engine_group == ::ge::kScalGroupMme) {
            run_mme(b, op, j.shapes[size_t(op.mme_tmpl - tmpls.data())]);
        } else {
            n += run_tpc(api, b, op.tpc, op.tpc.kernel_text_hbm_va == kGatherText ? gather : reduce);
        }
    }
    return n;
}

// New: the plan's records as the executor launches them; returns gather plus reduce cycles, counts in recs.
uint64_t run_new(const tsim::Api& api, const Case& c, const std::vector<uint8_t>& gather, const std::vector<uint8_t>& reduce,
                 bool plant, std::vector<uint8_t>& out, std::string& recs) {
    const banz::IdxMmePlan p = banz::plan_idx_score_mme(c.l, true, 128u);
    banz::IdxMmeJobs       j = banz::build_idx_mme_jobs(c.l, p, banz::idx_mme_bounds_valid(c.l));
    if (!j.ready) {
        recs = "refused: " + j.why;
        return UINT64_MAX;
    }
    if (plant) plant_round8(j);
    simab::Bench                                 b;
    const Inputs                                 in = add_inputs(b, c);
    const std::vector<::ge::MmeDescriptorTemplate> tmpls(j.shapes.size());
    const banz::IdxExecKernels k{{kGatherText, 0u, false}, {kReduceText, 0u, false}, {}, &tmpls};
    banz::IdxExecScoreIn         e{b.mem.regions[size_t(in.q.region)].va, block_of(b, in.w), block_of(b, in.bt),
                                   block_of(b, in.keys), block_of(b, in.cand), block_of(b, in.scores), f32_bits(c.w_scale)};
    std::string                  why;
    const auto ops = banz::idx_exec_score_ops(c.l, j, e, add_scratch(b, j), k, &why);
    if (ops.empty()) {
        recs = why;
        return UINT64_MAX;
    }
    const uint64_t n = run_ops(api, b, ops, j, tmpls, gather, reduce);
    recs = "groups " + std::to_string(p.groups.size()) + " ops " + std::to_string(ops.size()) + " gathers " +
           std::to_string(j.gathers.size()) + " mats " + std::to_string(j.mats.size()) + " reduces " +
           std::to_string(j.reduces.size());
    out = region_bytes(b, in.scores_region);
    return simab::clean(b) ? n : UINT64_MAX;
}

// Cases kept: one chat only at 1 row; 32 heads at 1, 6 and 48 rows; at 55K tokens 8 heads, and past 6 rows mixed
// chats only (the simulator's live kernel is slow there).
bool kept(uint32_t tokens, uint32_t rows, uint32_t heads, const std::string& data) {
    if (rows == 1u && data != "one") return false;
    if (heads == 32u && (rows == 12u || rows == 24u)) return false;
    return tokens < 55329u || (heads == 8u && (rows <= 6u || data == "chats"));
}

std::vector<std::string> names() {
    std::vector<std::string> out;
    for (const char* layer : {"r2", "r1", "cl"}) {
        for (uint32_t tokens : {300u, 4096u, 55329u}) {
            for (uint32_t rows : {1u, 6u, 12u, 24u, 48u}) {
                for (uint32_t heads : {8u, 32u}) {
                    for (const char* data : {"one", "chats", "pad"}) {
                        if (!kept(tokens, rows, heads, data)) continue;
                        out.push_back(std::string(layer) + "_" + std::to_string(tokens) + "_" + std::to_string(rows) + "_" +
                                      std::to_string(heads) + "_" + data);
                    }
                }
            }
        }
    }
    return out;
}

}  // namespace

// The wide cases: 4 and 8 mixed chats (24, 48 rows) up to 64K and 128K tokens on every layer kind, candidate lists a
// row's own (mix) or one a chat (mixs); and one chat's 6 rows at 16K, 32K and 64K with one list (one) or a list a row
// (chats) on the candidate layer; 16 and 24 mixed chats (96, 144 rows) at 16K and 64K on every layer kind.
std::vector<std::string> wide_names() {
    std::vector<std::string> out;
    for (uint32_t tokens : {65536u, 131072u}) {
        for (uint32_t rows : {24u, 48u}) {
            for (const char* kind : {"r2_%u_%u_8_mix", "r1_%u_%u_8_mix", "cl_%u_%u_8_mix", "cl_%u_%u_8_mixs"}) {
                char name[48];
                std::snprintf(name, sizeof(name), kind, tokens, rows);
                out.push_back(name);
            }
        }
    }
    for (uint32_t tokens : {16384u, 32768u, 65536u}) {
        for (const char* data : {"one", "chats"}) out.push_back("cl_" + std::to_string(tokens) + "_6_8_" + data);
    }
    for (uint32_t tokens : {16384u, 65536u}) {
        for (uint32_t rows : {96u, 144u}) {
            for (const char* kind : {"r2_%u_%u_8_mix", "r1_%u_%u_8_mix", "cl_%u_%u_8_mix", "cl_%u_%u_8_mixs"}) {
                char name[48];
                std::snprintf(name, sizeof(name), kind, tokens, rows);
                out.push_back(name);
            }
        }
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc <= 2) {
        const bool wide = argc == 2 && std::strcmp(argv[1], "wide") == 0;
        for (const auto& n : wide ? wide_names() : names()) std::printf("%s\n", n.c_str());
        return 0;
    }
    Case c;
    if ((argc != 7 && argc != 8) || !parse(argv[5], uint32_t(std::atoi(argv[6])), c)) {
        std::fprintf(stderr, "usage: test_score_mme <sim> <score.o> <gather.o> <reduce.o> <case> <seed> [plant]\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto score = tsim::elf_text(argv[2]), gather = tsim::elf_text(argv[3]), reduce = tsim::elf_text(argv[4]);
    std::vector<uint8_t> la, lb;
    std::string          recs;
    const uint64_t na = run_live(api, c, score, la), nb = run_new(api, c, gather, reduce, argc == 8, lb, recs);
    size_t diff = 0u, first = SIZE_MAX;
    for (size_t i = 0u; i < la.size() && i < lb.size(); ++i) {
        if (la[i] != lb[i] && first == SIZE_MAX) first = i;
        diff += la[i] != lb[i] ? 1u : 0u;
    }
    const bool ok = la.size() == lb.size() && diff == 0u && na != UINT64_MAX && nb != UINT64_MAX;
    std::printf("case %s seed %s S %u %s live %llu new %llu diff %zu first %lld %s\n", argv[5], argv[6], c.l.slots,
                recs.c_str(), (unsigned long long)na, (unsigned long long)nb, diff,
                first == SIZE_MAX ? -1LL : (long long)first, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}
