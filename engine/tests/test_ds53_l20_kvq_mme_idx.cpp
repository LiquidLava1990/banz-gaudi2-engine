// SPDX-License-Identifier: Apache-2.0
// The matrix key index over 4 bit key pages (BANZ_DSV41_KV_QUANT=1 beside BANZ_DSV41_MME_IDX=1), no card.
//   rules <repo>   which key pools the two matrix paths take, the launches of a tile, the SRAM banks, the kernel names
//   list           the simulator case names
//   sim <libtpcsim.so> <elf folder> <case> [control]
// A sim case makes one set of keys twice, as BF16 blocks and as the 4 bit pages of kv_page_fp4.hpp (pages apart by a whole
// page, everything between them noise), then runs one path's own ops over both: the ops the engine builds, every TPC op
// through its compiled kernel in the vendor simulator with the op's descriptors, SRFs and boxes, the matrix jobs on the
// host at the ops' addresses. The two scores buffers must be equal byte for byte, and in the FP8 path the FP8 key tiles
// too. `control` flips one stored code of a key that is read: the scores must then differ.
// Case <path>_<layer>_<tokens>_<rows>_<chats>:
//   path   fp8 (mme_idx.hpp, layer by layer), bf16 (mme_indexer.hpp, layer by layer), dd (idx_exec.hpp, direct decode)
//   layer  r2 (ratio 2), r1 (ratio 1), cl (ratio 1, candidate blocks)
//   chats  one (one chat, its blocks in order), pool (one of three chats, blocks shuffled in the pool), mix (rows of
//          several chats of different lengths; no fp8, which leaves such steps to the score kernel)
#include "banz/core/chain/slot_waits.hpp"
#include "banz/core/key_search/idx_exec.hpp"
#include "banz/core/key_search/idx_score_mme_jobs.hpp"
#include "banz/core/key_search/mme_idx.hpp"
#include "banz/core/key_search/mme_indexer.hpp"

#include "../../kernels/tests/sim_ab.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace ks = banz::core::key_search;
namespace at = banz::core::attention;
using Ops    = std::vector<::ge::ChainOpSpec>;

constexpr uint32_t kDim = 128u, kPageBytes = 128u * 890u, kSramBytes = 47u << 20u;
// Text addresses the ops carry, and the ELF behind each.
constexpr uint64_t kQuantText = 0x100u, kUnpackText = 0x200u, kReduceF32Text = 0x300u, kGatherText = 0x400u, kReduceBfText = 0x500u;

int g_fails = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

// ---- the keys, as BF16 blocks and as 4 bit pages ----

constexpr float kCode[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

struct Keys {
    uint32_t              rows = 0u, blocks = 0u, offset = 0u;  // rows a block; offset: the key block in its page
    std::vector<uint16_t> bf16;                                 // [blocks][rows][128]
    std::vector<uint8_t>  pages;                                // [blocks][kPageBytes]
};

void store_key(Keys& k, uint32_t block, uint32_t row, std::mt19937& g) {
    uint16_t* bf   = &k.bf16[(size_t(block) * k.rows + row) * kDim];
    uint8_t*  page = &k.pages[size_t(block) * kPageBytes + k.offset];
    uint8_t*  code = page + size_t(row / 4u) * at::kKvqLine + 64u * (row % 4u);
    uint8_t*  scale = page + size_t(k.rows / 4u + row / 64u) * at::kKvqLine + 4u * (row % 64u);
    std::fill_n(code, 64u, uint8_t(0u));
    for (uint32_t d = 0u; d < 4u; ++d) {
        const int e = int(g() % 9u) - 6;
        scale[d]    = uint8_t(127 + e);
        for (uint32_t i = 0u; i < 32u; ++i) {
            uint32_t c = g() % 16u;
            if (c == 8u) c = 0u;  // a zero is code 0
            code[2u * i + d / 2u] = uint8_t(code[2u * i + d / 2u] | (c << (4u * (d % 2u))));
            const float v         = std::ldexp(kCode[c & 7u], e);
            bf[32u * d + i]       = simab::to_bf16((c & 8u) != 0u ? -v : v);
        }
    }
}

Keys make_keys(uint32_t rows, uint32_t blocks, std::mt19937& g) {
    Keys k;
    k.rows   = rows;
    k.blocks = blocks;
    k.offset = at::kvq_latent_block_bytes(rows);
    k.bf16.resize(size_t(blocks) * rows * kDim);
    k.pages.resize(size_t(blocks) * kPageBytes);
    for (uint8_t& b : k.pages) b = uint8_t(g());
    for (uint32_t b = 0u; b < blocks; ++b) {
        for (uint32_t r = 0u; r < rows; ++r) store_key(k, b, r, g);
    }
    return k;
}

// ---- a case ----

struct Chat {
    uint32_t r0 = 0u, n = 0u, len = 0u;  // first row, real rows, tokens stored with its last row
};

struct Case {
    std::string           path, layer, chats;
    uint32_t              tokens = 0u, rows = 0u, real = 0u, heads = 8u, ratio = 1u, mb = 0u, mc = 0u, slots = 0u;
    bool                  cand = false;
    std::vector<Chat>     chat;
    std::vector<int32_t>  positions, slot_of, tables, cands;
    std::vector<uint16_t> q, w;
    Keys                  keys;
};

uint32_t up(uint32_t v, uint32_t m) { return (v + m - 1u) / m * m; }

void place_chats(Case& c) {
    const uint32_t per = c.path == "dd" ? 6u : 64u;
    if (c.chats != "mix") {
        c.real = c.path == "dd" ? c.rows : c.rows - 5u;  // the last rows of a prompt piece are padding
        c.chat = {{0u, c.real, c.tokens}};
    } else {
        c.real = c.rows;
        for (uint32_t r0 = 0u; r0 < c.rows; r0 += per) {
            const uint32_t n = std::min(per, c.rows - r0);
            c.chat.push_back({r0, n, std::max(n + 40u, c.tokens / (uint32_t(c.chat.size()) + 1u) - 17u)});
        }
    }
    c.positions.assign(c.rows, -1);
    c.slot_of.assign(c.rows, -1);
    for (size_t k = 0u; k < c.chat.size(); ++k) {
        for (uint32_t i = 0u; i < c.chat[k].n; ++i) {
            c.positions[c.chat[k].r0 + i] = int32_t(c.chat[k].len - c.chat[k].n + i);
            c.slot_of[c.chat[k].r0 + i]   = int32_t(k);
        }
    }
}

// Every chat's blocks in the pool (and for `pool` two more chats' between them), in the table row of each of its rows.
void place_blocks(Case& c, std::mt19937& g) {
    const uint32_t rows = 128u / c.ratio;
    c.mb                = c.tokens / c.ratio / rows + 2u;
    const size_t         owners = c.chats == "pool" ? 3u : c.chat.size();
    std::vector<int32_t> ids(owners * c.mb);
    std::iota(ids.begin(), ids.end(), 0);
    if (c.chats != "one") std::shuffle(ids.begin(), ids.end(), g);
    c.tables.assign(size_t(c.rows) * c.mb, -1);
    for (uint32_t r = 0u; r < c.rows; ++r) {
        const size_t owner = c.chats == "pool" ? 1u : size_t(std::max(c.slot_of[r], 0));
        std::copy_n(&ids[owner * c.mb], c.mb, &c.tables[size_t(r) * c.mb]);
    }
    c.keys = make_keys(rows, uint32_t(ids.size()), g);
}

// Ascending candidate blocks of a chat from its last real row's reach; a shorter row's list is that list's prefix.
void place_cands(Case& c, std::mt19937& g) {
    c.mc = c.cand ? 512u : 16u;
    c.cands.assign(size_t(c.rows) * c.mc, -1);
    if (!c.cand) return;
    for (const Chat& ch : c.chat) {
        const uint32_t       first = (ch.len - ch.n + 1u) / 8u;  // whole blocks every row of the chat reaches
        std::vector<int32_t> b(first);
        std::iota(b.begin(), b.end(), 0);
        std::shuffle(b.begin(), b.end(), g);
        b.resize(std::min<size_t>(first, c.mc - 20u));
        std::sort(b.begin(), b.end());
        for (uint32_t r = ch.r0; r < ch.r0 + ch.n; ++r) std::copy(b.begin(), b.end(), &c.cands[size_t(r) * c.mc]);
    }
}

Case make_case(const std::string& name) {
    Case c;
    char path[8] = {}, layer[8] = {}, chats[8] = {};
    if (std::sscanf(name.c_str(), "%7[a-z0-9]_%7[a-z0-9]_%u_%u_%7s", path, layer, &c.tokens, &c.rows, chats) != 5) {
        throw std::runtime_error("bad case " + name);
    }
    c.path  = path;
    c.layer = layer;
    c.chats = chats;
    c.ratio = c.layer == "r2" ? 2u : 1u;
    c.cand  = c.layer == "cl";
    std::mt19937 g(c.tokens * 31u + c.rows * 7u + uint32_t(c.path.size() + c.chats.size()));
    place_chats(c);
    place_blocks(c, g);
    place_cands(c, g);
    uint32_t reach = 0u;
    for (int32_t p : c.positions) reach = std::max(reach, uint32_t(p + 1) / c.ratio);
    c.slots = up(c.cand ? std::min(reach, c.mc * 8u) : reach, 128u);
    c.q.resize(size_t(c.rows) * c.heads * kDim);
    for (size_t b = 0u; b < c.q.size() / 32u; ++b) {
        const int e = int(g() % 3u) - 4;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const float v    = std::ldexp(kCode[g() % 8u], e);
            c.q[32u * b + i] = simab::to_bf16((g() & 1u) != 0u ? -v : v);
        }
    }
    for (uint32_t i = 0u; i < c.rows * c.heads; ++i) c.w.push_back(simab::to_bf16(float(int(g() % 401u) - 100) / 100.0f));
    c.w.resize(c.w.size() + 32u, uint16_t(0u));  // the reduce reads two bytes past the last weight, as in the arena
    return c;
}

// ---- card descriptors and simulator tensors ----

uint64_t va_of(const ::ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low; }

::ge::BlockTpcTensor card(const simab::Bench& b, const tsim::Tensor& t) {
    const tsim::HwDesc   d = tsim::make_desc(t, b.mem.regions[size_t(t.region)].va + t.offset);
    ::ge::BlockTpcTensor o{};
    o.base_addr_low  = uint32_t(d.base);
    o.base_addr_high = uint32_t(d.base >> 32u);
    o.tensor_config  = d.config;
    o.dim_0_size = d.dim[0].size, o.dim_0_stride = d.dim[0].stride;
    o.dim_1_size = d.dim[1].size, o.dim_1_stride = d.dim[1].stride;
    o.dim_2_size = d.dim[2].size, o.dim_2_stride = d.dim[2].stride;
    o.dim_3_size = d.dim[3].size, o.dim_3_stride = d.dim[3].stride;
    o.dim_4_size = d.dim[4].size, o.dim_4_stride = d.dim[4].stride;
    return o;
}

std::pair<int, uint64_t> locate(const simab::Bench& b, uint64_t va) {
    for (size_t r = 0u; r < b.mem.regions.size(); ++r) {
        const auto& reg = b.mem.regions[r];
        if (va >= reg.va && va < reg.va + reg.bytes) return {int(r), va - reg.va};
    }
    throw std::runtime_error("an op's address is in no buffer");
}

uint8_t* bytes_at(simab::Bench& b, uint64_t va) {
    const auto [r, off] = locate(b, va);
    return b.mem.regions[size_t(r)].data() + off;
}

tsim::Tensor sim_tensor(const simab::Bench& b, const ::ge::BlockTpcTensor& t) {
    tsim::Tensor s;
    std::tie(s.region, s.offset) = locate(b, va_of(t));
    s.dt     = tsim::Dt(t.tensor_config & 0xFu);
    s.rank   = ((t.tensor_config >> 16u) & 7u) + 1u;
    s.pad    = t.padding_value;
    s.size   = {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
    s.stride = {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride};
    for (uint32_t i = 0u; i < 5u; ++i) {
        s.size[i] = std::max(1u, s.size[i]);
        if (i >= s.rank) s.stride[i] = 0u;
    }
    return s;
}

// ---- the matrix engine on the host ----

float f32_bf16(uint16_t b) { return ks::mme_indexer_ref::bf16_to_f32(b); }

float f32_f8(uint8_t b) {
    const int   e = (b >> 3u) & 15, m = b & 7;
    const float v = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
    return (b & 0x80u) != 0u ? -v : v;
}

std::vector<float> operand(simab::Bench& b, uint64_t va, size_t values, ::ge::MmeDType dt) {
    std::vector<float> out(values);
    const uint8_t*     p = bytes_at(b, va);
    std::array<float, 256> f8{};
    for (uint32_t i = 0u; i < 256u; ++i) f8[i] = f32_f8(uint8_t(i));
    for (size_t i = 0u; i < values; ++i) {
        uint16_t v = 0u;
        if (dt == ::ge::MmeDType::BF16) std::memcpy(&v, p + 2u * i, 2u);
        out[i] = dt == ::ge::MmeDType::BF16 ? f32_bf16(v) : f8[p[i]];
    }
    return out;
}

struct MatShape {
    uint32_t        m = 0u, n = 0u;
    ::ge::MmeDType  in = ::ge::MmeDType::BF16, out = ::ge::MmeDType::BF16;
};

void run_matrix(simab::Bench& b, const ::ge::ChainOpSpec& op, const MatShape& s) {
    const std::vector<float> a = operand(b, op.mme_addr_a, size_t(s.m) * kDim, s.in);
    const std::vector<float> k = operand(b, op.mme_addr_b, size_t(s.n) * kDim, s.in);
    uint8_t*                 c = bytes_at(b, op.mme_addr_c);
    std::vector<float>       kt(k.size()), acc(s.n);  // keys by value, so the inner loop runs over keys
    for (uint32_t j = 0u; j < s.n; ++j) {
        for (uint32_t d = 0u; d < kDim; ++d) kt[size_t(d) * s.n + j] = k[size_t(j) * kDim + d];
    }
    for (uint32_t i = 0u; i < s.m; ++i) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (uint32_t d = 0u; d < kDim; ++d) {
            const float  x   = a[size_t(i) * kDim + d];
            const float* col = &kt[size_t(d) * s.n];
            for (uint32_t j = 0u; j < s.n; ++j) acc[j] += x * col[j];
        }
        for (uint32_t j = 0u; j < s.n; ++j) {
            const size_t at_c = size_t(i) * s.n + j;
            if (s.out == ::ge::MmeDType::FP32) {
                std::memcpy(c + 4u * at_c, &acc[j], 4u);
            } else {
                const uint16_t v = simab::to_bf16(acc[j]);
                std::memcpy(c + 2u * at_c, &v, 2u);
            }
        }
    }
}

// ---- what every op has finished before it starts ----

struct Span {
    uint64_t lo = 0u, hi = 0u;
    bool     meets(const Span& o) const noexcept { return lo < o.hi && o.lo < hi; }
};

Span span_of(const ::ge::BlockTpcTensor& t) {
    static const std::map<uint32_t, uint32_t> kBytes = {{::ge::kTpcDtUint8, 1u}, {::ge::kTpcDtBf16, 2u},
                                                        {::ge::kTpcDtFp32, 4u}, {::ge::kTpcDtInt32, 4u}};
    const uint32_t rank = ((t.tensor_config >> 16u) & 7u) + 1u;
    uint64_t       last = uint64_t(t.dim_0_size - 1u);
    if (rank > 1u) last += uint64_t(t.dim_1_size - 1u) * t.dim_1_stride;
    if (rank > 2u) last += uint64_t(t.dim_2_size - 1u) * t.dim_2_stride;
    if (rank > 3u) last += uint64_t(t.dim_3_size - 1u) * t.dim_3_stride;
    return {va_of(t), va_of(t) + (last + 1u) * kBytes.at(t.tensor_config & 0xFu)};
}

bool is_tpc(const ::ge::ChainOpSpec& op) { return op.engine_group == ::ge::kScalGroupTpc; }

// The first tensor a kernel writes; it writes every later one too.
size_t first_out(const ::ge::TpcLaunchParams& p) {
    if (p.kernel_text_hbm_va == kReduceF32Text) return 5u;
    return p.kernel_text_hbm_va == kReduceBfText ? 4u : 3u;
}

void spans(const ::ge::ChainOpSpec& op, std::vector<Span>& rd, std::vector<Span>& wr) {
    if (!is_tpc(op)) {
        for (uint32_t i = 0u; i < op.mme_b2b_read_count; ++i) rd.push_back({op.mme_b2b_reads[i].lo, op.mme_b2b_reads[i].hi});
        for (uint32_t i = 0u; i < op.mme_b2b_write_count; ++i) wr.push_back({op.mme_b2b_writes[i].lo, op.mme_b2b_writes[i].hi});
        return;
    }
    for (size_t i = 0u; i < op.tpc.tensors.size(); ++i) (i < first_out(op.tpc) ? rd : wr).push_back(span_of(op.tpc.tensors[i]));
}

// done[y][x]: op x is over before op y starts, by the model of core/chain/slot_waits.hpp: y waits for x, or for a later
// launch of x's engines that runs on all of them, or comes behind such a launch of its own engines that did.
std::vector<std::vector<bool>> finished_before(const Ops& ops) {
    const size_t                   n = ops.size();
    std::vector<std::vector<bool>> done(n, std::vector<bool>(n, false));
    for (size_t y = 0u; y < n; ++y) {
        const bool sobs = (ops[y].flags & ::ge::kChainOpExplicitSobSlots) != 0u;
        for (size_t x = 0u; x < y; ++x) {
            const bool     tpc    = is_tpc(ops[x]);
            const uint32_t bit    = 1u << (ops[x].signal_sob_slot + (tpc ? 0u : ::ge::ChainSyncConfig::kNumTpcSobs));
            const auto     w      = ops[y].wait_before;
            const bool     all    = w == ::ge::ChainBarrierMode::kWaitAll ||
                                 w == (tpc ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kWaitMme);
            const bool     waited = sobs ? (ops[y].wait_sob_mask & bit) != 0u : all;
            const bool     wide   = !tpc || ::banz::core::chain::grid_covers_all_cores(ops[x].tpc.grid_size[0]);
            const bool     queued = tpc == is_tpc(ops[y]) && wide;
            if (waited) done[y][x] = true;
            for (size_t z = 0u; waited && wide && z < x; ++z) {
                if (is_tpc(ops[z]) == tpc) done[y][z] = true;
            }
            if (!waited && !queued) continue;
            for (size_t z = 0u; z < x; ++z) done[y][z] = done[y][z] || done[x][z];
        }
    }
    return done;
}

// Pairs of ops that touch the same SRAM bytes, one writing, with nothing that keeps them apart.
size_t loose_pairs(const Ops& ops, const Span& sram) {
    const auto done  = finished_before(ops);
    size_t     loose = 0u;
    std::vector<std::vector<Span>> rd(ops.size()), wr(ops.size());
    for (size_t i = 0u; i < ops.size(); ++i) spans(ops[i], rd[i], wr[i]);
    const auto meet = [&sram](const std::vector<Span>& a, const std::vector<Span>& b) {
        for (const Span& x : a) {
            for (const Span& y : b) {
                if (x.meets(sram) && x.meets(y)) return true;
            }
        }
        return false;
    };
    for (size_t y = 0u; y < ops.size(); ++y) {
        for (size_t x = 0u; x < y; ++x) {
            if (!done[y][x] && (meet(wr[x], rd[y]) || meet(wr[x], wr[y]) || meet(rd[x], wr[y]))) ++loose;
        }
    }
    return loose;
}

// ---- one run of a case ----

struct Bound {
    simab::Bench         b;
    ::ge::BlockTpcTensor q, w, pos, bt, keys, cand, scores;
    int                  scores_region = -1;
    uint64_t             sram          = 0u;
};

void bind(Bound& x, const Case& c, bool pages) {
    using tsim::Dt;
    simab::Bench& b = x.b;
    const auto add  = [&b](const auto& v, Dt dt, std::initializer_list<uint32_t> dims) {
        return card(b, simab::ten(simab::add_vec(b, v, false), dt, dims));
    };
    x.q    = add(c.q, Dt::BF16, {kDim, c.heads, c.rows});
    x.w    = add(c.w, Dt::BF16, {c.heads, c.rows});
    x.pos  = add(c.positions, Dt::I32, {c.rows});
    x.bt   = add(c.tables, Dt::I32, {c.mb, c.rows});
    x.cand = add(c.cands, Dt::I32, {c.mc, c.rows});
    if (pages) {
        tsim::Tensor t = simab::ten(simab::add_vec(b, c.keys.pages, false), Dt::U8,
                                    {at::kKvqLine, at::kvq_key_lines(c.keys.rows), 1u, c.keys.blocks});
        t.offset       = c.keys.offset;
        t.stride[3]    = kPageBytes;
        x.keys         = card(b, t);
    } else {
        x.keys = add(c.keys.bf16, Dt::BF16, {kDim, c.keys.rows, 1u, c.keys.blocks});
    }
    x.scores_region = b.mem.add(size_t(c.slots) * c.rows * 2u, true, 0x5A);
    x.scores        = card(b, simab::ten(x.scores_region, Dt::BF16, {c.slots, c.rows}));
    x.sram          = b.mem.regions[size_t(b.mem.add(kSramBytes, true, 0x5A))].va;
}

struct Elfs {
    std::map<uint64_t, std::vector<uint8_t>> text;
    void load(const std::string& dir, uint64_t va, const char* name) { text[va] = tsim::elf_text(dir + "/" + name + ".o"); }
};

void run_tpc(const tsim::Api& api, simab::Bench& b, const ::ge::TpcLaunchParams& p, const Elfs& elfs) {
    b.launch.tensors.clear();
    for (const auto& t : p.tensors) b.launch.tensors.push_back(sim_tensor(b, t));
    b.launch.srfs = p.srfs;
    b.launch.grid = {p.grid_size[0], 1u, 1u, 1u, 1u};
    const uint32_t n = p.grid_size[0], step = std::max(1u, p.box_size[0]);
    for (uint32_t off = 0u; off < n; off += step) {
        simab::run_box(api, b, elfs.text.at(p.kernel_text_hbm_va), off, std::min(step, n - off));
    }
}

struct Result {
    std::vector<uint8_t> scores, tiles;  // tiles: every FP8 key tile with its scales, as the matrix jobs read them
    size_t               ops = 0u, unpacks = 0u, loose = 0u;
    bool                 clean = false;
};

template <class Shape>
void run_ops(const tsim::Api& api, Bound& x, const Ops& ops, const Elfs& elfs, const Shape& shape_of, Result& out) {
    for (const auto& op : ops) {
        if (!is_tpc(op)) {
            run_matrix(x.b, op, shape_of(op));
            continue;
        }
        run_tpc(api, x.b, op.tpc, elfs);
        out.unpacks += op.tpc.kernel_text_hbm_va == kUnpackText ? 1u : 0u;
        if (op.tpc.kernel_text_hbm_va != kQuantText || op.tpc.srfs[0] != ks::kMmeIdxQ2F8ModeGatherK) continue;
        const uint8_t* tile = bytes_at(x.b, va_of(op.tpc.tensors[3]));
        out.tiles.insert(out.tiles.end(), tile, tile + size_t(op.tpc.srfs[2]) * kDim);
    }
    out.ops += ops.size();
}

MatShape shape_of_template(const ::ge::ChainOpSpec& op) {
    const auto& k = op.mme_tmpl->key;
    return {uint32_t(k.m), uint32_t(k.n), k.dtype, k.out_dtype};
}

// The FP8 path as MmeIdxCache builds and cuts it, on the layout ensure_resources gives its tightest tier but one.
void run_fp8(const tsim::Api& api, const Case& c, const Elfs& elfs, Bound& x, Result& out, const std::string& quant_name) {
    ks::MmeIdxCache     m{ks::MmeIdxKernels{{quant_name.c_str(), ""}, {}}};
    ks::MmeIdxPlanIndex pi;
    std::string         err;
    pi.r_tile = c.rows >= 128u ? 128u : 64u, pi.heads_local = c.heads, pi.rows = c.rows, pi.s_tile_cap = 2048u;
    pi.has_tmpl_2048 = true;
    const uint32_t mt = pi.r_tile * c.heads;
    for (auto& [s, t] : std::map<uint32_t, ::ge::MmeDescriptorTemplate*>{{128u, &pi.tmpl_128}, {256u, &pi.tmpl_256},
                             {512u, &pi.tmpl_512}, {1024u, &pi.tmpl_1024}, {2048u, &pi.tmpl_2048}}) {
        check(ks::MmeIdxCache::compile_fp8_template(mt, s, *t, &err), "FP8 template " + std::to_string(s) + ": " + err);
    }
    m.q2f8_va = kQuantText, m.reduce_va = kReduceF32Text, m.unpack_va = kUnpackText;
    m.sram_max_m = mt, m.sram_max_s = 2048u;
    uint64_t   cur  = x.sram;
    const auto take = [&cur](uint64_t bytes) { return std::exchange(cur, cur + up(uint32_t(bytes), 256u)); };
    m.sram_q_f8_va  = take(uint64_t(kDim) * c.heads * c.rows);
    m.sram_w_eff_va = take(uint64_t(c.heads) * c.rows * 4u);
    for (uint64_t& va : m.sram_k_f8_va) va = take(kDim * 2048u);
    for (uint64_t& va : m.sram_k_sc_va) va = take(2048u * 4u);
    for (uint64_t& va : m.sram_dots_va) va = take(uint64_t(mt) * 2048u * 2u);
    m.sram_used_bytes = cur - x.sram;

    ks::MmeIdxLayerPlan     lp;
    const ks::MmeIdxKeyPool pool = ks::mme_idx_key_pool(x.keys);
    check(pool.block_rows == c.keys.rows, "the plan reads " + std::to_string(pool.block_rows) + " rows a block");
    lp.rows = c.rows, lp.heads_local = c.heads, lp.full_slots = c.slots, lp.ratio = c.ratio, lp.use_cand = c.cand ? 1u : 0u;
    lp.w_scale_bits = 0x3D000000u;
    lp.block_size = pool.block_rows, lp.code_pages = pool.code_pages, lp.num_blocks = c.keys.blocks;
    lp.mb = c.mb, lp.bt_rows = c.rows, lp.mc = c.mc, lp.cand_rows = c.rows, lp.scores_va = va_of(x.scores);
    lp.q_t = x.q, lp.w_t = x.w, lp.positions_t = x.pos, lp.bt_t = x.bt, lp.keys_t = x.keys, lp.cand_t = x.cand;
    if (lp.code_pages) {
        check(m.place_unpack_banks(x.sram, x.sram + kSramBytes), "the unpack banks fit");
        m.zero_table_hbm.dev_va = x.b.mem.regions[size_t(simab::add_vec(x.b, std::vector<int32_t>(64u, 0), false))].va;
    }
    std::vector<std::pair<uint32_t, uint32_t>> tiles;
    ks::MmeIdxCache::decompose_s_tiles(c.slots, pi.s_tile_cap, tiles);
    const uint32_t n_rc = up(c.real, pi.r_tile) / pi.r_tile, bt_row = c.cand ? c.real - 1u : 0u;
    for (size_t t = 0u; t < tiles.size(); t += 5u) {  // several chains a layer, as past kMmeIdxMaxChunkOps
        Ops          ops;
        const size_t end = std::min(tiles.size(), t + 5u);
        m.build_chunk_ops(pi, lp, c.slots, c.real, n_rc, bt_row, tiles, t, end, t == 0u, ops);
        check(ops.size() == (t == 0u ? 1u : 0u) + (end - t) * (ks::MmeIdxCache::gather_op_count(lp) + 2u * n_rc), "ops a chain");
        out.loose += loose_pairs(ops, {x.sram, x.sram + kSramBytes});
        run_ops(api, x, ops, elfs, shape_of_template, out);
    }
    m.zero_table_hbm = {};
}

// The BF16 path as MmeIndexerCache's chain arguments make it; `mix`: one gather a row tile, from its own chat's table.
void run_bf16(const tsim::Api& api, const Case& c, const Elfs& elfs, Bound& x, Result& out, bool pages) {
    const auto              sram = ks::MmeIndexerSramPlan::build(x.sram, kSramBytes, 1024u, 1024u, false);
    ks::MmeIndexerTemplates tmpls;
    std::string             err;
    const uint32_t          r_tile = 64u;
    check(sram.validate() && tmpls.compile_all(r_tile * c.heads, false, &err, 1024u), "BF16 templates: " + err);
    check(ks::mme_indexer_key_rows(x.keys, pages) == c.keys.rows, "the plan reads the pool's rows a block");
    check(ks::mme_indexer_key_rows(x.keys, !pages) == 0u, "the other gather refuses the pool");
    std::vector<uint32_t> reach(c.rows / r_tile, 0u);
    for (uint32_t r = 0u; r < c.rows; ++r) reach[r / r_tile] = std::max(reach[r / r_tile], uint32_t(c.positions[r] + 1) / c.ratio);
    ks::MmeIndexerChainArgs a;
    a.kg_kernel_va = pages ? kUnpackText : kGatherText, a.red_kernel_va = kReduceBfText;
    a.sram = &sram, a.tmpls = &tmpls;
    a.q_va = va_of(x.q), a.w_t = x.w, a.positions_t = x.pos, a.bt_t = x.bt, a.keys_t = x.keys, a.cand_t = x.cand;
    a.scores_out_va = va_of(x.scores);
    a.rows = c.rows, a.heads = c.heads, a.r_tile = r_tile, a.s_act = c.slots, a.s_tile_cap = 1024u, a.ratio = c.ratio;
    a.s_valid_max = *std::max_element(reach.begin(), reach.end());
    a.use_cand = c.cand ? 1u : 0u, a.bt_row = c.cand ? c.real - 1u : 0u, a.w_scale_bits = 0x3D000000u;
    a.causal_skip = !c.cand, a.r_tile_max_reach = c.cand ? nullptr : reach.data(), a.gather_per_tile = c.chats == "mix";
    Ops ops;
    check(ks::build_mme_indexer_chain_ops(a, ops, nullptr, &err), "BF16 chain: " + err);
    out.loose += loose_pairs(ops, {x.sram, x.sram + kSramBytes});
    run_ops(api, x, ops, elfs, shape_of_template, out);
}

// Direct decode's executor on its records, with the gather the pages need and the pool's rows a block.
void run_dd(const tsim::Api& api, const Case& c, const Elfs& elfs, Bound& x, Result& out, bool pages) {
    banz::IdxMmeLaunch l;
    l.index_heads = c.heads, l.ratio = c.ratio, l.block_rows = c.keys.rows, l.slots = c.slots;
    l.use_cand = c.cand, l.cand_blocks = c.cand ? c.mc : 0u, l.table_width = c.mb;
    l.positions = c.positions, l.block_tables = c.tables;
    if (c.cand) l.cand = c.cands;
    const banz::IdxMmePlan p = banz::plan_idx_score_mme(l, true, 128u);
    const banz::IdxMmeJobs j = banz::build_idx_mme_jobs(l, p, banz::idx_mme_bounds_valid(l));
    check(j.ready, "direct decode records: " + j.why);
    if (!j.ready) return;
    const std::vector<::ge::MmeDescriptorTemplate> tmpls(j.shapes.size());
    const banz::IdxExecKernels k{{pages ? kUnpackText : kGatherText, 0u, false}, {kReduceBfText, 0u, false}, {}, &tmpls};
    const banz::IdxExecScoreIn in{va_of(x.q), x.w, x.bt, x.keys, x.cand, x.scores, 0x3D000000u};
    banz::IdxExecScratch       s;
    s.sram_tile = x.sram, s.sram_dots = x.sram + (1u << 20u);
    s.bounds    = x.b.mem.regions[size_t(simab::add_vec(x.b, j.bounds, false))].va;
    std::string why;
    const Ops   ops = banz::idx_exec_score_ops(l, j, in, s, k, &why);
    check(!ops.empty(), "direct decode ops: " + why);
    run_ops(api, x, ops, elfs, [&](const ::ge::ChainOpSpec& op) {
        const auto& sh = j.shapes[size_t(op.mme_tmpl - tmpls.data())];
        return MatShape{sh.m, sh.n, ::ge::MmeDType::BF16, ::ge::MmeDType::FP32};
    }, out);
}

Result run_case(const tsim::Api& api, const Case& c, const Elfs& elfs, bool pages) {
    Bound  x;
    Result out;
    bind(x, c, pages);
    if (c.path == "fp8") run_fp8(api, c, elfs, x, out, "q_to_f8");
    if (c.path == "bf16") run_bf16(api, c, elfs, x, out, pages);
    if (c.path == "dd") run_dd(api, c, elfs, x, out, pages);
    const auto& sc = x.b.mem.regions[size_t(x.scores_region)];
    out.scores.assign(sc.data(), sc.data() + sc.bytes);
    out.clean = simab::clean(x.b);
    return out;
}

// One stored code of the first key the case's first real row reads.
void flip_code(Case& c) {
    const uint32_t ci = c.cand ? uint32_t(c.cands[size_t(c.real - 1u) * c.mc]) * 8u : 0u;
    const uint32_t row = ci % c.keys.rows, block = uint32_t(c.tables[ci / c.keys.rows]);
    uint8_t* codes = &c.keys.pages[size_t(block) * kPageBytes + c.keys.offset + size_t(row / 4u) * at::kKvqLine + 64u * (row % 4u)];
    for (uint32_t i = 0u; i < 64u; ++i) codes[i] ^= 0x88u;  // every value's sign
}

int sim_case(const char* sim, const std::string& dir, const std::string& name, bool control) {
    tsim::Api api;
    api.load(sim);
    Elfs elfs;
    elfs.load(dir, kQuantText, "banz_dsv41_idx_q_to_f8");
    elfs.load(dir, kUnpackText, "banz_dsv41_idx_k_gather_fp4");
    elfs.load(dir, kReduceF32Text, "banz_dsv41_idx_mme_reduce_f32");
    elfs.load(dir, kGatherText, "banz_dsv41_idx_k_gather_bf16");
    elfs.load(dir, kReduceBfText, "banz_dsv41_idx_mme_reduce_bf16");
    Case c = make_case(name);
    const Result bf16 = run_case(api, c, elfs, false);
    if (control) flip_code(c);
    const Result fp4 = run_case(api, c, elfs, true);
    size_t       differ = 0u, scored = 0u, masked = 0u, untouched = 0u;
    for (size_t i = 0u; i + 1u < bf16.scores.size(); i += 2u) {
        uint16_t a = 0u, b = 0u;
        std::memcpy(&a, &bf16.scores[i], 2u);
        std::memcpy(&b, &fp4.scores[i], 2u);
        differ += a != b ? 1u : 0u;
        masked += a == 0xFF80u ? 1u : 0u;
        untouched += a == 0x5A5Au ? 1u : 0u;
        scored += a != 0xFF80u && a != 0x5A5Au && a != 0u ? 1u : 0u;
    }
    const bool tiles_same = bf16.tiles == fp4.tiles;
    std::printf("case %s%s: slots %u rows %u, %zu scores differ, FP8 key tiles %s (%zu bytes), %zu nonzero, %zu masked, %zu "
                "untouched, ops %zu to %zu, unordered SRAM pairs %zu and %zu %s\n", name.c_str(), control ? " control" : "", c.slots,
                c.rows, differ, tiles_same ? "equal" : "differ", bf16.tiles.size(), scored, masked, untouched, bf16.ops, fp4.ops,
                bf16.loose, fp4.loose, differ == 0u && tiles_same ? "EQUAL" : "DIFFER");
    check(bf16.clean && fp4.clean, "no access outside a buffer");
    check(scored > c.slots, "the case scores something");
    check(fp4.unpacks > 0u && bf16.unpacks == 0u, "only the pages are unpacked");
    // The FP8 path over BF16 blocks has such pairs from three tiles on: a tile's key scales overwrite a bank the reduce two
    // tiles before still reads, with queue order alone between them. Those ops are unchanged here; the count is only shown.
    check(fp4.loose == 0u, "every SRAM reuse of the 4 bit page ops is ordered");
    check(control ? differ > 0u : differ == 0u && tiles_same, control ? "a changed key is seen" : "4 bit pages score as BF16 blocks");
    return g_fails == 0 ? 0 : 1;
}

// ---- rules ----

::ge::BlockTpcTensor pool_of(::ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1) {
    ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(0x1000u, dt, d0, d1);
    t.dim_3_size = 9u;
    return t;
}

void pools() {
    const auto is = [](const ::ge::BlockTpcTensor& t, uint32_t rows, bool pages) {
        const ks::MmeIdxKeyPool p = ks::mme_idx_key_pool(t);
        return p.block_rows == rows && p.code_pages == pages && ks::mme_indexer_key_rows(t, true) == (pages ? rows : 0u) &&
               ks::mme_indexer_key_rows(t, false) == (pages ? 0u : rows);
    };
    check(is(pool_of(::ge::kTpcDtBf16, 128u, 128u), 128u, false), "BF16 blocks of 128");
    check(is(pool_of(::ge::kTpcDtBf16, 128u, 64u), 64u, false), "BF16 blocks of 64");
    check(is(pool_of(::ge::kTpcDtUint8, 256u, 34u), 128u, true), "pages of 128 rows");
    check(is(pool_of(::ge::kTpcDtUint8, 256u, 17u), 64u, true), "pages of 64 rows");
    check(is(pool_of(::ge::kTpcDtUint8, 256u, 33u), 0u, false), "a page of another layout is taken by neither path");
    check(is(pool_of(::ge::kTpcDtBf16, 256u, 34u), 0u, false), "256 BF16 values a row are no page");
    check(is(pool_of(::ge::kTpcDtBf16, 512u, 128u), 0u, false), "latent rows are no keys");
}

std::string read_text(const std::string& path) {
    std::ifstream f(path);
    return {std::istreambuf_iterator<char>(f), {}};
}

// The page gather's name comes from the quant kernel's, so the session's name must have a kernel source behind it.
void kernel_names(const std::string& repo) {
    check(ks::mme_idx_unpack_name("a_q_to_f8") == "a_k_gather_fp4", "the page gather beside the quant kernel");
    check(ks::mme_idx_unpack_name("a_q_to_f8_v2").empty() && ks::mme_idx_unpack_name("").empty(), "no name, no guess");
    const std::string session = read_text(repo + "/tools/banz_dsv41_session.hpp");
    const size_t      at_k = session.find("kMmeIdxKernels{{\""), from = at_k == std::string::npos ? 0u : at_k + 17u;
    const std::string name = ks::mme_idx_unpack_name(session.substr(from, session.find('"', from) - from));
    check(at_k != std::string::npos && !name.empty(), "the session names the quant kernel");
    check(!read_text(repo + "/kernels/src/" + name + ".c").empty(), "no source for the page gather " + name);
}

void banks() {
    ks::MmeIdxCache m;
    m.sram_max_s      = 2048u;
    m.sram_used_bytes = 5000u;
    const uint64_t base = 0x10010u, bank = 128u * 2048u * 2u;
    check(!m.place_unpack_banks(base, base + 5000u + 2u * bank - 1u) && m.sram_k_bf_va[0] == 0u, "a short window is refused");
    check(m.place_unpack_banks(base, base + 6000u + 2u * bank), "the banks fit");
    check(m.sram_k_bf_va[0] >= base + 5000u && m.sram_k_bf_va[0] % 256u == 0u && m.sram_k_bf_va[1] == m.sram_k_bf_va[0] + bank &&
              base + m.sram_used_bytes == m.sram_k_bf_va[1] + bank, "above the layout, apart, counted");
}

// The launches of one tile: BF16 blocks keep their one launch as it was, pages take the unpack before the quant.
void tile_launches() {
    ks::MmeIdxCache m;
    m.q2f8_va = kQuantText, m.unpack_va = kUnpackText;
    m.sram_k_f8_va[1] = 0x9000u, m.sram_k_sc_va[1] = 0xA000u, m.sram_k_bf_va[1] = 0xB000u, m.zero_table_hbm.dev_va = 0xC000u;
    ks::MmeIdxLayerPlan lp;
    lp.keys_t = pool_of(::ge::kTpcDtBf16, 128u, 64u), lp.bt_t = pool_of(::ge::kTpcDtInt32, 7u, 9u), lp.cand_t = pool_of(::ge::kTpcDtInt32, 5u, 9u);
    lp.use_cand = 1u;
    Ops plain, pages;
    m.append_gather_k_op(lp, 512u, 256u, 900u, 3u, 1u, ::ge::ChainBarrierMode::kWaitTpc, plain, true, 2u, 0x18u);
    check(plain.size() == 1u && ks::MmeIdxCache::gather_op_count(lp) == 1u, "BF16 blocks: one launch a tile");
    check(plain[0].tpc.kernel_text_hbm_va == kQuantText && plain[0].wait_sob_mask == 0x18u && plain[0].signal_sob_slot == 2u &&
              plain[0].tpc.tensors.size() == 5u && plain[0].tpc.tensors[0].dim_0_size == 128u &&
              plain[0].tpc.srfs == std::vector<uint32_t>({1u, 512u, 256u, 900u, 0u, 3u, 1u}), "BF16 blocks: the launch as before");
    lp.keys_t = pool_of(::ge::kTpcDtUint8, 256u, 17u), lp.code_pages = true;
    m.append_gather_k_op(lp, 512u, 256u, 900u, 3u, 1u, ::ge::ChainBarrierMode::kWaitTpc, pages, true, 2u, 0x18u);
    check(pages.size() == 2u && ks::MmeIdxCache::gather_op_count(lp) == 2u, "pages: two launches a tile");
    if (pages.size() == 2u) {
        check(pages[0].tpc.kernel_text_hbm_va == kUnpackText && pages[0].wait_sob_mask == 0x18u && pages[0].signal_sob_slot == 2u &&
                  pages[0].tpc.srfs == std::vector<uint32_t>({0u, 512u, 256u, 900u, 3u, 1u}), "the unpack takes the tile's slots and waits");
        check(pages[1].tpc.kernel_text_hbm_va == kQuantText && pages[1].wait_sob_mask == 1u << 2u && pages[1].signal_sob_slot == 2u &&
                  va_of(pages[1].tpc.tensors[0]) == va_of(pages[0].tpc.tensors[3]) && pages[1].tpc.tensors[0].dim_3_size == 1u &&
                  pages[1].tpc.srfs == std::vector<uint32_t>({1u, 0u, 256u, 256u, 0u, 0u, 0u}), "the quant reads the unpacked tile behind it");
    }
    m.zero_table_hbm = {};
}

// A step of several chats is no launch of the FP8 path, whatever the pages hold: the score kernel keeps it.
void mixed_rows() {
    ::ge::DirectScalCard dev;
    ks::MmeIdxCache      m;
    ks::MmeIdxLayerPlan  lp;
    lp.bt_rows    = 4u;
    lp.code_pages = true;
    uint32_t      row = 9u;
    const int32_t same[4] = {2, 2, 2, 2}, two[4] = {2, 2, 1, 1};
    m.set_host_row_slots(same, 4u);
    check(m.verify_uniform_rows(dev, lp, 128u, 4u, false, row) && row == 0u, "one chat's rows are taken");
    m.set_host_row_slots(two, 4u);
    check(!m.verify_uniform_rows(dev, lp, 128u, 4u, false, row), "two chats' rows are left to the score kernel");
}

std::vector<std::string> case_names() {
    return {"fp8_r2_300_64_one",    "fp8_r1_300_64_pool",   "fp8_r2_9000_128_pool",  "fp8_r1_26000_64_pool", "fp8_r2_60000_64_one",
            "fp8_cl_700_64_one",    "fp8_cl_30000_128_pool",
            "bf16_r2_300_64_one",   "bf16_r1_9000_128_pool", "bf16_r1_26000_64_one", "bf16_r2_5000_128_mix", "bf16_r1_7000_192_mix",
            "bf16_cl_30000_64_pool",
            "dd_r2_300_6_one",      "dd_r1_20000_6_pool",   "dd_r2_9000_24_mix",     "dd_r1_5000_12_mix",    "dd_cl_30000_6_pool",
            "dd_cl_6000_12_mix"};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "";
    if (what == "list") {
        for (const std::string& n : case_names()) std::printf("%s\n", n.c_str());
        return 0;
    }
    if (what == "sim" && argc >= 5) {
        try {
            return sim_case(argv[2], argv[3], argv[4], argc > 5 && std::string(argv[5]) == "control");
        } catch (const std::exception& e) {
            std::printf("FAIL %s\n", e.what());
            return 1;
        }
    }
    if (what != "rules" || argc < 3) return (std::printf("usage: rules <repo> | list | sim <sim> <elfs> <case> [control]\n"), 2);
    pools();
    kernel_names(argv[2]);
    banks();
    tile_launches();
    mixed_rows();
    std::printf("%s\n", g_fails == 0 ? "PASS rules" : "FAIL rules");
    return g_fails == 0 ? 0 : 1;
}
