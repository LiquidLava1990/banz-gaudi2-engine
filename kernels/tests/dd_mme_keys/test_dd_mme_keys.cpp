// Simulator proof that the Direct Decode matrix attention (BANZ_DSV41_DD_MME_ATTN: banz_dsv4_dd_kv_keylist, then
// banz_dsv4_kv_gather_bf16 or banz_dsv4_kv_gather_fp4 into the key tile under the softmax mask) reads exactly the keys
// of the sink kernel (mla_dsa_attn_decode_sink_lean_bf16 on BF16 pages, mla_dsa_attn_decode_sink_fp4 on 4-bit pages):
// for every query row the same window ring rows and page rows, each as often. The launches are the engine's own: the
// sink launch as the binder builds it (sink_lean_holes/test_sink_lean.cpp), the key list and gather launches made from
// it by DdKvKeylistParams::from_paged_attn, build_dd_kv_keylist_tpc_op and make_gather_op (banz/core/attention/dd_mme_attn.hpp).
//
// Reading the sink kernel's keys back: every ring and page row of a case is one key id, its latent 1.0 at value
// id % 448 and at value 448 + id / 448 (its chunk), 0 elsewhere. Head h's query is -16384 at every chunk value but its
// own, so chunk h keys score 0 and every other key weighs exactly 0. Head h's output then holds mult / n_h at value
// id % 448 for each chunk h key read mult times, and out_lse = ln(n_h): the multiset comes back exactly. The matrix
// path's keys are the tile rows under its mask, decoded the same way and checked against the entry naming them.
//
// Lists are the host's: the ring part as dw::window_ring_list(128, q_pos) writes it (addons/dsv41/src/dsv41_views.cpp:627),
// then the indexer's ascending picks 128 + ci with -1 holes (the list-ready guard lets them through), -1 up to 640;
// seq_meta {128 + compressed rows, q_pos, 0, 128 + picks} (compressed_seq_meta). The key list never reads the ring
// part, it rebuilds it from q_pos; the control breaks that contract (three ring entries read -1) and must differ.
// usage: test_dd_mme_keys <libtpcsim.so> <sink.o> <keylist.o> <gather.o> <bf16|fp4> [case] [control]
//        (no arguments: list the case names)
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <random>

#include "../../../addons/dsv41/runner/banz_dsv41_direct_decode.hpp"
#include "banz/dsv41_kv_quant.hpp"
#include "../sim_ab.hpp"

namespace {

using namespace banz::core::key_search;
using namespace banz::dsv41;

constexpr uint32_t kD = 512u, kHeads = 16u, kBoxH = 4u, kWin = 128u, kWidth = 640u, kKeys = 640u;
constexpr uint32_t kCols = 448u, kChunks = 16u, kMaxKeys = kCols * kChunks;
constexpr uint16_t kOne = 0x3F80u;          // BF16 1.0
constexpr float    kFar = -16384.0f;        // head h's query at the other chunks' values
constexpr float    kSinkLogit = -30000.0f;  // weighs 0 beside a key that scores 0
constexpr uint8_t  kFp4One = 2u;            // E2M1 code of 1.0
constexpr uint8_t  kFp4Scale = 0x98u;       // latent scale byte of 1.0 (BF16 bits 0x3600 + 16 b)

using HoleFn = std::function<bool(uint32_t row, uint32_t pos)>;
using MapFn  = std::function<int32_t(uint32_t chat, uint32_t lb)>;
using KeySet = std::map<uint32_t, uint32_t>;  // key id -> times read

struct Chat {
    uint32_t rows;   // query rows at positions pos, pos + 1, ...
    int32_t  pos;
    int32_t  slot;   // ring slot; negative or at the case's slots: no window keys
    uint32_t comp;   // compressed rows (kv_len = 128 + comp)
    uint32_t picks;  // indexer picks a row (sparse_count = 128 + picks), at most comp
};

struct Case {
    std::string       name;
    uint32_t          bucket;   // launch rows 6, 8, 24 or 48; rows past the chats are padding (q_pos -1)
    uint32_t          block;    // page rows, 64 or 128
    uint32_t          pages;    // physical pages in the pool
    uint32_t          slots;    // ring slots
    uint32_t          logical;  // logical blocks of a block table row
    std::vector<Chat> chats;
    HoleFn            hole;     // list positions past the ring part that read -1
    MapFn             map;      // physical page of logical block lb (may fall outside the pool)
};

bool no_holes(uint32_t, uint32_t) { return false; }
int32_t identity(uint32_t, uint32_t lb) { return int32_t(lb); }

// A seeded permutation of the pages, offset per chat.
MapFn shuffled(uint32_t pages, uint32_t seed) {
    std::vector<int32_t> perm(pages);
    for (uint32_t i = 0u; i < pages; ++i) perm[i] = int32_t(i);
    std::mt19937 g(seed);
    std::shuffle(perm.begin(), perm.end(), g);
    return [perm, pages](uint32_t chat, uint32_t lb) { return perm[(lb + 13u * chat) % pages]; };
}

// Many logical blocks on few pages: every 7th block unmapped (-1), every 11th past the pool.
MapFn folded(uint32_t pages, uint32_t mul) {
    return [pages, mul](uint32_t, uint32_t lb) {
        if (lb % 7u == 3u) return int32_t(-1);
        if (lb % 11u == 5u) return int32_t(pages + 2u);
        return int32_t((lb * mul) % pages);
    };
}

std::vector<Case> small_cases() {
    const auto tail7 = [](uint32_t, uint32_t p) { return p >= kWidth - 7u; };
    const auto inner_37 = [](uint32_t, uint32_t p) { return p % 37u == 5u; };
    return {
        {"b6_one_row", 6u, 64u, 64u, 1u, 64u, {{1u, 9000, 0, 4096u, 512u}}, no_holes, identity},
        {"b6_chat6_tail7", 6u, 64u, 64u, 1u, 64u, {{6u, 8191, 0, 4096u, 512u}}, tail7, identity},
        {"b6_three_chats_perm", 6u, 128u, 40u, 3u, 40u,
         {{2u, 10000, 0, 5000u, 512u}, {2u, 10500, 1, 5000u, 512u}, {2u, 9999, 2, 5000u, 512u}}, inner_37,
         shuffled(40u, 0xB10Cu)},
        {"b6_early", 6u, 64u, 1u, 2u, 1u, {{4u, 5, 0, 2u, 2u}, {2u, 126, 1, 31u, 31u}}, no_holes, identity},
        {"b6_window_layer", 6u, 64u, 1u, 2u, 1u, {{3u, 1000, 0, 0u, 0u}, {3u, 77, 1, 0u, 0u}}, no_holes, identity},
        {"b6_lengths", 6u, 64u, 64u, 3u, 64u,
         {{2u, 9000, 0, 4096u, 1u}, {2u, 9100, 1, 4096u, 255u}, {2u, 9200, 2, 4096u, 511u}}, no_holes, identity},
        {"b6_bad_slots", 6u, 64u, 64u, 1u, 64u, {{3u, 9000, 1, 4096u, 512u}, {3u, 9050, -1, 4096u, 512u}}, tail7,
         identity},
    };
}

std::vector<Case> large_cases() {
    const auto per_row = [](uint32_t r, uint32_t p) { return (p * 7u + r * 13u) % (r + 3u) == 0u; };
    const auto odd = [](uint32_t, uint32_t p) { return p % 32u == 5u; };
    const auto edges = [](uint32_t, uint32_t p) { return p % 32u == 31u || p % 32u == 0u; };
    const auto run40 = [](uint32_t, uint32_t p) { return p >= 300u && p < 340u; };
    const auto tail1 = [](uint32_t, uint32_t p) { return p == kWidth - 1u; };
    const Chat c6{6u, 20000, 0, 5000u, 512u};
    auto chats = [&c6](uint32_t n) {
        std::vector<Chat> v(n, c6);
        for (uint32_t i = 0u; i < n; ++i) v[i].slot = int32_t(i), v[i].pos = c6.pos + int32_t(i * 911u);
        return v;
    };
    std::vector<Chat> c13 = chats(2u), c25 = chats(4u);
    c13.push_back({1u, 4321, 2, 5000u, 512u});
    c25.push_back({1u, 777, 4, 388u, 388u});
    std::vector<Chat> c48 = chats(8u);
    for (Chat& c : c48) c.comp = 6000u;
    return {
        {"b8_seven_rows", 8u, 64u, 64u, 2u, 64u, {{6u, 30000, 0, 4096u, 512u}, {1u, 777, 1, 388u, 388u}}, per_row,
         identity},
        {"b24_thirteen", 24u, 128u, 40u, 3u, 40u, c13, odd, identity},
        {"b24_full", 24u, 64u, 88u, 4u, 88u, chats(4u), edges, shuffled(88u, 0x2424u)},
        {"b48_twentyfive", 48u, 64u, 80u, 5u, 80u, c25, run40, identity},
        {"b48_full", 48u, 64u, 96u, 8u, 96u, c48, tail1, shuffled(96u, 0x4848u)},
        {"long_160k_folded", 6u, 64u, 100u, 1u, 1280u, {{6u, 163840, 0, 81920u, 512u}}, tail1, folded(100u, 37u)},
        {"long_96k_r1_folded", 6u, 128u, 52u, 1u, 384u, {{6u, 98304, 0, 49152u, 512u}}, odd, folded(52u, 29u)},
    };
}

std::vector<Case> all_cases() {
    std::vector<Case> v = small_cases();
    for (Case& c : large_cases()) v.push_back(std::move(c));
    return v;
}

// Key ids: ring rows first (slot by slot), then page rows (page by page).
struct Universe {
    uint32_t slots = 0u, block = 0u, pages = 0u;
    uint32_t size() const { return slots * kWin + pages * block; }
    uint32_t ring_key(uint32_t slot, uint32_t row) const { return slot * kWin + row; }
    uint32_t page_key(uint32_t page, uint32_t row) const { return slots * kWin + page * block + row; }
    // The key a key list entry names; UINT32_MAX outside the case.
    uint32_t entry_key(int32_t pb, int32_t sl) const {
        if (sl < 0) return UINT32_MAX;
        if (pb < 0) return (uint32_t(~pb) < slots && uint32_t(sl) < kWin) ? ring_key(uint32_t(~pb), uint32_t(sl)) : UINT32_MAX;
        return (uint32_t(pb) < pages && uint32_t(sl) < block) ? page_key(uint32_t(pb), uint32_t(sl)) : UINT32_MAX;
    }
    std::string name(uint32_t id) const {
        if (id < slots * kWin) return "ring slot " + std::to_string(id / kWin) + " row " + std::to_string(id % kWin);
        const uint32_t p = id - slots * kWin;
        return "page " + std::to_string(p / block) + " row " + std::to_string(p % block);
    }
};

uint32_t fp4_lines(uint32_t rows) { return rows + rows / 8u; }

float bf16_value(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

void key_row_bf16(uint32_t id, uint16_t* row) {
    std::fill(row, row + kD, uint16_t(0));
    row[id % kCols] = kOne;
    row[kCols + id / kCols] = kOne;
}

// Row t of a 4-bit page (addons/dsv41/include/banz/dsv41_kv_quant.hpp): line t holds the codes, 16-bit lane i values i,
// 128 + i, 256 + i and 384 + i from the low nibble up; 32 scale bytes from byte 32 (t % 8) of line rows + t / 8.
void key_row_fp4(uint32_t id, uint8_t* page, uint32_t rows, uint32_t t) {
    uint8_t* codes = page + size_t(t) * 256u;
    std::memset(codes, 0, 256u);
    for (uint32_t v : {id % kCols, kCols + id / kCols}) {
        const uint32_t c = v / 128u, i = v % 128u;
        codes[2u * i + (c >> 1u)] |= uint8_t(kFp4One << (4u * (c & 1u)));
    }
    std::memset(page + size_t(rows + t / 8u) * 256u + 32u * (t % 8u), kFp4Scale, 32u);
}

// The ring part the host writes (dw::window_ring_list): oldest ring row first, -1 for ring rows past q_pos.
void ring_part(int32_t q_pos, int32_t* lst) {
    const uint32_t oldest = uint32_t(q_pos) % kWin + 1u;
    for (uint32_t i = 0u; i < kWin; ++i) {
        const int32_t s = int32_t((oldest + i) % kWin);
        lst[i] = s > q_pos ? -1 : s;
    }
}

// A row's indexer picks: distinct compressed rows, ascending (idx_emit writes them in position order).
std::vector<int32_t> picks_of(const Chat& ch, uint32_t row) {
    std::mt19937         g(0x51D0u + row);
    std::vector<char>    used(ch.comp, 0);
    std::vector<int32_t> out;
    while (out.size() < ch.picks) {
        const uint32_t s = g() % ch.comp;
        if (used[s] == 0) out.push_back(int32_t(s));
        used[s] = 1;
    }
    std::sort(out.begin(), out.end());
    return out;
}

struct Tables {
    std::vector<int32_t> meta, list, bt, slots;
};

void fill_row(const Case& c, uint32_t chat, uint32_t k, uint32_t r, bool control, Tables& t) {
    const Chat&   ch    = c.chats[chat];
    const int32_t q_pos = ch.pos + int32_t(k);
    int32_t*      meta  = t.meta.data() + 4u * r;
    meta[0] = int32_t(kWin + ch.comp);
    meta[1] = q_pos;
    meta[3] = int32_t(kWin + ch.picks);
    t.slots[r] = ch.slot;
    int32_t* lst = t.list.data() + size_t(kWidth) * r;
    ring_part(q_pos, lst);
    if (control) lst[3] = lst[50] = lst[127] = -1;
    const std::vector<int32_t> picks = picks_of(ch, r);
    for (uint32_t p = 0u; p < picks.size(); ++p) lst[kWin + p] = c.hole(r, kWin + p) ? -1 : int32_t(kWin) + picks[p];
    for (uint32_t lb = 0u; lb < c.logical; ++lb) t.bt[size_t(c.logical) * r + lb] = c.map(chat, lb);
}

Tables make_tables(const Case& c, bool control) {
    Tables t;
    t.meta.assign(size_t(4u) * c.bucket, 0);
    t.list.assign(size_t(kWidth) * c.bucket, -1);
    t.bt.assign(size_t(c.logical) * c.bucket, -1);
    t.slots.assign(c.bucket, -1);
    uint32_t r = 0u;
    for (uint32_t chat = 0u; chat < c.chats.size(); ++chat) {
        for (uint32_t k = 0u; k < c.chats[chat].rows; ++k, ++r) fill_row(c, chat, k, r, control, t);
    }
    for (; r < c.bucket; ++r) t.meta[4u * r + 1u] = -1;
    return t;
}

struct Regions {
    int q = -1, pool = -1, bt = -1, meta = -1, list = -1, out = -1, lse = -1, sink = -1, win = -1, slots = -1;
    int pb = -1, sl = -1, mask = -1, tile[2] = {-1, -1};
};

template <typename T>
T* at(simab::Bench& b, int region) {
    return reinterpret_cast<T*>(b.mem.regions[size_t(region)].data());
}
template <typename T>
const T* at(const simab::Bench& b, int region) {
    return reinterpret_cast<const T*>(b.mem.regions[size_t(region)].data());
}

// Ring and page rows of every key; the q of every head (-16384 at the other chunks' values).
void fill_keys(simab::Bench& b, const Regions& g, const Universe& u, bool fp4) {
    for (uint32_t s = 0u; s < u.slots; ++s) {
        for (uint32_t j = 0u; j < kWin; ++j) {
            key_row_bf16(u.ring_key(s, j), at<uint16_t>(b, g.win) + size_t(s * kWin + j) * kD);
        }
    }
    const size_t page_bytes = fp4 ? size_t(fp4_lines(u.block)) * 256u : size_t(u.block) * kD * 2u;
    for (uint32_t p = 0u; p < u.pages; ++p) {
        uint8_t* page = at<uint8_t>(b, g.pool) + page_bytes * p;
        for (uint32_t t = 0u; t < u.block; ++t) {
            if (fp4) key_row_fp4(u.page_key(p, t), page, u.block, t);
            else key_row_bf16(u.page_key(p, t), reinterpret_cast<uint16_t*>(page) + size_t(t) * kD);
        }
    }
}

void fill_query(simab::Bench& b, const Regions& g, uint32_t rows) {
    uint16_t* q = at<uint16_t>(b, g.q);
    std::fill(q, q + size_t(kD) * kHeads * rows, uint16_t(0));
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t h = 0u; h < kHeads; ++h) {
            for (uint32_t c = 0u; c < kChunks; ++c) {
                if (c != h) q[(size_t(r) * kHeads + h) * kD + kCols + c] = simab::to_bf16(kFar);
            }
        }
    }
    float* sink = at<float>(b, g.sink);
    std::fill(sink, sink + kHeads, kSinkLogit);
}

// A read-only input region, zero until filled.
int add_input(simab::Bench& b, size_t bytes) { return b.mem.add(bytes, false, 0); }

Regions make_regions(simab::Bench& b, const Case& c, const Tables& t, uint32_t tile_rows, bool fp4) {
    Regions        g;
    const uint32_t R = c.bucket;
    const size_t   page_bytes = fp4 ? size_t(fp4_lines(c.block)) * 256u : size_t(c.block) * kD * 2u;
    g.q     = add_input(b, size_t(kD) * kHeads * R * 2u);
    g.pool  = add_input(b, page_bytes * c.pages);
    g.bt    = simab::add_vec(b, t.bt, false);
    g.meta  = simab::add_vec(b, t.meta, false);
    g.list  = simab::add_vec(b, t.list, false);
    g.out   = simab::add_out(b, size_t(kD) * kHeads * R * 2u);
    g.lse   = simab::add_out(b, size_t(kHeads) * R * 4u);
    g.sink  = add_input(b, size_t(kHeads) * 4u);
    g.win   = add_input(b, size_t(kD) * kWin * c.slots * 2u);
    g.slots = simab::add_vec(b, t.slots, false);
    g.pb    = simab::add_out(b, size_t(kKeys) * R * 4u);
    g.sl    = simab::add_out(b, size_t(kKeys) * R * 4u);
    g.mask  = simab::add_out(b, size_t(kKeys / 32u) * R * 4u);
    for (int& tile : g.tile) tile = simab::add_out(b, size_t(kD) * kKeys * tile_rows * 2u);
    return g;
}

// The bound sink launch (rule_mla_dsa_attn_decode_sink): q, k and v over one pool, block tables, seq_meta, the list,
// out, out_lse, attn_sink, the BF16 ring, row slots; scale, mask mode 3, window 128, diff block 1, 1 KV head,
// normalized out, shared KV, no softcap.
::ge::TpcLaunchParams sink_params(const simab::Bench& b, const Regions& g, const Case& c, bool fp4) {
    auto           va   = [&b](int r) { return b.mem.regions[size_t(r)].va; };
    const uint32_t R    = c.bucket;
    const auto     pool = fp4 ? tpc_tensor_4d(va(g.pool), ::ge::kTpcDtUint8, 256u, fp4_lines(c.block), 1u, c.pages)
                              : tpc_tensor_4d(va(g.pool), ::ge::kTpcDtBf16, kD, c.block, 1u, c.pages);
    ::ge::TpcLaunchParams p;
    p.tensors = {tpc_tensor_3d(va(g.q), ::ge::kTpcDtBf16, kD, kHeads, R),
                 pool,
                 pool,
                 tpc_tensor_2d(va(g.bt), ::ge::kTpcDtInt32, c.logical, R),
                 tpc_tensor_2d(va(g.meta), ::ge::kTpcDtInt32, 4u, R),
                 tpc_tensor_2d(va(g.list), ::ge::kTpcDtInt32, kWidth, R),
                 tpc_tensor_3d(va(g.out), ::ge::kTpcDtBf16, kD, kHeads, R),
                 tpc_tensor_2d(va(g.lse), ::ge::kTpcDtFp32, kHeads, R),
                 tpc_tensor_2d(va(g.sink), ::ge::kTpcDtFp32, kHeads, 1u),
                 tpc_tensor_4d(va(g.win), ::ge::kTpcDtBf16, kD, kWin, 1u, c.slots),
                 tpc_tensor_2d(va(g.slots), ::ge::kTpcDtInt32, R, 1u)};
    const float scale = 1.0f / std::sqrt(float(kD));
    uint32_t    bits  = 0u;
    std::memcpy(&bits, &scale, 4u);
    p.srfs         = {bits, 3u, kWin, 1u, 1u, 0u, 1u << 18, 0u};
    p.grid_size[0] = kHeads / kBoxH;
    p.grid_size[1] = R;
    return p;
}

// The simulator form of an engine tensor: its region found by address, sizes and strides as they are.
tsim::Tensor sim_tensor(const tsim::Memory& m, const ::ge::BlockTpcTensor& e) {
    const uint64_t va = tpc_tensor_va(e);
    tsim::Tensor   t;
    for (size_t i = 0u; i < m.regions.size(); ++i) {
        if (va >= m.regions[i].va && va < m.regions[i].va + m.regions[i].bytes) t.region = int(i);
    }
    if (t.region < 0) throw std::runtime_error("tensor address outside every region");
    t.offset = va - m.regions[size_t(t.region)].va;
    t.dt     = tsim::Dt(e.tensor_config & 0xFu);
    t.rank   = ((e.tensor_config >> 16u) & 7u) + 1u;
    t.pad    = e.padding_value;
    t.size   = {e.dim_0_size, e.dim_1_size, e.dim_2_size, e.dim_3_size, e.dim_4_size};
    t.stride = {e.dim_0_stride, e.dim_1_stride, e.dim_2_stride, e.dim_3_stride, e.dim_4_stride};
    return t;
}

tsim::Launch sim_launch(const tsim::Memory& m, const ::ge::TpcLaunchParams& p) {
    tsim::Launch l;
    for (const auto& e : p.tensors) l.tensors.push_back(sim_tensor(m, e));
    l.srfs = p.srfs;
    for (size_t i = 0u; i < 5u; ++i) l.grid[i] = p.grid_size[i];
    return l;
}

// Every box of a launch whose index space is dim 0 only (the key list and gather launches), as make_tpc_op cuts it.
void run_op(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, const ::ge::TpcLaunchParams& p) {
    if (p.grid_size[1] != 1u || p.grid_size[2] != 1u) throw std::runtime_error("run_op: index space beyond dim 0");
    b.launch = sim_launch(b.mem, p);
    b.mem.text = &text;
    const uint32_t n = p.grid_size[0], box = p.box_size[0];
    for (uint32_t x = 0u; x < n; x += box) {
        (void)tsim::run_box(api, b.mem, text, b.launch, {int(x), 0, 0, 0, 0}, {int(std::min(box, n - x)), 1, 1, 1, 1},
                            nullptr);
    }
    b.mem.text = nullptr;
}

// Every box of the sink launch: 4 heads by 1 row, the index space in heads.
void run_sink(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, const ::ge::TpcLaunchParams& p) {
    b.launch = sim_launch(b.mem, p);
    b.mem.text = &text;
    for (uint32_t y = 0u; y < p.grid_size[1]; ++y) {
        for (uint32_t x = 0u; x < p.grid_size[0]; ++x) {
            (void)tsim::run_box(api, b.mem, text, b.launch, {int(x * kBoxH), int(y), 0, 0, 0},
                                {int(kBoxH), 1, 1, 1, 1}, nullptr);
        }
    }
    b.mem.text = nullptr;
}

// Head h's keys from its output row and out_lse; false with a reason when the output does not decode.
bool head_keys(const uint16_t* o, float lse, uint32_t h, KeySet& keys, std::string& why) {
    if (!std::isfinite(lse) || o[kCols + h] == 0u) return true;  // no key at all, or none of chunk h
    const double n = std::round(std::exp(double(lse)));
    if (std::fabs(std::exp(double(lse)) - n) > 1e-3 * n || o[kCols + h] != kOne) {
        why = "head " + std::to_string(h) + " lse " + std::to_string(lse) + " does not give a key count";
        return false;
    }
    for (uint32_t c = 0u; c < kChunks; ++c) {
        if (c != h && o[kCols + c] != 0u) {
            why = "head " + std::to_string(h) + " weighs a chunk " + std::to_string(c) + " key";
            return false;
        }
    }
    for (uint32_t col = 0u; col < kCols; ++col) {
        const double m = double(bf16_value(o[col])) * n, mr = std::round(m);
        if (std::fabs(m - mr) > 0.25) {
            why = "head " + std::to_string(h) + " value " + std::to_string(col) + " is no whole count";
            return false;
        }
        if (mr > 0.0) keys[h * kCols + col] += uint32_t(mr);
    }
    return true;
}

bool sink_keys(const simab::Bench& b, const Regions& g, uint32_t r, KeySet& keys, std::string& why) {
    for (uint32_t h = 0u; h < kHeads; ++h) {
        const uint16_t* o = at<uint16_t>(b, g.out) + (size_t(r) * kHeads + h) * kD;
        if (!head_keys(o, at<float>(b, g.lse)[size_t(r) * kHeads + h], h, keys, why)) return false;
    }
    return true;
}

// The key a tile row holds; UINT32_MAX unless it is exactly one key's row.
uint32_t tile_key(const uint16_t* row) {
    uint32_t col = UINT32_MAX, chunk = UINT32_MAX, ones = 0u;
    for (uint32_t i = 0u; i < kD; ++i) {
        if (row[i] == 0u) continue;
        if (row[i] != kOne) return UINT32_MAX;
        ++ones;
        if (i < kCols) {
            col = i;
        } else {
            chunk = i - kCols;
        }
    }
    return (ones == 2u && col != UINT32_MAX && chunk < kChunks) ? chunk * kCols + col : UINT32_MAX;
}

// Row r's keys under the mask: each tile row must be the key its entry names; rows off the mask must be zero.
bool matrix_keys(const simab::Bench& b, const Regions& g, const Universe& u, uint32_t r, int tile, uint32_t tile_row,
                 KeySet& keys, std::string& why) {
    const int32_t*  pb   = at<int32_t>(b, g.pb) + size_t(r) * kKeys;
    const int32_t*  sl   = at<int32_t>(b, g.sl) + size_t(r) * kKeys;
    const uint32_t* mask = at<uint32_t>(b, g.mask) + size_t(r) * (kKeys / 32u);
    for (uint32_t k = 0u; k < kKeys; ++k) {
        const uint16_t* row  = at<uint16_t>(b, tile) + (size_t(tile_row) + k) * kD;
        const bool      live = ((mask[k / 32u] >> (k % 32u)) & 1u) != 0u;
        const uint32_t  id   = tile_key(row);
        if (!live && std::any_of(row, row + kD, [](uint16_t v) { return v != 0u; })) {
            why = "entry " + std::to_string(k) + " is off the mask but its tile row is not zero";
            return false;
        }
        if (live && (id == UINT32_MAX || id != u.entry_key(pb[k], sl[k]))) {
            why = "entry " + std::to_string(k) + " (" + std::to_string(pb[k]) + ", " + std::to_string(sl[k]) +
                  ") gathered a row that is not the one it names";
            return false;
        }
        if (live) keys[id] += 1u;
    }
    return true;
}

// The first key the two sets do not read equally often, named; empty when they agree.
std::string first_difference(const KeySet& sink, const KeySet& mat, const Universe& u) {
    const auto times = [](const KeySet& s, uint32_t id) {
        const auto it = s.find(id);
        return it == s.end() ? 0u : it->second;
    };
    for (const KeySet* s : {&sink, &mat}) {
        for (const auto& kv : *s) {
            const uint32_t a = times(sink, kv.first), m = times(mat, kv.first);
            if (a != m) return u.name(kv.first) + ": sink x" + std::to_string(a) + ", matrix x" + std::to_string(m);
        }
    }
    return "";
}

size_t total(const std::vector<KeySet>& rows) {
    size_t n = 0u;
    for (const KeySet& s : rows) {
        for (const auto& kv : s) n += kv.second;
    }
    return n;
}

struct Texts {
    std::vector<uint8_t> sink, keylist, gather;
};

// The bucket's group split as the engine plans it behind its attention scratch.
DdMmeAttnShape plan_shape(uint32_t rows) {
    DirectDecodeDims           dims{};
    DirectDecodeAttnSramLayout attn{};
    DdMmeAttnShape             shape{};
    std::string                err;
    if (!DirectDecodeAttnSramLayout::build(0x00007FFC00000000ULL, kDirectDecodeG2TotalSramBytes, rows, dims, attn, &err) ||
        !DdMmeAttnShape::plan(dims.mme_attn, rows, kKeys, DdMmeAttnSramLayout::free_after(attn), shape, &err)) {
        throw std::runtime_error("plan rows " + std::to_string(rows) + ": " + err);
    }
    return shape;
}

DirectDecodeKernelEntry fake_entry(uint64_t va) {
    DirectDecodeKernelEntry e{};
    e.hbm_va = va;
    return e;
}

// The key list launch the engine makes from the sink launch, run.
void run_keylist(const tsim::Api& api, simab::Bench& b, const Regions& g, const ::ge::TpcLaunchParams& sp,
                 uint32_t rows, const std::vector<uint8_t>& text) {
    DdKvKeylistParams kp{};
    ::ge::ChainOpSpec op{};
    std::string       err;
    auto              va = [&b](int r) { return b.mem.regions[size_t(r)].va; };
    // The model's rows of a page: dim 1 of a BF16 pool, an FP4 page's latent rows (its dim 0 is a line).
    const uint32_t    page_rows = latent_block_rows(sp.tensors[1].dim_0_size, sp.tensors[1].dim_1_size);
    if (!DdKvKeylistParams::from_paged_attn(sp, fake_entry(0x1000u), page_rows, rows, kKeys, kDdKvKeylistModeSparse,
                                            va(g.pb), va(g.sl), va(g.mask), 0u, kDdKvKeylistSobSlot, kp, &err) ||
        !build_dd_kv_keylist_tpc_op(kp, op, &err)) {
        throw std::runtime_error("key list launch: " + err);
    }
    run_op(api, b, text, op.tpc);
}

struct Sets {
    std::vector<KeySet> sink, mat;
    std::string         why;
};

// Each group's gather launch as the chain emits it, run, and the keys of the group's rows read off its tile.
bool gather_groups(const tsim::Api& api, simab::Bench& b, const Regions& g, const Universe& u,
                   const ::ge::TpcLaunchParams& sp, const DdMmeAttnShape& shape, const std::vector<uint8_t>& text,
                   Sets& s) {
    DdMmeAttnBindings   bind{};
    DdMmeAttnSramLayout sram{};
    DdMmeAttnKernels    kernels{};
    auto                va = [&b](int r) { return b.mem.regions[size_t(r)].va; };
    if (!DdMmeAttnBindings::from_paged_attn(sp, shape, va(g.q), va(g.out), bind)) throw std::runtime_error("bindings");
    bind.gather_pb_va = va(g.pb);
    bind.gather_sl_va = va(g.sl);
    bind.mask_va      = va(g.mask);
    sram.k_tile[0]    = va(g.tile[0]);
    sram.k_tile[1]    = va(g.tile[1]);
    kernels.gather    = fake_entry(0x2000u);
    const detail_ddattn::BuildCtx ctx{shape, sram, kernels, bind};
    for (uint32_t grp = 0u; grp < shape.groups(); ++grp) {
        run_op(api, b, text, detail_ddattn::make_gather_op(ctx, DdMmeAttnStep{DdMmeAttnStepKind::kGather, grp, 0u, -1}).tpc);
        for (uint32_t i = 0u; i < shape.group_rows; ++i) {
            const uint32_t r = ctx.first_row(grp) + i;
            if (!matrix_keys(b, g, u, r, g.tile[ctx.bank(grp)], i * kKeys, s.mat[r], s.why)) {
                s.why = "row " + std::to_string(r) + ": " + s.why;
                return false;
            }
        }
    }
    return true;
}

struct Outcome {
    bool        ok = false;
    std::string line;
};

Outcome compare_rows(const Case& c, const Universe& u, const Sets& s, const simab::Bench& b) {
    const size_t n_sink = total(s.sink), n_mat = total(s.mat);
    std::string  diff;
    for (uint32_t r = 0u; r < c.bucket && diff.empty(); ++r) {
        const std::string d = first_difference(s.sink[r], s.mat[r], u);
        if (!d.empty()) diff = "row " + std::to_string(r) + " " + d;
    }
    const bool ok = diff.empty() && simab::clean(b) && n_sink > 0u && simab::written_bytes(b) > 0u;
    return {ok, "sink_keys=" + std::to_string(n_sink) + " matrix_keys=" + std::to_string(n_mat) +
                    (diff.empty() ? "" : " first " + diff) + (ok ? " EQUAL" : " DIFF")};
}

Outcome run_case(const tsim::Api& api, const Case& c, const Texts& tx, bool fp4, bool control) {
    const Universe u{c.slots, c.block, c.pages};
    if (u.size() > kMaxKeys) throw std::runtime_error(c.name + ": more keys than the encoding holds");
    const DdMmeAttnShape shape = plan_shape(c.bucket);
    simab::Bench         b;
    const Regions        g = make_regions(b, c, make_tables(c, control), shape.group_rows, fp4);
    fill_keys(b, g, u, fp4);
    fill_query(b, g, c.bucket);
    const ::ge::TpcLaunchParams sp = sink_params(b, g, c, fp4);
    run_sink(api, b, tx.sink, sp);
    run_keylist(api, b, g, sp, c.bucket, tx.keylist);
    Sets s{std::vector<KeySet>(c.bucket), std::vector<KeySet>(c.bucket), ""};
    for (uint32_t r = 0u; r < c.bucket && s.why.empty(); ++r) {
        if (!sink_keys(b, g, r, s.sink[r], s.why)) s.why = "sink row " + std::to_string(r) + ": " + s.why;
    }
    if (!s.why.empty() || !gather_groups(api, b, g, u, sp, shape, tx.gather, s)) return {false, s.why + " DIFF"};
    return compare_rows(c, u, s, b);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : all_cases()) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    if (argc < 6 || (std::string(argv[5]) != "bf16" && std::string(argv[5]) != "fp4")) {
        std::fprintf(stderr, "usage: test_dd_mme_keys <libtpcsim.so> <sink.o> <keylist.o> <gather.o> <bf16|fp4> "
                             "[case] [control]\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const Texts       tx{tsim::elf_text(argv[2]), tsim::elf_text(argv[3]), tsim::elf_text(argv[4])};
    const bool        fp4 = std::string(argv[5]) == "fp4";
    const std::string only = argc > 6 ? argv[6] : "";
    const bool        control = argc > 7 && std::string(argv[7]) == "control";
    int               fails = 0, ran = 0;
    for (const Case& c : all_cases()) {
        if (!only.empty() && c.name != only) continue;
        ++ran;
        Outcome o;
        try {
            o = run_case(api, c, tx, fp4, control);
        } catch (const std::exception& e) {
            o = {false, std::string("refused: ") + e.what() + " DIFF"};
        }
        std::printf("case %-22s %s rows=%u %s\n", c.name.c_str(), fp4 ? "fp4" : "bf16", c.bucket, o.line.c_str());
        fails += o.ok ? 0 : 1;
    }
    if (ran == 0) fails = 1;
    std::printf("RESULT %s cases=%d failures=%d%s\n", fails == 0 ? "PASS" : "FAIL", ran, fails,
                control ? " (control)" : "");
    return fails == 0 ? 0 : 1;
}
