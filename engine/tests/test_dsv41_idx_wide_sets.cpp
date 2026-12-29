// Host test of the wide key search's tile sets in turn and batches (banz/core/key_search/wide_sets.hpp).
// Proves, for dense and candidate launches at 6, 24, 48, 72, 96 and 144 rows (1 to 24 chats), 4K, 14K, 40K and mixed
// lengths, one and four cards:
//   - same ops as the plain form (banz/core/key_search/idx_exec.hpp idx_exec_score_ops) record for record, only the SRAM key tile and
//     dots addresses moved, so every kernel and matrix job computes the same bytes;
//   - SRAM: every key tile and dots region inside one set of the caller's room (the step path: two sets of 3.5 MiB at
//     the attention region start; the one chat hook: 1,160,192 B above its highest region, two sets at 8 heads, one
//     at 32), at most the room's tiles a batch
//     (1 in the sets form);
//   - waits: replaying the chain builder's explicit SOB rule (an op waits every earlier op that signalled a slot in its
//     mask), every pair of ops whose SRAM regions overlap with a write is ordered, so no reader sees a half written
//     tile and no writer overwrites a region still read; the score regions of unordered reduces are disjoint; the last
//     op comes after every op.
#include "banz/core/key_search/wide_sets.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

namespace wl = banz::core::idx_wide;

constexpr uint64_t kBase  = 0x7f000000ULL;  // SRAM base of the sets
constexpr uint64_t kTile  = 0x7e000000ULL;  // plain form's key tile and dots (another SRAM spot)
constexpr uint64_t kDots  = kTile + (256u << 10u);
constexpr uint64_t kBound = 0x9000000ULL;
constexpr uint64_t kSet   = wl::kSetBytes;

struct Case {
    std::string          name;
    std::vector<int32_t> pos;    // a position a row, chats of 6 rows in order
    bool                 cand  = false;
    uint32_t             world = 4u;
};

std::vector<int32_t> chats(uint32_t n, const std::vector<int32_t>& base) {
    std::vector<int32_t> pos;
    for (uint32_t c = 0; c < n; ++c) {
        for (int32_t r = 0; r < 6; ++r) pos.push_back(base[c % base.size()] + 100 * int32_t(c) + r);
    }
    return pos;
}

::ge::TpcLaunchParams bound(uint32_t rows, bool cand) {
    auto t = [](uint64_t va, uint32_t d0, uint32_t d1) {
        return banz::idx_exec_tensor(va, ::ge::kTpcDtBf16, d0, d1, d0);
    };
    ::ge::TpcLaunchParams p{};
    p.tensors = {t(0x2000000ULL, 128u, 32u * rows), t(0x3000000ULL, 32u, rows), t(0x4000000ULL, rows, 1u),
                 t(0x1000000ULL, 256u, rows),       t(0x5000000ULL, 128u, 64u), t(0x6000000ULL, 2048u, rows),
                 t(0x7000000ULL, 16384u, rows)};
    p.srfs = {4u, cand ? 1u : 0u, 0x3e000000u};
    return p;
}

struct Built {
    ::ge::TpcLaunchParams p;
    banz::IdxMmeLaunch    l;
    banz::IdxMmeJobs      j;
};

bool build(const Case& c, Built& b) {
    const uint32_t rows = static_cast<uint32_t>(c.pos.size());
    b.p                 = bound(rows, c.cand);
    std::vector<banz::core::IdxWideRow> wr;
    for (size_t i = 0; i < c.pos.size(); ++i) wr.push_back({int32_t(i / 6u), c.pos[i]});
    wl::LaunchIn in{};
    in.bound  = &b.p;
    in.rows   = &wr;
    in.slots  = 16384u;
    in.heads  = 32u;
    in.world  = c.world;
    in.tables = [&wr](uint64_t, uint32_t width, std::vector<int32_t>& out) {
        out.assign(size_t(width) * wr.size(), 0);
        for (size_t r = 0; r < wr.size(); ++r) {
            for (uint32_t k = 0; k < width; ++k) out[r * width + k] = wr[r].slot * 1000 + int32_t(k);
        }
        return true;
    };
    std::string why = wl::make_launch(in, b.l);
    if (why.empty()) wl::stable_jobs(b.l, b.j, why);
    check(why.empty(), c.name + ": records built " + why);
    check(!why.empty() || b.j.bounds.size() * sizeof(int32_t) <= wl::kBoundSlotBytes,
          c.name + ": bound arrays fit one ring slot (" + std::to_string(b.j.bounds.size() * 4u) + " B)");
    return why.empty();
}

wl::ExecRes res() {
    wl::ExecRes r;
    r.kernels.gather = {0xA000ULL, 0x11ULL, false};
    r.kernels.reduce = {0xB000ULL, 0x22ULL, false};
    r.sram_tile      = kTile;
    r.sram_dots      = kDots;
    r.sram_win_base  = kTile;
    r.sram_win_bytes = 50329600ULL;
    return r;
}

uint64_t elem_bytes(const ::ge::BlockTpcTensor& t) { return (t.tensor_config & 0xFu) == ::ge::kTpcDtBf16 ? 2u : 4u; }

struct Span {
    uint64_t lo = 0ULL, hi = 0ULL;
};

Span tensor_span(const ::ge::BlockTpcTensor& t) {
    const uint64_t va = wl::tensor_va(t);
    return {va, va + (uint64_t(t.dim_1_size - 1u) * t.dim_1_stride + t.dim_0_size) * elem_bytes(t)};
}

bool in_sram(const Span& s) { return s.lo >= kTile && s.hi <= kBase + 2u * kSet; }

// SRAM reads and writes of one op of the sets chain.
void footprint(const banz::IdxMmeJobs& j, const wl::SetsChain& sc, size_t i, std::vector<Span>& rd,
               std::vector<Span>& wr) {
    const ::ge::ChainOpSpec& op = sc.ops[i];
    const wl::OpRec&         rc = sc.recs[i];
    rd.clear();
    wr.clear();
    if (rc.kind == wl::OpKind::kMat) {
        const banz::IdxMmeShape s = j.mats[rc.index].shape;
        rd.push_back({op.mme_addr_b, op.mme_addr_b + uint64_t(s.n) * 128u * 2u});
        wr.push_back({op.mme_addr_c, op.mme_addr_c + uint64_t(s.m) * s.n * 4u});
        return;
    }
    if (rc.kind == wl::OpKind::kGather) {
        wr.push_back(tensor_span(op.tpc.tensors[3]));
        return;
    }
    const Span d = tensor_span(op.tpc.tensors[0]);
    if (in_sram(d)) rd.push_back(d);
}

bool overlap(const Span& a, const Span& b) { return a.lo < b.hi && b.lo < a.hi; }

// Ops each op is ordered after, by the builder's explicit SOB rule and transitivity.
std::vector<std::vector<bool>> ordered_after(const wl::SetsChain& sc) {
    const size_t                   n = sc.ops.size();
    std::vector<std::vector<bool>> hb(n, std::vector<bool>(n, false));
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < i; ++k) {
            const ::ge::ChainOpSpec& o   = sc.ops[k];
            const uint32_t           bit = o.engine_group == ::ge::kScalGroupMme ? 16u + o.signal_sob_slot
                                                                                 : uint32_t(o.signal_sob_slot);
            if (!o.signal_after || (sc.ops[i].wait_sob_mask & (1u << bit)) == 0u) continue;
            hb[i][k] = true;
            for (size_t m = 0; m < k; ++m) hb[i][m] = hb[i][m] || hb[k][m];
        }
    }
    return hb;
}

std::string op_text(const ::ge::ChainOpSpec& op) {
    std::string s = std::to_string(op.engine_group) + "/" + std::to_string(op.tpc.kernel_text_hbm_va) + "/";
    for (uint32_t v : op.tpc.srfs) s += std::to_string(v) + ",";
    for (uint32_t g : op.tpc.grid_size) s += std::to_string(g) + ".";
    for (uint32_t g : op.tpc.box_size) s += std::to_string(g) + ".";
    for (const auto& t : op.tpc.tensors) {
        s += std::to_string(wl::tensor_va(t)) + ":" + std::to_string(t.dim_0_size) + "x" +
             std::to_string(t.dim_1_size) + "s" + std::to_string(t.dim_1_stride) + ";";
    }
    return s + std::to_string(op.mme_addr_a) + "|" + std::to_string(op.mme_addr_b) + "|" +
           std::to_string(op.mme_addr_c);
}

// The plain op of a sets op's record with the plain SRAM addresses moved to the sets ones.
::ge::ChainOpSpec moved(const ::ge::ChainOpSpec& plain, const banz::IdxMmeJobs& j, const wl::SetsChain& sc,
                        const wl::OpRec& rc) {
    ::ge::ChainOpSpec op = plain;
    if (rc.kind == wl::OpKind::kGather) {
        op.tpc.tensors[3].base_addr_low  = static_cast<uint32_t>(sc.tile[rc.index]);
        op.tpc.tensors[3].base_addr_high = static_cast<uint32_t>(sc.tile[rc.index] >> 32u);
    } else if (rc.kind == wl::OpKind::kMat) {
        op.mme_addr_b = sc.tile[j.mats[rc.index].gather];
        op.mme_addr_c = sc.dots[rc.index];
    } else if (j.reduces[rc.index].mat != banz::kIdxMmeNoMat) {
        const uint64_t va = wl::tensor_va(op.tpc.tensors[0]) - kDots + sc.dots[j.reduces[rc.index].mat];
        op.tpc.tensors[0].base_addr_low  = static_cast<uint32_t>(va);
        op.tpc.tensors[0].base_addr_high = static_cast<uint32_t>(va >> 32u);
    }
    return op;
}

// Index of each record's op in the plain form: per gather its op, then each of its matrix jobs and their reduces;
// the fills last.
void plain_index(const banz::IdxMmeJobs& j, std::vector<size_t>& g, std::vector<size_t>& m, std::vector<size_t>& r) {
    g.assign(j.gathers.size(), 0u);
    m.assign(j.mats.size(), 0u);
    r.assign(j.reduces.size(), 0u);
    size_t at = 0u;
    for (uint32_t gi = 0; gi < j.gathers.size(); ++gi) {
        g[gi] = at++;
        for (uint32_t mi = 0; mi < j.mats.size(); ++mi) {
            if (j.mats[mi].gather != gi) continue;
            m[mi] = at++;
            for (uint32_t ri = 0; ri < j.reduces.size(); ++ri) {
                if (j.reduces[ri].mat == mi) r[ri] = at++;
            }
        }
    }
    for (uint32_t ri = 0; ri < j.reduces.size(); ++ri) {
        if (j.reduces[ri].mat == banz::kIdxMmeNoMat) r[ri] = at++;
    }
}

void check_same_ops(const Built& b, const wl::SetsChain& sc, const std::string& tag) {
    std::string                    why;
    const wl::ExecRes              r = res();
    wl::TmplCache                  cache;
    std::vector<::ge::MmeDescriptorTemplate> tmpls;
    std::vector<::ge::ChainOpSpec> plain;
    check(wl::score_ops(b.l, b.j, b.p, r, kBound, cache, tmpls, plain, why), tag + ": plain ops " + why);
    std::vector<size_t> gi, mi, ri;
    plain_index(b.j, gi, mi, ri);
    check(sc.ops.size() == plain.size() && sc.recs.size() == plain.size(), tag + ": one op a record");
    std::vector<int> seen(plain.size(), 0);
    bool             same = sc.ops.size() == plain.size();
    for (size_t i = 0; same && i < sc.ops.size(); ++i) {
        const wl::OpRec& rc = sc.recs[i];
        const size_t     at = rc.kind == wl::OpKind::kGather ? gi[rc.index]
                              : rc.kind == wl::OpKind::kMat  ? mi[rc.index]
                                                             : ri[rc.index];
        ++seen[at];
        same = op_text(moved(plain[at], b.j, sc, rc)) == op_text(sc.ops[i]) &&
               (sc.ops[i].mme_tmpl == nullptr) == (plain[at].mme_tmpl == nullptr);
    }
    check(same && std::all_of(seen.begin(), seen.end(), [](int s) { return s == 1; }),
          tag + ": same ops as the plain form, only SRAM addresses moved");
}

void check_sram(const Built& b, const wl::SetsChain& sc, const wl::ExecRoom& room, const std::string& tag) {
    const uint32_t max_tiles = room.batch_tiles;
    const uint64_t set_b     = room.set_bytes();
    auto in_one_set = [&room, set_b](uint64_t lo, uint64_t bytes) {
        const uint64_t s = (lo - room.base) / set_b;
        return lo >= room.base && s < room.sets && lo + bytes <= room.base + (s + 1u) * set_b && lo % 256u == 0u;
    };
    bool ok = true;
    for (uint32_t g = 0; g < b.j.gathers.size(); ++g) ok = ok && in_one_set(sc.tile[g], b.j.gathers[g].s_tile * 256ull);
    for (uint32_t m = 0; m < b.j.mats.size(); ++m) {
        ok = ok && in_one_set(sc.dots[m], uint64_t(b.j.mats[m].shape.m) * b.j.mats[m].shape.n * 4u);
    }
    check(ok, tag + ": every key tile and dots region inside one set of the room, 256 B aligned");
    bool tiles_ok = !sc.batch_tiles.empty();
    for (uint32_t n : sc.batch_tiles) tiles_ok = tiles_ok && n >= 1u && n <= max_tiles;
    check(tiles_ok, tag + ": at most " + std::to_string(max_tiles) + " tiles a batch");
}

void check_waits(const Built& b, const wl::SetsChain& sc, const std::string& tag) {
    const auto        hb = ordered_after(sc);
    const size_t      n  = sc.ops.size();
    std::vector<Span> ri, wi, rk, wk;
    bool              ok = true;
    for (size_t k = 1; k < n && ok; ++k) {
        footprint(b.j, sc, k, rk, wk);
        for (size_t i = 0; i < k && ok; ++i) {
            footprint(b.j, sc, i, ri, wi);
            bool clash = false;
            for (const Span& w : wk) {
                for (const Span& o : ri) clash = clash || overlap(w, o);
                for (const Span& o : wi) clash = clash || overlap(w, o);
            }
            for (const Span& r : rk) {
                for (const Span& o : wi) clash = clash || overlap(r, o);
            }
            if (clash && !hb[k][i]) {
                ok = false;
                std::fprintf(stderr, "  unordered SRAM clash: op %zu after op %zu\n", k, i);
            }
        }
    }
    check(ok, tag + ": every SRAM clash ordered");
    bool last_after_all = n > 0u;
    for (size_t i = 0; i + 1u < n; ++i) last_after_all = last_after_all && hb[n - 1u][i];
    check(last_after_all, tag + ": the last op after every op");
    bool explicit_all = true;
    for (const auto& op : sc.ops) {
        explicit_all = explicit_all && (op.flags & ::ge::kChainOpExplicitSobSlots) != 0u && op.signal_after;
    }
    check(explicit_all, tag + ": explicit SOB slots on every op");
}

// Reduces write [their rows with a bound, their slots]; two reduces may run unordered, so these must not overlap.
void check_scores_disjoint(const Built& b, const std::string& tag) {
    const auto& j  = b.j;
    bool        ok = true;
    for (size_t x = 0; x < j.reduces.size(); ++x) {
        for (size_t y = x + 1u; y < j.reduces.size(); ++y) {
            const auto& a = j.reduces[x];
            const auto& c = j.reduces[y];
            const bool  slots = a.s_start < c.s_start + c.s_tile && c.s_start < a.s_start + a.s_tile;
            for (uint32_t r = 0; slots && r < j.rows; ++r) {
                const bool both = j.bounds[size_t(a.bounds) * j.rows + r] >= 0 &&
                                  j.bounds[size_t(c.bounds) * j.rows + r] >= 0;
                ok              = ok && !both;
            }
        }
    }
    check(ok, tag + ": score regions of the reduces disjoint");
}

// One chain in `room`: built, same ops as the plain form, inside the room, every SRAM clash ordered.
void check_room(const Built& b, const wl::ExecRoom& room, const std::string& tag) {
    wl::TmplCache cache;
    wl::SetsChain sc;
    std::string   why;
    check(wl::sets_chain(b.l, b.j, b.p, res(), room, kBound, cache, sc, why), tag + ": built " + why);
    check_same_ops(b, sc, tag);
    check_sram(b, sc, room, tag);
    check_waits(b, sc, tag);
}

void run_case(const Case& c) {
    Built b;
    if (!build(c, b)) return;
    check_scores_disjoint(b, c.name);
    for (const wl::Form f : {wl::Form::kSets, wl::Form::kBatches}) {
        check_room(b, wl::room_of(f, kBase), c.name + (f == wl::Form::kSets ? " sets" : " batches"));
    }
}

// The one chat hook's room above its highest region (6 rows): 1,160,192 B; two sets at 8 heads a card, one at 32.
void test_caller_rooms() {
    const wl::ExecRoom fixed = wl::room_of(wl::Form::kBatches, kBase);
    check(fixed.base == kBase && fixed.bytes == 2u * kSet && fixed.sets == 2u && fixed.batch_tiles == 8u &&
              wl::room_of(wl::Form::kSets, kBase).batch_tiles == 1u,
          "the step path's room: the attention region start, two sets of 3.5 MiB, 8 or 1 tiles a batch");
    constexpr uint64_t kOneChat = 1160192u;
    Built              b8, b32;
    if (build({"6 rows 40K dense, 8 heads", chats(1u, {40020}), false, 4u}, b8)) {
        check_room(b8, {kBase, kOneChat, 2u, 8u}, "one chat, 8 heads, two sets");
        check_room(b8, {kBase, kOneChat, 1u, 8u}, "one chat, 8 heads, one set");
    }
    if (build({"6 rows 40K dense, 32 heads", chats(1u, {40020}), false, 1u}, b32)) {
        check_room(b32, {kBase, kOneChat, 1u, 8u}, "one chat, 32 heads, one set");
        wl::TmplCache cache;
        wl::SetsChain sc;
        std::string   why;
        check(!wl::sets_chain(b32.l, b32.j, b32.p, res(), {kBase, kOneChat, 2u, 8u}, kBound, cache, sc, why) &&
                  why == "a key tile and its dots above one SRAM set" && sc.ops.empty(),
              "32 heads in two sets of the one chat room: refused with its reason, no ops");
        check(!wl::sets_chain(b32.l, b32.j, b32.p, res(), {kBase, 2u * kSet, 3u, 8u}, kBound, cache, sc, why) &&
                  why == "room sets not 1 or 2",
              "three sets refused");
        check(!wl::sets_chain(b32.l, b32.j, b32.p, res(), {kBase, 2u * kSet, 2u, 0u}, kBound, cache, sc, why) &&
                  why == "room tiles a batch 0",
              "no tiles a batch refused");
    }
}

void test_batches_fill_sets() {
    Built b;
    if (!build({"48 rows 40K dense", chats(8u, {40020}), false, 4u}, b)) return;
    wl::TmplCache cache;
    wl::SetsChain sc;
    std::string   why;
    check(wl::sets_chain(b.l, b.j, b.p, res(), wl::room_of(wl::Form::kBatches, kBase), kBound, cache, sc, why),
          "built " + why);
    // M 48: a tile is 256 KiB keys plus 192 KiB dots, so 8 tiles fill 3.5 MiB exactly.
    check(!sc.batch_tiles.empty() &&
              *std::max_element(sc.batch_tiles.begin(), sc.batch_tiles.end()) == wl::kMaxBatchTiles,
          "full batches of 8 at 8 heads a card");
}

void test_form_choice() {
    check(wl::parse_form(nullptr) == wl::Form::kPlain && wl::parse_form("plain") == wl::Form::kPlain &&
              wl::parse_form("sets") == wl::Form::kSets && wl::parse_form("batches") == wl::Form::kBatches &&
              wl::parse_form("Batches") == wl::Form::kPlain,
          "BANZ_DECODE_IDX_MME_WIDE_FORM: plain (default), sets or batches, exactly");
    check(wl::form_sram_bytes(wl::Form::kPlain) == (1280ull << 10u) &&
              wl::form_sram_bytes(wl::Form::kSets) == 2u * kSet && wl::form_sram_bytes(wl::Form::kBatches) == 2u * kSet,
          "SRAM a form: 1.25 MiB plain, 2 x 3.5 MiB sets and batches");
    Built b;
    if (!build({"48 rows 40K dense", chats(8u, {40020}), false, 4u}, b)) return;
    wl::ExecRes r = res();
    r.sram_tile   = kBase;
    r.sram_dots   = kBase + (256u << 10u);
    for (const wl::Form f : {wl::Form::kPlain, wl::Form::kSets, wl::Form::kBatches}) {
        wl::TmplCache                            cache;
        std::vector<::ge::MmeDescriptorTemplate> tmpls;
        std::vector<::ge::ChainOpSpec>           ops;
        std::string                              why;
        check(wl::form_ops(f, b.l, b.j, b.p, r, kBound, cache, tmpls, ops, why), "form ops built " + why);
        bool explicit_all = !ops.empty(), tmpl_ok = true;
        for (const auto& op : ops) {
            explicit_all = explicit_all && (op.flags & ::ge::kChainOpExplicitSobSlots) != 0u;
            if (op.engine_group == ::ge::kScalGroupMme) {
                tmpl_ok = tmpl_ok && op.mme_tmpl >= tmpls.data() && op.mme_tmpl < tmpls.data() + tmpls.size();
            }
        }
        check(explicit_all == (f != wl::Form::kPlain), "explicit waits only in sets and batches");
        check(tmpl_ok, "matrix ops point into the templates the caller keeps");
    }
}

}  // namespace

int main() {
    test_form_choice();
    const std::vector<Case> cases = {
        {"48 rows 40K dense", chats(8u, {40020}), false, 4u},
        {"48 rows 40K candidates", chats(8u, {40020}), true, 4u},
        {"48 rows 4K dense", chats(8u, {4020}), false, 4u},
        {"48 rows mixed dense", chats(8u, {4020, 40020, 16020, 60020}), false, 4u},
        {"48 rows mixed candidates", chats(8u, {4020, 40020, 16020, 60020}), true, 4u},
        {"24 rows 40K dense", chats(4u, {40020}), false, 4u},
        {"24 rows mixed dense", chats(4u, {4020, 40020}), false, 4u},
        {"24 rows 40K one card (M 192)", chats(4u, {40020}), false, 1u},
        {"6 rows 14K dense", chats(1u, {14020}), false, 4u},
        {"6 rows 40K candidates", chats(1u, {40020}), true, 4u},
        {"72 rows mixed dense", chats(12u, {4020, 14020, 40020}), false, 4u},
        {"96 rows mixed dense", chats(16u, {4020, 14020, 40020, 60020}), false, 4u},
        {"96 rows mixed candidates", chats(16u, {4020, 14020, 40020, 60020}), true, 4u},
        {"144 rows mixed dense", chats(24u, {4020, 14020, 40020, 60020}), false, 4u},
        {"144 rows mixed candidates", chats(24u, {4020, 14020, 40020, 60020}), true, 4u},
        {"144 rows 40K dense", chats(24u, {40020}), false, 4u},
        {"144 rows 40K one card (M 192)", chats(24u, {40020}), false, 1u},
    };
    for (const Case& c : cases) run_case(c);
    test_batches_fill_sets();
    test_caller_rooms();
    std::printf("dsv41_idx_wide_sets: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
