// Drafter walk width, host side (core walk_width.hpp and wide_walk.hpp; lane walkwide). Five modes over a
// BANZ_DSV41_MTP_WALK_DUMP file (record: u32 magic "WMD1", u32 items, u32 K; per item u32 slot, i32 position,
// i32 anchor, u32 rows; then each item's rows x K pairs (i32 id, f32 logit), best first, id -1 past the finite ones):
//   check <rank0.bnzw> <dump.bin> <replay.tsv>   every call split into the 4 ranks' top W and walked as the runner
//                                                walks: W 64 by the plain merge and walk (core session walk_draft_rows);
//                                                W 1,024 and the dump's K by the runner's greedy wide path
//                                                (session::wide_walk_topk_slice: the ranks' rows visited in unary order
//                                                with the pair bound). Each pick list must equal the replay's k64,
//                                                k1024 and kdump column. Exit 1 if not.
//   bench <rank0.bnzw> <dump.bin> <out.tsv>      host price on this CPU at W 64, 256, 1,024, 4,096: the top W of one
//                                                rank's 5 rows (32,320 logits a row shaped from the dump), the merge
//                                                and walk of one chat (plain at 64, wide above), the pair bound build.
//   full <rank0.bnzw> <dump.bin> <replay.tsv>    the card form of the whole vocabulary walk (core full_walk.hpp) at
//                                                1, 2, 4 and 8 cards: every card's part of each dumped row (words not
//                                                dumped at -inf), its best word and slot, the slot pick. Each pick list
//                                                must equal the replay's kdump column (the whole vocabulary walk).
//   fp8 <rank0.bnzw> <dump.bin> <replay.tsv>     the replay with the pair tables in FP8 (card form, 4 cards): a tsv on
//                                                stdout (k1024 = exact card form, kdump = FP8) for analyze_dump.py
//   chain <rank0.bnzw> <dump.bin> <any>          the card chain on the host (core card_walk_host, FP8) against the FP8
//                                                card form on every call at 1, 2, 4, 8 cards and 4 calls a chain
#include "banz/core/drafts/full_walk.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz_dsv41_mtp.hpp"
#include "banz_dsv41_session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace ss  = banz::dsv41::session;
namespace mtp = banz::dsv41::mtp;
namespace sess = banz::core::session;
namespace wd  = banz::core::drafts;

namespace {

constexpr uint32_t kMagic = 0x31444D57u;  // "WMD1"
constexpr uint32_t kRanks = 4u;
constexpr uint32_t kHead  = 64u;
using Clock               = std::chrono::steady_clock;

struct Call {
    int32_t              anchor = 0;
    uint32_t             rows   = 0u;
    std::vector<int32_t> ids;  // rows x K
    std::vector<float>   vals;
};

struct Dump {
    uint32_t          k = 0u;
    std::vector<Call> calls;
};

bool read_record(std::FILE* f, Dump& d) {
    uint32_t head[3] = {};
    if (std::fread(head, sizeof(head), 1u, f) != 1u || head[0] != kMagic) return false;
    d.k = head[2];
    std::vector<uint32_t> item(size_t(head[1]) * 4u);
    if (!item.empty() && std::fread(item.data(), 4u, item.size(), f) != item.size()) return false;
    std::vector<int32_t> pairs;
    for (uint32_t i = 0u; i < head[1]; ++i) {
        Call c;
        c.anchor = static_cast<int32_t>(item[i * 4u + 2u]);
        c.rows   = item[i * 4u + 3u];
        pairs.resize(size_t(c.rows) * d.k * 2u);
        if (!pairs.empty() && std::fread(pairs.data(), 4u, pairs.size(), f) != pairs.size()) return false;
        c.ids.resize(size_t(c.rows) * d.k);
        c.vals.resize(c.ids.size());
        for (size_t j = 0u; j < c.ids.size(); ++j) {
            c.ids[j] = pairs[2u * j];
            std::memcpy(&c.vals[j], &pairs[2u * j + 1u], 4u);
        }
        d.calls.push_back(std::move(c));
    }
    return true;
}

bool read_dump(const char* path, Dump& d) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return false;
    while (read_record(f, d)) {}
    std::fclose(f);
    return !d.calls.empty();
}

// The call's rows as the ranks' top `w` (local ids), as the cards hand them to the walk; 5 rows, unused rows empty.
std::vector<ss::RankMtpTopK> split(const Call& c, uint32_t k, uint32_t w, uint32_t vocab) {
    const uint32_t               shard = vocab / kRanks;
    std::vector<ss::RankMtpTopK> parts(kRanks);
    for (uint32_t r = 0u; r < kRanks; ++r) {
        parts[r].shard_elems = shard;
        parts[r].k           = w;
        parts[r].num_rows    = ss::kMtpDraftRows;
        parts[r].rows.assign(size_t(ss::kMtpDraftRows) * w, ss::MtpCand{});
    }
    for (uint32_t row = 0u; row < c.rows && row < ss::kMtpDraftRows; ++row) {
        std::vector<uint32_t> fill(kRanks, 0u);
        for (uint32_t j = 0u; j < k; ++j) {
            const int32_t id = c.ids[size_t(row) * k + j];
            if (id < 0) continue;
            const uint32_t r = uint32_t(id) / shard;
            if (r >= kRanks || fill[r] >= w) continue;
            parts[r].rows[size_t(row) * w + fill[r]++] = ss::MtpCand{c.vals[size_t(row) * k + j], int32_t(id - r * shard)};
        }
    }
    return parts;
}

std::string join(const std::vector<int32_t>& v) {
    std::string s;
    for (size_t i = 0u; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
}

mtp::MtpConfig walk_config() {
    mtp::MtpConfig cfg{};
    cfg.mode = mtp::MtpMode::Auto;
    return cfg;
}

// W 64: the plain merge and walk of the runner's walk over 64.
std::vector<int32_t> plain_walk(const std::vector<ss::RankMtpTopK>& parts, const Call& c,
                                const banz::spec::PairTables& t) {
    mtp::MarkovWalkResult res;
    std::string           err;
    const wd::PairMax     none;
    if (!sess::walk_draft_rows(walk_config(), {t, none, t.vocab, kHead, kHead}, parts, 0u,
                               std::min(c.rows, ss::kMtpDraftRows), c.anchor, banz::spec::SampleShape{},
                               banz::spec::DrawKey{}, 0u, res, err)) {
        std::fprintf(stderr, "walk refused: %s\n", err.c_str());
    }
    return res.tokens;
}

// W above 64: the runner's greedy wide path (core session wide_walk_rows over the ranks' rows, sorted here, so heaps).
std::vector<int32_t> wide_walk(const std::vector<ss::RankMtpTopK>& parts, const Call& c, uint32_t w,
                               const banz::spec::PairTables& t, const wd::PairMax& pm) {
    mtp::MarkovWalkResult res;
    std::string           err;
    if (!sess::wide_walk_rows(walk_config(), t, pm, parts, 0u, std::min(c.rows, ss::kMtpDraftRows), t.vocab, w, kHead,
                              c.anchor, res, err)) {
        std::fprintf(stderr, "wide walk refused: %s\n", err.c_str());
    }
    return res.tokens;
}

std::vector<std::vector<std::string>> read_tsv(const char* path) {
    std::ifstream                         f(path);
    std::vector<std::vector<std::string>> out;
    for (std::string line; std::getline(f, line);) {
        std::vector<std::string> cols;
        std::stringstream        s(line);
        for (std::string col; std::getline(s, col, '\t');) cols.push_back(col);
        out.push_back(std::move(cols));
    }
    return out;
}

int check(const banz::spec::PairTables& t, const Dump& d, const wd::PairMax& pm, const char* replay_path) {
    const auto tsv = read_tsv(replay_path);
    if (tsv.size() != d.calls.size() + 1u) {
        std::fprintf(stderr, "check: replay has %zu lines for %zu calls\n", tsv.size(), d.calls.size());
        return 1;
    }
    size_t same64 = 0u, same1024 = 0u, same_k = 0u, moved = 0u;
    for (size_t i = 0u; i < d.calls.size(); ++i) {
        const Call&       c   = d.calls[i];
        const std::string w64 = join(plain_walk(split(c, d.k, kHead, t.vocab), c, t));
        const std::string w1k = join(wide_walk(split(c, d.k, 1024u, t.vocab), c, 1024u, t, pm));
        same64 += w64 == tsv[i + 1u][2];
        same1024 += w1k == tsv[i + 1u][4];
        same_k += join(wide_walk(split(c, d.k, d.k, t.vocab), c, d.k, t, pm)) == tsv[i + 1u][5];
        moved += w64 != w1k;
    }
    std::printf("check: %zu calls; width 64 (plain) equals replay k64 on %zu, width 1024 (wide, bound) equals replay "
                "k1024 on %zu, width %u (wide, bound) equals replay kdump on %zu; picks that move between 64 and 1024: "
                "%zu; pair bound built in %.0f ms\n",
                d.calls.size(), same64, same1024, d.k, same_k, moved, pm.build_ms());
    const bool ok = same64 == d.calls.size() && same1024 == d.calls.size() && same_k == d.calls.size();
    return ok ? 0 : 1;
}

// Card c of `world`'s logits [rows][part count] of one call: the dumped words of its part, every other word -inf.
std::vector<std::vector<float>> card_rows(const Call& c, uint32_t k, uint32_t world, uint32_t vocab) {
    std::vector<std::vector<float>> out(world);
    for (uint32_t w = 0u; w < world; ++w) {
        out[w].assign(size_t(c.rows) * wd::vocab_part(vocab, world, w).count, -std::numeric_limits<float>::infinity());
    }
    for (uint32_t row = 0u; row < c.rows; ++row) {
        for (uint32_t j = 0u; j < k; ++j) {
            const int32_t id = c.ids[size_t(row) * k + j];
            if (id < 0 || uint32_t(id) >= vocab) continue;
            for (uint32_t w = 0u; w < world; ++w) {
                const wd::VocabPart p = wd::vocab_part(vocab, world, w);
                if (uint32_t(id) < p.first || uint32_t(id) >= p.first + p.count) continue;
                out[w][size_t(row) * p.count + (uint32_t(id) - p.first)] = c.vals[size_t(row) * k + j];
            }
        }
    }
    return out;
}

int full(const banz::spec::PairTables& t, const Dump& d, const char* replay_path) {
    const auto tsv = read_tsv(replay_path);
    if (tsv.size() != d.calls.size() + 1u) {
        std::fprintf(stderr, "full: replay has %zu lines for %zu calls\n", tsv.size(), d.calls.size());
        return 1;
    }
    bool ok = true;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        size_t same = 0u;
        for (size_t i = 0u; i < d.calls.size(); ++i) {
            const Call&               c     = d.calls[i];
            const auto                cards = card_rows(c, d.k, world, t.vocab);
            std::vector<const float*> rows;
            for (const auto& r : cards) rows.push_back(r.data());
            const std::vector<int32_t> anchor{c.anchor};
            same += join(wd::full_walk_chats(t, world, rows, anchor, c.rows)[0]) == tsv[i + 1u][5];
        }
        std::printf("full: %u cards: the card form equals replay kdump on %zu of %zu calls\n", world, same,
                    d.calls.size());
        ok = ok && same == d.calls.size();
    }
    return ok ? 0 : 1;
}

// Subnormal FP32 values of a table, and its smallest non zero magnitude.
void subnormals(const char* name, const float* v, size_t n) {
    size_t sub = 0u, zero = 0u;
    float  low = std::numeric_limits<float>::infinity();
    for (size_t i = 0u; i < n; ++i) {
        const float a = std::fabs(v[i]);
        sub += std::fpclassify(v[i]) == FP_SUBNORMAL;
        zero += a == 0.0f;
        if (a > 0.0f) low = std::min(low, a);
    }
    std::fprintf(stderr, "fp8: %s %zu values, %zu subnormal, %zu zero, smallest non zero %.3g\n", name, n, sub, zero, low);
}

// The replay with the pair tables in FP8 (card form at 4 cards): the replay's tsv to stdout with column k1024 the
// exact card form and kdump the FP8 card form, for analyze_dump.py; counts and subnormals to stderr.
int fp8(const banz::spec::PairTables& t, const Dump& d, const char* replay_path) {
    const auto tsv = read_tsv(replay_path);
    wd::Fp8Pairs q;
    std::string  err;
    if (tsv.size() != d.calls.size() + 1u || !wd::quantize_pairs_fp8(t, q, &err)) {
        std::fprintf(stderr, "fp8: replay lines %zu for %zu calls; %s\n", tsv.size(), d.calls.size(), err.c_str());
        return 1;
    }
    subnormals("pred", t.pred, size_t(t.vocab) * t.rank);
    subnormals("succ", t.succ, size_t(t.vocab) * t.rank);
    std::printf("position\tanchor\tk64\tk256\tk1024\tkdump\td1_unary\tdump_is_whole\n");
    size_t same = 0u, exact = 0u;
    for (size_t i = 0u; i < d.calls.size(); ++i) {
        const Call&               c     = d.calls[i];
        const auto                cards = card_rows(c, d.k, 4u, t.vocab);
        std::vector<const float*> rows;
        for (const auto& r : cards) rows.push_back(r.data());
        const std::vector<int32_t> anchor{c.anchor};
        const std::string          e = join(wd::full_walk_chats(t, 4u, rows, anchor, c.rows)[0]);
        const std::string          f = join(wd::full_walk_chats(q, 4u, rows, anchor, c.rows)[0]);
        const auto&                r = tsv[i + 1u];
        exact += e == r[5], same += f == r[5];
        std::printf("%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", r[0].c_str(), r[1].c_str(), r[2].c_str(), r[3].c_str(),
                    e.c_str(), f.c_str(), r[6].c_str(), r[7].c_str());
    }
    std::fprintf(stderr, "fp8: %zu calls; exact card form equals kdump on %zu, FP8 card form on %zu\n", d.calls.size(),
                 exact, same);
    return exact == d.calls.size() ? 0 : 1;
}

// Calls i .. i + chats - 1 as one chain of `chats` chats on `world` cards: every card's rows [chats * 5][part], a call
// with fewer rows padded with -inf rows (its walk stops there, as the card chain's does).
std::vector<std::vector<float>> group_rows(const Dump& d, size_t i, uint32_t chats, uint32_t world, uint32_t vocab) {
    std::vector<std::vector<float>> out(world);
    for (uint32_t chat = 0u; chat < chats; ++chat) {
        const auto one = card_rows(d.calls[i + chat], d.k, world, vocab);
        for (uint32_t w = 0u; w < world; ++w) {
            const size_t part = wd::vocab_part(vocab, world, w).count;
            out[w].insert(out[w].end(), one[w].begin(), one[w].end());
            out[w].resize(size_t(chat + 1u) * ss::kMtpDraftRows * part, -std::numeric_limits<float>::infinity());
        }
    }
    return out;
}

// The card chain on the host (core card_walk_host: part and slot kernels per card, the exchange as the rank order
// FP32 sum of zero padded slots, one read of the heads at the end) over every recorded call, FP8 tables, against the
// FP8 card form (full_walk_chats): one chat a call at 1, 2, 4 and 8 cards, and 4 calls as 4 chats of one chain at 4
// cards. Exit 1 unless every draft is equal.
int chain(const banz::spec::PairTables& t, const Dump& d) {
    wd::Fp8Pairs q;
    std::string  err;
    if (!wd::quantize_pairs_fp8(t, q, &err)) return std::fprintf(stderr, "chain: %s\n", err.c_str()), 1;
    bool ok = true;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        size_t same = 0u;
        for (const Call& c : d.calls) {
            const auto                cards = card_rows(c, d.k, world, t.vocab);
            std::vector<const float*> rows;
            for (const auto& r : cards) rows.push_back(r.data());
            const std::vector<int32_t> anchor{c.anchor};
            same += wd::card_walk_host(q, world, rows, anchor, c.rows) == wd::full_walk_chats(q, world, rows, anchor, c.rows);
        }
        std::printf("chain: %u cards, one chat a call: card chain equals the FP8 card form on %zu of %zu calls\n", world,
                    same, d.calls.size());
        ok = ok && same == d.calls.size();
    }
    size_t groups = 0u, same = 0u;
    for (size_t i = 0u; i + 4u <= d.calls.size(); i += 4u, ++groups) {
        const auto                cards = group_rows(d, i, 4u, 4u, t.vocab);
        std::vector<const float*> rows;
        for (const auto& r : cards) rows.push_back(r.data());
        std::vector<int32_t> anchors;
        for (size_t j = i; j < i + 4u; ++j) anchors.push_back(d.calls[j].anchor);
        same += wd::card_walk_host(q, 4u, rows, anchors, ss::kMtpDraftRows) ==
                wd::full_walk_chats(q, 4u, rows, anchors, ss::kMtpDraftRows);
    }
    std::printf("chain: 4 cards, 4 calls as 4 chats: equal on %zu of %zu chains\n", same, groups);
    return ok && same == groups ? 0 : 1;
}

// One rank's shard row shaped from a dumped row: the rank's dumped logits at their places, the rest below them.
std::vector<float> shard_row(const Call& c, uint32_t row, uint32_t k, uint32_t rank, uint32_t shard, uint32_t& seed) {
    float floor = std::numeric_limits<float>::infinity();
    for (uint32_t j = 0u; j < k; ++j) {
        if (c.ids[size_t(row) * k + j] >= 0) floor = std::min(floor, c.vals[size_t(row) * k + j]);
    }
    std::vector<float> out(shard);
    for (float& v : out) {
        seed = seed * 1664525u + 1013904223u;
        v    = floor - 0.5f - 6.0f * float(seed >> 8) / float(1u << 24);
    }
    for (uint32_t j = 0u; j < k; ++j) {
        const int32_t id = c.ids[size_t(row) * k + j];
        if (id >= 0 && uint32_t(id) / shard == rank) out[uint32_t(id) % shard] = c.vals[size_t(row) * k + j];
    }
    return out;
}

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

// Mean ms to take the top `w` of one 5 row block of one rank (the live per rank top k, before the merge).
double time_topk(const std::vector<std::vector<float>>& blocks, uint32_t shard, uint32_t w) {
    ss::RankMtpTopK out;
    const auto      t0 = Clock::now();
    for (const auto& b : blocks) {
        banz::core::fast_logits::extract_rank_mtp_topk_rows_fast(b.data(), ss::kMtpDraftRows, shard, w, out);
    }
    return ms_since(t0) / double(blocks.size());
}

// Mean ms of the merge over 4 ranks and the walk of one chat, over many different calls (cold pair rows).
double time_walk(const Dump& d, uint32_t w, const banz::spec::PairTables& t, const wd::PairMax& pm) {
    const size_t                              n = std::min<size_t>(d.calls.size(), 600u);
    std::vector<std::vector<ss::RankMtpTopK>> parts;
    for (size_t i = 0u; i < n; ++i) parts.push_back(split(d.calls[i], d.k, w, t.vocab));
    size_t     sink = 0u;
    const auto t0   = Clock::now();
    for (size_t i = 0u; i < n; ++i) {
        sink += (w > kHead ? wide_walk(parts[i], d.calls[i], w, t, pm) : plain_walk(parts[i], d.calls[i], t)).size();
    }
    const double ms = ms_since(t0) / double(n);
    return sink > 0u ? ms : -1.0;
}

std::vector<std::vector<float>> shard_blocks(const Dump& d, uint32_t shard) {
    uint32_t                        seed = 12345u;
    std::vector<std::vector<float>> blocks;  // 5 row blocks of rank 0..3 shards, from 64 calls
    for (size_t i = 0u; i < 64u && i < d.calls.size(); ++i) {
        std::vector<float> b;
        for (uint32_t row = 0u; row < ss::kMtpDraftRows; ++row) {
            const auto r = row < d.calls[i].rows ? shard_row(d.calls[i], row, d.k, uint32_t(i % kRanks), shard, seed)
                                                  : std::vector<float>(shard, -1e30f);
            b.insert(b.end(), r.begin(), r.end());
        }
        blocks.push_back(std::move(b));
    }
    return blocks;
}

int bench(const banz::spec::PairTables& t, const Dump& d, const wd::PairMax& pm, const char* out_path) {
    std::FILE* out = std::fopen(out_path, "w");
    if (out == nullptr) return 1;
    const uint32_t shard  = t.vocab / kRanks;
    const auto     blocks = shard_blocks(d, shard);
    std::fprintf(out, "width\ttopk_ms_per_5rows_one_rank\twalk_ms_per_chat\n");
    for (const uint32_t w : {64u, 256u, 1024u, 4096u}) {
        (void)time_topk(blocks, shard, w);  // warm
        std::fprintf(out, "%u\t%.4f\t%.4f\n", w, time_topk(blocks, shard, w), time_walk(d, w, t, pm));
    }
    std::fprintf(out, "pair_bound_build_ms\t%.0f\n", pm.build_ms());
    std::fclose(out);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: banz_dsv41_walk_width_tool check|bench|full|fp8|chain <rank0.bnzw> <dump.bin> <replay.tsv|out>\n");
        return 2;
    }
    banz::dsv41::MarkovTables tables;
    std::string               err;
    if (!banz::dsv41::load_markov_tables(argv[2], tables, &err)) {
        std::fprintf(stderr, "walk width tool: %s\n", err.c_str());
        return 1;
    }
    Dump d;
    if (!read_dump(argv[3], d)) {
        std::fprintf(stderr, "walk width tool: cannot read %s\n", argv[3]);
        return 1;
    }
    const banz::spec::PairTables t = tables.pairs();
    if (std::string(argv[1]) == "full") return full(t, d, argv[4]);
    if (std::string(argv[1]) == "fp8") return fp8(t, d, argv[4]);
    if (std::string(argv[1]) == "chain") return chain(t, d);
    wd::PairMax                  pm;
    if (!pm.build(t, 0u)) {
        std::fprintf(stderr, "walk width tool: pair bound not built\n");
        return 1;
    }
    return std::string(argv[1]) == "check" ? check(t, d, pm, argv[4]) : bench(t, d, pm, argv[4]);
}
