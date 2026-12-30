// SPDX-License-Identifier: Apache-2.0
// Tail pruning of the expert router's picks (kernels/src/banz_dsv4_router_prune_f32.c) and the key indexer's smaller top-k
// (BANZ_DSV41_DSA_TOPK), with no card. cmake/ds52_l17.cmake runs each part:
//   rule                what the switches' texts mean, and the launch they make
//   readers             the host readers of the picks skip a dropped one
//   picks               the 256, 384 and 512 keys of a row against a full sort: exact, no key twice, none outside the row
//   spec <repo>         the spec text with a smaller top-k: one number differs
//   env <keys> <on|off> <least>    the switches as this process reads them
//   graph <repo> <keys>            the graphs, lists and row counts under BANZ_DSV41_DSA_TOPK=<keys>
//   elf <prune.o>                  the kernel's code is under 64 KB
//   sim <lib> <prune.o> <select.o> both compiled kernels in the vendor's TPC simulator against host references
#include "banz/core/experts/tight_m_plan.hpp"
#include "banz/core/key_search/idx_cand_check.hpp"
#include "banz_dsv41_session.hpp"
#include "tpcsim.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <variant>
#include <vector>

namespace {

namespace dw = banz::dsv41;
namespace ds = banz::dsv41::session;
namespace ex = banz::core::experts;
namespace cc = banz::core::key_search::cand_check;

constexpr float kNan = std::numeric_limits<float>::quiet_NaN(), kInf = std::numeric_limits<float>::infinity();

int  g_checks = 0, g_fails = 0;
bool check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok && ++g_fails <= 40) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return ok;
}

std::string text_of(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
std::string spec_of(const std::string& repo) { return repo + "/models/deepseek_v4_1_flash_1214.json"; }

// ---- The rule on the host ----

struct Picks {
    uint32_t             top_k = 6u, rows = 0u;
    std::vector<int32_t> ids;
    std::vector<float>   w;
};

// What the kernel does to one row, from its contract; returns the picks that stay.
uint32_t prune_row(int32_t* ids, float* w, uint32_t top_k, float cumprob, uint32_t min_topk) {
    float total = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        if (!(w[k] >= 0.0f)) return top_k;
        total += w[k];
    }
    if (!(total > 0.0f) || !std::isfinite(total)) return top_k;
    float    kept = 0.0f;
    uint32_t keep = 0u;
    while (keep < top_k && (keep < min_topk || kept < cumprob * total)) kept += w[keep++];
    if (keep == top_k) return top_k;
    const float up = total / kept;
    for (uint32_t k = 0u; k < top_k; ++k) {
        w[k]   = k < keep ? w[k] * up : 0.0f;
        ids[k] = k < keep ? ids[k] : -1;
    }
    return keep;
}

// Router rows of every kind: spread, one heavy pick, all equal, ties at the edge, weights out of order (the picks rank by
// a biased score), NaN, infinity, a negative weight, zeros, and a row that was pruned before.
Picks make_picks(uint32_t rows, uint32_t seed) {
    Picks        p{6u, rows, std::vector<int32_t>(size_t(rows) * 6u), std::vector<float>(size_t(rows) * 6u)};
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.01f, 1.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        int32_t* const id = &p.ids[size_t(r) * 6u];
        float* const   w  = &p.w[size_t(r) * 6u];
        const uint32_t kind = (r + seed) % 12u;
        for (uint32_t k = 0u; k < 6u; ++k) {
            id[k] = static_cast<int32_t>((rng() % 64u) * 6u + k);
            w[k]  = u(rng) * std::pow(kind % 2u ? 0.35f : 0.8f, float(k));
        }
        if (kind == 2u) std::fill_n(w, 6u, 0.25f);
        if (kind == 3u) w[0] = 40.0f;
        if (kind == 4u) w[4] = w[3], w[5] = w[3];
        if (kind == 5u) std::swap(w[0], w[5]);
        float sum = 0.0f;
        for (uint32_t k = 0u; k < 6u; ++k) sum += w[k];
        for (uint32_t k = 0u; k < 6u; ++k) w[k] = w[k] / sum * 1.5f;
        if (kind == 6u) w[rng() % 6u] = kNan;
        if (kind == 7u) std::fill_n(w, 6u, kNan);
        if (kind == 8u) w[0] = kInf;
        if (kind == 9u) w[5] = -w[5];
        if (kind == 10u) std::fill_n(w, 6u, 0.0f);
        if (kind == 11u) id[5] = -1, w[5] = 0.0f;
    }
    return p;
}

uint32_t ulps(float a, float b) {
    const int64_t d = int64_t(std::bit_cast<int32_t>(a)) - int64_t(std::bit_cast<int32_t>(b));
    return static_cast<uint32_t>(std::min<int64_t>(std::llabs(d), 1 << 30));
}

struct Tally {
    uint32_t rows = 0u, pruned = 0u, inexact = 0u;
};

// `got` against the rule applied to `in`: the same picks stay, their weights within one step, every other byte as it was.
void compare_rows(const Picks& in, const Picks& got, float cumprob, uint32_t min_topk, const std::string& at, Tally& t) {
    const uint32_t K = in.top_k;
    for (uint32_t r = 0u; r < in.rows; ++r) {
        std::vector<int32_t> ids(&in.ids[size_t(r) * K], &in.ids[size_t(r) * K] + K);
        std::vector<float>   w(&in.w[size_t(r) * K], &in.w[size_t(r) * K] + K);
        const int32_t* const gi = &got.ids[size_t(r) * K];
        const float* const   gw = &got.w[size_t(r) * K];
        const uint32_t keep = prune_row(ids.data(), w.data(), K, cumprob, min_topk);
        const std::string row = at + " row " + std::to_string(r);
        ++t.rows;
        check(std::memcmp(ids.data(), gi, K * 4u) == 0, row + ": the picks that stay");
        if (keep == K) {
            check(std::memcmp(w.data(), gw, K * 4u) == 0, row + ": a whole row keeps its bytes");
            continue;
        }
        ++t.pruned;
        float before = 0.0f, after = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            check(ulps(w[k], gw[k]) <= 1u, row + ": weight " + std::to_string(k));
            t.inexact += w[k] != gw[k] ? 1u : 0u;
            if (k >= keep) check(gi[k] == -1 && std::bit_cast<uint32_t>(gw[k]) == 0u, row + ": a dropped pick is -1 and 0");
            before += in.w[size_t(r) * K + k], after += gw[k];
        }
        check(keep >= min_topk, row + ": at least the least picks stay");
        check(std::fabs(after - before) <= 4e-7f * before, row + ": the routed scale stays");
    }
}

void test_rule() {
    const auto cum = [](const char* t) { return ds::tail_prune::rule_of(t, nullptr).cumprob; };
    for (const char* t : {"", "0", "0.0", "0.84", "0.849999", "0.991", "1", "1.0", "-0.9", "+0.9", " 0.9", "0.9 ", "0.9x", "0,9",
                          "9e-1", "0x1p-1", "nan", "inf", "on", "."}) {
        check(cum(t) == 0.0f, std::string("cumprob '") + t + "' is off");
    }
    check(cum(nullptr) == 0.0f && !ds::tail_prune::rule_of(nullptr, "3").on(), "cumprob unset is off");
    check(cum("0.85") == 0.85f && cum("0.9") == 0.9f && cum("0.90") == 0.9f && cum(".95") == 0.95f && cum("0.99") == 0.99f,
          "cumprob from 0.85 to 0.99 is taken");
    const auto least = [](const char* t) { return ds::tail_prune::rule_of("0.9", t).min_topk; };
    for (const char* t : {"", "0", "1", "7", "9", "44", "4x", " 4", "-2", "four"}) check(least(t) == 4u, std::string("least '") + t + "' is 4");
    for (uint32_t n = 2u; n <= 6u; ++n) check(least(std::to_string(n).c_str()) == n, "least " + std::to_string(n));
    check(least(nullptr) == 4u, "least unset is 4");

    for (const char* t : {"", "0", "128", "255", "257", "0256", "256 ", " 384", "+384", "384k", "1024", "auto"}) {
        check(cc::dsa_topk_of(t) == 512u, std::string("top-k '") + t + "' is 512");
    }
    check(cc::dsa_topk_of(nullptr) == 512u && cc::dsa_topk_of("256") == 256u && cc::dsa_topk_of("384") == 384u && cc::dsa_topk_of("512") == 512u,
          "top-k 256, 384 and 512 are taken, unset is 512");

    dw::RoceFp32Kernel kernel{};
    kernel.text_va = 0x71000u, kernel.code_hash = 7u;
    for (const uint32_t rows : {1u, 24u, 25u, 128u, 2048u}) {
        const auto p = ds::tail_prune::launch_of(kernel, 0x100000000ULL, 0x200000000ULL, 6u, rows, ds::tail_prune::rule_of("0.9", "3"));
        check(p.kernel_text_hbm_va == 0x71000u && p.tensors.size() == 2u && p.srfs.size() == 2u, "two tables and two values");
        check(p.srfs[0] == std::bit_cast<uint32_t>(0.9f) && p.srfs[1] == 3u, "the values are the rule");
        check(p.grid_size[0] == rows && p.box_size[0] * 24u >= rows && (p.box_size[0] - 1u) * 24u < rows, "a member a row, 24 boxes at most");
        for (const auto& t : p.tensors) check(t.dim_0_size == 6u && t.dim_1_size == rows, "tables of 6 picks a row");
    }
}

void test_readers() {
    for (const uint32_t rows : {1u, 3u, 16u, 37u, 128u}) {
        for (uint32_t rank = 0u; rank < 4u; ++rank) {
            Picks    p       = make_picks(rows, 5u + rows);
            uint32_t dropped = 0u;
            for (uint32_t r = 0u; r < rows; ++r) dropped += 6u - prune_row(&p.ids[size_t(r) * 6u], &p.w[size_t(r) * 6u], 6u, 0.85f, 2u);
            check(rows < 12u || dropped > 0u, "the rows lose picks");
            std::vector<uint32_t> want(96u, 0u);
            std::vector<ex::TightMRoutedItem> items;
            for (uint32_t tk = 0u; tk < rows * 6u; ++tk) {
                const int32_t e = p.ids[tk];
                if (e < 0 || uint32_t(e) % 4u != rank) continue;
                ++want[uint32_t(e) / 4u];
                items.push_back({tk, int32_t(tk / 6u), p.w[tk], uint32_t(e) / 4u});
            }
            const auto same = [&](const std::vector<uint32_t>& counts, const std::vector<ex::TightMRoutedItem>& got, uint32_t n, const char* who) {
                bool ok = n == items.size() && counts == want;
                for (uint32_t i = 0u; ok && i < n; ++i) {
                    ok = got[i].tk == items[i].tk && got[i].tok == items[i].tok && got[i].local_slot == items[i].local_slot &&
                         std::bit_cast<uint32_t>(got[i].w) == std::bit_cast<uint32_t>(items[i].w);
                }
                check(ok, std::string(who) + " skips dropped picks, rows " + std::to_string(rows) + " rank " + std::to_string(rank));
            };
            std::vector<uint32_t> counts(96u, 0u);
            std::vector<ex::TightMRoutedItem> got(size_t(rows) * 6u + 16u);
            uint32_t n = ex::collect_tight_m_routed_into(p.ids.data(), p.w.data(), rows, 6u, rank, 4u, 96u, counts.data(), got.data());
            same(counts, got, n, "collect_tight_m_routed_into");
            std::fill(counts.begin(), counts.end(), 0u);
            n = ex::collect_tight_m_routed_multi_chunk_into(p.ids.data(), p.w.data(), 1u, rows, &rows, 6u, rank, 4u, 96u, counts.data(), got.data());
            same(counts, got, n, "collect_tight_m_routed_multi_chunk_into");
        }
    }
}

// ---- The keys a row keeps ----

uint16_t bf16(float v) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16u); }

// kind 0 spread, 1 few values (many ties), 2 all equal, 3 some NaN, 4 mostly -inf, 5 signed zeros, 6 more NaN than keys.
std::vector<uint16_t> make_scores(uint32_t slots, uint32_t kind, uint32_t seed) {
    std::mt19937                    rng(seed * 31u + kind);
    std::normal_distribution<float> d(0.0f, 3.0f);
    std::vector<uint16_t>           s(slots);
    for (uint16_t& v : s) {
        v = bf16(d(rng));
        if (kind == 1u) v = bf16(float(int(rng() % 5u)) - 2.0f);
        if (kind == 2u) v = bf16(1.25f);
        if (kind == 3u && rng() % 97u == 0u) v = 0x7FC0u;
        if (kind == 4u && rng() % 8u != 0u) v = cc::kNegInfBf16;
        if (kind == 5u) v = rng() % 2u ? 0x8000u : 0x0000u;
        if (kind == 6u && rng() % 4u != 0u) v = 0x7FC0u;
    }
    return s;
}

// The k best of a row by a full stable sort: NaN first, then the value, the lowest slot first on equal ones.
std::vector<uint32_t> best_of(const uint16_t* s, uint32_t n, uint32_t k) {
    std::vector<uint32_t> at(n);
    for (uint32_t i = 0u; i < n; ++i) at[i] = i;
    const auto value = [&](uint32_t i) { return std::bit_cast<float>(uint32_t(s[i]) << 16u); };
    std::stable_sort(at.begin(), at.end(), [&](uint32_t a, uint32_t b) {
        const bool na = std::isnan(value(a)), nb = std::isnan(value(b));
        return na != nb ? na : !na && value(a) > value(b);
    });
    at.resize(std::min(k, n));
    std::sort(at.begin(), at.end());
    return at;
}

bool clean_picks(const std::vector<uint32_t>& p, uint32_t n) {
    return std::adjacent_find(p.begin(), p.end(), [](uint32_t a, uint32_t b) { return a >= b; }) == p.end() && (p.empty() || p.back() < n);
}

void test_picks() {
    constexpr uint32_t kSlots = 4096u;
    for (uint32_t kind = 0u; kind < 7u; ++kind) {
        const std::vector<uint16_t> s = make_scores(kSlots, kind, 3u);
        for (const uint32_t n : {0u, 1u, 255u, 256u, 257u, 384u, 385u, 512u, 2047u, kSlots}) {
            std::vector<uint32_t> wider;
            for (const uint32_t k : {512u, 384u, 256u}) {
                const std::vector<uint32_t> got = cc::top_k_row(s.data(), n, k);
                const std::string at = "kind " + std::to_string(kind) + " n " + std::to_string(n) + " k " + std::to_string(k);
                check(got == best_of(s.data(), n, k) && got.size() == std::min(n, k), at + ": the exact best keys");
                check(clean_picks(got, n), at + ": ascending, none twice, none outside");
                check(k == 512u || std::includes(wider.begin(), wider.end(), got.begin(), got.end()), at + ": inside the wider list");
                wider = got;
            }
        }
        const std::vector<uint16_t> other = make_scores(kSlots, kind, 4u);
        const int32_t               pos   = 2u * kSlots - 1u;
        const auto a = cc::compare_picks(s.data(), other.data(), kSlots, 1u, &pos, 512u, cc::Reach{2u, 0u, 0u});
        const auto b = cc::compare_picks(s.data(), other.data(), kSlots, 1u, &pos, cc::dsa_topk_of(nullptr), cc::Reach{2u, 0u, 0u});
        check(a.picks_differ == b.picks_differ && a.diffs.size() == b.diffs.size(), "the check compares 512 keys without the switch");
    }
    for (const uint32_t k : {256u, 384u, 512u}) {
        check(cc::row_k(2 * int32_t(k) - 1, k, cc::Reach{2u, 0u, 0u}) == k && cc::row_k(99, k, cc::Reach{2u, 0u, 0u}) == 50u &&
                  cc::row_k(-1, k, cc::Reach{2u, 0u, 0u}) == 0u,
              "a row keeps its keys up to the top-k");
    }
}

// ---- The spec and the graphs ----

void test_spec(const std::string& repo) {
    const std::string own = text_of(spec_of(repo));
    std::string       err;
    check(!own.empty(), "the spec reads");
    for (const uint32_t k : {256u, 384u}) {
        std::string text = own;
        check(ds::dsa_spec::set_topk(text, k, err), "the spec takes " + std::to_string(k) + ": " + err);
        size_t differ = 0u;
        for (size_t i = 0u; i < std::min(own.size(), text.size()); ++i) differ += own[i] != text[i] ? 1u : 0u;
        check(text.size() == own.size() && differ > 0u && differ <= 3u, "only the three digits differ");
        const ds::dsa_spec::File f = ds::dsa_spec::make_file(spec_of(repo), k);
        ge::ModelGraphSpec       a{}, b{};
        check(f.err.empty() && text_of(f.path) == text && text_of(f.path) == text, "the memory file reads twice: " + f.err);
        check(ge::ModelGraphSpec::load_file(f.path, a, &err) && ge::ModelGraphSpec::load_file(spec_of(repo), b, &err) &&
                  a.attention.sparse_indexer.topk_tokens == k && b.attention.sparse_indexer.topk_tokens == 512u,
              "the graphs would read " + std::to_string(k));
    }
    for (const char* bad : {"{}", "{\"topk_tokens\": 64}", "{\"topk_tokens\": 5120}", "{\"topk_tokens\": \"512\"}", "{\"topk_tokens\":",
                            "{\"topk_tokens\": 512, \"x\": {\"topk_tokens\": 512}}"}) {
        std::string text = bad;
        check(!ds::dsa_spec::set_topk(text, 256u, err) && text == bad && !err.empty(), std::string("refused: ") + bad);
    }
    check(ds::dsa_spec::make_file(repo + "/models/no_such_spec.json", 256u).path.empty(), "a missing spec is refused");
}

void test_env(uint32_t keys, bool on, uint32_t least) {
    check(cc::dsa_topk() == keys && ds::kTopK == keys && ds::Rank::kChat.top_k == keys, "the indexer keeps " + std::to_string(keys));
    check(ds::tail_prune::rule().on() == on && ds::tail_prune::rule().min_topk == least, "the pruning rule");
}

const ge::LayerOpNode* node_of(const ge::LayerGraph& g, uint32_t layer, const std::string& op) {
    for (const ge::LayerPlan& lp : g.layers()) {
        for (const ge::LayerOpNode& n : lp.ops) if (lp.logical_layer_id == layer && n.name == op) return &n;
    }
    return nullptr;
}

void test_graph(const std::string& repo, uint32_t keys) {
    const ds::dsa_spec::File file = ds::dsa_spec::file_of(spec_of(repo));
    check(file.err.empty() && (file.path == spec_of(repo)) == (keys == 512u), "512 compiles from the model's own file, less from the copy");
    check(ds::dsa_spec::file_of(spec_of(repo)).path == file.path, "one copy a process");
    dw::DriverOptions o;
    o.spec_path = file.path, o.world = 4u, o.layers = {2u, 20u, 24u}, o.indexer_on_card = true;
    dw::RankDriver d;
    std::string    err;
    if (!check(d.compile(o, &err), "the graph compiles: " + err)) return;
    uint32_t lists = 0u;
    for (const uint32_t layer : {2u, 20u, 24u}) {
        const std::string at = "layer " + std::to_string(layer);
        for (const char* op : {"idx_select", "idx_emit"}) {
            const ge::LayerOpNode* n  = node_of(d.graph(), layer, op);
            const auto*            ip = n != nullptr ? std::get_if<ge::OpIndexerPayload>(&n->payload) : nullptr;
            check(ip != nullptr && ip->topk == keys && ip->entry0 == 128u, at + " " + op + " keeps the keys behind the window");
        }
        for (const ge::LayerPlan& lp : d.graph().layers()) {
            for (const ge::LayerOpNode& n : lp.ops) {
                const auto* ap = std::get_if<ge::OpAttentionPayload>(&n.payload);
                if (lp.logical_layer_id != layer || ap == nullptr || !ap->list_from_model) continue;
                ++lists;
                check(ap->sparse_topk == 128u + keys, at + " attends the window and the keys, not " + std::to_string(ap->sparse_topk));
            }
        }
    }
    check(lists >= 3u, "every layer has its list");
    const ge::LayerOpNode* cand = node_of(d.graph(), 20u, "idx_cand_select");
    const auto*            cp   = cand != nullptr ? std::get_if<ge::OpIndexerPayload>(&cand->payload) : nullptr;
    check(cp != nullptr && cp->topk == 2048u, "the candidate blocks stay 2048");

    dw::DenseKvVa kv;
    kv.layer = 24, kv.kv_source = 20, kv.window = 128u, kv.ring = 128u, kv.read_ratio = 4u, kv.list_width = 128u + keys;
    for (const int32_t p : {3, 1023, 1024, 1535, 2047, 2048, 40000}) {
        const uint32_t       groups = uint32_t(p + 1) / 4u;
        std::vector<int32_t> meta, list;
        check(ds::kv_meta(kv, p, true, meta, list, err) && meta == dw::compressed_seq_meta(128u, groups, p, std::min(groups, keys)),
              "the row count at " + std::to_string(p));
        check(ds::kv_meta(kv, p, false, meta, list, err) == (groups <= keys), "without the card's index at " + std::to_string(p));
    }
}

// ---- The compiled kernels ----

size_t test_elf(const std::string& path) {
    const size_t bytes = tsim::elf_text(path).size();
    std::printf("%s: .text %zu B (limit 65536)\n", path.c_str(), bytes);
    check(bytes > 0u && bytes < 65536u, "the kernel's code is under 64 KB");
    return bytes;
}

template <class T>
int put(tsim::Memory& mem, const std::vector<T>& v, bool writable) {
    const int r = mem.add(v.size() * sizeof(T), writable, 0u);
    std::memcpy(mem.regions[size_t(r)].data(), v.data(), v.size() * sizeof(T));
    return r;
}
template <class T>
std::vector<T> take(const tsim::Memory& mem, int region, size_t n) {
    std::vector<T> v(n);
    std::memcpy(v.data(), mem.regions[size_t(region)].data(), n * sizeof(T));
    return v;
}
void check_memory(const tsim::Memory& mem, const std::string& at) {
    check(mem.violations.empty(), at + ": " + (mem.violations.empty() ? std::string() : mem.violations.front()));
    for (const auto& r : mem.regions) check(r.guards_ok(), at + ": no byte outside a table is written");
}

Picks sim_prune(const tsim::Api& api, const std::vector<uint8_t>& text, const Picks& in, float cumprob, uint32_t least, const std::string& at) {
    tsim::Memory mem;
    const int    ids = put(mem, in.ids, true), w = put(mem, in.w, true);
    tsim::Launch l;
    l.tensors = {{ids, tsim::Dt::I32, 2u, {in.top_k, in.rows, 1u, 1u, 1u}}, {w, tsim::Dt::F32, 2u, {in.top_k, in.rows, 1u, 1u, 1u}}};
    l.srfs    = {std::bit_cast<uint32_t>(cumprob), least};
    l.grid    = {in.rows, 1u, 1u, 1u, 1u};
    tsim::run_grid(api, mem, text, l, 24u);
    check_memory(mem, at);
    return {in.top_k, in.rows, take<int32_t>(mem, ids, in.ids.size()), take<float>(mem, w, in.w.size())};
}

bool same_bytes(const Picks& a, const Picks& b) {
    return a.ids == b.ids && std::memcmp(a.w.data(), b.w.data(), a.w.size() * 4u) == 0;
}

void sim_prune_cases(const tsim::Api& api, const std::string& elf) {
    const std::vector<uint8_t> text = tsim::elf_text(elf);
    struct Ask { float cumprob; uint32_t least; };
    Tally t;
    for (const uint32_t rows : {1u, 7u, 24u, 61u, 128u}) {
        const Picks in = make_picks(rows, rows);
        for (const Ask a : {Ask{0.85f, 2u}, Ask{0.85f, 4u}, Ask{0.90f, 4u}, Ask{0.95f, 5u}, Ask{0.99f, 4u}, Ask{0.90f, 6u}}) {
            const std::string at  = "prune rows " + std::to_string(rows) + " cumprob " + std::to_string(a.cumprob) + " least " + std::to_string(a.least);
            const Picks       got = sim_prune(api, text, in, a.cumprob, a.least, at);
            compare_rows(in, got, a.cumprob, a.least, at, t);
        }
        for (const Ask a : {Ask{0.0f, 4u}, Ask{1.0f, 4u}, Ask{kNan, 4u}, Ask{-0.9f, 4u}, Ask{0.9f, 0u}}) {
            check(same_bytes(in, sim_prune(api, text, in, a.cumprob, a.least, "off")), "a value outside the contract writes nothing");
        }
    }
    check(t.pruned * 4u > t.rows && t.pruned < t.rows, "some rows lose picks and some do not");
    std::printf("prune: %u rows, %u pruned, %u weights one step off the host's\n", t.rows, t.pruned, t.inexact);
}

// The slots a row's select tables name: those above the cut, and the first `m` equal to it.
std::vector<uint32_t> named_slots(const int32_t* bits, const int32_t* meta, uint32_t slots) {
    std::vector<uint32_t> out;
    int32_t               equal = meta[0];
    for (uint32_t s = 0u; s < slots && s < uint32_t(meta[2]); ++s) {
        const uint32_t word = 64u * (s / 1024u) + 8u * ((s % 128u) / 16u) + (s % 1024u) / 128u, bit = s % 16u;
        const uint32_t v = static_cast<uint32_t>(bits[word]);
        if ((v >> bit) & 1u) out.push_back(s);
        else if (((v >> (16u + bit)) & 1u) && equal-- > 0) out.push_back(s);
    }
    return out;
}

void sim_select_cases(const tsim::Api& api, const std::string& elf) {
    constexpr uint32_t kSlots = 2048u, kRows = 21u, kWords = 128u, kSumm = 64u;
    const std::vector<uint8_t> text = tsim::elf_text(elf);
    std::vector<uint16_t>      scores;
    std::vector<int32_t>       pos;
    for (uint32_t r = 0u; r < kRows; ++r) {
        const std::vector<uint16_t> s = make_scores(kSlots, r % 7u, 100u + r);
        scores.insert(scores.end(), s.begin(), s.end());
        const uint32_t reach[] = {kSlots, 1500u, 385u, 384u, 256u, 100u};
        pos.push_back(r == 20u ? -1 : int32_t(2u * reach[r % 6u]) - 1);
    }
    for (const uint32_t k : {256u, 384u, 512u}) {
        tsim::Memory mem;
        const int    s = put(mem, scores, false), p = put(mem, pos, false);
        const int    b = mem.add(size_t(kWords) * kRows * 4u, true, 0u), u = mem.add(size_t(kSumm) * kRows * 4u, true, 0u);
        const int    m = mem.add(size_t(64u) * kRows * 4u, true, 0u);
        tsim::Launch l;
        l.tensors = {{s, tsim::Dt::BF16, 2u, {kSlots, kRows, 1u, 1u, 1u}}, {p, tsim::Dt::I32, 1u, {kRows, 1u, 1u, 1u, 1u}},
                     {b, tsim::Dt::I32, 2u, {kWords, kRows, 1u, 1u, 1u}}, {u, tsim::Dt::I32, 2u, {kSumm, kRows, 1u, 1u, 1u}},
                     {m, tsim::Dt::I32, 2u, {64u, kRows, 1u, 1u, 1u}}};
        l.srfs    = {0u, 2u, 0u, k, 0u};
        mem.text  = &text;
        for (uint32_t r = 0u; r < kRows; r += 3u) tsim::run_box(api, mem, text, l, {0, int(r), 0, 0, 0}, {1, 3, 1, 1, 1}, nullptr);
        mem.text = nullptr;
        check_memory(mem, "select " + std::to_string(k));
        const std::vector<int32_t> bits = take<int32_t>(mem, b, size_t(kWords) * kRows), meta = take<int32_t>(mem, m, size_t(64u) * kRows);
        for (uint32_t r = 0u; r + 1u < kRows; ++r) {
            const uint32_t              n   = uint32_t(pos[r] + 1) / 2u;
            const std::vector<uint32_t> got = named_slots(&bits[size_t(r) * kWords], &meta[size_t(r) * 64u], kSlots);
            const std::string at = "select top " + std::to_string(k) + " row " + std::to_string(r) + " of " + std::to_string(n);
            check(got == best_of(&scores[size_t(r) * kSlots], n, k), at + ": the exact best keys");
            check(got.size() == std::min(n, k) && clean_picks(got, n), at + ": all of them, none twice, none outside");
        }
        std::printf("select: top %u exact over %u rows\n", k, kRows - 1u);
    }
}

int usage(const char* name) {
    std::fprintf(stderr, "usage: %s rule | readers | picks | spec <repo> | env <keys> <on|off> <least> | graph <repo> <keys> | elf <prune.o> | "
                         "sim <lib> <prune.o> <select.o>\n", name);
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "";
    if (what == "rule") test_rule();
    else if (what == "readers") test_readers();
    else if (what == "picks") test_picks();
    else if (what == "spec" && argc >= 3) test_spec(argv[2]);
    else if (what == "env" && argc == 5) test_env(uint32_t(std::atoi(argv[2])), std::string(argv[3]) == "on", uint32_t(std::atoi(argv[4])));
    else if (what == "graph" && argc == 4) test_graph(argv[2], uint32_t(std::atoi(argv[3])));
    else if (what == "elf" && argc == 3) test_elf(argv[2]);
    else if (what == "sim" && argc == 5) {
        tsim::Api api;
        api.load(argv[2]);
        sim_prune_cases(api, argv[3]);
        sim_select_cases(api, argv[4]);
    } else return usage(argv[0]);
    std::printf("test_ds52_l17_prune_topk %s: %d checks, %d failed\n", what.c_str(), g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
