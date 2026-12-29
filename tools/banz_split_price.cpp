// SPDX-License-Identifier: Apache-2.0
// Price sheet of a dense model on a box of cards: many copies on few cards each, or one model over all cards. Writing
// step, first word and chat memory at 1 to 16 chats, from the core split plan (banz/core/dense_split.hpp), the core
// exchange cost and the two lane piece. Host only, opens no card. The model's numbers are arguments, the rates below
// carry their marks: M measured, D derived from measured, E estimate. Card time only, no host time, no drafts.
#include "banz/core/dense_split.hpp"
#include "banz/core/exchange_cost.hpp"
#include "banz/core/piece_lanes.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace {

namespace core = banz::core;

struct Model {
    uint32_t layers = 0u, full_layers = 0u, window = 0u, box = 4u;
    core::DenseSplitInput split{};
};

struct Rates {
    double mme_gb_s    = 1850.0;  // M sustained matrix engine read (web GW_HW_HBM_ROOFLINE)
    double mme_launch  = 1.9;     // D: 16 x 4096 x 4096 FP8 in 10.99 us (M, GW_HW_MME_GEOMETRY) less its read
    double fp8_tflops  = 683.0;   // D: 2048 x 5120 x 1792 in 55 us (M, UNPACKORDER_RESULT.md:95)
    double bf16_tflops = 300.0;   // E: attention matrices, isolated about 350 (GW_HW_MME_GEOMETRY)
    double scores_g_s  = 67.0;    // M: prompt softmax, 1e9 scores a second a card (PROMPTGAP_RESULT.md:185)
    double tpc_gb_s    = 2000.0;  // E: copy 2,134 (M, GW_HW_HBM_ROOFLINE)
    double kv_gb_s     = 1488.0;  // M: int4 rows read by a TPC kernel (GW_HW_HBM_L0CD)
    double small_us    = 4.7;     // D: combine kernel 3.9 (M, COMBINE2) plus 0.8 idle a launch (M, 1CAT_REPLAY)
    double small_jobs  = 9.0;     // E: vector launches a layer
};

constexpr double   kKvHeadBytes   = 144.0;  // int4, bf16 scale a 32 values, K and V of one 128 wide head, one token
constexpr uint32_t kPassQueries   = 4u;     // query heads one read of the keys serves (banz_splitkv_int4_attn_bf16.c:131)
constexpr uint32_t kPieceRows     = 2048u;
constexpr uint32_t kRowBlock      = 128u;

struct Layout {
    uint32_t             cards = 1u;  // cards a copy
    core::DenseSplitPlan plan{};
};

double matrix_us(const Rates& r, double bytes, double rows) {
    return r.mme_launch + std::max(bytes / (r.mme_gb_s * 1e3), 2.0 * bytes * rows / (r.fp8_tflops * 1e6));
}

double sum_us(const Model& m, uint32_t cards, double rows) {
    return core::exchange_cost_us(uint64_t(rows) * m.split.ffn.hidden * 2u, cards, core::ExchangeForm::kInChain);
}

// Norms (four a layer, two reads and a write) and the gated activation of `rows` rows.
double small_kernels_us(const Model& m, const Rates& r, uint32_t cards, double rows) {
    const double bytes = rows * 2.0 * (4.0 * 3.0 * m.split.ffn.hidden + 3.0 * m.split.ffn.ffn / cards);
    return r.small_jobs * r.small_us + bytes / (r.tpc_gb_s * 1e3);
}

double dense_us(const Model& m, const Rates& r, const Layout& l, double rows) {
    const auto& c = l.plan.card[0];
    const double out = double(c.query.count) * m.split.head_dim * m.split.ffn.hidden;
    return matrix_us(r, double(c.attn_bytes) - out, rows) + matrix_us(r, out, rows) +
           matrix_us(r, double(c.ffn_bytes) * 2.0 / 3.0, rows) + matrix_us(r, double(c.ffn_bytes) / 3.0, rows);
}

// Reading the keys and values of one chat's rows in a writing step, all layers.
double step_keys_us(const Model& m, const Rates& r, const Layout& l, double context, double rows) {
    const auto&  c      = l.plan.card[0];
    const double passes = double((c.query.count / c.kv.count + kPassQueries - 1u) / kPassQueries);
    const double tokens = m.full_layers * context + (m.layers - m.full_layers) * std::min<double>(context, m.window);
    return tokens * kKvHeadBytes * c.kv.count * passes * rows / (r.kv_gb_s * 1e3);
}

double step_ms(const Model& m, const Rates& r, const Layout& l, uint32_t chats, double context, double rows_a_chat) {
    const uint32_t copies = m.box / l.cards;
    const double   mine   = double((chats + copies - 1u) / copies);
    const double   rows   = mine * rows_a_chat;
    const double   layer  = dense_us(m, r, l, rows) + small_kernels_us(m, r, l.cards, rows) +
                         l.plan.sums_a_layer * sum_us(m, l.cards, rows);
    const double head = matrix_us(r, double(l.plan.card[0].head_bytes), rows) + sum_us(m, l.cards, 1.0);
    return (m.layers * layer + mine * step_keys_us(m, r, l, context, rows_a_chat) + head) / 1e3;
}

struct PieceParts {
    double dense = 0.0, small = 0.0, softmax = 0.0, attn_matrix = 0.0, sums = 0.0, total = 0.0;
};

// One prompt piece of `rows` rows behind `prior` rows, ms.
PieceParts piece(const Model& m, const Rates& r, const Layout& l, double prior, double rows, uint32_t lanes) {
    const double mid    = prior + rows / 2.0 + kRowBlock / 2.0;
    const double keys   = m.full_layers * mid + (m.layers - m.full_layers) * std::min(mid, double(m.window + kRowBlock));
    const double scores = keys * rows * l.plan.card[0].query.count;
    PieceParts   p{};
    p.dense       = m.layers * dense_us(m, r, l, rows) / 1e3;
    p.small       = m.layers * small_kernels_us(m, r, l.cards, rows) / 1e3;
    p.softmax     = scores / (r.scores_g_s * 1e6);
    p.attn_matrix = scores * 4.0 * m.split.head_dim / (r.bf16_tflops * 1e9);
    p.sums        = m.layers * l.plan.sums_a_layer * sum_us(m, l.cards, rows) / 1e3;
    const double engine = p.dense + p.small + p.softmax + p.attn_matrix;
    p.total = engine + p.sums;
    if (lanes < 2u || l.cards < 2u) return p;
    const auto cost = core::exchange_cost(uint64_t(rows) * m.split.ffn.hidden * 2u, l.cards, core::ExchangeForm::kInChain,
                                          core::ExchangeAlgo::kNone);
    core::PieceTimes t{};
    t.layers        = m.layers;
    t.part_fixed_us = r.small_jobs * r.small_us / 2.0;
    t.attention_us  = (engine * 1e3 / m.layers - 2.0 * t.part_fixed_us) / 2.0;
    t.ffn_us        = t.attention_us;
    t.sum_us        = cost.wire_us;
    t.sum_fixed_us  = cost.total_us() - cost.wire_us;
    p.total         = core::piece_lane_us(t, core::piece_lanes_pay(t)) / 1e3;
    return p;
}

double prompt_s(const Model& m, const Rates& r, const Layout& l, uint32_t tokens, uint32_t lanes) {
    double ms = 0.0;
    for (uint32_t at = 0u; at < tokens; at += kPieceRows) ms += piece(m, r, l, at, std::min(kPieceRows, tokens - at), lanes).total;
    return ms / 1e3;
}

// Mean and last first word when `chats` prompts arrive at once and each copy reads its own one after another.
void together(double one, uint32_t chats, uint32_t copies, double& mean, double& last) {
    double sum = 0.0;
    for (uint32_t i = 0u; i < chats; ++i) sum += one * (i / copies + 1u);
    mean = sum / chats;
    last = one * ((chats + copies - 1u) / copies);
}

void print_steps(const Model& m, const Rates& r, const std::vector<Layout>& ls) {
    std::printf("\nwriting step, ms (card time)\nrows a chat | context | chats");
    for (const auto& l : ls) std::printf(" | %u x %u card", m.box / l.cards, l.cards);
    for (double rows : {1.0, 8.0})
        for (double ctx : {2048.0, 14336.0, 40960.0})
            for (uint32_t chats : {1u, 2u, 4u, 8u, 12u, 16u}) {
                std::printf("\n%.0f | %.0f | %u", rows, ctx, chats);
                for (const auto& l : ls) std::printf(" | %.2f", step_ms(m, r, l, chats, ctx, rows));
            }
}

void print_prompts(const Model& m, const Rates& r, const std::vector<Layout>& ls) {
    std::printf("\n\nfirst word, s\nprompt | chats | lanes | layout: mean / last");
    for (uint32_t tokens : {2048u, 14336u, 40960u})
        for (uint32_t chats : {1u, 2u, 4u, 8u, 12u, 16u})
            for (uint32_t lanes : {1u, 2u}) {
                std::printf("\n%u | %u | %u", tokens, chats, lanes);
                for (const auto& l : ls) {
                    double mean = 0.0, last = 0.0;
                    together(prompt_s(m, r, l, tokens, lanes), chats, m.box / l.cards, mean, last);
                    std::printf(" | %.2f / %.2f", mean, last);
                }
            }
    std::printf("\n\none piece of %u rows, ms: dense, small, softmax, attention matrix, sums; total 1 lane, 2 lanes", kPieceRows);
    for (const auto& l : ls)
        for (double prior : {0.0, 12288.0, 38912.0}) {
            const auto p = piece(m, r, l, prior, kPieceRows, 1u);
            std::printf("\n%u cards, prior %.0f: %.1f %.1f %.1f %.1f %.1f; %.1f, %.1f", l.cards, prior, p.dense, p.small, p.softmax,
                        p.attn_matrix, p.sums, p.total, piece(m, r, l, prior, kPieceRows, 2u).total);
        }
}

// 96 GiB less 8 GiB reserve, the embedding table held whole in BF16 on every card.
void print_memory(const Model& m, const std::vector<Layout>& ls) {
    std::printf("\n\nmemory a card: weights GiB, KV bytes a token (full layers), window KiB a chat, M tokens a box at 1, 16 chats");
    const double gib = 1024.0 * 1024.0 * 1024.0;
    for (const auto& l : ls) {
        const auto&  c      = l.plan.card[0];
        const double weight = double(m.layers) * double(c.layer_bytes()) + double(c.head_bytes) + 2.0 * m.split.vocab * m.split.ffn.hidden;
        const double token  = m.full_layers * kKvHeadBytes * c.kv.count;
        const double ring   = double(m.layers - m.full_layers) * kKvHeadBytes * c.kv.count * (m.window + kPieceRows);
        const auto   copies = double(m.box / l.cards);
        std::printf("\n%u cards: %.2f, %.0f, %.0f", l.cards, weight / gib, token, ring / 1024.0);
        for (double chats : {1.0, 16.0}) std::printf(", %.1f", copies * (88.0 * gib - weight - ring * std::max(1.0, chats / copies)) / token / 1e6);
    }
}

void print_sums(const Model& m) {
    std::printf("\n\none sum inside the chain, us, by rows (4 cards)");
    for (uint32_t rows : {1u, 4u, 8u, 16u, 64u, 128u, 1024u, 2048u}) std::printf(" | %u: %.1f", rows, sum_us(m, 4u, rows));
    std::printf("\ncheck: 60 KiB %.1f (M 17.5), 20 MiB %.0f (M 365 to 370)\n", core::exchange_cost_us(61440u, 4u, core::ExchangeForm::kInChain),
                core::exchange_cost_us(20u << 20, 4u, core::ExchangeForm::kInChain));
}

bool read_args(int argc, char** argv, Model& m, bool& low) {
    std::map<std::string, uint32_t*> keys = {
        {"--layers", &m.layers},         {"--full-layers", &m.full_layers}, {"--window", &m.window},
        {"--cards", &m.box},             {"--hidden", &m.split.ffn.hidden}, {"--ffn", &m.split.ffn.ffn},
        {"--heads", &m.split.query_heads}, {"--kv-heads", &m.split.kv_heads}, {"--head-dim", &m.split.head_dim},
        {"--vocab", &m.split.vocab}};
    m.split.ffn.activation = "silu";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gate") == 0) { m.split.output_gate = true; continue; }
        if (std::strcmp(argv[i], "--low") == 0) { low = true; continue; }
        const auto it = keys.find(argv[i]);
        if (it == keys.end() || i + 1 >= argc) return false;
        *it->second = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    }
    return m.layers > 0u && m.full_layers <= m.layers && m.box > 0u;
}

}  // namespace

int main(int argc, char** argv) {
    Model m{};
    Rates r{};
    bool  low = false;
    if (!read_args(argc, argv, m, low)) {
        std::fprintf(stderr, "usage: banz_split_price --layers N --full-layers N --window N --hidden N --ffn N --heads N --kv-heads N "
                             "--head-dim N --vocab N [--cards N] [--gate] [--low]\n");
        return 2;
    }
    if (low) {
        r.fp8_tflops = 220.0;  // M: all matrix work of a served prompt piece ran at 207 to 233 (ACCOUNT_RESULT.md 9.1)
        r.small_jobs = 18.0;   // E: nothing fused
        r.mme_gb_s   = 1329.0; // M: low end of wide weight reads (GW_HW_HBM_STRIDE_GEMV)
    }
    std::vector<Layout> ls;
    for (uint32_t cards = 1u; cards <= m.box; cards *= 2u) {
        Layout      l{cards, {}};
        std::string err;
        m.split.ffn.cards = cards;
        if (!core::make_dense_split(m.split, l.plan, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        ls.push_back(std::move(l));
    }
    print_steps(m, r, ls);
    print_prompts(m, r, ls);
    print_memory(m, ls);
    print_sums(m);
    return 0;
}
