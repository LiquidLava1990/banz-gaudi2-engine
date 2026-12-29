// The attention index and the attention of a Qwen4 step past the budget, against plain host formulas, launched as the
// engine does (tools/banz_qwen4_direct_decode.hpp, idx_rule_rows and qsa_attn_rows):
//   pick_*  a chain of four launches over three kernels: banz_qwen4_idx_rule_bf16 (keys and queries),
//           banz_qwen4_idx_rule_pick_f32 modes 0 and 1 (scores, threshold), banz_qwen4_qsa_sparse_idx_pipe_bf16 mode 3 (table)
//   skv_*   banz_qwen4_splitkv_int4_pipe_bf16: attention of 16 query heads on 2 heads of 4-bit keys and values, over the
//           whole chat or over a pick table, in splits and folded
// The index rule: a finished group of 4 tokens has the key bf16(mean of the raw keys), RMS norm, turned by the group's first
// position; a row scores every finished group, sum over 4 heads of max(0, q . k), takes the 512 best (the lowest group first
// on a tie) and its own unfinished tokens.
#include "plain_rig.hpp"

namespace {

using namespace plain;
using simab::ten;
using tsim::Dt;

constexpr uint32_t kDim = 128u, kIndexHeads = 4u, kRaw = kDim * (kIndexHeads + 1u), kRing = 64u, kSlots = 9u, kPositions = 8192u;
constexpr uint32_t kGroups = kPositions / 4u, kBudget = 2048u, kTable = kBudget + 64u, kBest = kBudget / 4u;

struct Rows {
    std::vector<int32_t> pos, slot;
};
// `chats` chats with `each` rows in a row, chat c ends at `last` - 37 c.
Rows make_rows(uint32_t chats, uint32_t each, uint32_t last) {
    Rows s;
    for (uint32_t c = 0; c < chats; ++c) {
        for (uint32_t t = 0; t < each; ++t) s.pos.push_back(int32_t(last - 37u * c - each + 1u + t)), s.slot.push_back(int32_t(kSlots - 1u - c));
    }
    return s;
}

std::vector<float> turn_table() {  // cosines of 32 angles twice, sines of them twice
    std::vector<float> t(size_t(kDim) * kPositions);
    for (size_t p = 0; p < kPositions; ++p) {
        for (size_t i = 0; i < 64u; ++i) {
            const double a = double(p) / std::pow(1e7, 2.0 * double(i % 32u) / 64.0);
            t[p * kDim + i] = float(std::cos(a)), t[p * kDim + 64u + i] = float(std::sin(a));
        }
    }
    return t;
}

// Norm (weight stored as weight - 1), rounded; then the first 64 values turned, x cos + (-x[32..63], x[0..31]) sin, each
// product and the sum rounded to BF16.
std::vector<Spread> turned(const Row& x, const Row& w, const float* table) {
    double sum = 0.0;
    for (uint16_t v : x) sum += double(from_bf16(v)) * from_bf16(v);
    const double        k = 1.0 / std::sqrt(sum / kDim + 1e-6);
    std::vector<Spread> n(kDim), y(kDim);
    for (size_t i = 0; i < kDim; ++i) {
        const double v = k * from_bf16(x[i]) * (1.0 + from_bf16(w[i]));
        n[i] = spread(v, std::fabs(v) * kNormSlack);
    }
    const auto rot = [&](size_t i, uint16_t a, uint16_t b) {
        const double c = from_bf16(bf16_of(table[i])), s = from_bf16(bf16_of(table[64u + i]));
        const double other = i < 32u ? -from_bf16(b) : from_bf16(b);
        return double(from_bf16(bf16_of(from_bf16(a) * c))) + from_bf16(bf16_of(other * s));
    };
    for (size_t i = 0; i < kDim; ++i) {
        if (i >= 64u) { y[i] = n[i]; continue; }
        const Spread &a = n[i], &b = n[i ^ 32u];
        const double  all[4] = {rot(i, a.lo, b.lo), rot(i, a.lo, b.hi), rot(i, a.hi, b.lo), rot(i, a.hi, b.hi)};
        y[i] = {bf16_of(rot(i, a.mid, b.mid)), bf16_of(*std::min_element(all, all + 4)), bf16_of(*std::max_element(all, all + 4))};
    }
    return y;
}

struct IndexData {
    Row                raw, q_weight, k_weight, ring, keys;
    std::vector<float> table;
};

void check_keys(Rig& rig, const Rows& s, const IndexData& d, int queries, int ring, int keys) {
    for (size_t r = 0; r < s.pos.size(); ++r) {
        const size_t p = size_t(s.pos[r]), slot = size_t(s.slot[r]);
        for (size_t h = 0; h < kIndexHeads; ++h) {
            const auto      want = turned(part(d.raw, r * kRaw + h * kDim, kDim), d.q_weight, &d.table[p * kDim]);
            const uint16_t* got  = rig.claim<uint16_t>(queries, (r * kIndexHeads + h) * kDim, kDim);
            for (size_t i = 0; i < kDim; ++i) rig.take("query", r, h * kDim + i, got[i], want[i]);
        }
        const uint16_t* saved = rig.claim<uint16_t>(ring, (slot * kRing + p % kRing) * kDim, kDim);
        for (size_t i = 0; i < kDim; ++i) rig.take("raw key", r, i, saved[i], exact(d.raw[r * kRaw + kDim * kIndexHeads + i]));
        if (p % 4u != 3u) continue;
        Row mean(kDim);
        for (size_t i = 0; i < kDim; ++i) {
            double sum = 0.0;
            for (size_t back = 0; back < 4u; ++back) {  // a token of this step, else what the ring held before it
                const bool here = back <= r && s.slot[r - back] == s.slot[r];
                sum += from_bf16(here ? d.raw[(r - back) * kRaw + kDim * kIndexHeads + i] : d.ring[(slot * kRing + (p - back) % kRing) * kDim + i]);
            }
            mean[i] = bf16_of(sum / 4.0);
        }
        const auto      want = turned(mean, d.k_weight, &d.table[(p - 3u) * kDim]);
        const uint16_t* got  = rig.claim<uint16_t>(keys, (slot * kGroups + p / 4u) * kDim, kDim);
        for (size_t i = 0; i < kDim; ++i) rig.take("group key", r, i, got[i], want[i]);
    }
}

// The row's table from the queries and keys the kernels wrote: groups clearly above the threshold must be in, clearly below
// must not; an exact tie takes the lowest groups.
void check_table(Rig& rig, size_t r, int32_t pos, const uint16_t* q, const uint16_t* keys, const int32_t* got) {
    const size_t        tokens = size_t(pos) + 1u, groups = tokens / 4u;
    std::vector<double> score(groups);
    std::vector<size_t> order(groups);
    for (size_t g = 0; g < groups; ++g) {
        order[g] = g;
        for (size_t h = 0; h < kIndexHeads; ++h) {
            double dot = 0.0;
            for (size_t i = 0; i < kDim; ++i) dot += double(from_bf16(q[h * kDim + i])) * from_bf16(keys[g * kDim + i]);
            score[g] += std::max(0.0, dot);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return score[a] > score[b]; });
    const size_t         n = std::min<size_t>(groups, kBest);
    std::vector<uint8_t> in(groups, 0);
    size_t               found = 0;
    int32_t              last = -1;
    for (size_t i = 0; i < kBudget; i += 4u) {
        const int32_t t = got[i];
        const bool    pad = i >= 4u * n;
        bool          ok = pad ? t == -1 : t > last && t % 4 == 0 && size_t(t) / 4u < groups;
        for (int32_t j = 1; j < 4; ++j) ok = ok && got[i + size_t(j)] == (pad ? -1 : t + j);
        rig.check(ok, "table entry", r, i, t, pad ? -1.0 : double(last));
        if (!pad && ok) in[size_t(t) / 4u] = 1u, ++found, last = t;
    }
    rig.check(found == n, "groups picked", r, 0, double(found), double(n));
    const double edge = groups > n ? score[order[n - 1u]] : 0.0;
    for (size_t i = 0; i < groups && groups > n; ++i) {
        const size_t g = order[i];
        const bool   near_edge = std::fabs(score[g] - edge) <= 2e-6 * (1.0 + edge) && score[g] != edge;
        rig.check(near_edge || (in[g] != 0u) == (i < n), "group", r, g, in[g], i < n ? 1.0 : 0.0);
    }
    for (size_t i = 0; i < 64u; ++i) {
        const double want = i < tokens % 4u ? double(groups * 4u + i) : -1.0;
        rig.check(got[kBudget + i] == want, "own token", r, i, got[kBudget + i], want);
    }
}

// `same`: every key of a chat is one of 8, so many groups tie.
void pick(Rig& rig, uint32_t seed, uint32_t chats, uint32_t each, uint32_t last, bool same) {
    std::mt19937   g(1103u + seed * 7919u + chats * 17u + each + last);
    const Rows     s = make_rows(chats, each, last);
    const uint32_t rows = chats * each, words = kGroups / 32u, splits = std::max(1u, kCores / std::min(rows, kCores));
    IndexData      d = {random_row(g, size_t(kRaw) * rows, 1.2f), random_row(g, kDim, 0.3f), random_row(g, kDim, 0.3f),
                        random_row(g, size_t(kDim) * kRing * kSlots, 1.2f), random_row(g, size_t(kDim) * kGroups * kSlots, 1.0f), turn_table()};
    for (size_t k = 8u * kDim; same && k < d.keys.size(); ++k) d.keys[k] = d.keys[k % (8u * kDim)];
    const int q = rig.out(size_t(kDim) * kIndexHeads * rows * 2u), ring = rig.io(d.ring), keys = rig.io(d.keys), pos = rig.in(s.pos);
    const int slot = rig.in(s.slot), score = rig.out(size_t(kGroups) * rows * 4u), above = rig.out(size_t(words) * rows * 4u);
    const int equal = rig.out(size_t(words) * rows * 4u), meta = rig.out(rows * 16u), table = rig.out(size_t(kTable) * rows * 4u);
    const int seen = rig.out(rows * 4u), raw = rig.in(d.raw), q_w = rig.in(d.q_weight), k_w = rig.in(d.k_weight), turn = rig.in(d.table);
    const std::vector<tsim::Tensor> t = {
        ten(q, Dt::BF16, {kDim, kIndexHeads, rows}), ten(keys, Dt::BF16, {kDim, kGroups, kSlots}), ten(pos, Dt::I32, {rows}), ten(slot, Dt::I32, {rows}),
        ten(score, Dt::F32, {kGroups, rows}), ten(above, Dt::I32, {words, rows}), ten(equal, Dt::I32, {words, rows}), ten(meta, Dt::I32, {4u, rows}),
        ten(table, Dt::I32, {kTable, rows}), ten(seen, Dt::I32, {rows})};
    const auto ring_t = ten(ring, Dt::BF16, {kDim, kRing, kSlots}), ln = ten(q_w, Dt::BF16, {kDim}), raw_t = ten(raw, Dt::BF16, {kRaw, rows});
    const Grid over = {rows, 1u, 1u}, share = {ceil_div(rows, kCores), 1u, 1u};
    rig.use(0);
    rig.run({raw_t, ln, ten(k_w, Dt::BF16, {kDim}), ten(turn, Dt::F32, {kDim, kPositions}), t[0], ring_t, t[1], t[2], t[3]},
            {rows, 0u, 1u | 4u | 8u | 16u, bits(1e-6f)}, over, share, ~0u);
    rig.use(1);
    rig.run(t, {0u, rows, splits, kBudget}, {splits, rows, 1u}, {1u, 1u, 1u}, ~0u);
    rig.run(t, {1u, rows, splits, kBudget}, over, share, ~0u);
    rig.use(2);
    rig.run({raw_t, ln, ln, t[0], ring_t, t[1], t[9], t[3], t[4], t[5], t[6], t[7], t[8]},
            {3u, rows, 1u, kBudget, 0u, 1u, bits(1e-6f), bits(1.0f), bits(1.0f / float(kDim))}, over, share, ~0u);
    check_keys(rig, s, d, q, ring, keys);
    for (size_t r = 0; r < rows; ++r) {
        rig.check(*rig.claim<int32_t>(seen, r, 1u) == (s.pos[r] + 1) / 4 * 4, "tokens seen", r, 0, 0, 0);
        const size_t chat = size_t(s.slot[r]) * kGroups * kDim;
        check_table(rig, r, s.pos[r], rig.claim<uint16_t>(q, r * kIndexHeads * kDim, 1u), rig.claim<uint16_t>(keys, chat, 0u),
                    rig.claim<int32_t>(table, r * kTable, kTable));
    }
    rig.claim<float>(score, 0, size_t(kGroups) * rows), rig.claim<int32_t>(above, 0, size_t(words) * rows);  // between the launches
    rig.claim<int32_t>(equal, 0, size_t(words) * rows), rig.claim<int32_t>(meta, 0, 4u * rows);
}

// ---- attention over 4-bit keys and values ----

constexpr uint32_t kWide = 256u, kQueries = 16u, kPairs = 2u, kStore = 4096u;

struct Store {
    Row                  q;
    std::vector<uint8_t> k, v;
    std::vector<float>   k_scale, v_scale;
};
double nibble(const std::vector<uint8_t>& packed, size_t at, size_t d) {  // values 0..127 low nibbles, 128..255 high ones
    const uint8_t b = packed[at * 128u + d % 128u], n = d < 128u ? b & 15u : b >> 4;
    return n < 8u ? n : double(n) - 16.0;
}

void check_head(Rig& rig, const Store& d, size_t r, size_t head, size_t slot, const std::vector<int32_t>& tokens, const uint16_t* got) {
    std::vector<double> logit, out(kWide, 0.0), size(kWide, 0.0);
    double              top = -1e300, size_q = 0.0, sum = 0.0;
    const auto          at = [&](int32_t p) { return (slot * kStore + size_t(p)) * kPairs + head / (kQueries / kPairs); };
    for (int32_t p : tokens) {
        double dot = 0.0, a = 0.0;
        for (size_t i = 0; i < kWide; ++i) {
            const double t = double(from_bf16(d.q[(r * kQueries + head) * kWide + i])) * nibble(d.k, at(p), i);
            dot += t, a += std::fabs(t);
        }
        logit.push_back(dot * d.k_scale[at(p)] * 0.0625), top = std::max(top, logit.back());
        size_q = std::max(size_q, a * d.k_scale[at(p)] * 0.0625);
    }
    for (size_t n = 0; n < tokens.size(); ++n) {
        const double w = std::exp(logit[n] - top);
        sum += w;
        for (size_t i = 0; i < kWide; ++i) {
            const double t = w * d.v_scale[at(tokens[n])] * nibble(d.v, at(tokens[n]), i);
            out[i] += t, size[i] += std::fabs(t);
        }
    }
    const double room = 2e-6 + 40.0 * kStep * size_q + double(tokens.size()) * 2.0 * kStep;  // exponential, logits, sums token by token
    for (size_t i = 0; i < kWide; ++i) rig.take("attention", r, head * kWide + i, got[i], tokens.empty() ? exact(0) : spread(out[i] / sum, size[i] / sum * room));
}

// `picked`: tokens from a table of kTable entries with -1 in it, else the whole chat.
void attention(Rig& rig, uint32_t seed, uint32_t rows, uint32_t splits, uint32_t len, bool picked) {
    std::mt19937 g(1301u + seed * 7919u + rows * 13u + splits + len);
    const uint32_t slots = 3u;
    const size_t   lines = size_t(slots) * kStore * kPairs;
    Store          d{random_row(g, size_t(kWide) * kQueries * rows, 1.0f), std::vector<uint8_t>(lines * 128u), std::vector<uint8_t>(lines * 128u),
                     uniform(g, lines, 0.02f, 0.12f), uniform(g, lines, 0.02f, 0.3f)};
    for (auto* v : {&d.k, &d.v}) for (uint8_t& b : *v) b = uint8_t(g());
    std::vector<int32_t>              slot, lens, table(size_t(kTable) * rows, -1);
    std::vector<std::vector<int32_t>> tokens(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        slot.push_back(int32_t(r % slots)), lens.push_back(int32_t(len - std::min(len, 5u * (r % 4u))));
        for (int32_t p = 0; p < lens[r]; ++p) {
            if (!picked || (g() % 100u < 45u && tokens[r].size() < kBudget)) tokens[r].push_back(p);
        }
        for (size_t i = 0; picked && i < tokens[r].size(); ++i) table[size_t(r) * kTable + i + (i >= tokens[r].size() - 2u ? kTable - tokens[r].size() - 60u : 0u)] = tokens[r][i];
    }
    const int out = rig.out(size_t(kWide) * kQueries * rows * 2u), sums = rig.out(size_t(kWide) * splits * kQueries * rows * 4u);
    const int top = rig.out(size_t(splits) * kQueries * rows * 4u), weight = rig.out(size_t(splits) * kQueries * rows * 4u);
    const uint32_t store = slots * kStore;
    const std::vector<tsim::Tensor> t = {
        ten(rig.in(d.q), Dt::BF16, {kWide, kQueries, rows}), ten(rig.in(d.k), Dt::U8, {128u, kPairs, store}), ten(rig.in(d.k_scale), Dt::F32, {kPairs, store}),
        ten(rig.in(d.v), Dt::U8, {128u, kPairs, store}), ten(rig.in(d.v_scale), Dt::F32, {kPairs, store}), ten(rig.in(slot), Dt::I32, {rows}),
        ten(rig.in(lens), Dt::I32, {rows}), ten(rig.in(table), Dt::I32, {kTable, rows}), ten(out, Dt::BF16, {kWide, kQueries, rows}),
        ten(sums, Dt::F32, {kWide, splits, kQueries, rows}), ten(top, Dt::F32, {splits, kQueries, rows}), ten(weight, Dt::F32, {splits, kQueries, rows})};
    const auto pass = [&](uint32_t mode, Grid grid) {
        rig.run(t, {bits(0.0625f), mode, splits, kQueries / kPairs, kStore, picked ? kTable : 0u, 5u}, grid, {1u, 1u, 1u}, ~0u);
    };
    pass(0u, {kPairs, splits, rows});
    if (splits > 1u) {
        pass(1u, {kQueries, 1u, rows});
        rig.claim<float>(sums, 0, size_t(kWide) * splits * kQueries * rows);
        rig.claim<float>(top, 0, size_t(splits) * kQueries * rows), rig.claim<float>(weight, 0, size_t(splits) * kQueries * rows);
    }
    for (size_t r = 0; r < rows; ++r) {
        for (size_t h = 0; h < kQueries; ++h) {
            check_head(rig, d, r, h, size_t(slot[r]), tokens[r], rig.claim<uint16_t>(out, (r * kQueries + h) * kWide, kWide));
        }
    }
}

std::vector<Case> cases() {
    std::vector<Case> out;
    struct Pick { const char* name; uint32_t chats, each, last; bool same; };
    for (const Pick p : {Pick{"pick_1x1", 1u, 1u, 6002u, false}, Pick{"pick_1x8", 1u, 8u, 6005u, false}, Pick{"pick_8x4", 8u, 4u, 8191u, false},
                         Pick{"pick_short", 1u, 8u, 1500u, false}, Pick{"pick_edge", 1u, 8u, 2054u, false}, Pick{"pick_tie", 2u, 4u, 7001u, true}}) {
        out.push_back({p.name, [=](Rig& r, uint32_t s) { pick(r, s, p.chats, p.each, p.last, p.same); }});
    }
    struct Skv { const char* name; uint32_t rows, splits, len; bool picked; };
    for (const Skv p : {Skv{"skv_1_all", 1u, 12u, 700u, false}, Skv{"skv_1_one", 1u, 12u, 1u, false}, Skv{"skv_1_table", 1u, 12u, 4000u, true},
                        Skv{"skv_8_all", 8u, 3u, 300u, false}, Skv{"skv_8_table", 8u, 3u, 2100u, true}, Skv{"skv_16_all", 16u, 1u, 129u, false},
                        Skv{"skv_32_all", 32u, 1u, 70u, false}}) {
        out.push_back({p.name, [=](Rig& r, uint32_t s) { attention(r, s, p.rows, p.splits, p.len, p.picked); }});
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) { return main_of(cases(), argc, argv); }
