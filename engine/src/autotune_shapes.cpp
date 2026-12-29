// Shape planner: the step cost model, the cost table text form and the plan search (contract in
// autotune_shapes.hpp). Pure CPU; nothing here knows a model, only layouts, buckets and cost figures.
#include "banz/autotune_shapes.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

namespace banz::shapes {

double Curve::at(double v) const noexcept {
    const size_t n = std::min(x.size(), y.size());
    if (n == 0u) return 0.0;
    if (n == 1u) return std::max(0.0, y[0]);
    size_t hi = 1u;
    while (hi + 1u < n && v > x[hi]) ++hi;
    const double span = x[hi] - x[hi - 1u];
    const double val = span > 0.0 ? y[hi - 1u] + (v - x[hi - 1u]) * (y[hi] - y[hi - 1u]) / span : y[hi];
    return std::max(0.0, val);
}

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

bool read_u32(std::string_view s, uint32_t& out) {
    if (s.empty()) return false;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc() && end == s.data() + s.size();
}

bool read_u64(std::string_view s, uint64_t& out) {
    if (s.empty()) return false;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc() && end == s.data() + s.size();
}

bool read_double(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::vector<std::string_view> split(std::string_view s, char sep) {
    std::vector<std::string_view> out;
    size_t start = 0u;
    while (true) {
        const size_t end = s.find(sep, start);
        out.push_back(s.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start));
        if (end == std::string_view::npos) return out;
        start = end + 1u;
    }
}

bool same_layout(const Layout& a, const Layout& b) {
    return a.cards == b.cards && a.dense_split == b.dense_split && a.expert_split == b.expert_split;
}

// One step: layout, bucket, rows, context and attention path (measured or estimated alike).
bool same_step(const StepCostPoint& a, const StepCostPoint& b) {
    return same_layout(a.layout, b.layout) && a.bucket == b.bucket && a.rows == b.rows &&
           a.positions == b.positions && a.attn == b.attn;
}

bool mme_ok(const CostTable& t, uint32_t bucket) {
    return !t.attn_mme.ms.x.empty() && std::binary_search(t.mme_buckets.begin(), t.mme_buckets.end(), bucket);
}

AttnPath path_for(const CostTable& t, uint32_t thr, uint32_t bucket) {
    return thr > 0u && bucket >= thr && mme_ok(t, bucket) ? AttnPath::Mme : AttnPath::Tpc;
}

Tile tile_for(uint32_t thr, uint32_t bucket) { return thr > 0u && bucket >= thr ? Tile::Large : Tile::Small; }

void fill_attn(const CostTable& t, ShapePlan& p) {
    p.attn.clear();
    for (uint32_t b : p.buckets) p.attn.push_back(path_for(t, p.attn_mme_min_rows, b));
}

}  // namespace

// ------------------------------------------------------------------------------------------------ layouts

bool layout_ok(const Layout& l, std::string* why) {
    std::string w;
    if (l.cards == 0u || l.dense_split == 0u || l.expert_split == 0u) {
        w = "cards, dense split and expert split must be at least 1";
    } else if (l.dense_split != l.cards) {
        w = "the dense part must be split over all " + std::to_string(l.cards) +
            " cards; copies over card groups are not modelled";
    } else if (l.cards % l.expert_split != 0u) {
        w = "the expert split " + std::to_string(l.expert_split) + " must divide the " + std::to_string(l.cards) +
            " cards";
    }
    if (why != nullptr) *why = w;
    return w.empty();
}

std::string layout_name(const Layout& l) {
    const std::string n = std::to_string(l.cards);
    if (l.expert_split <= 1u) return "TP" + n;
    if (l.expert_split == l.cards) return "EP" + n;
    return "TP" + n + "EP" + std::to_string(l.expert_split);
}

bool parse_layout_name(std::string_view name, Layout& out) {
    uint32_t n = 0u;
    uint32_t m = 1u;
    if (name.size() < 3u) return false;
    const std::string_view head = name.substr(0u, 2u);
    const size_t ep = name.find("EP", 2u);
    if (head == "EP") {
        if (!read_u32(name.substr(2u), n)) return false;
        m = n;
    } else if (head == "TP") {
        const bool hybrid = ep != std::string_view::npos;
        if (!read_u32(hybrid ? name.substr(2u, ep - 2u) : name.substr(2u), n)) return false;
        if (hybrid && !read_u32(name.substr(ep + 2u), m)) return false;
    } else {
        return false;
    }
    out = Layout{n, n, m};
    return layout_ok(out, nullptr);
}

const ShapePlan* live_plan(const CostTable& t, const Layout& l) {
    const ShapePlan* fallback = nullptr;
    for (const LayoutPlan& lp : t.live) {
        if (same_layout(lp.layout, l)) return &lp.plan;
        if (fallback == nullptr && same_layout(lp.layout, t.layout)) fallback = &lp.plan;
    }
    return fallback;
}

// ------------------------------------------------------------------------------------- cost table text form

namespace {

using Fields = std::vector<std::pair<std::string, std::string>>;

// The key=value fields of one line. Every key must be read exactly once; a missing required key, a bad value or a
// key nobody reads fails with a message.
class Reader {
public:
    explicit Reader(const Fields& f) : f_(f), used_(f.size(), false) {}

    bool fail(std::string msg) {
        if (err.empty()) err = std::move(msg);
        return false;
    }
    bool text(std::string_view key, std::string& out, bool required) {
        const std::string* v = find(key, required);
        if (v != nullptr) out = *v;
        return v != nullptr || !required;
    }
    bool u32(std::string_view key, uint32_t& out, bool required) {
        const std::string* v = find(key, required);
        if (v == nullptr) return !required;
        return read_u32(*v, out) || fail("bad whole number " + std::string(key) + "=" + *v);
    }
    bool u64(std::string_view key, uint64_t& out, bool required) {
        const std::string* v = find(key, required);
        if (v == nullptr) return !required;
        return read_u64(*v, out) || fail("bad whole number " + std::string(key) + "=" + *v);
    }
    bool num(std::string_view key, double& out, bool required) {
        const std::string* v = find(key, required);
        if (v == nullptr) return !required;
        return read_double(*v, out) || fail("bad number " + std::string(key) + "=" + *v);
    }
    bool layout(std::string_view key, Layout& out) {
        const std::string* v = find(key, false);
        if (v == nullptr) return true;
        return parse_layout_name(*v, out) || fail("bad layout " + *v + " (TP<n>, EP<n> or TP<n>EP<m>)");
    }
    bool list(std::string_view key, std::vector<uint32_t>& out, bool required);
    bool curve(std::string_view key, Curve& out, bool required);
    bool done() {
        for (size_t i = 0u; i < f_.size(); ++i) {
            if (!used_[i]) return fail("unknown key " + f_[i].first);
        }
        return err.empty();
    }

    std::string err;

private:
    const std::string* find(std::string_view key, bool required) {
        for (size_t i = 0u; i < f_.size(); ++i) {
            if (f_[i].first != key) continue;
            used_[i] = true;
            return &f_[i].second;
        }
        if (required) fail("missing " + std::string(key));
        return nullptr;
    }

    const Fields&     f_;
    std::vector<bool> used_;
};

bool Reader::list(std::string_view key, std::vector<uint32_t>& out, bool required) {
    const std::string* v = find(key, required);
    if (v == nullptr) return !required;
    out.clear();
    for (std::string_view item : split(*v, ',')) {
        uint32_t b = 0u;
        if (!read_u32(item, b) || b == 0u) return fail("bad list " + std::string(key) + "=" + *v);
        out.push_back(b);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return true;
}

bool Reader::curve(std::string_view key, Curve& out, bool required) {
    const std::string* v = find(key, required);
    if (v == nullptr) return !required;
    out = Curve{};
    for (std::string_view pt : split(*v, ',')) {
        const std::vector<std::string_view> xy = split(pt, ':');
        double px = 0.0;
        double py = 0.0;
        if (xy.size() != 2u || !read_double(std::string(xy[0]), px) || !read_double(std::string(xy[1]), py)) {
            return fail("bad point " + std::string(pt) + " in " + std::string(key));
        }
        if (!out.x.empty() && px <= out.x.back()) return fail("curve " + std::string(key) + ": x must rise");
        out.x.push_back(px);
        out.y.push_back(py);
    }
    return true;
}

bool read_part_body(Reader& r, Part& p) {
    std::string follows;
    std::string scale;
    if (!r.text("follows", follows, true) || !r.text("scale", scale, true)) return false;
    if (follows != "bucket" && follows != "rows") return r.fail("follows must be bucket or rows, got " + follows);
    if (scale != "copied" && scale != "dense") return r.fail("scale must be copied or dense, got " + scale);
    p.follows = follows == "bucket" ? Follows::Bucket : Follows::Rows;
    p.scale = scale == "dense" ? Scale::Dense : Scale::Copied;
    return r.curve("pts", p.ms, true) && r.curve("pos", p.pos, false);
}

bool on_layout(Reader& r, CostTable& t) {
    std::string why;
    if (!r.u32("cards", t.layout.cards, true) || !r.u32("dense", t.layout.dense_split, true) ||
        !r.u32("expert", t.layout.expert_split, true)) {
        return false;
    }
    return layout_ok(t.layout, &why) || r.fail(why);
}

bool on_fixed(Reader& r, CostTable& t) { return r.num("ms", t.fixed_ms, true); }

bool on_part(Reader& r, CostTable& t) {
    Part p;
    if (!r.text("name", p.name, true) || !read_part_body(r, p)) return false;
    t.parts.push_back(std::move(p));
    return true;
}

bool on_attn(Reader& r, CostTable& t) {
    std::string path;
    if (!r.text("path", path, true)) return false;
    if (path == "tpc") {
        t.attn_tpc.name = "attn_tpc";
        return read_part_body(r, t.attn_tpc);
    }
    if (path != "mme") return r.fail("path must be tpc or mme, got " + path);
    t.attn_mme.name = "attn_mme";
    return read_part_body(r, t.attn_mme) && r.list("buckets", t.mme_buckets, false);
}

bool on_experts(Reader& r, CostTable& t) {
    ExpertCost& e = t.experts;
    return r.num("total", e.total, true) && r.num("ms_per_expert", e.ms_per_expert, true) &&
           r.num("imbalance", e.imbalance, true) && r.curve("distinct", e.distinct, true) &&
           r.curve("large_tile", e.large_tile, false);
}

bool on_exchange(Reader& r, CostTable& t) {
    ExchangeCost& x = t.exchange;
    return r.num("per_step", x.per_step, true) && r.num("bytes_per_row", x.bytes_per_row, true) &&
           r.num("latency_us", x.latency_us, true) && r.num("link_gbps", x.link_gbps, true);
}

bool on_draft(Reader& r, CostTable& t) {
    DraftOption d;
    if (!r.text("name", d.name, true) || !r.u32("rows", d.rows_per_chat, true) ||
        !r.num("tokens", d.tokens_per_step, true) || !r.curve("host", d.host_ms, true)) {
        return false;
    }
    if (d.rows_per_chat == 0u || d.tokens_per_step <= 0.0) return r.fail("rows and tokens must be above 0");
    t.drafts.push_back(std::move(d));
    return true;
}

bool on_memory(Reader& r, CostTable& t) {
    return r.num("arena_bytes_per_row", t.arena_bytes_per_row, true) && r.num("warm_ms", t.warm_ms_per_bucket, true);
}

bool on_bucket_cost(Reader& r, CostTable& t) {
    BucketCost b;
    if (!r.u32("bucket", b.bucket, true) || !r.u64("arena_bytes", b.arena_bytes, false) ||
        !r.num("warm_ms", b.warm_ms, false)) {
        return false;
    }
    t.bucket_costs.push_back(b);
    return true;
}

bool on_allowed(Reader& r, CostTable& t) { return r.list("buckets", t.allowed, true); }

bool on_fixed_buckets(Reader& r, CostTable& t) { return r.list("buckets", t.fixed, true); }

bool on_live(Reader& r, CostTable& t) {
    LayoutPlan lp{Layout{0u, 0u, 0u}, ShapePlan{}};
    ShapePlan& p = lp.plan;
    if (!r.layout("layout", lp.layout) || !r.list("buckets", p.buckets, true) || !r.list("warm", p.warm, true) ||
        !r.u32("attn_mme_min_rows", p.attn_mme_min_rows, true) ||
        !r.u32("large_expert_tile_min_rows", p.large_expert_tile_min_rows, false)) {
        return false;
    }
    for (uint32_t w : p.warm) {
        if (!std::binary_search(p.buckets.begin(), p.buckets.end(), w)) {
            return r.fail("warm bucket " + std::to_string(w) + " is not among the buckets");
        }
    }
    t.live.push_back(std::move(lp));
    return true;
}

bool on_measured(Reader& r, CostTable& t) {
    MeasuredStep m;
    StepCostPoint& s = m.step;
    s.layout = Layout{0u, 0u, 0u};
    std::string attn;
    if (!r.layout("layout", s.layout) || !r.u32("bucket", s.bucket, true) || !r.u32("rows", s.rows, true) ||
        !r.u32("positions", s.positions, false) || !r.text("attn", attn, true) || !r.num("ms", s.ms, true) ||
        !r.text("source", m.source, false)) {
        return false;
    }
    if (attn != "tpc" && attn != "mme") return r.fail("attn must be tpc or mme, got " + attn);
    if (s.rows == 0u || s.rows > s.bucket) {
        return r.fail("rows " + std::to_string(s.rows) + " must be 1 to the bucket " + std::to_string(s.bucket));
    }
    if (s.ms <= 0.0) return r.fail("ms must be above 0");
    s.attn = attn == "mme" ? AttnPath::Mme : AttnPath::Tpc;
    t.measured.push_back(std::move(m));
    return true;
}

using Handler = bool (*)(Reader&, CostTable&);

struct Item {
    std::string_view name;
    Handler          fn;
};

constexpr Item kItems[] = {
    {"layout", on_layout},     {"fixed", on_fixed},       {"part", on_part},
    {"attn", on_attn},         {"experts", on_experts},   {"exchange", on_exchange},
    {"draft", on_draft},       {"memory", on_memory},     {"bucket_cost", on_bucket_cost},
    {"allowed", on_allowed},   {"fixed_buckets", on_fixed_buckets},
    {"live", on_live},         {"measured", on_measured},
};

bool split_line(std::string_view raw, std::string& item, Fields& kv, std::string& why) {
    std::vector<std::string_view> toks;
    for (std::string_view tok : split(raw.substr(0u, raw.find('#')), ' ')) {
        while (!tok.empty() && (tok.back() == '\r' || tok.back() == '\t')) tok.remove_suffix(1u);
        if (!tok.empty()) toks.push_back(tok);
    }
    item = toks.empty() ? std::string() : std::string(toks[0]);
    for (size_t i = 1u; i < toks.size(); ++i) {
        const size_t eq = toks[i].find('=');
        if (eq == std::string_view::npos || eq == 0u) {
            why = "expected key=value, got " + std::string(toks[i]);
            return false;
        }
        kv.emplace_back(std::string(toks[i].substr(0u, eq)), std::string(toks[i].substr(eq + 1u)));
    }
    return true;
}

bool parse_line(std::string_view raw, CostTable& t, std::string& why) {
    std::string item;
    Fields kv;
    if (!split_line(raw, item, kv, why)) return false;
    if (item.empty()) return true;
    for (const Item& it : kItems) {
        if (it.name != item) continue;
        Reader r(kv);
        const bool ok = it.fn(r, t) && r.done();
        if (!ok) why = r.err;
        return ok;
    }
    why = "unknown item " + item;
    return false;
}

// Entries without a layout take the table's; today's plans get their attention path a bucket.
void fill_defaults(CostTable& t) {
    for (LayoutPlan& lp : t.live) {
        if (lp.layout.cards == 0u) lp.layout = t.layout;
        fill_attn(t, lp.plan);
    }
    for (MeasuredStep& m : t.measured) {
        if (m.step.layout.cards == 0u) m.step.layout = t.layout;
    }
}

bool refuse(std::string* err, std::string why) {
    if (err != nullptr) *err = std::move(why);
    return false;
}

std::string ms_text(double ms) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", ms);
    return buf;
}

std::string step_name(const StepCostPoint& s) {
    std::string out = layout_name(s.layout) + " bucket " + std::to_string(s.bucket) + " rows " +
                      std::to_string(s.rows) + (s.attn == AttnPath::Mme ? " attn mme" : " attn tpc");
    if (s.positions > 0u) out += " positions " + std::to_string(s.positions);
    return out + (s.measured ? " measured" : " estimated");
}

std::string source_text(const MeasuredStep& m) { return m.source.empty() ? "no source given" : m.source; }

}  // namespace

bool repeats_agree(const std::vector<MeasuredStep>& steps, std::string* why) {
    for (size_t i = 0u; i < steps.size(); ++i) {
        for (size_t j = i + 1u; j < steps.size(); ++j) {
            const StepCostPoint& a = steps[i].step;
            const StepCostPoint& b = steps[j].step;
            if (!same_step(a, b) || a.measured != b.measured) continue;
            if (std::max(a.ms, b.ms) <= std::min(a.ms, b.ms) * (1.0 + kRepeatShare)) continue;
            return refuse(why, "two times of one step disagree, " + step_name(a) + ": " + ms_text(a.ms) + " ms (" +
                                   source_text(steps[i]) + ") and " + ms_text(b.ms) + " ms (" + source_text(steps[j]) +
                                   ") are more than " + ms_text(100.0 * kRepeatShare) +
                                   " percent apart; drop the stale one or give each its context (positions=)");
        }
    }
    if (why != nullptr) why->clear();
    return true;
}

bool parse_cost_table(std::string_view text, CostTable& out, std::string* err) {
    CostTable t;
    size_t line_no = 0u;
    std::string why;
    for (std::string_view raw : split(text, '\n')) {
        ++line_no;
        const size_t before = t.measured.size();
        if (!parse_line(raw, t, why)) return refuse(err, "line " + std::to_string(line_no) + ": " + why);
        for (size_t i = before; i < t.measured.size(); ++i) {
            std::string& src = t.measured[i].source;
            src = "line " + std::to_string(line_no) + (src.empty() ? "" : " " + src);
        }
    }
    fill_defaults(t);
    if (!repeats_agree(t.measured, &why)) return refuse(err, why);
    out = std::move(t);
    if (err != nullptr) err->clear();
    return true;
}

// ------------------------------------------------------------------------------------------- step cost model

namespace {

double part_ms(const Part& p, const CostTable& t, const Layout& l, uint32_t bucket, uint32_t rows,
               uint32_t positions) {
    double v = p.ms.at(p.follows == Follows::Bucket ? bucket : rows);
    if (p.scale == Scale::Dense) v *= static_cast<double>(t.layout.dense_split) / l.dense_split;
    if (positions > 0u && !p.pos.x.empty()) v *= p.pos.at(positions);
    return v;
}

// Distinct experts a card scale from the table's expert split to the asked one (capped by the local experts); a
// card computes expert_split / dense_split of each expert; the slowest card's excess grows with the square root of
// the expert split and is 0 when every card holds a slice of every expert.
double expert_ms(const CostTable& t, const Layout& l, uint32_t rows, Tile tile) {
    const ExpertCost& e = t.experts;
    if (e.total <= 0.0 || e.distinct.x.empty()) return 0.0;
    const double et = t.layout.expert_split;
    const double el = l.expert_split;
    const double per_card = std::min(e.distinct.at(rows) * et / el, e.total / el);
    const double slice = (el / l.dense_split) / (et / t.layout.dense_split);
    const double imbalance = el > 1.0 ? e.imbalance * std::sqrt(el / et) : 0.0;
    double ms = per_card * e.ms_per_expert * slice * (1.0 + imbalance);
    if (tile == Tile::Large && !e.large_tile.x.empty()) ms *= e.large_tile.at(rows);
    return ms;
}

double exchange_ms(const CostTable& t, const Layout& l, uint32_t bucket) {
    const ExchangeCost& x = t.exchange;
    if (l.cards <= 1u || x.per_step <= 0.0) return 0.0;
    const double wire_us = x.link_gbps > 0.0 ? 2.0 * bucket * x.bytes_per_row / (l.cards * x.link_gbps * 1e3) : 0.0;
    return x.per_step * (x.latency_us + wire_us) / 1e3;
}

double model_ms(const CostTable& t, const Layout& l, uint32_t bucket, uint32_t rows, AttnPath a, Tile tile,
                uint32_t positions) {
    double ms = t.fixed_ms;
    for (const Part& p : t.parts) ms += part_ms(p, t, l, bucket, rows, positions);
    ms += part_ms(a == AttnPath::Mme ? t.attn_mme : t.attn_tpc, t, l, bucket, rows, positions);
    return ms + expert_ms(t, l, rows, tile) + exchange_ms(t, l, bucket);
}

// The mean of the repeats of `probe`'s step (they agree, repeats_agree): the measured ones when there are any,
// else the step builder's estimates.
bool find_measured(const CostTable& t, const StepCostPoint& probe, double& ms, bool& estimate) {
    double sum[2] = {0.0, 0.0};
    uint32_t n[2] = {0u, 0u};
    for (const MeasuredStep& m : t.measured) {
        if (!same_step(m.step, probe)) continue;
        const size_t k = m.step.measured ? 1u : 0u;
        sum[k] += m.step.ms;
        ++n[k];
    }
    const size_t k = n[1] > 0u ? 1u : 0u;
    if (n[k] == 0u) return false;
    ms = sum[k] / n[k];
    estimate = k == 0u;
    return true;
}

bool has_measured_twin(const CostTable& t, const StepCostPoint& s) {
    for (const MeasuredStep& m : t.measured) {
        if (m.step.measured && same_step(m.step, s)) return true;
    }
    return false;
}

// Measured minus model of one attention path, a bucket by rows (flat beyond the measured rows). Points are added
// sorted by bucket, then rows.
struct Series {
    std::vector<uint32_t>            buckets;
    std::vector<std::vector<double>> rows;
    std::vector<std::vector<double>> value;

    void add(uint32_t bucket, uint32_t r, double v) {
        if (buckets.empty() || buckets.back() != bucket) {
            buckets.push_back(bucket);
            rows.emplace_back();
            value.emplace_back();
        }
        rows.back().push_back(r);
        value.back().push_back(v);
    }

    bool at(uint32_t bucket, uint32_t r, double& out) const {
        const auto it = std::lower_bound(buckets.begin(), buckets.end(), bucket);
        if (it == buckets.end() || *it != bucket) return false;
        const size_t i = static_cast<size_t>(it - buckets.begin());
        const std::vector<double>& xs = rows[i];
        const std::vector<double>& ys = value[i];
        size_t hi = 1u;
        while (hi < xs.size() && r > xs[hi]) ++hi;
        if (r <= xs.front() || hi == xs.size()) {
            out = r <= xs.front() ? ys.front() : ys.back();
            return true;
        }
        out = ys[hi - 1u] + (r - xs[hi - 1u]) * (ys[hi] - ys[hi - 1u]) / (xs[hi] - xs[hi - 1u]);
        return true;
    }
};

size_t path_index(AttnPath a) { return a == AttnPath::Mme ? 1u : 0u; }

// A step takes the residuals of its own path in its bucket, else those of the other path there (the bucket's own
// cost), else the median of all: the two paths misfit the model differently, so they never blend.
struct Residuals {
    Series path[2];
    double median = 0.0;

    double at(uint32_t bucket, AttnPath a, uint32_t r) const {
        const size_t i = path_index(a);
        double v = 0.0;
        if (path[i].at(bucket, r, v) || path[1u - i].at(bucket, r, v)) return v;
        return median;
    }
};

struct Resid {
    AttnPath attn   = AttnPath::Tpc;
    uint32_t bucket = 0u;
    uint32_t rows   = 0u;
    double   value  = 0.0;

    bool same_shape(const Resid& o) const { return attn == o.attn && bucket == o.bucket && rows == o.rows; }
};

// Residuals of the steps on `l` (an estimate only where its step was not measured), sorted by path, bucket and
// rows; repeated (path, bucket, rows) averaged.
std::vector<Resid> point_residuals(const CostTable& t, const Layout& l) {
    std::vector<Resid> pts;
    const ShapePlan* live = live_plan(t, l);
    const uint32_t tthr = live != nullptr ? live->large_expert_tile_min_rows : 0u;
    for (const MeasuredStep& m : t.measured) {
        const StepCostPoint& s = m.step;
        if (!same_layout(s.layout, l) || (!s.measured && has_measured_twin(t, s))) continue;
        const double model = model_ms(t, l, s.bucket, s.rows, s.attn, tile_for(tthr, s.bucket), s.positions);
        pts.push_back(Resid{s.attn, s.bucket, s.rows, s.ms - model});
    }
    std::sort(pts.begin(), pts.end(), [](const Resid& a, const Resid& b) {
        if (a.attn != b.attn) return path_index(a.attn) < path_index(b.attn);
        return a.bucket != b.bucket ? a.bucket < b.bucket : a.rows < b.rows;
    });
    std::vector<Resid> merged;
    for (size_t i = 0u; i < pts.size();) {
        size_t j = i;
        double sum = 0.0;
        for (; j < pts.size() && pts[j].same_shape(pts[i]); ++j) sum += pts[j].value;
        merged.push_back(pts[i]);
        merged.back().value = sum / static_cast<double>(j - i);
        i = j;
    }
    return merged;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2u == 1u ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

Residuals residuals_for(const CostTable& t, const Layout& l) {
    std::vector<Resid> pts = point_residuals(t, l);
    if (pts.empty()) pts = point_residuals(t, t.layout);
    Residuals r;
    std::vector<double> all;
    for (const Resid& p : pts) {
        r.path[path_index(p.attn)].add(p.bucket, p.rows, p.value);
        all.push_back(p.value);
    }
    r.median = median_of(std::move(all));
    return r;
}

// A measured step answers on its own layout and context with today's tile; otherwise model plus residual, never
// below a tenth of the model.
double step_cost(const CostTable& t, const Layout& l, const Residuals& res, uint32_t bucket, uint32_t rows,
                 AttnPath a, Tile tile, Tile live_tile, uint32_t positions, bool& measured) {
    double ms = 0.0;
    bool estimate = false;
    const StepCostPoint probe{l, bucket, rows, positions, a, 0.0, true};
    if (tile == live_tile && find_measured(t, probe, ms, estimate)) {
        measured = !estimate;
        return ms;
    }
    measured = false;
    const double model = model_ms(t, l, bucket, rows, a, tile, positions);
    return std::max(model + res.at(bucket, a, rows), 0.1 * model);
}

}  // namespace

double step_ms(const CostTable& t, const Layout& l, uint32_t bucket, uint32_t rows, AttnPath attn, bool* measured,
               uint32_t positions) {
    const ShapePlan* live = live_plan(t, l);
    const Tile tile = tile_for(live != nullptr ? live->large_expert_tile_min_rows : 0u, bucket);
    bool m = false;
    const double v = step_cost(t, l, residuals_for(t, l), bucket, rows, attn, tile, tile, positions, m);
    if (measured != nullptr) *measured = m;
    return v;
}

// ------------------------------------------------------------------------------------------------ plan search

namespace {

constexpr double kTie           = 1e-12;
constexpr size_t kMaxCandidates = 20u;
constexpr size_t kMaxBuckets    = 63u;

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

struct Opt {
    size_t   draft  = 0u;
    uint32_t rows   = 0u;
    double   host   = 0.0;
    double   tokens = 1.0;
};

struct Target {
    const CountTarget* count = nullptr;
    size_t             pos   = 0u;  // index into Ctx::positions
    std::vector<Opt>   opts;        // opts[0] is today's option
};

struct Pick {
    size_t   opt      = 0u;
    uint32_t launches = 1u;
    uint32_t rows     = 0u;  // rows a launch
    size_t   bi       = 0u;
    AttnPath attn     = AttnPath::Tpc;
    Tile     tile     = Tile::Small;
    double   step     = kInf;
    double   tps      = -1.0;
    bool     measured = false;
};

struct View {
    uint64_t kept = 0u;  // bit i: Ctx::buckets[i] has a plan
    uint32_t thr  = 0u;  // matrix engine attention from this bucket
    uint32_t tthr = 0u;  // large expert tile from this bucket
};

struct Eval {
    bool     valid         = false;
    View     view;
    double   loss          = 0.0;
    double   cost          = 0.0;
    uint32_t new_shapes    = 0u;
    uint32_t draft_changes = 0u;
    uint64_t arena         = 0u;
    double   boot          = 0.0;
    uint64_t used          = 0u;
};

struct Ctx {
    const CostTable*      t    = nullptr;
    Layout                l;
    const ShapePlan*      live = nullptr;
    Limits                lim;
    std::vector<uint32_t> buckets;    // allowed, ascending
    std::vector<uint32_t> positions;  // distinct contexts of the targets
    std::vector<Target>   targets;
    std::vector<Pick>     best;       // the reference pick a target
    uint32_t              max_rows = 1u;
    std::vector<size_t>   first_ge;   // rows -> first bucket index that holds them
    std::vector<double>   ms;         // step table, index from cell()
    std::vector<char>     meas;
    std::vector<uint64_t> arena;      // a bucket
    std::vector<double>   warm;       // a bucket
    uint64_t              base      = 0u;  // always kept: fixed buckets and today's above the decode range
    uint64_t              cand      = 0u;  // searched
    uint64_t              live_kept = 0u;
    uint64_t              live_warm = 0u;
    std::vector<uint32_t> thr_list;
    std::vector<uint32_t> tile_list;
};

size_t cell(const Ctx& c, size_t pos, size_t bi, AttnPath a, Tile s, uint32_t rows) {
    const size_t shape = ((pos * c.buckets.size() + bi) * 2u + static_cast<size_t>(a)) * 2u + static_cast<size_t>(s);
    return shape * (c.max_rows + 1u) + rows;
}

size_t top_of(uint64_t kept) { return 63u - static_cast<size_t>(std::countl_zero(kept)); }

void sort_unique(std::vector<uint32_t>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

bool index_of(const Ctx& c, uint32_t bucket, size_t& out) {
    const auto it = std::lower_bound(c.buckets.begin(), c.buckets.end(), bucket);
    if (it == c.buckets.end() || *it != bucket) return false;
    out = static_cast<size_t>(it - c.buckets.begin());
    return true;
}

bool mask_of(const Ctx& c, const std::vector<uint32_t>& list, const char* what, uint64_t& mask, std::string& why) {
    for (uint32_t b : list) {
        size_t i = 0u;
        if (!index_of(c, b, i)) {
            why = std::string(what) + " bucket " + std::to_string(b) + " is not in the allowed list";
            return false;
        }
        mask |= 1ull << i;
    }
    return true;
}

size_t position_index(Ctx& c, uint32_t positions) {
    const auto it = std::find(c.positions.begin(), c.positions.end(), positions);
    if (it != c.positions.end()) return static_cast<size_t>(it - c.positions.begin());
    c.positions.push_back(positions);
    return c.positions.size() - 1u;
}

bool find_draft(const CostTable& t, const std::string& name, size_t& out) {
    for (size_t i = 0u; i < t.drafts.size(); ++i) {
        if (t.drafts[i].name != name) continue;
        out = i;
        return true;
    }
    return false;
}

bool add_target(Ctx& c, const CountTarget& ct, std::string& why) {
    const std::string who = "count " + std::to_string(ct.chats);
    if (ct.chats == 0u) {
        why = who + ": chats must be at least 1";
        return false;
    }
    if (std::find(ct.options.begin(), ct.options.end(), ct.live) == ct.options.end()) {
        why = who + ": today's option " + ct.live + " is not among its options";
        return false;
    }
    Target tg;
    tg.count = &ct;
    tg.pos = position_index(c, ct.positions);
    std::vector<std::string> names{ct.live};
    for (const std::string& o : ct.options) {
        if (std::find(names.begin(), names.end(), o) == names.end()) names.push_back(o);
    }
    for (const std::string& o : names) {
        size_t d = 0u;
        if (!find_draft(*c.t, o, d)) {
            why = who + ": unknown draft option " + o;
            return false;
        }
        const DraftOption& dr = c.t->drafts[d];
        tg.opts.push_back(Opt{d, ct.chats * dr.rows_per_chat, dr.host_ms.at(ct.chats), dr.tokens_per_step});
        c.max_rows = std::max(c.max_rows, tg.opts.back().rows);
    }
    c.targets.push_back(std::move(tg));
    return true;
}

void fill_prices(Ctx& c) {
    c.arena.assign(c.buckets.size(), 0u);
    c.warm.assign(c.buckets.size(), c.t->warm_ms_per_bucket);
    for (size_t i = 0u; i < c.buckets.size(); ++i) {
        c.arena[i] = static_cast<uint64_t>(std::llround(c.t->arena_bytes_per_row * c.buckets[i]));
    }
    for (const BucketCost& bc : c.t->bucket_costs) {
        size_t i = 0u;
        if (!index_of(c, bc.bucket, i)) continue;
        if (bc.arena_bytes > 0u) c.arena[i] = bc.arena_bytes;
        if (bc.warm_ms > 0.0) c.warm[i] = bc.warm_ms;
    }
}

void fill_thresholds(Ctx& c) {
    c.thr_list = {0u, c.live->attn_mme_min_rows};
    for (uint32_t b : c.buckets) {
        if (mme_ok(*c.t, b)) c.thr_list.push_back(b);
    }
    c.tile_list = {c.live->large_expert_tile_min_rows};
    if (!c.t->experts.large_tile.x.empty()) {
        c.tile_list.push_back(0u);
        c.tile_list.insert(c.tile_list.end(), c.buckets.begin(), c.buckets.end());
    }
    sort_unique(c.thr_list);
    sort_unique(c.tile_list);
}

// Buckets above the largest decode step keep today's state; fixed buckets stay; the rest is searched.
bool setup_buckets(Ctx& c, std::string& why) {
    c.buckets = c.t->allowed;
    if (c.buckets.empty() || c.buckets.size() > kMaxBuckets) {
        why = "the allowed list needs 1 to 63 buckets";
        return false;
    }
    uint64_t fixed = 0u;
    if (!mask_of(c, c.live->buckets, "today's", c.live_kept, why) ||
        !mask_of(c, c.live->warm, "today's warm", c.live_warm, why) || !mask_of(c, c.t->fixed, "fixed", fixed, why)) {
        return false;
    }
    if (c.live_kept == 0u) {
        why = "today's plan has no buckets";
        return false;
    }
    c.first_ge.assign(c.max_rows + 1u, c.buckets.size());
    for (uint32_t r = 0u; r <= c.max_rows; ++r) {
        const auto it = std::lower_bound(c.buckets.begin(), c.buckets.end(), r);
        c.first_ge[r] = static_cast<size_t>(it - c.buckets.begin());
    }
    const size_t cap = std::min(c.first_ge[c.max_rows], c.buckets.size() - 1u);
    for (size_t i = 0u; i < c.buckets.size(); ++i) {
        const uint64_t bit = 1ull << i;
        if (i <= cap && (fixed & bit) == 0u) c.cand |= bit;
        else if ((fixed & bit) != 0u || (c.live_kept & bit) != 0u) c.base |= bit;
    }
    if (static_cast<size_t>(std::popcount(c.cand)) > kMaxCandidates) {
        why = std::to_string(std::popcount(c.cand)) + " candidate buckets; at most 20 are searched";
        return false;
    }
    fill_prices(c);
    fill_thresholds(c);
    return true;
}

bool setup(Ctx& c, const CostTable& t, const Layout& l, const std::vector<CountTarget>& counts, const Limits& lim,
           std::string& why) {
    c.t = &t;
    c.l = l;
    c.lim = lim;
    if (!repeats_agree(t.measured, &why)) return false;
    std::string lw;
    if (!layout_ok(l, &lw)) {
        why = "layout " + layout_name(l) + ": " + lw;
        return false;
    }
    c.live = live_plan(t, l);
    if (c.live == nullptr) {
        why = "no plan of today for layout " + layout_name(l) + " or the table's layout";
        return false;
    }
    if (counts.empty() || t.drafts.empty()) {
        why = counts.empty() ? "no chat counts to plan" : "the cost table has no draft options";
        return false;
    }
    for (const CountTarget& ct : counts) {
        if (!add_target(c, ct, why)) return false;
    }
    return setup_buckets(c, why);
}

void fill_bucket(Ctx& c, const Residuals& res, size_t p, size_t bi) {
    const uint32_t b = c.buckets[bi];
    const uint32_t top = std::min(b, c.max_rows);
    const Tile live_tile = tile_for(c.live->large_expert_tile_min_rows, b);
    for (const AttnPath a : {AttnPath::Tpc, AttnPath::Mme}) {
        if (a == AttnPath::Mme && !mme_ok(*c.t, b)) continue;
        for (const Tile s : {Tile::Small, Tile::Large}) {
            for (uint32_t r = 1u; r <= top; ++r) {
                bool m = false;
                const size_t i = cell(c, p, bi, a, s, r);
                c.ms[i] = step_cost(*c.t, c.l, res, b, r, a, s, live_tile, c.positions[p], m);
                c.meas[i] = m ? 1 : 0;
            }
        }
    }
}

void build_steps(Ctx& c) {
    const Residuals res = residuals_for(*c.t, c.l);
    const size_t n = c.positions.size() * c.buckets.size() * 4u * (c.max_rows + 1u);
    c.ms.assign(n, kInf);
    c.meas.assign(n, 0);
    for (size_t p = 0u; p < c.positions.size(); ++p) {
        for (size_t bi = 0u; bi < c.buckets.size(); ++bi) fill_bucket(c, res, p, bi);
    }
}

Pick make_pick(const Ctx& c, const Target& tg, size_t k, size_t bi, AttnPath a, Tile s, uint32_t launches,
               uint32_t rows) {
    Pick p;
    p.opt = k;
    p.launches = launches;
    p.rows = rows;
    p.bi = bi;
    p.attn = a;
    p.tile = s;
    const size_t i = cell(c, tg.pos, bi, a, s, rows);
    p.step = c.ms[i] * launches;
    p.measured = c.meas[i] != 0;
    const Opt& o = tg.opts[k];
    p.tps = std::isfinite(p.step) ? o.tokens * 1000.0 / (p.step + o.host) : -1.0;
    return p;
}

bool tile_allowed(const Ctx& c, uint32_t bucket, Tile s) {
    return !c.t->experts.large_tile.x.empty() || s == tile_for(c.live->large_expert_tile_min_rows, bucket);
}

Pick best_in_bucket(const Ctx& c, const Target& tg, size_t k, size_t bi, uint32_t launches, uint32_t rows) {
    Pick best;
    for (const AttnPath a : {AttnPath::Tpc, AttnPath::Mme}) {
        for (const Tile s : {Tile::Small, Tile::Large}) {
            if (!tile_allowed(c, c.buckets[bi], s)) continue;
            const Pick p = make_pick(c, tg, k, bi, a, s, launches, rows);
            if (p.tps > best.tps) best = p;
        }
    }
    return best;
}

// The best the engine allows for one option: every bucket as the largest kept one (its launch count), every
// bucket that holds a launch, both paths, the tiles the table prices.
Pick best_for_option(const Ctx& c, const Target& tg, size_t k) {
    const uint32_t r = tg.opts[k].rows;
    Pick best;
    for (size_t top = 0u; top < c.buckets.size(); ++top) {
        const uint32_t launches = ceil_div(r, c.buckets[top]);
        const uint32_t rows = ceil_div(r, launches);
        for (size_t bi = c.first_ge[rows]; bi <= top; ++bi) {
            const Pick p = best_in_bucket(c, tg, k, bi, launches, rows);
            if (p.tps > best.tps) best = p;
        }
    }
    return best;
}

Pick reference(const Ctx& c, const Target& tg) {
    Pick best;
    for (size_t k = 0u; k < tg.opts.size(); ++k) {
        const Pick p = best_for_option(c, tg, k);
        if (p.tps > best.tps) best = p;
    }
    return best;
}

Pick serve(const Ctx& c, const Target& tg, size_t k, const View& v, size_t top) {
    const uint32_t r = tg.opts[k].rows;
    const uint32_t launches = ceil_div(r, c.buckets[top]);
    const uint32_t rows = ceil_div(r, launches);
    const size_t from = c.first_ge[rows];
    const size_t bi = from + static_cast<size_t>(std::countr_zero(v.kept >> from));
    const uint32_t b = c.buckets[bi];
    return make_pick(c, tg, k, bi, path_for(*c.t, v.thr, b), tile_for(v.tthr, b), launches, rows);
}

// Today's option, or another one when it gains more than the draft margin and options are free.
Pick pick_for(const Ctx& c, const Target& tg, const View& v, size_t top, bool free) {
    const Pick today = serve(c, tg, 0u, v, top);
    if (!free) return today;
    Pick other;
    for (size_t k = 1u; k < tg.opts.size(); ++k) {
        const Pick p = serve(c, tg, k, v, top);
        if (p.tps > other.tps) other = p;
    }
    return other.tps > today.tps * (1.0 + c.lim.draft_margin) ? other : today;
}

double loss_of(double tps, double best) { return best > 0.0 ? std::clamp(1.0 - tps / best, 0.0, 1.0) : 0.0; }

template <class Visit>
double walk(const Ctx& c, const View& v, bool free, Visit&& visit) {
    const size_t top = top_of(v.kept);
    double sum = 0.0;
    double wsum = 0.0;
    for (size_t i = 0u; i < c.targets.size(); ++i) {
        const Pick p = pick_for(c, c.targets[i], v, top, free);
        const double w = c.targets[i].count->weight;
        sum += w * loss_of(p.tps, c.best[i].tps);
        wsum += w;
        visit(i, p);
    }
    return wsum > 0.0 ? sum / wsum : 0.0;
}

void score(const Ctx& c, Eval& e, bool free) {
    e.used = 0u;
    e.draft_changes = 0u;
    e.loss = walk(c, e.view, free, [&e](size_t, const Pick& p) {
        e.used |= 1ull << p.bi;
        e.draft_changes += p.opt != 0u ? 1u : 0u;
    });
}

uint32_t new_shapes(const Ctx& c, const View& v) {
    uint32_t n = 0u;
    for (uint64_t m = v.kept; m != 0u; m &= m - 1u) {
        const size_t i = static_cast<size_t>(std::countr_zero(m));
        const uint32_t b = c.buckets[i];
        const bool in_live = ((c.live_kept >> i) & 1u) != 0u;
        const bool same_path = path_for(*c.t, v.thr, b) == path_for(*c.t, c.live->attn_mme_min_rows, b);
        const bool same_tile = tile_for(v.tthr, b) == tile_for(c.live->large_expert_tile_min_rows, b);
        n += in_live && same_path && same_tile ? 0u : 1u;
    }
    return n;
}

uint64_t arena_of(const Ctx& c, uint64_t kept) {
    uint64_t sum = 0u;
    for (uint64_t m = kept; m != 0u; m &= m - 1u) sum += c.arena[static_cast<size_t>(std::countr_zero(m))];
    return sum;
}

double boot_of(const Ctx& c, uint64_t warm) {
    double sum = 0.0;
    for (uint64_t m = warm; m != 0u; m &= m - 1u) sum += c.warm[static_cast<size_t>(std::countr_zero(m))];
    return sum;
}

uint64_t warm_mask(const Ctx& c, uint64_t kept, uint64_t used) { return (used | (c.base & c.live_warm)) & kept; }

double cost_of(const Ctx& c, double loss, uint64_t arena, double boot_ms) {
    return loss + c.lim.loss_per_gib * static_cast<double>(arena) / 1073741824.0 +
           c.lim.loss_per_boot_s * boot_ms / 1000.0;
}

bool better(const Eval& a, const Eval& b) {
    if (!b.valid) return true;
    if (a.cost < b.cost - kTie) return true;
    if (a.cost > b.cost + kTie) return false;
    if (a.draft_changes != b.draft_changes) return a.draft_changes < b.draft_changes;
    if (a.arena != b.arena) return a.arena < b.arena;
    if (a.boot != b.boot) return a.boot < b.boot;
    return a.view.kept < b.view.kept;
}

void consider(const Ctx& c, const View& v, std::vector<Eval>& exact) {
    Eval e;
    e.view = v;
    e.new_shapes = new_shapes(c, v);
    if (e.new_shapes >= exact.size()) return;
    e.arena = arena_of(c, v.kept);
    if (c.lim.arena_bytes > 0u && e.arena > c.lim.arena_bytes) return;
    score(c, e, true);
    e.boot = boot_of(c, warm_mask(c, v.kept, e.used));
    if (c.lim.boot_ms > 0.0 && e.boot > c.lim.boot_ms + 1e-9) return;
    e.cost = cost_of(c, e.loss, e.arena, e.boot);
    e.valid = true;
    if (better(e, exact[e.new_shapes])) exact[e.new_shapes] = e;
}

// Thresholds that pick the same kept buckets are one plan: the smallest kept bucket they select stands for them.
uint32_t canonical(const Ctx& c, uint64_t kept, uint32_t thr, bool attention) {
    if (thr == 0u) return 0u;
    for (uint64_t m = kept; m != 0u; m &= m - 1u) {
        const uint32_t b = c.buckets[static_cast<size_t>(std::countr_zero(m))];
        if (b >= thr && (!attention || mme_ok(*c.t, b))) return b;
    }
    return 0u;
}

void try_tiles(const Ctx& c, uint64_t kept, uint32_t thr, std::vector<Eval>& exact) {
    std::vector<uint32_t> seen;
    for (uint32_t tt : c.tile_list) {
        const uint32_t ct = canonical(c, kept, tt, false);
        if (std::find(seen.begin(), seen.end(), ct) != seen.end()) continue;
        seen.push_back(ct);
        consider(c, View{kept, thr, ct}, exact);
    }
}

void try_thresholds(const Ctx& c, uint64_t kept, std::vector<Eval>& exact) {
    std::vector<uint32_t> seen;
    for (uint32_t thr : c.thr_list) {
        const uint32_t ct = canonical(c, kept, thr, true);
        if (std::find(seen.begin(), seen.end(), ct) != seen.end()) continue;
        seen.push_back(ct);
        try_tiles(c, kept, ct, exact);
    }
}

std::vector<Eval> search(const Ctx& c) {
    std::vector<Eval> exact(c.lim.max_new_shapes + 1u);
    std::vector<size_t> idx;
    for (uint64_t m = c.cand; m != 0u; m &= m - 1u) idx.push_back(static_cast<size_t>(std::countr_zero(m)));
    const uint64_t subsets = 1ull << idx.size();
    for (uint64_t s = 0u; s < subsets; ++s) {
        uint64_t kept = c.base;
        for (size_t j = 0u; j < idx.size(); ++j) kept |= ((s >> j) & 1u) << idx[j];
        if (kept != 0u) try_thresholds(c, kept, exact);
    }
    return exact;
}

const char* attn_name(AttnPath a) { return a == AttnPath::Mme ? "MME" : "TPC"; }

const char* tile_name(Tile s) { return s == Tile::Large ? "large" : "small"; }

std::string hole_why(const Ctx& c, const Target& tg, const Pick& p, const Pick& q) {
    const DraftOption& pd = c.t->drafts[tg.opts[p.opt].draft];
    const DraftOption& qd = c.t->drafts[tg.opts[q.opt].draft];
    std::vector<std::string> parts;
    if (pd.rows_per_chat != qd.rows_per_chat) {
        parts.push_back("rows a chat " + std::to_string(pd.rows_per_chat) + " (best " +
                        std::to_string(qd.rows_per_chat) + ")");
    } else if (p.opt != q.opt) {
        parts.push_back("draft option " + pd.name + " (best " + qd.name + ")");
    }
    if (p.launches != q.launches) {
        parts.push_back(std::to_string(p.launches) + " launches (best " + std::to_string(q.launches) + ")");
    }
    if (p.bi != q.bi) {
        parts.push_back("bucket " + std::to_string(c.buckets[p.bi]) + " for " + std::to_string(p.rows) +
                        " rows (best " + std::to_string(c.buckets[q.bi]) + ")");
    }
    if (p.attn != q.attn) {
        parts.push_back(std::string("attention on ") + attn_name(p.attn) + " (best " + attn_name(q.attn) + ")");
    }
    if (p.tile != q.tile) {
        parts.push_back(std::string(tile_name(p.tile)) + " expert tile (best " + tile_name(q.tile) + ")");
    }
    std::string out;
    for (const std::string& s : parts) out += (out.empty() ? "" : "; ") + s;
    return out.empty() ? "slower step than the best" : out;
}

CountResult count_result(const Ctx& c, size_t i, const Pick& p) {
    const Target& tg = c.targets[i];
    const Opt& o = tg.opts[p.opt];
    CountResult r;
    r.chats = tg.count->chats;
    r.positions = tg.count->positions;
    r.rows = o.rows;
    r.bucket = c.buckets[p.bi];
    r.launches = p.launches;
    r.attn = p.attn;
    r.tile = p.tile;
    r.option = c.t->drafts[o.draft].name;
    r.step_ms = p.step;
    r.host_ms = o.host;
    r.tok_s_chat = p.tps;
    r.best_tok_s_chat = c.best[i].tps;
    r.loss = loss_of(p.tps, c.best[i].tps);
    r.measured = p.measured;
    return r;
}

std::vector<uint32_t> buckets_of(const Ctx& c, uint64_t mask) {
    std::vector<uint32_t> out;
    for (uint64_t m = mask; m != 0u; m &= m - 1u) out.push_back(c.buckets[static_cast<size_t>(std::countr_zero(m))]);
    return out;
}

ShapePlan plan_of(const Ctx& c, const View& v, uint64_t warm) {
    ShapePlan p;
    p.buckets = buckets_of(c, v.kept);
    p.warm = buckets_of(c, warm);
    p.attn_mme_min_rows = v.thr;
    p.large_expert_tile_min_rows = v.tthr;
    fill_attn(*c.t, p);
    return p;
}

// Each searched bucket of the plan against its price: the loss without it (same thresholds), its arena, its warm
// build when the plan builds it at boot, and the counts whose steps run in it (`picks`: bucket index a target).
std::vector<BucketValue> values_of(const Ctx& c, const View& v, bool free, double loss, uint64_t warm,
                                   const std::vector<size_t>& picks) {
    std::vector<BucketValue> out;
    for (uint64_t m = v.kept & c.cand; m != 0u; m &= m - 1u) {
        const size_t i = static_cast<size_t>(std::countr_zero(m));
        BucketValue bv;
        bv.bucket = c.buckets[i];
        bv.attn = path_for(*c.t, v.thr, bv.bucket);
        bv.arena_bytes = c.arena[i];
        bv.warm_ms = ((warm >> i) & 1u) != 0u ? c.warm[i] : 0.0;
        for (size_t k = 0u; k < picks.size(); ++k) {
            if (picks[k] == i) bv.serves.push_back(c.targets[k].count->chats);
        }
        Eval without;
        without.view = View{v.kept & ~(1ull << i), v.thr, v.tthr};
        if (without.view.kept != 0u) score(c, without, free);
        bv.loss_saved = (without.view.kept != 0u ? without.loss : 1.0) - loss;
        out.push_back(std::move(bv));
    }
    return out;
}

// The full account of one plan. `warm_given` is today's warm set for today's plan; otherwise the plan builds at
// boot the buckets its counts use plus today's warm buckets it keeps unsearched.
PlanChoice choice_of(const Ctx& c, const View& v, bool free, const uint64_t* warm_given) {
    Eval e;
    e.view = v;
    score(c, e, free);
    PlanChoice out;
    std::vector<size_t> picks;
    walk(c, v, free, [&c, &out, &picks](size_t i, const Pick& p) {
        picks.push_back(p.bi);
        out.counts.push_back(count_result(c, i, p));
        if (out.counts.back().loss <= c.lim.hole_loss) return;
        const Target& tg = c.targets[i];
        out.holes.push_back(Hole{tg.count->chats, tg.count->positions, out.counts.back().loss,
                                 hole_why(c, tg, p, c.best[i])});
    });
    const uint64_t warm = warm_given != nullptr ? *warm_given : warm_mask(c, v.kept, e.used);
    out.plan = plan_of(c, v, warm);
    out.loss = e.loss;
    out.draft_changes = e.draft_changes;
    out.new_shapes = new_shapes(c, v);
    out.arena_bytes = arena_of(c, v.kept);
    out.boot_ms = boot_of(c, warm);
    out.cost = cost_of(c, out.loss, out.arena_bytes, out.boot_ms);
    out.values = values_of(c, v, free, e.loss, warm, picks);
    return out;
}

PlanChoice live_choice(const Ctx& c) {
    const View v{c.live_kept, c.live->attn_mme_min_rows, c.live->large_expert_tile_min_rows};
    PlanChoice out = choice_of(c, v, false, &c.live_warm);
    out.plan = *c.live;
    return out;
}

std::vector<PlanChoice> best_list(const Ctx& c, const std::vector<Eval>& exact) {
    std::vector<PlanChoice> out;
    double last = kInf;
    for (const Eval& e : exact) {
        if (!e.valid || e.cost >= last - kTie) continue;
        out.push_back(choice_of(c, e.view, true, nullptr));
        last = e.cost;
    }
    return out;
}

std::string limits_refusal(const Ctx& c, const PlanChoice& live) {
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "no plan fits the limits (arena %.1f MiB, boot %.0f ms, %u new shapes); today's plan needs "
                  "%.1f MiB and %.0f ms",
                  c.lim.arena_bytes / 1048576.0, c.lim.boot_ms, c.lim.max_new_shapes,
                  live.arena_bytes / 1048576.0, live.boot_ms);
    return buf;
}

std::string join_u32(const std::vector<uint32_t>& v) {
    std::string out;
    for (uint32_t x : v) out += (out.empty() ? "" : ",") + std::to_string(x);
    return out.empty() ? "-" : out;
}

std::string join_attn(const std::vector<AttnPath>& v) {
    std::string out;
    for (AttnPath a : v) out += (out.empty() ? "" : ",") + std::string(attn_name(a));
    return out.empty() ? "-" : out;
}

std::string format_values(const std::vector<BucketValue>& values) {
    std::string out;
    char buf[200];
    for (const BucketValue& v : values) {
        std::snprintf(buf, sizeof buf, "  value bucket=%u attn=%s loss_saved=%.4f arena_mib=%.1f warm_ms=%.0f serves=",
                      v.bucket, attn_name(v.attn), v.loss_saved, v.arena_bytes / 1048576.0, v.warm_ms);
        out += buf + join_u32(v.serves) + "\n";
    }
    return out;
}

}  // namespace

PlanResult plan_shapes(const CostTable& t, const Layout& l, const std::vector<CountTarget>& counts,
                       const Limits& lim) {
    PlanResult out;
    Ctx c;
    if (!setup(c, t, l, counts, lim, out.refusal)) return out;
    build_steps(c);
    for (const Target& tg : c.targets) c.best.push_back(reference(c, tg));
    out.live = live_choice(c);
    out.best = best_list(c, search(c));
    if (out.best.empty()) out.refusal = limits_refusal(c, out.live);
    return out;
}

std::string format_choice(const PlanChoice& c) {
    char buf[320];
    size_t measured = 0u;
    for (const CountResult& r : c.counts) measured += r.measured ? 1u : 0u;
    std::snprintf(buf, sizeof buf,
                  " attn_mme_min_rows=%u large_expert_tile_min_rows=%u new_shapes=%u draft_changes=%u "
                  "arena_mib=%.1f boot_ms=%.0f measured=%zu/%zu loss=%.3f cost=%.3f\n",
                  c.plan.attn_mme_min_rows, c.plan.large_expert_tile_min_rows, c.new_shapes, c.draft_changes,
                  c.arena_bytes / 1048576.0, c.boot_ms, measured, c.counts.size(), c.loss, c.cost);
    std::string out = "plan buckets=" + join_u32(c.plan.buckets) + " attn=" + join_attn(c.plan.attn) +
                      " warm=" + join_u32(c.plan.warm) + buf;
    for (const CountResult& r : c.counts) {
        std::snprintf(buf, sizeof buf,
                      "  chats=%u pos=%u rows=%u bucket=%u x%u attn=%s tile=%s option=%s step=%.2f%c host=%.2f "
                      "tok_s=%.1f best=%.1f loss=%.3f\n",
                      r.chats, r.positions, r.rows, r.bucket, r.launches, attn_name(r.attn), tile_name(r.tile),
                      r.option.c_str(), r.step_ms, r.measured ? 'M' : 'E', r.host_ms, r.tok_s_chat,
                      r.best_tok_s_chat, r.loss);
        out += buf;
    }
    out += format_values(c.values);
    for (const Hole& h : c.holes) {
        std::snprintf(buf, sizeof buf, "  hole chats=%u pos=%u loss=%.3f: ", h.chats, h.positions, h.loss);
        out += buf + h.why + "\n";
    }
    return out;
}

}  // namespace banz::shapes
