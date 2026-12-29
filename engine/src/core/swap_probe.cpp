// Swap probe: see banz/core/swap_probe.hpp.
#include "banz/core/swap_probe.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <utility>

namespace banz::core {

namespace {

using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
using Sets  = std::vector<std::vector<SwapItem>>;

// One set of the round in one form: items as run, the all pairs plan (the swap form and the model), the phased
// steps, the card addresses and the host model of every rank's dst and out.
struct SetRun {
    std::vector<SwapItem>           items;
    SwapPlan                        plan;
    std::vector<PhasedItem>         phased;
    SwapAddrs                       at;
    std::vector<std::vector<Bytes>> want_dst, want_out;  // [item][rank]
};

struct RoundRun {
    std::vector<SetRun>                set;
    std::vector<std::vector<uint32_t>> by_layer;  // set indices a layer
    uint64_t                           bytes_out = 0u;
};

struct Failure {
    std::atomic<bool> failed{false}, timed_out{false};
    std::mutex        mu;
    std::string       err;
    void              note(uint32_t rank, const std::string& e) {
        std::lock_guard<std::mutex> l(mu);
        if (failed.exchange(true)) return;
        timed_out = e.find("time") != std::string::npos || e.find("Time") != std::string::npos;
        err       = "rank " + std::to_string(rank) + ": " + e;
    }
};

bool refuse(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

uint64_t stride_of(const SwapItem& it) { return it.stride == 0u ? it.bytes : it.stride; }

uint32_t layer_kind(const SwapRound& round, uint32_t l) {
    if (l + 1u == round.layers && !round.last_layer.empty()) return 2u;
    const bool src = std::find(round.src_layers.begin(), round.src_layers.end(), l) != round.src_layers.end();
    return src && !round.src_layer.empty() ? 1u : 0u;
}

// Rank r's input of item i of set s: finite BF16 values, different for every set, item and rank.
Bytes input_bytes(uint32_t s, uint32_t i, uint32_t r, uint64_t bytes) {
    std::vector<uint16_t> v;
    fill_exchange_input(r + 8u * ((s * 7u + i) % 5u), static_cast<size_t>((bytes + 1u) / 2u), v);
    Bytes out(bytes);
    std::memcpy(out.data(), v.data(), bytes);
    return out;
}

void own_block(const SwapItem& it, uint32_t rank, const Bytes& src, Bytes& dst) {
    if (it.form == SwapForm::kGather) std::memcpy(dst.data() + rank * stride_of(it), src.data(), it.bytes);
}

uint64_t addr(const Bytes& b) { return reinterpret_cast<uint64_t>(b.data()); }

void host_sum(const DeterministicReduceDesc& d) {
    const uint16_t* ptrs[ge::kMaxWorldSize]{};
    for (uint32_t s = 0u; s < d.world_size; ++s) ptrs[s] = reinterpret_cast<const uint16_t*>(d.slot_hbm_vas[s]);
    deterministic_reduce_bf16_canonical(ptrs, d.world_size, d.numel, reinterpret_cast<uint16_t*>(d.dst_hbm_va),
                                        nullptr);
}

// The host model of a set: zero dst and out with the own gather block in place, the plan's copies, every sum.
void build_model(SetRun& s, uint32_t world, const std::vector<std::vector<Bytes>>& src) {
    const size_t                    n = s.items.size();
    std::vector<std::vector<Bytes>> dst(n), out(n);
    SwapAddrs                       host;
    host.src.assign(n, {});
    host.dst.assign(n, {});
    host.out.assign(n, {});
    for (size_t i = 0u; i < n; ++i) {
        const SwapItemBytes b = swap_item_bytes(s.items[i], world);
        dst[i].assign(world, Bytes(b.dst, 0u));
        out[i].assign(world, Bytes(b.out, 0u));
        for (uint32_t r = 0u; r < world; ++r) {
            own_block(s.items[i], r, src[i][r], dst[i][r]);
            host.src[i][r] = addr(src[i][r]);
            host.dst[i][r] = addr(dst[i][r]);
            host.out[i][r] = addr(out[i][r]);
        }
    }
    apply_swap_on_host(s.plan, host);
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t r = 0u; r < world && s.items[i].form == SwapForm::kSum; ++r) host_sum(swap_sum_desc(s.plan, i, host, r));
    }
    s.want_dst = std::move(dst);
    s.want_out = std::move(out);
}

// Allocates and fills rank r's buffers of a set: src with its input, dst and out zero, the own gather block in place.
bool stage_rank(const SwapCase& c, SetRun& s, uint32_t world, uint32_t r, const std::vector<std::vector<Bytes>>& src,
                std::string* err) {
    for (size_t i = 0u; i < s.items.size(); ++i) {
        const SwapItemBytes b = swap_item_bytes(s.items[i], world);
        Bytes               dst(b.dst, 0u);
        own_block(s.items[i], r, src[i][r], dst);
        uint64_t& sv = s.at.src[i][r];
        uint64_t& dv = s.at.dst[i][r];
        uint64_t& ov = s.at.out[i][r];
        sv           = c.alloc(r, b.src, err);
        dv           = sv == 0u ? 0u : c.alloc(r, b.dst, err);
        ov           = (dv == 0u || b.out == 0u) ? 0u : c.alloc(r, b.out, err);
        if (sv == 0u || dv == 0u || (b.out != 0u && ov == 0u)) return false;
        if (!c.mem->put(r, sv, src[i][r].data(), b.src, err) || !c.mem->put(r, dv, dst.data(), b.dst, err)) return false;
        if (b.out != 0u && !c.mem->put(r, ov, Bytes(b.out, 0u).data(), b.out, err)) return false;
    }
    return true;
}

bool stage_set(const SwapCase& c, SetRun& s, uint32_t si, std::string* err) {
    const uint32_t                  world = c.coll->world_size();
    const size_t                    n     = s.items.size();
    std::vector<std::vector<Bytes>> src(n);
    for (uint32_t i = 0u; i < n; ++i) {
        const uint64_t bytes = swap_item_bytes(s.items[i], world).src;
        for (uint32_t r = 0u; r < world; ++r) src[i].push_back(input_bytes(si, i, r, bytes));
    }
    s.at.src.assign(n, {});
    s.at.dst.assign(n, {});
    s.at.out.assign(n, {});
    for (uint32_t r = 0u; r < world; ++r) {
        if (!stage_rank(c, s, world, r, src, err)) return false;
    }
    build_model(s, world, src);
    return true;
}

bool add_set(const SwapCase& c, const std::vector<SwapItem>& items, bool phased, RoundRun& rr, std::string* err) {
    const uint32_t world = c.coll->world_size(), links = c.coll->active_links_per_peer();
    SetRun         s{};
    for (const SwapItem& it : items) s.items.push_back(phased ? phased_item(it) : it);
    if (!plan_swap(s.items, world, links, c.cut, swap_all_pairs(world), s.plan, err)) return false;
    s.phased.resize(phased ? s.items.size() : 0u);
    for (size_t i = 0u; i < s.phased.size(); ++i) {
        if (!plan_phased_item(s.items[i], world, links, c.chunk_bytes, s.phased[i], err)) return false;
    }
    rr.set.push_back(std::move(s));
    return true;
}

bool build_round(const SwapCase& c, const SwapRound& round, bool phased, RoundRun& rr, std::string* err) {
    const Sets* lists[3] = {&round.layer, &round.src_layer, &round.last_layer};
    uint32_t    first[3] = {0u, 0u, 0u};
    for (uint32_t k = 0u; k < 3u; ++k) {
        first[k] = static_cast<uint32_t>(rr.set.size());
        for (const auto& items : *lists[k]) {
            if (!add_set(c, items, phased, rr, err)) return false;
        }
    }
    for (uint32_t l = 0u; l < round.layers; ++l) {
        const uint32_t        k = layer_kind(round, l);
        std::vector<uint32_t> idx;
        for (uint32_t j = 0u; j < lists[k]->size(); ++j) idx.push_back(first[k] + j);
        for (const uint32_t j : idx) rr.bytes_out += rr.set[j].plan.bytes_out[0];
        rr.by_layer.push_back(std::move(idx));
    }
    for (uint32_t s = 0u; s < rr.set.size(); ++s) {
        if (!stage_set(c, rr.set[s], s, err)) return false;
    }
    return true;
}

SwapAddrs item_at(const SwapAddrs& at, uint32_t i, uint64_t off) {
    SwapAddrs a;
    a.src.assign(1u, at.src[i]);
    a.dst.assign(1u, at.dst[i]);
    a.out.assign(1u, at.out[i]);
    for (uint32_t r = 0u; r < kSwapMaxWorld; ++r) {
        if (a.src[0][r] != 0u) a.src[0][r] += off;
        if (a.dst[0][r] != 0u) a.dst[0][r] += off;
        if (a.out[0][r] != 0u) a.out[0][r] += off;
    }
    return a;
}

bool gate_in_time(SwapGate& gate, double timeout_ms, std::string* err) {
    return gate.pass(timeout_ms) || refuse(err, "a rank missed a gate in time");
}

// One rank's phased run of item i of a set: lead gates, then every step (post, wait, sum, gate).
bool run_phased_item(const SwapCase& c, SetRun& s, uint32_t i, SwapRunner& run, SwapGate& gate, uint32_t rank,
                     uint8_t& seq, std::string* err) {
    const PhasedItem& t  = s.phased[i];
    bool              ok = true;
    for (uint32_t g = 0u; ok && g < t.lead_gates; ++g) ok = gate_in_time(gate, c.timeout_ms, err);
    for (size_t k = 0u; ok && k < t.steps.size(); ++k) {
        const PhasedStep& st = t.steps[k];
        const SwapAddrs   a  = item_at(s.at, i, st.off);
        ok = run.post(rank, st.plan, a, seq, err) && run.wait(rank, st.plan, seq, c.timeout_ms, err);
        ++seq;
        if (ok && st.sum_after) ok = c.reduce(swap_sum_desc(st.plan, 0u, a, rank), err);
        if (ok && st.gate_after) ok = gate_in_time(gate, c.timeout_ms, err);
    }
    if (!ok) gate.abort();
    return ok;
}

bool run_set(const SwapCase& c, SetRun& s, SwapRunner& run, SwapGate& gate, uint32_t rank, bool phased, uint8_t& seq,
             std::string* err) {
    if (!phased) return run_swap_set(run, gate, rank, s.plan, s.at, seq++, c.timeout_ms, c.reduce, {}, err);
    for (uint32_t i = 0u; i < s.phased.size(); ++i) {
        if (!run_phased_item(c, s, i, run, gate, rank, seq, err)) return false;
    }
    return true;
}

bool run_rank_round(const SwapCase& c, RoundRun& rr, SwapRunner& run, SwapGate& gate, uint32_t rank, bool phased,
                    uint8_t& seq, std::string* err) {
    for (const std::vector<uint32_t>& sets : rr.by_layer) {
        for (const uint32_t si : sets) {
            if (!run_set(c, rr.set[si], run, gate, rank, phased, seq, err)) return false;
        }
    }
    return gate_in_time(gate, c.timeout_ms, err);
}

struct Stamps {
    std::vector<Clock::time_point> t0, t1;
};

void rank_job(const SwapCase& c, RoundRun& rr, SwapRunner& run, SwapGate& gate, uint32_t rank, bool phased,
              Stamps& st, Failure& f) {
    const uint32_t world = c.coll->world_size();
    uint8_t        seq   = 0u;
    for (uint32_t it = 0u; it < c.iters; ++it) {
        std::string e;
        bool        ok              = gate_in_time(gate, c.timeout_ms, &e);
        st.t0[it * world + rank]    = Clock::now();
        ok                          = ok && run_rank_round(c, rr, run, gate, rank, phased, seq, &e);
        st.t1[it * world + rank]    = Clock::now();
        if (ok) continue;
        f.note(rank, e);
        gate.abort();
        return;
    }
}

bool time_rounds(const SwapCase& c, RoundRun& rr, SwapRunner& run, bool phased, std::vector<double>& us,
                 SwapRoundOutcome& o) {
    const uint32_t world = c.coll->world_size();
    SwapGate       gate(world);
    Failure        f;
    Stamps         st;
    st.t0.resize(size_t(c.iters) * world);
    st.t1.resize(size_t(c.iters) * world);
    c.workers->all([&](uint32_t r) { rank_job(c, rr, run, gate, r, phased, st, f); });
    o.timed_out = f.timed_out.load();
    o.err       = f.err;
    if (f.failed.load()) return false;
    for (uint32_t it = 0u; it < c.iters; ++it) {
        const auto first = *std::min_element(st.t0.begin() + it * world, st.t0.begin() + (it + 1u) * world);
        const auto last  = *std::max_element(st.t1.begin() + it * world, st.t1.begin() + (it + 1u) * world);
        us.push_back(std::chrono::duration<double, std::micro>(last - first).count());
    }
    return true;
}

bool same(const SwapCase& c, uint32_t rank, uint64_t va, const Bytes& want, SwapRoundOutcome& o) {
    if (want.empty()) return true;
    Bytes got(want.size());
    if (!c.mem->get(rank, va, got.data(), got.size(), &o.err)) return false;
    const auto mm = std::mismatch(got.begin(), got.end(), want.begin());
    if (mm.first == got.end()) return true;
    o.bad_byte = mm.first - got.begin();
    return false;
}

bool compare_set(const SwapCase& c, const SetRun& s, int32_t si, SwapRoundOutcome& o) {
    const uint32_t world = c.coll->world_size();
    for (uint32_t i = 0u; i < s.items.size() * world; ++i) {
        const uint32_t it = i / world, r = i % world;
        if (same(c, r, s.at.dst[it][r], s.want_dst[it][r], o) && same(c, r, s.at.out[it][r], s.want_out[it][r], o)) continue;
        o.bad_set  = si;
        o.bad_item = static_cast<int32_t>(it);
        o.bad_rank = static_cast<int32_t>(r);
        return false;
    }
    return true;
}

bool case_ok(const SwapCase& c, const SwapRound& round, std::string* err) {
    const bool ok = c.coll != nullptr && c.mem != nullptr && c.workers != nullptr && c.alloc && c.reduce &&
                    c.workers->size() == c.coll->world_size() && c.iters >= 1u && c.timeout_ms > 0.0 &&
                    round.layers >= 1u && !round.layer.empty();
    return ok || refuse(err, "swap probe: bad case (collective, memory, workers one a rank, alloc, reduce, iterations, "
                             "time limit, at least one layer of sets)");
}

}  // namespace

const std::vector<std::vector<SwapItem>>& swap_round_sets(const SwapRound& round, uint32_t l) {
    const uint32_t k = layer_kind(round, l);
    return k == 2u ? round.last_layer : (k == 1u ? round.src_layer : round.layer);
}

SwapItem phased_item(const SwapItem& it) {
    SwapItem out = it;
    if (it.form == SwapForm::kSeam) {
        out.form  = SwapForm::kGather;
        out.reach = 1u;
    }
    return out;
}

namespace {

bool plan_phased_bcast(const SwapItem& it, uint32_t world, uint32_t links, PhasedItem& out, std::string* err) {
    out.lead_gates = 1u;
    for (uint32_t k = 1u; k < world; ++k) {
        PhasedStep st{};
        st.gate_after = k + 1u == world;
        const uint64_t pair = swap_pair_bit(it.root, (it.root + k) % world);
        if (!plan_swap({it}, world, links, kSwapPhasedCut, pair, st.plan, err)) return false;
        out.steps.push_back(std::move(st));
    }
    return true;
}

bool plan_phased_sum(const SwapItem& it, uint32_t world, uint32_t links, uint32_t chunk_bytes, PhasedItem& out,
                     std::string* err) {
    const uint32_t cut = (chunk_bytes < 2u || chunk_bytes >= it.bytes) ? it.bytes : (chunk_bytes & ~1u);
    for (uint64_t off = 0u; off < it.bytes; off += cut) {
        SwapItem part = it;
        part.bytes    = static_cast<uint32_t>(std::min<uint64_t>(cut, it.bytes - off));
        part.stride   = static_cast<uint32_t>(stride_of(it));
        for (const uint64_t mask : swap_phases(world)) {
            PhasedStep st{};
            st.off = off;
            if (!plan_swap({part}, world, links, kSwapPhasedCut, mask, st.plan, err)) return false;
            out.steps.push_back(std::move(st));
        }
        PhasedStep sum{};
        sum.off       = off;
        sum.sum_after = true;
        if (!plan_swap({part}, world, links, kSwapPhasedCut, 0u, sum.plan, err)) return false;
        out.steps.push_back(std::move(sum));
    }
    return true;
}

}  // namespace

bool plan_phased_item(const SwapItem& it, uint32_t world, uint32_t links, uint32_t chunk_bytes, PhasedItem& out,
                      std::string* err) {
    out = PhasedItem{};
    if (it.form == SwapForm::kBcast) return plan_phased_bcast(it, world, links, out, err);
    if (it.form == SwapForm::kSum) return plan_phased_sum(it, world, links, chunk_bytes, out, err);
    out.lead_gates = 2u;
    for (const uint64_t mask : swap_phases(world)) {
        PhasedStep st{};
        if (!plan_swap({it}, world, links, kSwapPhasedCut, mask, st.plan, err)) return false;
        out.steps.push_back(std::move(st));
    }
    return !out.steps.empty() || refuse(err, "phased: no phases for a group of " + std::to_string(world));
}

SwapRoundOutcome run_swap_round(const SwapCase& c, const SwapRound& round, bool phased) {
    SwapRoundOutcome o{};
    RoundRun         rr{};
    SwapRunner       run{};
    if (!case_ok(c, round, &o.err) || !run.bind(*c.coll, &o.err) || !build_round(c, round, phased, rr, &o.err)) return o;
    o.bytes_out = rr.bytes_out;
    std::vector<double> us;
    if (!time_rounds(c, rr, run, phased, us, o)) return o;
    o.called = true;
    o.times  = summarize_times(us);
    o.equal  = true;
    for (uint32_t s = 0u; o.equal && s < rr.set.size(); ++s) o.equal = compare_set(c, rr.set[s], static_cast<int32_t>(s), o);
    return o;
}

}  // namespace banz::core
