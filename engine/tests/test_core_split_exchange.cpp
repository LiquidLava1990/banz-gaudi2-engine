// CTest test_core_split_exchange: the rows split collectives on the core swap set (banz/core/split_exchange.hpp), on
// the CPU synthetic mesh of 2, 4 and 8 rank threads. Each call against its host model: gathers land every rank's
// block in rank order (the own block by copy), a sum scatter gives each rank the rank order sum of its part (the same
// canonical sum the phased form runs), a broadcast lands the root's bytes everywhere; a round of 21 layers of the
// row split's calls with addresses that change call to call; zero byte calls run no set; a lost write fails every
// rank within the limit and a reset brings the next call back; one rank's refusal fails every rank and a reset puts
// them on one set count again; an abort from outside wakes every waiting rank.
#include "banz/core/split_exchange.hpp"
#include "synthetic_mesh.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace core = banz::core;
using synth::bf16_pattern;
using synth::Bytes;
using synth::host_copy;
using synth::host_reduce;
using synth::on_ranks;
using synth::pattern;
using synth::va;
using synth::Wire;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
}

std::unique_ptr<synth::Mesh> make_mesh(uint32_t ways, Wire wire) {
    std::string err;
    auto        m = synth::make_mesh(ways, wire, &err);
    check(m != nullptr, "synthetic mesh of " + std::to_string(ways) + ": " + err);
    return m;
}

// The host model of a sum scatter: part p of every rank's `src`, summed in rank order.
Bytes model_sum(std::vector<Bytes>& src, uint32_t p, size_t part) {
    std::array<uint64_t, ge::kMaxWorldSize> slots{};
    for (size_t s = 0u; s < src.size(); ++s) slots[s] = va(src[s]) + p * part;
    Bytes want(part);
    synth::rank_order_sum(slots.data(), static_cast<uint32_t>(src.size()), part / 2u, va(want));
    return want;
}

void check_gather(uint32_t w) {
    auto m = make_mesh(w, Wire::kClean);
    if (!m) return;
    core::SplitExchange x(w, 2000.0);
    std::string         err;
    check(x.bind(m->coll, &err), "bind at " + std::to_string(w) + " " + err);
    const std::vector<uint64_t> sizes = {64u * 5120u, 64u * 4u, 64u * 24u, 64u * 24u};  // rows, scales, ids, weights
    std::vector<std::vector<Bytes>> src(w), dst(w);
    for (uint32_t r = 0u; r < w; ++r) {
        for (size_t i = 0u; i < sizes.size(); ++i) {
            src[r].push_back(pattern(sizes[i], r * 16u + uint32_t(i)));
            dst[r].push_back(Bytes(sizes[i] * w, 0xEEu));
        }
    }
    const bool ok = on_ranks(w, [&](uint32_t r, std::string* e) {
        std::vector<core::SplitGather> parts;
        for (size_t i = 0u; i < sizes.size(); ++i) parts.push_back({va(src[r][i]), va(dst[r][i]), sizes[i]});
        return x.gather(r, parts, host_copy, e);
    });
    bool same = ok;
    for (uint32_t r = 0u; same && r < w; ++r) {
        for (size_t i = 0u; same && i < sizes.size(); ++i) {
            for (uint32_t s = 0u; same && s < w; ++s) {
                same = std::memcmp(dst[r][i].data() + s * sizes[i], src[s][i].data(), sizes[i]) == 0;
            }
        }
    }
    check(same, "four gathers in one set land every block at " + std::to_string(w));
    check(x.counts(0).sets == 1u && x.counts(0).copies == sizes.size(), "one set, own blocks copied at " + std::to_string(w));
}

void check_sum(uint32_t w) {
    auto m = make_mesh(w, Wire::kClean);
    if (!m) return;
    core::SplitExchange x(w, 2000.0);
    std::string         err;
    check(x.bind(m->coll, &err), "bind sum " + err);
    const size_t       elems = 64u * 320u, part = elems * 2u;
    std::vector<Bytes> src(w), rx(w), out(w), want(w);
    for (uint32_t r = 0u; r < w; ++r) {
        src[r] = bf16_pattern(elems * w, 100u + r);
        rx[r]  = Bytes(part * w, 0xEEu);
        out[r] = Bytes(part, 0x11u);
    }
    for (uint32_t p = 0u; p < w; ++p) want[p] = model_sum(src, p, part);
    const bool ok = on_ranks(w, [&](uint32_t r, std::string* e) {
        return x.sum_scatter(r, va(src[r]), va(rx[r]), va(out[r]), part, host_reduce, e);
    });
    bool same = ok;
    for (uint32_t p = 0u; same && p < w; ++p) same = out[p] == want[p];
    check(same, "sum scatter equals the rank order sum at " + std::to_string(w));
}

void check_bcast(uint32_t w) {
    auto m = make_mesh(w, Wire::kClean);
    if (!m) return;
    core::SplitExchange x(w, 2000.0);
    std::string         err;
    check(x.bind(m->coll, &err), "bind bcast " + err);
    for (const uint32_t root : {0u, w - 1u}) {
        std::vector<Bytes> buf(w), other(w);
        for (uint32_t r = 0u; r < w; ++r) {
            buf[r]   = r == root ? pattern(8192u, 7u + root) : Bytes(8192u, 0xEEu);
            other[r] = Bytes(8192u, 0x22u);
        }
        const Bytes want = buf[root];
        const bool  in_place = on_ranks(w, [&](uint32_t r, std::string* e) {
            return x.bcast(r, root, va(buf[r]), va(buf[r]), 8192u, host_copy, e);
        });
        x.reset();  // nothing failed: a reset changes nothing
        const bool out_place = on_ranks(w, [&](uint32_t r, std::string* e) {
            return x.bcast(r, root, va(buf[r]), va(other[r]), 8192u, host_copy, e);
        });
        bool same = in_place && out_place;
        for (uint32_t r = 0u; same && r < w; ++r) same = buf[r] == want && other[r] == want;
        check(same, "broadcast from root " + std::to_string(root) + " at " + std::to_string(w));
    }
}

// The calls of a 21 layer round of the row split (seam style gathers, key gathers and two broadcasts on source layers,
// four row gathers, one sum a layer), the buffers swapped every other layer so addresses change call to call.
void check_round(uint32_t w) {
    auto m = make_mesh(w, Wire::kClean);
    if (!m) return;
    core::SplitExchange x(w, 2000.0);
    std::string         err;
    check(x.bind(m->coll, &err), "bind round " + err);
    const uint32_t rows = 64u;
    struct RankBufs {
        std::array<Bytes, 2> win_src, win_dst, rows_src, rows_dst, sum_src, sum_rx, sum_out, state;
    };
    std::vector<RankBufs> b(w);
    for (uint32_t r = 0u; r < w; ++r) {
        for (int k = 0; k < 2; ++k) {
            b[r].win_src[k]  = pattern(rows * 1024u, r * 4u + k);
            b[r].win_dst[k]  = Bytes(rows * 1024u * w);
            b[r].rows_src[k] = pattern(rows * 5120u, 50u + r * 4u + k);
            b[r].rows_dst[k] = Bytes(rows * 5120u * w);
            b[r].sum_src[k]  = bf16_pattern(rows * 512u * w, 90u + r * 4u + k);
            b[r].sum_rx[k]   = Bytes(rows * 1024u * w);
            b[r].sum_out[k]  = Bytes(rows * 1024u);
            b[r].state[k]    = r == w - 1u ? pattern(4096u, 77u + k) : Bytes(4096u);
        }
    }
    const bool ok = on_ranks(w, [&](uint32_t r, std::string* e) {
        bool good = true;
        for (uint32_t li = 0u; good && li < 21u; ++li) {
            const int k = int(li & 1u);
            good = x.gather(r, {{va(b[r].win_src[k]), va(b[r].win_dst[k]), rows * 1024u}}, host_copy, e);
            if (good && li % 6u == 2u) good = x.bcast(r, w - 1u, va(b[r].state[k]), va(b[r].state[k]), 4096u, host_copy, e);
            if (good) good = x.gather(r, {{va(b[r].rows_src[k]), va(b[r].rows_dst[k]), rows * 5120u}}, host_copy, e);
            if (good) good = x.sum_scatter(r, va(b[r].sum_src[k]), va(b[r].sum_rx[k]), va(b[r].sum_out[k]),
                                           rows * 1024u, host_reduce, e);
        }
        return good;
    });
    bool same = ok;
    for (uint32_t r = 0u; same && r < w; ++r) {
        for (uint32_t s = 0u; same && s < w; ++s) {
            same = std::memcmp(b[r].rows_dst[0].data() + s * rows * 5120u, b[s].rows_src[0].data(), rows * 5120u) == 0 &&
                   b[r].state[0] == b[w - 1u].state[0];
        }
    }
    check(same, "21 layer round, addresses changing, every block right at " + std::to_string(w));
    check(x.counts(0).sets == 21u * 3u + 4u, "one set a call in the round (" + std::to_string(x.counts(0).sets) + ")");
}

void check_zero_and_refusal() {
    auto m = make_mesh(4u, Wire::kClean);
    if (!m) return;
    core::SplitExchange x(4u, 500.0);
    std::string         err;
    check(x.bind(m->coll, &err), "bind zero " + err);
    const bool zero = on_ranks(4u, [&](uint32_t r, std::string* e) {
        return x.gather(r, {{1u, 1u, 0u}}, host_copy, e) && x.sum_scatter(r, 1u, 1u, 1u, 0u, host_reduce, e) &&
               x.bcast(r, 0u, 1u, 1u, 0u, host_copy, e);
    });
    check(zero && x.counts(0).sets == 0u, "zero byte calls run no set");
    Bytes      a(16u), d(64u);
    const bool odd = on_ranks(4u, [&](uint32_t r, std::string* e) {
        return x.sum_scatter(r, va(a), va(d), va(d), 15u, host_reduce, e);
    });
    check(!odd, "an odd sum is refused on every rank");
    core::SplitExchange unbound(4u, 100.0);
    std::string         e2;
    Bytes               s(64u), t(256u);
    check(!unbound.gather(0u, {{va(s), va(t), 64u}}, host_copy, &e2) && !e2.empty(), "an unbound exchange refuses");
}

void check_lost_write_and_reset() {
    auto m = make_mesh(4u, Wire::kDropWrite);
    if (!m) return;
    core::SplitExchange x(4u, 200.0);
    std::string         err;
    check(x.bind(m->coll, &err), "bind fault " + err);
    std::vector<Bytes> src(4u), dst(4u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        src[r] = pattern(4096u, r);
        dst[r] = Bytes(4096u * 4u);
    }
    auto call = [&](uint32_t r, std::string* e) { return x.gather(r, {{va(src[r]), va(dst[r]), 4096u}}, host_copy, e); };
    const auto t0   = std::chrono::steady_clock::now();
    const bool lost = on_ranks(4u, call);
    const double s  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(m->fault_done && !lost && s < 5.0, "a lost write fails the set within the limit (" + std::to_string(s) + " s)");
    x.reset();
    const bool again = on_ranks(4u, call);
    bool       same  = again;
    for (uint32_t r = 0u; same && r < 4u; ++r) {
        for (uint32_t q = 0u; same && q < 4u; ++q) same = std::memcmp(dst[r].data() + q * 4096u, src[q].data(), 4096u) == 0;
    }
    check(same, "after reset the next call runs and lands every block");
}

// Rank 0 refuses its call (an odd sum) while the others wait at the gate: every rank fails, their set counts part
// ways, and after a reset all of them run the next call on one count again (the address table is by count parity).
void check_one_rank_refuses() {
    auto m = make_mesh(4u, Wire::kClean);
    if (!m) return;
    core::SplitExchange x(4u, 2000.0);
    std::string         err;
    check(x.bind(m->coll, &err), "bind one refuses " + err);
    std::vector<Bytes> src(4u), rx(4u), out(4u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        src[r] = bf16_pattern(4u * 512u, 300u + r);
        rx[r]  = Bytes(4u * 1024u);
        out[r] = Bytes(1024u);
    }
    std::vector<std::string> errs;
    const bool               split = on_ranks(4u, [&](uint32_t r, std::string* e) {
        return x.sum_scatter(r, va(src[r]), va(rx[r]), va(out[r]), r == 0u ? 1023u : 1024u, host_reduce, e);
    }, &errs);
    check(!split && !errs[0].empty() && !errs[3].empty(), "one rank's refusal fails every rank: " + errs[3]);
    x.reset();
    const bool again = on_ranks(4u, [&](uint32_t r, std::string* e) {
        return x.sum_scatter(r, va(src[r]), va(rx[r]), va(out[r]), 1024u, host_reduce, e);
    });
    bool same = again;
    for (uint32_t p = 0u; same && p < 4u; ++p) same = out[p] == model_sum(src, p, 1024u);
    check(same, "after reset all ranks run the next sum on one count");
}

void check_abort_wakes() {
    auto m = make_mesh(4u, Wire::kClean);
    if (!m) return;
    core::SplitExchange x(4u, 10000.0);
    std::string         err;
    check(x.bind(m->coll, &err), "bind abort " + err);
    std::vector<Bytes> src(4u), dst(4u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        src[r] = pattern(1024u, r);
        dst[r] = Bytes(4096u);
    }
    const auto  t0 = std::chrono::steady_clock::now();
    std::thread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        x.abort();
    });
    const bool woke = on_ranks(3u, [&](uint32_t r, std::string* e) {  // rank 3 never comes
        return x.gather(r, {{va(src[r]), va(dst[r]), 1024u}}, host_copy, e);
    });
    stopper.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(!woke && s < 2.0, "an abort wakes the ranks at the gate (" + std::to_string(s) + " s)");
}

}  // namespace

int main() {
    for (const uint32_t w : {2u, 4u, 8u}) {
        check_gather(w);
        check_sum(w);
        check_bcast(w);
        check_round(w);
    }
    check_zero_and_refusal();
    check_lost_write_and_reset();
    check_one_rank_refuses();
    check_abort_wakes();
    std::printf("test_core_split_exchange: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
