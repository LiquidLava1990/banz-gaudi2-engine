// CTest test_core_link_run: launch without waiting (banz/core/chain/link_run.hpp) on a host model of an ordered card.
// The model card keeps a word memory; a step is a list of ops (dst = mix(src, constant)); a synchronous step runs at
// once, an asynchronous one is queued and runs, in order, when the host waits. A host read or write happens only after
// a stop. One worker script of a row split layer's shape (chains, launches, copies, host reads before an exchange and
// a routing read, host writes of tables) runs with the switch off, on, and each kind alone: the memory and every host
// read are equal, the waits fall from one a step to one a stop. A card without ordered async chains, an unknown kind
// and empty steps keep the synchronous form.
#include "banz/core/chain/link_run.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

namespace {

namespace chain = banz::core::chain;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
}

constexpr uint32_t kWords = 64u;

// The model card: memory, the queue of async steps, and the order steps ran in.
struct ModelCard {
    std::array<uint64_t, kWords>                    mem{};
    std::deque<std::vector<::ge::ChainOpSpec>>      queue;
    std::vector<uint32_t>                           ran;  // first op's constant of every step, in run order
    uint64_t                                        sync_runs = 0u, async_runs = 0u, waits = 0u;

    void exec(const std::vector<::ge::ChainOpSpec>& ops) {
        for (const ::ge::ChainOpSpec& op : ops) {
            const uint32_t src = op.tpc.grid_size[0] % kWords, dst = op.tpc.grid_size[1] % kWords;
            mem[dst] = mem[src] * 1000003ULL + op.tpc.box_size[0];
        }
        ran.push_back(ops.front().tpc.box_size[0]);
    }
    chain::LinkCard card(bool ordered) {
        chain::LinkCard c;
        c.ordered_async = ordered;
        c.run_sync = [this](const std::vector<::ge::ChainOpSpec>& ops, std::string*) {
            if (!queue.empty()) return false;  // the run must have drained first
            ++sync_runs;
            exec(ops);
            return true;
        };
        c.run_async = [this](const std::vector<::ge::ChainOpSpec>& ops, std::string*) {
            ++async_runs;
            queue.push_back(ops);
            return true;
        };
        c.wait = [this](std::string*) {
            ++waits;
            while (!queue.empty()) {
                exec(queue.front());
                queue.pop_front();
            }
            return true;
        };
        return c;
    }
};

::ge::ChainOpSpec op(uint32_t src, uint32_t dst, uint32_t k) {
    ::ge::ChainOpSpec o{};
    o.engine_group     = ::ge::kScalGroupTpc;
    o.tpc.grid_size[0] = src;
    o.tpc.grid_size[1] = dst;
    o.tpc.box_size[0]  = k;
    return o;
}

struct Outcome {
    std::array<uint64_t, kWords> mem{};
    std::vector<uint64_t>        reads;
    std::vector<uint32_t>        ran;
    chain::LinkCounts            counts{};
    uint64_t                     card_waits = 0u, sync_runs = 0u;
    bool                         ok = true;
};

// Two layers of a row split worker's shape: a pre chain, copies, an exchange stop, shard chains, a sum launch, a
// routing read stop, table writes from the host, an expert chain, a sum stop, combine launches.
Outcome run_script(const char* links, bool ordered) {
    ModelCard     m;
    for (uint32_t i = 0u; i < kWords; ++i) m.mem[i] = i + 1u;
    chain::LinkRun run(m.card(ordered), chain::parse_links(links));
    Outcome        out;
    std::string    err;
    auto ch  = [&](std::vector<::ge::ChainOpSpec> ops) { out.ok = out.ok && run.run(chain::LinkKind::kChain, ops, &err); };
    auto one = [&](uint32_t s, uint32_t d, uint32_t k) {
        out.ok = out.ok && run.run(chain::LinkKind::kLaunch, {op(s, d, k)}, &err);
    };
    auto host_read  = [&](uint32_t w) { out.ok = out.ok && run.stop(&err); out.reads.push_back(m.mem[w]); };
    auto host_write = [&](uint32_t w, uint64_t v) { out.ok = out.ok && run.stop(&err); m.mem[w] = v; };
    for (uint32_t layer = 0u; layer < 2u; ++layer) {
        const uint32_t b = layer * 100u;
        one(0, 1, b + 1);                                        // x_res copy
        ch({op(1, 2, b + 2), op(2, 3, b + 3), op(3, 4, b + 4)});  // pre attention chain
        one(4, 5, b + 5);                                        // q_lat copy
        one(5, 6, b + 6);                                        // window tail out
        host_read(6);                                            // exchange: its data must be on the card
        m.mem[7] = m.mem[6] + 7u;                                // the exchange lands (host model of the wire)
        for (uint32_t s = 0u; s < 4u; ++s) {
            ch({op(7, 8 + s, b + 10 + s), op(8 + s, 12 + s, b + 20 + s)});  // shard chains
        }
        one(12, 16, b + 30);                                     // shard sum
        ch({op(16, 17, b + 31), op(17, 18, b + 32)});            // ffn prep
        host_read(18);                                           // gathers and the routing read
        host_write(19, m.mem[18] ^ 0x55u);                       // wave tables up
        ch({op(19, 20, b + 40), op(20, 21, b + 41)});            // expert wave
        host_read(21);                                           // sum exchange
        one(21, 22, b + 50);                                     // ffn sum
        one(22, 0, b + 51);                                      // post and x_res
    }
    out.ok = out.ok && run.stop(&err);
    out.mem        = m.mem;
    out.ran        = m.ran;
    out.counts     = run.counts();
    out.card_waits = m.waits;
    out.sync_runs  = m.sync_runs;
    return out;
}

void test_same_bytes_every_form() {
    const Outcome base = run_script("0", true);
    check(base.ok && base.counts.async_links == 0u && base.card_waits == 0u, "off: every step synchronous, no wait");
    for (const char* v : {"1", "chains", "launches", "chains,launches", "gathers", "attn"}) {
        const Outcome o = run_script(v, true);
        check(o.ok, std::string(v) + ": runs");
        check(o.mem == base.mem, std::string(v) + ": the same memory as the synchronous form");
        check(o.reads == base.reads, std::string(v) + ": every host read the same");
        check(o.ran == base.ran, std::string(v) + ": the same steps in the same order");
    }
}

void test_waits_fall_to_stops() {
    const Outcome all = run_script("1", true);
    check(all.counts.sync_links == 0u && all.counts.async_links == 26u, "1: all 26 steps go without a wait");
    check(all.card_waits == 7u, "1: one wait a stop that had steps pending (3 a layer and the end)");
    const Outcome chains = run_script("chains", true);
    check(chains.counts.async_links == 14u && chains.counts.sync_links == 12u, "chains: 14 chains go, 12 launches wait");
    const Outcome launches = run_script("launches", true);
    check(launches.counts.async_links == 12u && launches.counts.sync_links == 14u, "launches: 12 go, 14 chains wait");
}

void test_unordered_card_and_bad_value() {
    const Outcome o = run_script("1", false);
    check(o.ok && o.counts.async_links == 0u && o.card_waits == 0u, "a card without ordered async: synchronous");
    const chain::LinkSwitch bad = chain::parse_links("chains,fast");
    check(!bad.any() && !bad.why.empty(), "an unknown kind switches nothing and says why");
    const chain::LinkSwitch two = chain::parse_links("gathers,attn");
    check(two.gathers && two.attn && !two.chains && !two.launches, "a list sets its kinds only");
    ModelCard     m;
    chain::LinkRun run(m.card(true), chain::parse_links("1"));
    std::string   err;
    check(run.run(chain::LinkKind::kChain, {}, &err) && m.async_runs == 0u && !run.pending(), "an empty step sends nothing");
    const std::vector<::ge::ChainOpSpec> link = chain::one_tpc_link(::ge::TpcLaunchParams{});
    check(link.size() == 1u && link[0].wait_before == ::ge::ChainBarrierMode::kNone && link[0].signal_after,
          "a one op link waits nothing inside and signals");
}

// A wait that fails (a timeout: steps may still run on the card) is a card fault: the steps stay pending, no step
// runs after it (no synchronous fallback writing what queued steps read), and every later stop fails without waiting.
void test_failed_wait_is_a_card_fault() {
    ModelCard      m;
    chain::LinkCard card = m.card(true);
    card.wait            = [&m](std::string* e) {
        ++m.waits;
        if (e != nullptr) *e = "wait timed out";
        return false;
    };
    chain::LinkRun run(std::move(card), chain::parse_links("chains"));
    std::string    err;
    check(run.run(chain::LinkKind::kChain, {op(0u, 1u, 7u)}, &err) && run.pending(), "a chain goes without a wait");
    check(!run.stop(&err) && err == "wait timed out" && run.pending() && run.faulted(),
          "the failed wait leaves the steps pending and marks the run faulted");
    err.clear();
    check(!run.run(chain::LinkKind::kLaunch, {op(1u, 2u, 9u)}, &err) && m.sync_runs == 0u && !err.empty(),
          "no synchronous step runs after the fault, and it says why");
    err.clear();
    check(!run.run(chain::LinkKind::kChain, {op(1u, 2u, 9u)}, &err) && m.async_runs == 1u,
          "no async step either");
    check(!run.stop(nullptr) && m.waits == 1u, "a later stop fails without waiting again");
}

}  // namespace

int main() {
    test_same_bytes_every_form();
    test_waits_fall_to_stops();
    test_unordered_card_and_bad_value();
    test_failed_wait_is_a_card_fault();
    std::printf("test_core_link_run: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
