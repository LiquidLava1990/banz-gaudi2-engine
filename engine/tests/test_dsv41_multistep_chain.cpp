// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1 decode under one doorbell (tools/banz_dsv41_multistep.hpp) on a functional simulator of the compute queue:
// every chain is encoded with the engine's own packet builder exactly as DirectScalCard's batch encodes it, and a small
// scheduler decodes the packets and runs a 40 layer key value model from them, only once the host waits. A chain that is
// dropped, out of order, outside its barriers or patched too early changes the tokens.
#include "banz_dsv41_multistep.hpp"

#include "banz/core/direct/whole_chain.hpp"
#include "banz/scal_packets.hpp"
#include "banz_dsv41_direct_decode.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

using namespace banz::dsv41::multistep;
namespace dd = ::banz::core::direct;

namespace {

int g_checks = 0;
int g_failed = 0;
int g_rollbacks = 0;  // cases that went back, or stopped, without a wrong token published

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

uint64_t mix(uint64_t a, uint64_t b) {
    uint64_t h = (a ^ (b + 0x9E3779B97F4A7C15ULL + (a << 6u) + (a >> 2u))) * 0xBF58476D1CE4E5B9ULL;
    return h ^ (h >> 31u);
}

// ---- The compute queue ----

template <class T>
T packet_at(const std::vector<uint8_t>& ccb, size_t pos) {
    T out{};
    if (pos + sizeof(T) <= ccb.size()) std::memcpy(&out, ccb.data() + pos, sizeof(T));
    return out;
}

class SimCard {
public:
    using Program = std::function<void()>;

    bool     refuse_submit = false, lose_wait = false, poisoned = false;
    uint64_t foreign_units = 0u;  // completions of work somebody else puts on the queue behind a batch
    uint64_t doorbells = 0u, barriers = 0u, bytes = 0u;
    size_t   largest_chain = 0u;
    std::vector<std::string> bad_packets;

    ::ge::PreparedChain make(Program program) {
        ::ge::PreparedChain c;
        const uint64_t      at = 0x1001600000000000ULL + 0x10000ULL * (programs_.size() + 1u);
        c.tpc_exec_dev_va = at, c.tpc_dyn_core_addr = 0x40000000u + uint32_t(programs_.size()), c.tpc_image_bytes = 256u;
        c.mme_exec_dev_va = at + 0x8000ULL, c.mme_dyn_core_addr = 0x50000000u, c.mme_image_bytes = 256u;
        c.op_count = 2u;
        programs_[at] = std::move(program);
        return c;
    }

    bool     has_async_chain() const { return true; }
    uint64_t compute_cg_target() const { return cg_target_; }
    uint64_t last_async_chain_target() const { return async_target_; }
    bool     launch_chain_async(const ::ge::PreparedChain& c, std::string* err) {
        const ::ge::PreparedChain* one = &c;
        return launch_chains_batch_async(&one, 1u, err);
    }

    // DirectScalCard::launch_chains_batch_async: the same packets, the same split rule.
    bool launch_chains_batch_async(const ::ge::PreparedChain* const* chains, size_t count, std::string* err) {
        if (poisoned || refuse_submit) return detail::refuse(err, "submit refused");
        constexpr size_t kMaxPacket = 65536u - 512u;
        for (size_t i = 0u; i < count;) {
            ::ge::CommandStreamBuilder ccb;
            ccb.set_command_alignment(256u);
            size_t packed = 0u;
            base_[0] = base_[1] = 0u;
            for (; i < count && (packed == 0u || ccb.bytes().size() + 512u <= kMaxPacket); ++i, ++packed) encode(ccb, *chains[i]);
            largest_chain = std::max(largest_chain, (ccb.bytes().size() + packed - 1u) / packed);
            ccb.pad_to_256();
            if (ccb.has_error()) return detail::refuse(err, "packet builder error");
            queue_.push_back(ccb.bytes());
            bytes += ccb.bytes().size();
            ++doorbells;
            cg_target_ += packed;
            async_target_ = cg_target_;
        }
        cg_target_ += foreign_units, async_target_ += foreign_units;
        return true;
    }

    bool wait_chain(std::string* err, double = 5000.0) {
        if (poisoned) return detail::refuse(err, "card poisoned");
        if (lose_wait) return (poisoned = true, detail::refuse(err, "completion timeout"));
        for (const auto& ccb : queue_) execute(ccb);
        queue_.clear();
        async_target_ = 0u;  // as DirectScalCard::wait_chain leaves it
        return true;
    }

private:
    void encode(::ge::CommandStreamBuilder& ccb, const ::ge::PreparedChain& c) {
        const uint8_t groups[2] = {::ge::kScalGroupMme, ::ge::kScalGroupTpc};
        ccb.emit_alloc_barrier_v2(0u, 26u, groups, 2u, true, true, 1u);
        encode_engine(ccb, ::ge::kScalGroupTpc, c.tpc_exec_dev_va, c.tpc_dyn_core_addr);
        encode_engine(ccb, ::ge::kScalGroupMme, c.mme_exec_dev_va, c.mme_dyn_core_addr);
        ccb.emit_dispatch_barrier(groups, 2u);
    }
    void encode_engine(::ge::CommandStreamBuilder& ccb, uint8_t group, uint64_t image, uint32_t core) {
        if (base_[group] != image) ccb.emit_update_recipe_base_pair(image, image, &group, 1u);
        base_[group] = image;
        ccb.emit_dispatch_ecb_v3(group, core, 1u, true, true, 0u);
    }

    void bad(const char* what) { bad_packets.push_back(what); }

    // One chain: ALLOC_BARRIER, its engines' dispatches, DISPATCH_BARRIER. Nothing runs outside such a pair.
    void execute(const std::vector<uint8_t>& ccb) {
        uint64_t images[2] = {0u, 0u};
        bool     open      = false;
        uint32_t engines   = 0u;
        for (size_t pos = 0u; pos < ccb.size();) {
            const uint32_t op = packet_at<uint32_t>(ccb, pos) & 0x1Fu;
            if (op == ::ge::kOpNop) {
                pos += (size_t(packet_at<::ge::SchedCmdNop>(ccb, pos).padding_count) + 1u) * 4u;
            } else if (op == ::ge::kOpAllocBarrierV2) {
                if (open) bad("a barrier opened inside another");
                open = true, engines = 0u;
                pos += sizeof(::ge::SchedCmdAllocBarrierV2);
            } else if (op == ::ge::kOpUpdateRecipeBaseV2) {
                const auto hdr = packet_at<::ge::SchedCmdUpdateRecipeBaseV2Hdr>(ccb, pos);
                images[hdr.engine_group_type[0] & 1u] = packet_at<uint64_t>(ccb, pos + sizeof(hdr));
                pos += sizeof(hdr) + 3u * sizeof(uint64_t);
            } else if (op == ::ge::kOpDispatchComputeEcbListV3) {
                if (!open) bad("a dispatch outside a barrier");
                if (engines++ == 0u) run(images[::ge::kScalGroupTpc]);
                pos += sizeof(::ge::SchedCmdDispatchComputeEcbV3);
            } else if (op == ::ge::kOpDispatchBarrier) {
                if (!open || engines != 2u) bad("a barrier closed on the wrong dispatches");
                open = false;
                ++barriers;
                pos += sizeof(::ge::SchedCmdDispatchBarrier);
            } else {
                return bad("an unknown packet");
            }
        }
        if (open) bad("a barrier left open");
    }
    void run(uint64_t image) {
        const auto it = programs_.find(image);
        if (it == programs_.end()) return bad("a dispatch of no chain");
        it->second();
    }

    std::map<uint64_t, Program>       programs_;
    std::vector<std::vector<uint8_t>> queue_;
    uint64_t                          base_[2] = {0u, 0u};
    uint64_t                          cg_target_ = 100u, async_target_ = 0u;
};

// ---- The model on one rank ----

constexpr uint32_t kVocab     = 50000u;
constexpr uint32_t kPositions = 160u;
constexpr uint32_t kSlots     = 64u;
constexpr uint32_t kSteps     = kMaxUnroll;

struct SimRank {
    // A chain's image: what the host patched, read when the card runs the chain.
    struct Image {
        std::vector<uint32_t> positions;
        std::vector<uint64_t> route;  // the experts' chain as the host listed it; empty: it reads the card's route
    };
    struct Ran {
        uint32_t step, layer, part;
        bool operator==(const Ran&) const = default;
    };

    SimCard               card;
    uint64_t              seed;
    uint32_t              parts;
    std::vector<uint32_t> slots;  // of the rows of the launch
    std::vector<uint32_t> token_in;
    std::vector<ms::Ticket> stamp_in, stamp_out;
    std::array<std::vector<uint32_t>, kSteps> token_out;
    std::vector<uint64_t> kv, x, route;
    std::vector<Image>               images;
    std::vector<::ge::PreparedChain> chains;
    std::vector<Ran>                 order;

    explicit SimRank(uint64_t seed_, uint32_t parts_ = 1u)
        : seed(seed_), parts(parts_), stamp_out(kSlots), kv(size_t(kSlots) * kLayers * kPositions), x(kSlots), route(kSlots) {
        for (size_t i = 0u; i < kv.size(); ++i) kv[i] = mix(seed, i);
        for (auto& t : token_out) t.resize(kSlots);
        images.resize(size_t(kSteps) * kLayers * parts);
        for (uint32_t s = 0u; s < kSteps; ++s) {
            for (uint32_t l = 0u; l < kLayers; ++l) {
                for (uint32_t p = 0u; p < parts; ++p) chains.push_back(card.make([this, s, l, p] { run(s, l, p); }));
            }
        }
    }
    SimRank(const SimRank&) = delete;

    size_t    at(uint32_t s, uint32_t l, uint32_t p) const { return (size_t(s) * kLayers + l) * parts + p; }
    uint64_t& key(uint32_t slot, uint32_t layer, uint32_t pos) { return kv[(size_t(slot) * kLayers + layer) * kPositions + pos]; }

    void attention(uint32_t s, uint32_t l, const std::vector<uint32_t>& positions) {
        for (size_t r = 0u; r < slots.size(); ++r) {
            if (l == 0u) x[r] = mix(seed, s == 0u ? token_in[r] : token_out[s - 1u][r]);
            const uint32_t pos  = positions[r];
            uint64_t       seen = l;
            for (uint32_t q = pos >= 8u ? pos - 8u : 0u; q < pos; ++q) seen = mix(seen, key(slots[r], l, q));
            key(slots[r], l, pos) = mix(x[r], l);
            x[r]                  = mix(x[r], seen);
            route[r]              = x[r] % 97u;
        }
    }
    void experts(uint32_t s, uint32_t l, const std::vector<uint64_t>& listed) {
        for (size_t r = 0u; r < slots.size(); ++r) x[r] = mix(x[r], (listed.empty() ? route[r] : listed[r]) * (l + 1u));
        if (l + 1u != kLayers) return;
        for (size_t r = 0u; r < slots.size(); ++r) token_out[s][r] = uint32_t(x[r] % kVocab);
        std::copy(stamp_in.begin(), stamp_in.end(), stamp_out.begin());
    }
    void run(uint32_t s, uint32_t l, uint32_t p) {
        const Image& img = images[at(s, l, p)];
        order.push_back({s, l, p});
        if (p == 0u) attention(s, l, img.positions);
        if (p + 1u == parts) experts(s, l, img.route);
    }

    const ::ge::PreparedChain* patch(uint32_t s, uint32_t l, uint32_t p, const std::vector<uint32_t>& base, bool list_route) {
        Image& img = images[at(s, l, p)];
        img.positions = base;
        for (uint32_t& pos : img.positions) pos += s;
        img.route.clear();
        if (list_route && p == 1u) img.route.assign(route.begin(), route.begin() + std::ptrdiff_t(slots.size()));
        return &chains[at(s, l, p)];
    }

    void feed(const std::vector<uint32_t>& rows, const std::vector<uint32_t>& tokens) { slots = rows, token_in = tokens; }

    // Today's step: a doorbell a chain, and a wait before every expert chain the host lists.
    void ordinary_step(const std::vector<uint32_t>& base) {
        std::string err;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            for (uint32_t p = 0u; p < parts; ++p) {
                if (p == 1u) check(card.wait_chain(&err), "ordinary route wait " + err);
                check(card.launch_chain_async(*patch(0u, l, p, base, true), &err), "ordinary launch " + err);
            }
        }
        check(card.wait_chain(&err), "ordinary wait " + err);
    }
};

// ---- Chats and their ordinary run ----

struct Chat {
    uint32_t              slot = 0u, token = 0u, position = 0u, limit = kPositions, remaining = 48u;
    std::optional<uint32_t> eos;
    std::vector<uint32_t> stops;
    std::vector<uint32_t> made;
    ms::End               end = ms::End::full;

    bool done() const { return end != ms::End::full || remaining == 0u || position == limit; }
    ms::Request request() const {
        ms::Request r;
        r.position = position, r.limit = limit, r.remaining = remaining, r.reserved = kPositions - position;
        r.vocab = kVocab, r.eos = eos, r.stops = stops, r.terminal = end != ms::End::full, r.eligible = true;
        return r;
    }
    void take(uint32_t id) {
        made.push_back(id);
        token = id, ++position, --remaining;
        if (eos && id == *eos) end = ms::End::eos;
        else if (std::find(stops.begin(), stops.end(), id) != stops.end()) end = ms::End::stop;
    }
};

using Chats = std::vector<Chat>;

std::vector<Chat*> open_chats(Chats& chats) {
    std::vector<Chat*> out;
    for (Chat& c : chats) {
        if (!c.done()) out.push_back(&c);
    }
    return out;
}

void feed(SimRank& sim, const std::vector<Chat*>& rows, std::vector<uint32_t>& base) {
    std::vector<uint32_t> slots, tokens;
    base.clear();
    for (const Chat* c : rows) slots.push_back(c->slot), tokens.push_back(c->token), base.push_back(c->position);
    sim.feed(slots, tokens);
}

void ordinary(SimRank& sim, const std::vector<Chat*>& rows) {
    std::vector<uint32_t> base;
    feed(sim, rows, base);
    sim.ordinary_step(base);
    for (size_t i = 0u; i < rows.size(); ++i) rows[i]->take(sim.token_out[0][i]);
}

void run_ordinary(SimRank& sim, Chats& chats) {
    for (auto rows = open_chats(chats); !rows.empty(); rows = open_chats(chats)) ordinary(sim, rows);
}

// Same tokens, same end, and the same keys at every position the chat keeps.
bool same_chat(SimRank& a, const Chat& x, SimRank& b, const Chat& y) {
    if (x.made != y.made || x.end != y.end || x.position != y.position) return false;
    for (uint32_t l = 0u; l < kLayers; ++l) {
        for (uint32_t q = 0u; q < x.position; ++q) {
            if (a.key(x.slot, l, q) != b.key(y.slot, l, q)) return false;
        }
    }
    return true;
}

// ---- The window's port over the simulator ----

struct Faults {
    std::function<void(std::span<uint32_t>, std::span<ms::Ticket>)> read;  // changes what came back
    int  fail_layer = -1;       // of the window's second step: no chain
    bool fail_stage = false, fail_read = false, fail_cut = false, no_restore = false;
};

struct Bench {
    SimRank&              sim;
    Faults                faults{};
    std::vector<uint32_t> base{};
    std::vector<uint32_t> slots{};
    uint32_t              cuts = 0u, restores = 0u, aborts = 0u;
    uint32_t              sums_per_layer = 0u;

    // Rejected keys are overwritten with junk: a later step that read one would change its tokens.
    void junk(uint32_t slot, uint32_t from) {
        for (uint32_t l = 0u; l < kLayers; ++l) {
            for (uint32_t q = from; q < kPositions; ++q) sim.key(slot, l, q) = ~sim.key(slot, l, q);
        }
    }

    WindowPort port() {
        WindowPort p;
        p.token_feed  = true;
        p.shape.parts = sim.parts;
        p.shape.sums  = sums_per_layer * kLayers;
        p.source.fill = [this](const Place& at, Listed& out, std::string* err) {
            if (faults.fail_layer >= 0 && at.step == 1u && at.layer == uint32_t(faults.fail_layer)) return detail::refuse(err, "injected");
            out.staged = sums_per_layer > 0u;
            out.segments.push_back({sim.patch(at.step, at.layer, at.part, base, false), at.layer,
                                    at.part + 1u == sim.parts ? 1u : 0u, sums_per_layer, true});
            return true;
        };
        p.source.abort = [this](const std::string&) { ++aborts; };
        p.stage        = [this](std::span<const ms::Ticket> stamps, unsigned, std::string* err) {
            sim.stamp_in.assign(stamps.begin(), stamps.end());
            return !faults.fail_stage || detail::refuse(err, "injected");
        };
        p.read = [this](std::span<uint32_t> tokens, std::span<ms::Ticket> stamps, std::string* err) {
            const size_t count = tokens.size() / stamps.size();
            for (size_t r = 0u; r < stamps.size(); ++r) {
                for (size_t k = 0u; k < count; ++k) tokens[r * count + k] = sim.token_out[k][r];
                stamps[r] = sim.stamp_out[r];
            }
            if (faults.read) faults.read(tokens, stamps);
            return !faults.fail_read || detail::refuse(err, "injected");
        };
        p.cut = [this](uint32_t row, uint32_t position, std::string* err) {
            ++cuts;
            junk(slots[row], position);
            return !faults.fail_cut || detail::refuse(err, "injected");
        };
        p.restore = [this](std::span<const ms::Request> chats) {
            ++restores;
            for (size_t r = 0u; r < chats.size(); ++r) junk(slots[r], chats[r].position);
            return faults.no_restore || sim.card.poisoned ? ms::Restore::unknown : ms::Restore::idle_and_restored;
        };
        return p;
    }
};

struct Turn {
    Flat        end = Flat::declined;
    std::string why;
};

// One window over the open chats; what it publishes goes to the chats.
Turn window_turn(Window<SimCard>& win, Bench& b, const WindowPort& port, const std::vector<Chat*>& rows, unsigned steps) {
    feed(b.sim, rows, b.base);
    b.slots = b.sim.slots;
    std::vector<ms::Request> asks;
    for (const Chat* c : rows) asks.push_back(c->request());
    std::array<ChatTokens, kMaxDirectRows> out{};
    Turn t;
    t.end = win.run(ms::Setting{steps, true}, asks, port, std::span(out).first(std::min(rows.size(), out.size())), t.why);
    if (t.end != Flat::ran) return t;
    for (size_t i = 0u; i < rows.size(); ++i) {
        for (unsigned k = 0u; k < out[i].count; ++k) rows[i]->take(out[i].tokens[k]);
        check(rows[i]->position == out[i].next_position && rows[i]->end == out[i].end, "a published window's position and end");
    }
    return t;
}

// Windows where they go, single steps where they are declined. False once a window failed.
bool run_windows(Window<SimCard>& win, Bench& b, Chats& chats, unsigned steps, uint64_t* windows = nullptr) {
    const WindowPort port = b.port();
    for (auto rows = open_chats(chats); !rows.empty(); rows = open_chats(chats)) {
        const Turn t = window_turn(win, b, port, rows, steps);
        if (t.end == Flat::failed) return false;
        if (t.end == Flat::declined) ordinary(b.sim, rows);
        else if (windows != nullptr) ++*windows;
    }
    return true;
}

Chats make_chats(uint64_t seed, uint32_t n) {
    Chats out(n);
    for (uint32_t i = 0u; i < n; ++i) {
        const uint64_t h = mix(seed, i);
        out[i].slot = (i * 7u + uint32_t(seed % 5u)) % kSlots, out[i].token = uint32_t(h % kVocab), out[i].position = 9u + uint32_t(h % 40u);
        out[i].remaining = 12u + uint32_t((h >> 20u) % 30u);
    }
    return out;
}

// ---- Tokens against the ordinary path ----

struct Parity {
    uint64_t sequences = 0u, mismatches = 0u, windows = 0u, tokens = 0u;
};
Parity g_parity;

void compare(SimRank& a, const Chats& want, SimRank& b, const Chats& got, const std::string& what) {
    for (size_t i = 0u; i < want.size(); ++i) {
        const bool same = same_chat(a, want[i], b, got[i]);
        ++g_parity.sequences, g_parity.mismatches += same ? 0u : 1u, g_parity.tokens += got[i].made.size();
        check(same, what + " chat " + std::to_string(i));
    }
    check(b.card.bad_packets.empty(), what + " packets: " + (b.card.bad_packets.empty() ? "" : b.card.bad_packets.front()));
}

void parity_of(uint64_t seed, const Chats& start, unsigned steps, const std::string& what) {
    SimRank a(seed), b(seed);
    Chats   want = start, got = start;
    run_ordinary(a, want);
    Window<SimCard> win(b.card, 1u);
    Bench           bench{b};
    check(run_windows(win, bench, got, steps, &g_parity.windows), what + " ran");
    check(win.single_allowed() && bench.restores == 0u && bench.aborts == 0u, what + " rolled nothing back");
    compare(a, want, b, got, what);
}

// The first token of `chat` alone that stands at `index` for the first time.
uint32_t token_at(uint64_t seed, Chat chat, uint32_t index) {
    SimRank sim(seed);
    chat.eos.reset(), chat.stops.clear(), chat.remaining = index + 1u;
    Chats one{chat};
    run_ordinary(sim, one);
    return one[0].made.back();
}

void test_plain_parity() {
    for (uint64_t seed = 1u; seed <= 12u; ++seed) {
        for (unsigned steps = 2u; steps <= 8u; steps += (steps < 4u ? 1u : 4u)) {  // 2, 3, 4, 8 (8 runs as 4)
            for (uint32_t rows : {1u, 3u, 6u}) {
                parity_of(seed, make_chats(seed, rows), steps, "plain k=" + std::to_string(steps) + " rows=" + std::to_string(rows));
            }
        }
    }
}

// The terminal token at step 1, 2, 3 and 4 of a window, alone and beside chats that go on.
void test_terminal_steps() {
    for (uint64_t seed = 21u; seed <= 26u; ++seed) {
        for (uint32_t at = 0u; at < 8u; ++at) {
            for (uint32_t rows : {1u, 4u}) {
                Chats eos = make_chats(seed, rows), stop = eos, both = eos;
                eos[0].eos    = token_at(seed, eos[0], at);
                stop[0].stops = {49999u, token_at(seed, stop[0], at), 7u};
                both[0].eos   = token_at(seed, both[0], at + 1u);
                both[0].stops = {token_at(seed, both[0], at)};
                parity_of(seed, eos, 4u, "eos at " + std::to_string(at));
                parity_of(seed, stop, 4u, "stop at " + std::to_string(at));
                parity_of(seed, both, 3u, "stop before eos at " + std::to_string(at));
            }
        }
    }
    Chats full = make_chats(31u, 1u);  // the longest list a window takes, its last id the one that hits; one more is single
    full[0].stops.assign(ms::max_stop_ids - 1u, 49998u);
    full[0].stops.push_back(token_at(31u, full[0], 5u));
    parity_of(31u, full, 4u, "32 stop ids");
    full[0].stops.insert(full[0].stops.begin(), 49997u);
    parity_of(31u, full, 4u, "33 stop ids");
}

// A chat that ends on its context limit or its budget: windows shrink to the room, then single steps, then nothing.
void test_boundaries() {
    for (uint32_t room = 1u; room <= 9u; ++room) {
        Chats limit = make_chats(41u, 2u), budget = limit;
        limit[0].limit = limit[0].position + room;
        budget[1].remaining = room;
        parity_of(41u, limit, 4u, "limit in " + std::to_string(room));
        parity_of(41u, budget, 4u, "budget " + std::to_string(room));
    }
    SimRank         sim(42u);
    Window<SimCard> win(sim.card, 1u);
    Bench           bench{sim};
    Chats           one = make_chats(42u, 1u);
    std::vector<Chat*> rows{&one[0]};
    one[0].limit = one[0].position;
    check(window_turn(win, bench, bench.port(), rows, 4u).end == Flat::declined, "position == limit makes no window");
    one[0].limit = one[0].position - 1u;
    check(window_turn(win, bench, bench.port(), rows, 4u).end == Flat::declined, "position past the limit makes no window");
    one[0].limit = kPositions, one[0].stops = {kVocab};
    check(window_turn(win, bench, bench.port(), rows, 4u).end == Flat::declined, "a stop id outside the vocabulary makes no window");
    one[0].stops = {}, one[0].eos = kVocab + 3u;
    check(window_turn(win, bench, bench.port(), rows, 4u).end == Flat::declined, "an eos id outside the vocabulary makes no window");
    check(sim.card.doorbells == 0u && win.single_allowed(), "a refused window rings nothing");
}

// ---- Rollback ----

struct Case {
    const char* name;
    Faults      faults;
    Flat        want;
    uint32_t    sums = 0u;
    std::function<void(SimCard&)> card{};
};

std::vector<Case> rollback_cases() {
    const auto read = [](auto fn) { Faults f; f.read = fn; return f; };
    const auto with = [](auto fn) { Faults f; fn(f); return f; };
    return {
        {"vocab overflow at step 1", read([](auto t, auto) { t[0] = kVocab; }), Flat::declined},
        {"vocab overflow at the last step", read([](auto t, auto) { t.back() = UINT32_MAX; }), Flat::declined},
        {"a stale stamp", read([](auto, auto s) { --s[0].sequence; }), Flat::declined},
        {"another owner's stamp", read([](auto, auto s) { ++s.back().epoch; }), Flat::declined},
        {"a failed read", with([](Faults& f) { f.fail_read = true; }), Flat::declined},
        {"a cancel mid build", with([](Faults& f) { f.fail_layer = 17; }), Flat::declined},
        {"a cancel at the last layer", with([](Faults& f) { f.fail_layer = 39; }), Flat::declined},
        {"inputs that do not go up", with([](Faults& f) { f.fail_stage = true; }), Flat::declined},
        {"a cancel behind staged sends", with([](Faults& f) { f.fail_layer = 17; }), Flat::failed, 2u},
        {"no proof of the restore", with([](Faults& f) { f.fail_read = f.no_restore = true; }), Flat::failed},
        {"a refused submit", {}, Flat::declined, 0u, [](SimCard& c) { c.refuse_submit = true; }},
        {"a lost completion", {}, Flat::failed, 0u, [](SimCard& c) { c.lose_wait = true; }},
        {"a foreign completion target", {}, Flat::declined, 0u, [](SimCard& c) { c.foreign_units = 1u; }},
    };
}

void test_rollbacks() {
    for (const Case& c : rollback_cases()) {
        const std::string what = std::string("rollback, ") + c.name;
        const int         before = g_failed;
        SimRank           a(51u), b(51u);
        Chats             want = make_chats(51u, 3u), got = want;
        run_ordinary(a, want);
        Window<SimCard> win(b.card, 1u);
        Bench           bench{b};
        bench.sums_per_layer = c.sums;
        WindowPort port      = bench.port();
        port.limits.sum_banks = 320u;
        check(window_turn(win, bench, port, open_chats(got), 4u).end == Flat::ran, what + ": a window ahead of it");
        const Chats kept = got;
        bench.faults     = c.faults;
        if (c.card) c.card(b.card);
        const Turn t = window_turn(win, bench, port, open_chats(got), 4u);
        check(t.end == c.want && !t.why.empty(), what + ": answered (" + t.why + ")");
        for (size_t i = 0u; i < got.size(); ++i) check(got[i].made == kept[i].made, what + ": nothing published");
        bench.faults = {}, b.card.refuse_submit = false, b.card.foreign_units = 0u;
        if (c.want == Flat::failed) {
            check(!win.single_allowed() && !win.reopen(), what + ": the chats stay closed");
            check(c.sums == 0u || bench.aborts == 1u, what + ": the peers hear of staged sends");
        } else {
            check(win.single_allowed(), what + ": single steps go on");
            check(run_windows(win, bench, got, 4u), what + ": the rest runs");
            check(win.reopen(), what + ": windows open again");
            compare(a, want, b, got, what);
        }
        g_rollbacks += g_failed == before ? 1 : 0;
    }
}

// A chat that ends inside a window has its rejected tail cut at the position behind its last token, and only that chat.
void test_cut_position() {
    for (uint32_t at = 0u; at < 4u; ++at) {
        SimRank         sim(54u);
        Window<SimCard> win(sim.card, 1u);
        Bench           bench{sim};
        Chats           two = make_chats(54u, 2u);
        const uint32_t  from = two[1].position;
        two[1].eos           = token_at(54u, two[1], at);
        std::vector<std::pair<uint32_t, uint32_t>> cuts;
        WindowPort port = bench.port();
        port.cut        = [&cuts](uint32_t row, uint32_t position, std::string*) { return cuts.push_back({row, position}), true; };
        check(window_turn(win, bench, port, open_chats(two), 4u).end == Flat::ran, "a window with an end inside");
        check(two[1].made.size() == at + 1u && two[0].made.size() == 4u, "the ended chat keeps its tokens up to the end");
        const bool whole = at == 3u;
        check(cuts.size() == (whole ? 0u : 1u) && (whole || cuts[0] == std::pair(1u, from + at + 1u)), "its tail is cut behind them");
    }
}

// A cut that fails behind verified tokens: no token goes out and the chats stay closed.
void test_failed_cut() {
    SimRank         sim(52u);
    Window<SimCard> win(sim.card, 1u);
    Bench           bench{sim};
    Chats           one = make_chats(52u, 1u);
    one[0].eos            = token_at(52u, one[0], 1u);
    bench.faults.fail_cut = true;
    const Turn t          = window_turn(win, bench, bench.port(), open_chats(one), 4u);
    const bool ok         = t.end == Flat::failed && one[0].made.empty() && !win.single_allowed() && !win.reopen() && bench.aborts == 1u;
    check(ok, "a failed cut publishes nothing and closes the chats");
    g_rollbacks += ok ? 1 : 0;
}

// Windows after a rollback: single steps only until the owner reopens, then windows with stamps of a new epoch.
void test_single_only_recovery() {
    SimRank         a(53u), b(53u);
    Chats           want = make_chats(53u, 2u), got = want;
    run_ordinary(a, want);
    Window<SimCard> win(b.card, 1u);
    Bench           bench{b};
    bench.faults.read = [](auto t, auto) { t[1] = kVocab + 1u; };
    check(window_turn(win, bench, bench.port(), open_chats(got), 3u).end == Flat::declined, "the bad window goes back");
    bench.faults = {};
    const uint64_t rung = b.card.doorbells;
    check(window_turn(win, bench, bench.port(), open_chats(got), 3u).end == Flat::declined, "single steps only behind it");
    check(b.card.doorbells == rung && win.single_allowed(), "and no doorbell for the refusal");
    ordinary(b, open_chats(got));
    check(win.reopen(), "reopened");
    uint64_t windows = 0u;
    check(run_windows(win, bench, got, 3u, &windows) && windows > 0u, "windows go on");
    compare(a, want, b, got, "single only recovery");
    ++g_rollbacks;
}

// ---- Four ranks ----

class Mesh {
public:
    explicit Mesh(uint32_t world) : world_(world) {}
    bool agree(uint64_t digest) {
        std::unique_lock lock(m_);
        const uint64_t   turn = turn_;
        if (arrived_ == 0u) first_ = digest, same_ = true;
        same_ = same_ && digest == first_;
        if (++arrived_ == world_) {
            arrived_ = 0u, ++turn_, met_ = same_, ++votes;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&] { return turn_ != turn; });
        }
        return met_;
    }
    uint64_t votes = 0u;

private:
    std::mutex              m_;
    std::condition_variable cv_;
    uint32_t                world_, arrived_ = 0u;
    uint64_t                first_ = 0u, turn_ = 0u;
    bool                    same_ = true, met_ = true;
};

struct RankRun {
    std::unique_ptr<SimRank> sim;
    Chats                    chats;
    uint32_t                 rolled_back = 0u, windows = 0u;
    bool                     failed = false;
};

// Four ranks in step; `upset` spoils one rank's second window.
std::vector<RankRun> run_ranks(uint64_t seed, const std::function<void(uint32_t rank, Faults&)>& upset) {
    constexpr uint32_t   kWorld = 4u;
    Mesh                 mesh(kWorld);
    std::vector<RankRun> runs(kWorld);
    std::vector<std::thread> threads;
    for (uint32_t rank = 0u; rank < kWorld; ++rank) {
        runs[rank].sim   = std::make_unique<SimRank>(seed);
        runs[rank].chats = make_chats(seed, 4u);
        threads.emplace_back([&, rank] {
            RankRun&        run = runs[rank];
            Window<SimCard> win(run.sim->card, 1u);
            Bench           bench{*run.sim};
            WindowPort      port = bench.port();
            port.world = kWorld;
            port.agree = [&mesh](uint64_t digest) { return mesh.agree(digest); };
            uint32_t turn = 0u;
            for (auto rows = open_chats(run.chats); !rows.empty() && !run.failed; rows = open_chats(run.chats), ++turn) {
                bench.faults = {};
                if (turn == 1u) upset(rank, bench.faults);
                const uint32_t restores = bench.restores;
                const Turn     t        = window_turn(win, bench, port, rows, 4u);
                run.failed              = t.end == Flat::failed;
                run.windows += t.end == Flat::ran ? 1u : 0u;
                run.rolled_back += bench.restores - restores;
                if (t.end == Flat::declined) ordinary(*run.sim, rows), (void)win.reopen();
            }
        });
    }
    for (std::thread& t : threads) t.join();
    return runs;
}

void test_rank_consensus() {
    SimRank a(61u);
    Chats   want = make_chats(61u, 4u);
    run_ordinary(a, want);
    const auto expect = [&](const char* name, uint32_t rolled_back, const std::function<void(uint32_t, Faults&)>& upset) {
        const int  before = g_failed;
        const auto runs   = run_ranks(61u, upset);
        for (const RankRun& r : runs) {
            check(!r.failed && r.rolled_back == rolled_back && r.windows > 1u, std::string("ranks, ") + name + ": all went back together");
            check(r.sim->card.doorbells == runs[0].sim->card.doorbells, std::string("ranks, ") + name + ": the same doorbells");
            compare(a, want, *r.sim, r.chats, std::string("ranks, ") + name);
        }
        g_rollbacks += rolled_back > 0u && g_failed == before ? 1 : 0;
    };
    expect("no fault", 0u, [](uint32_t, Faults&) {});
    expect("one rank reads another token", 1u, [](uint32_t rank, Faults& f) {
        if (rank == 2u) f.read = [](auto t, auto) { t[1] = (t[1] + 1u) % kVocab; };
    });
    expect("one rank fails its read", 1u, [](uint32_t rank, Faults& f) { f.fail_read = rank == 0u; });
    // Ahead of the doorbell nobody rings: a decline without a restore.
    const auto runs = run_ranks(61u, [](uint32_t rank, Faults& f) { f.fail_layer = rank == 1u ? 23 : -1; });
    bool       ok   = true;
    for (const RankRun& r : runs) {
        ok = ok && !r.failed && r.rolled_back == 0u && r.sim->card.doorbells == runs[0].sim->card.doorbells;
        compare(a, want, *r.sim, r.chats, "ranks, one cannot build");
    }
    check(ok, "ranks, one cannot build: no rank rings alone");
    g_rollbacks += ok ? 1 : 0;
    // A rank that cannot prove its restore stops every rank.
    const auto stopped = run_ranks(61u, [](uint32_t rank, Faults& f) { f.fail_read = f.no_restore = rank == 3u; });
    ok                 = std::all_of(stopped.begin(), stopped.end(), [](const RankRun& r) { return r.failed; });
    check(ok, "ranks, one restore unproven: every rank stops");
    g_rollbacks += ok ? 1 : 0;
}

// ---- One step, one doorbell ----

struct FlatRow {
    uint32_t rows, before, on_card, listed;
    double   saved_ms;
};
std::vector<FlatRow> g_flat;

CompactSlots slots_of(SimRank& sim, const std::vector<uint32_t>& base, bool on_card) {
    CompactSlots s;
    s.attention     = [&sim, &base](const Place& at, std::string*) { return sim.patch(at.step, at.layer, 0u, base, false); };
    s.experts       = [&sim, &base, on_card](const Place& at, std::string*) { return sim.patch(at.step, at.layer, 1u, base, !on_card); };
    s.route_on_card = on_card;
    return s;
}

FlatSource direct_layers(SimRank& sim, const std::vector<uint32_t>& base, int fail_layer = -1) {
    FlatSource s;
    s.fill = [&sim, &base, fail_layer](const Place& at, Listed& out, std::string*) {
        if (int(at.layer) == fail_layer) return false;
        out.segments.push_back({sim.patch(at.step, at.layer, 0u, base, false), at.layer, 1u, 0u, true});
        return true;
    };
    return s;
}

std::vector<uint32_t> rows_of(SimRank& sim, uint64_t seed, uint32_t rows) {
    std::vector<uint32_t> base(rows), slots(rows), tokens(rows);
    for (uint32_t r = 0u; r < rows; ++r) slots[r] = r, tokens[r] = uint32_t(mix(seed, r) % kVocab), base[r] = 20u + r % 11u;
    sim.feed(slots, tokens);
    return base;
}

bool in_order(const SimRank& sim) {
    if (sim.order.size() != size_t(kLayers) * sim.parts) return false;
    for (uint32_t i = 0u; i < sim.order.size(); ++i) {
        if (!(sim.order[i] == SimRank::Ran{0u, i / sim.parts, i % sim.parts})) return false;
    }
    return true;
}

// One flattened step against the ordinary one: order, barriers, tokens. The doorbells it took.
uint64_t flat_against_ordinary(uint32_t rows, bool on_card) {
    const std::string what = "flat b=" + std::to_string(rows) + (on_card ? " route on card" : " route listed");
    const uint32_t    parts = rows <= kMaxDirectRows ? 1u : 2u;
    SimRank           a(71u, parts), b(71u, parts);
    a.ordinary_step(rows_of(a, 71u, rows));
    const auto base = rows_of(b, 71u, rows);
    Doorbells  counts;
    std::string why;
    const FlatSource source = parts == 1u ? direct_layers(b, base) : compact_source(slots_of(b, base, on_card));
    const FlatShape  shape  = parts == 1u ? FlatShape{} : compact_shape(true);
    check(flat_step(b.card, source, shape, {}, counts, why) == Flat::ran, what + " ran " + why);
    check(in_order(b) && b.card.barriers == size_t(kLayers) * parts, what + ": layers 0..39 in order, a barrier pair each");
    check(b.card.bad_packets.empty(), what + ": every dispatch inside its barriers");
    check(a.token_out[0] == b.token_out[0] && a.kv == b.kv, what + ": the ordinary tokens and keys");
    check(counts.rung == b.card.doorbells && counts.chains == a.card.doorbells, what + ": counted as rung");
    check(b.card.largest_chain <= DoorbellLimits{}.chain_bytes, what + ": a chain's command bytes " + std::to_string(b.card.largest_chain));
    return counts.rung;
}

void test_flat_steps() {
    for (uint32_t rows : {6u, 12u, 24u, 48u, 64u}) {
        const uint32_t before = kLayers * (rows <= kMaxDirectRows ? 1u : 2u);
        const uint64_t card = flat_against_ordinary(rows, true), listed = flat_against_ordinary(rows, false);
        check(card == 1u, "one doorbell at b=" + std::to_string(rows));
        check(listed == (rows <= kMaxDirectRows ? 1u : kLayers + 1u), "a doorbell a read back at b=" + std::to_string(rows));
        g_flat.push_back({rows, before, uint32_t(card), uint32_t(listed), SubmitCost{}.saved_ms({card, before, 1u, 1u})});
    }
}

// The experts listed from last step's route under one doorbell would run the wrong experts: why the read back is a gate.
void test_readback_gate() {
    SimRank    a(72u, 2u), b(72u, 2u), c(72u, 2u);
    a.ordinary_step(rows_of(a, 72u, 24u));
    auto       base = rows_of(b, 72u, 24u);
    Doorbells  counts;
    std::string why;
    check(flat_step(b.card, compact_source(slots_of(b, base, false)), compact_shape(false), {}, counts, why) == Flat::declined &&
              why.find("computed before it") != std::string::npos && b.card.doorbells == 0u,
          "a host listed route refuses the one doorbell: " + why);
    base               = rows_of(c, 72u, 24u);
    CompactSlots wrong = slots_of(c, base, false);
    wrong.route_on_card = true;  // a lie: the chains hold what the host read before the step
    check(flat_step(c.card, compact_source(std::move(wrong)), compact_shape(false), {}, counts, why) == Flat::ran, "the ungated step runs");
    check(a.token_out[0] != c.token_out[0], "and brings other tokens");
}

void test_flat_refusals() {
    const auto turn = [](const char* name, const std::function<void(FlatSource&, FlatShape&, DoorbellLimits&)>& spoil, Flat want) {
        SimRank     sim(73u);
        const auto  base   = rows_of(sim, 73u, 6u);
        FlatSource  source = direct_layers(sim, base);
        FlatShape   shape;
        DoorbellLimits limits;
        Doorbells   counts;
        std::string why;
        uint32_t    aborts = 0u;
        source.abort = [&aborts](const std::string&) { ++aborts; };
        spoil(source, shape, limits);
        const uint64_t before = sim.card.compute_cg_target();
        const Flat     end    = flat_step(sim.card, source, shape, limits, counts, why);
        const bool     ok     = end == want && !why.empty() && sim.card.doorbells == 0u && sim.card.compute_cg_target() == before &&
                        aborts == (want == Flat::failed ? 1u : 0u);
        check(ok, std::string("flat refusal, ") + name + ": " + why);
        g_rollbacks += ok ? 1 : 0;
        if (want == Flat::failed) return;
        SimRank a(73u);
        a.ordinary_step(rows_of(a, 73u, 6u));
        sim.order.clear();
        sim.ordinary_step(base);
        check(a.token_out[0] == sim.token_out[0] && a.kv == sim.kv, std::string("flat refusal, ") + name + ": the ordinary step goes on");
    };
    using S = FlatSource&;
    const auto change = [](std::function<void(const Place&, Listed&)> edit) {
        return [edit](S s, FlatShape&, DoorbellLimits&) {
            s.fill = [fill = s.fill, edit](const Place& at, Listed& out, std::string* err) {
                const bool ok = fill(at, out, err);
                edit(at, out);
                return ok;
            };
        };
    };
    turn("cancelled at layer 17", [](S s, FlatShape&, DoorbellLimits&) {
        s.fill = [fill = s.fill](const Place& at, Listed& out, std::string* err) { return at.layer != 17u && fill(at, out, err); };
    }, Flat::declined);
    turn("a dropped layer", change([](const Place& at, Listed& out) { if (at.layer == 9u) out.segments.clear(); }), Flat::declined);
    turn("a skipped layer", change([](const Place& at, Listed& out) { if (at.layer == 9u) out.segments[0].layer = 10u; }), Flat::declined);
    turn("a layer past the last", change([](const Place& at, Listed& out) { if (at.layer == 39u) out.segments[0].finishes = 2u; }), Flat::declined);
    turn("an empty chain", change([](const Place& at, Listed& out) { if (at.layer == 5u) out.segments[0].chain = nullptr; }), Flat::declined);
    turn("one image twice", change([first = std::make_shared<const ::ge::PreparedChain*>()](const Place& at, Listed& out) {
        if (at.layer == 0u) *first = out.segments[0].chain;
        if (at.layer == 1u) out.segments[0].chain = *first;
    }), Flat::declined);
    turn("more sums than banks", change([](const Place&, Listed& out) { out.segments[0].sums = 4u; }), Flat::declined);
    turn("more chains than a submit packs", [](S, FlatShape&, DoorbellLimits& l) { l.ring_bytes = 4096u; }, Flat::declined);
    turn("the shape's sums", [](S, FlatShape& s, DoorbellLimits&) { s.sums = 129u; }, Flat::declined);
    turn("staged sends, then a cancel", [](S s, FlatShape&, DoorbellLimits&) {
        s.fill = [fill = s.fill](const Place& at, Listed& out, std::string* err) {
            out.staged = true;
            return at.layer != 3u && fill(at, out, err);
        };
    }, Flat::failed);
}

// ---- Direct decode's own segments ----

struct Exchange {
    uint32_t              seq = 0u, staged = 0u;
    std::vector<uint32_t> committed;
    uint64_t              target = 0u;
    uint32_t              aborts = 0u;

    cc::SumChainCard card(SimCard& on) {
        cc::SumChainCard c;
        c.prepare_batch_fn = [this](const uint64_t*, const uint64_t*, uint32_t n, size_t, std::vector<cc::SumChainSlotPatch>& out, std::string*) {
            out.assign(n, {});
            for (auto& p : out) p.bank = seq++ % cc::kSumChainRingBanks;
            staged += n;
            return true;
        };
        c.commit_target_fn = [this, &on](const std::vector<cc::SumChainSlotPatch>& patches) {
            for (const auto& p : patches) committed.push_back(p.bank);
            target = on.last_async_chain_target();
        };
        c.abort_collective_fn = [this](const std::string&) { ++aborts; };
        return c;
    }
};

using DirectSegment = dd::SingleChainCompiledSegment;

// The segments production plans for a rank of DeepSeek V4.1 with every hook, over chains that run their sublayers.
std::vector<DirectSegment> plan_direct(SimRank& sim, const std::vector<uint32_t>& base, bool taps) {
    const banz::dsv41::DirectDecodeDims dims{};
    const auto& k = dims.layers;
    std::vector<bool> split(dims.num_layers);
    for (uint32_t l = 0u; l < dims.num_layers; ++l) split[l] = k.has(k.kv_source | k.index_source, l);
    std::vector<DirectSegment> out;
    for (const auto& p : dd::whole_chain::plan_segments(dims, true, true, true, taps, true, split, dims.num_layers)) {
        DirectSegment seg;
        seg.pre_hooks = p.pre_hooks, seg.steps = p.steps;
        for (const auto& st : p.steps) {
            if (cc::is_sum_step(st.kind)) seg.ar_src_vas.push_back(1u), seg.ar_dst_vas.push_back(2u);
            seg.layers_completed += st.kind == cc::SumChainStepKind::kFfnAr ? 1u : 0u;
        }
        seg.chain.prepared = sim.card.make([&sim, &base, steps = p.steps] {
            for (const auto& st : steps) {
                if (st.kind == cc::SumChainStepKind::kFfnAr) sim.experts(0u, st.layer_id, {});
                if (st.kind == cc::SumChainStepKind::kAttnAr) sim.attention(0u, st.layer_id, base);
            }
        });
        out.push_back(std::move(seg));
    }
    return out;
}

void test_direct_segments() {
    for (const bool taps : {true, false}) {
        SimRank a(81u), b(81u);
        a.ordinary_step(rows_of(a, 81u, 6u));
        const auto base     = rows_of(b, 81u, 6u);
        auto       segments = plan_direct(b, base, taps);
        Exchange   exchange;
        const cc::SumChainCard card = exchange.card(b.card);
        std::vector<::ge::PreparedChain> hook_chains;
        hook_chains.reserve(64u);
        std::vector<std::pair<uint32_t, int>> hooks_ran;
        const auto hook = [&](const cc::SumChainHookEvent& hk, Listed& out, std::string*) {
            hook_chains.push_back(b.card.make([&hooks_ran, hk] { hooks_ran.push_back({hk.layer_id, int(hk.kind)}); }));
            out.segments.push_back({&hook_chains.back(), hk.layer_id, 0u, 0u, false});
            return true;
        };
        uint32_t   patched = 0u;
        const auto patch   = [&](DirectSegment&, const std::vector<cc::SumChainSlotPatch>&, std::string*) { return ++patched > 0u; };
        SumSegments<DirectSegment> direct(segments, card, 6u * 5120u, hook, patch);
        Doorbells   counts;
        std::string why;
        const FlatSource  source = direct.source();
        const std::string what   = taps ? "direct segments, tapped rank" : "direct segments";
        check(flat_step(b.card, source, direct.shape(), {}, counts, why) == Flat::ran, what + " ran " + why);
        check(a.token_out[0] == b.token_out[0] && a.kv == b.kv, what + ": the ordinary tokens and keys");
        check(!taps || segments.size() == 14u, what + ": the live log's 14 segments, planned " + std::to_string(segments.size()));
        check(b.card.doorbells == 1u && counts.chains == segments.size() + hook_chains.size(), what + ": one doorbell for segments and hooks");
        check(patched == segments.size() && direct.shape().sums == 80u && exchange.staged == 80u, what + ": 80 sums staged");
        check(exchange.committed.size() == 80u && exchange.target == 100u + counts.chains, what + ": their banks held to the batch's target");
        check(!hooks_ran.empty() && hooks_ran.front().first == 0u && hooks_ran.back().first == kLayers, what + ": inputs first, head last");
        std::printf("DIRECT b=6 taps=%d segments=%zu hooks=%zu chains=%llu doorbells=%llu\n", int(taps), segments.size(), hook_chains.size(),
                    static_cast<unsigned long long>(counts.chains), static_cast<unsigned long long>(counts.rung));
    }
    // A segment whose patch refuses behind its staged sends: the peers hear of it and the step stops.
    SimRank    b(82u);
    const auto base     = rows_of(b, 82u, 6u);
    auto       segments = plan_direct(b, base, true);
    Exchange   exchange;
    const cc::SumChainCard card = exchange.card(b.card);
    uint32_t   patched = 0u;
    SumSegments<DirectSegment> direct(segments, card, 6u * 5120u, nullptr, [&](auto&, const auto&, std::string*) { return ++patched < 4u; });
    for (auto& s : segments) s.pre_hooks.clear();
    Doorbells   counts;
    std::string why;
    const FlatSource source = direct.source();
    const bool ok = flat_step(b.card, source, direct.shape(), {}, counts, why) == Flat::failed && exchange.aborts == 1u &&
                    b.card.doorbells == 0u && exchange.committed.empty();
    check(ok, "a refused patch behind staged sends stops the step: " + why);
    g_rollbacks += ok ? 1 : 0;
}

// TP4 puts 80 sums in a step and the ring has 128 banks: no window there, and one as soon as the ring holds its sums.
void test_window_sum_ring() {
    for (const auto& [banks, count] : {std::pair{128u, 0u}, {160u, 2u}, {240u, 3u}, {320u, 4u}}) {
        SimRank         sim(83u);
        Window<SimCard> win(sim.card, 1u);
        Bench           bench{sim};
        bench.sums_per_layer = 2u;
        WindowPort port      = bench.port();
        port.limits.sum_banks = banks;
        Chats      one = make_chats(83u, 1u);
        const Turn t   = window_turn(win, bench, port, open_chats(one), 4u);
        check(t.end == (count == 0u ? Flat::declined : Flat::ran) && one[0].made.size() == count && sim.card.doorbells == (count ? 1u : 0u),
              "ring of " + std::to_string(banks) + " banks: " + std::to_string(count) + " steps " + t.why);
        check(win.counts().rung == sim.card.doorbells && win.counts().steps == count, "and counted so");
    }
}

void test_window_needs() {
    const auto declined = [](const char* name, const std::function<void(WindowPort&)>& spoil, ms::Setting setting = {4u, true}) {
        SimRank         sim(84u);
        Window<SimCard> win(sim.card, 1u);
        Bench           bench{sim};
        WindowPort      port = bench.port();
        spoil(port);
        Chats one = make_chats(84u, 1u);
        feed(sim, open_chats(one), bench.base);
        const std::vector<ms::Request> asks{one[0].request()};
        std::array<ChatTokens, 1> out{};
        std::string why;
        check(win.run(setting, asks, port, out, why) == Flat::declined && sim.card.doorbells == 0u && win.single_allowed(),
              std::string("no window: ") + name);
    };
    declined("the switch is off", [](WindowPort&) {}, ms::parse(nullptr));
    declined("a bad switch", [](WindowPort&) {}, ms::parse("junk"));
    declined("the card feeds no token", [](WindowPort& p) { p.token_feed = false; });
    declined("no restore", [](WindowPort& p) { p.restore = nullptr; });
    declined("four ranks without a vote", [](WindowPort& p) { p.world = 4u; });
    declined("the ranks plan apart", [](WindowPort& p) { p.world = 4u, p.agree = [](uint64_t) { return false; }; });
    declined("a read back inside", [](WindowPort& p) { p.shape.split = true, p.source.reads_back = [](const Place& at) { return at.layer == 3u; }; });
}

void test_core_units() {
    ms::Request r{10u, 18u, 8u, 8u, 100u, {}, {}, false, true};
    for (const uint64_t units : {uint64_t(1u), uint64_t(80u), uint64_t(0u), UINT64_MAX}) {
        ms::Replay replay(7u);
        const auto t = replay.begin({2u}, r).value();
        check(replay.append(t, 0u) && replay.append(t, 1u), "two steps");
        const bool armed = replay.arm(t, 20u, units);
        check(armed == (units == 1u || units == 80u), "arm by " + std::to_string(units));
        const std::array<uint32_t, 2> ids{1u, 2u};
        if (armed) check(replay.verify(t, 20u + units, {t, ids, 12u, ms::End::full, true}), "verified at its own target");
    }
}

// ---- The rank's lane, and the host time of a flattened step ----

void test_lane() {
    SimRank    a(91u), sim(91u);
    a.ordinary_step(rows_of(a, 91u, 6u));
    const auto base = rows_of(sim, 91u, 6u);
    FlatLane<SimCard> lane;
    std::string       err;
    lane.setting = ms::parse(nullptr);
    lane.bind    = [&](uint32_t rows, FlatSource& s, FlatShape&) { return rows <= kMaxDirectRows && (s = direct_layers(sim, base), true); };
    check(lane.launch(sim.card, 6u, err) == Flat::declined && sim.card.doorbells == 0u, "off by default");
    lane.setting = ms::parse("2");
    check(lane.launch(sim.card, 24u, err) == Flat::declined && err.empty(), "a bucket without chains is left alone");
    check(lane.launch(sim.card, 6u, err) == Flat::ran && a.token_out[0] == sim.token_out[0] && sim.card.doorbells == 1u, "on");
    sim.card.lose_wait = true;
    check(lane.launch(sim.card, 6u, err) == Flat::failed && !err.empty(), "a stopped step names itself: " + err);
}

// The median time of `run`; `after` is not timed.
double median_us(const std::function<void()>& run, const std::function<void()>& after) {
    std::vector<double> us;
    for (int i = 0; i < 301; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        run();
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        after();
    }
    std::nth_element(us.begin(), us.begin() + 150, us.end());
    return us[150];
}

// Host time to encode and queue 80 chains, on kept chains (no patch, no model run in it).
void time_host_side() {
    SimCard card;
    std::vector<::ge::PreparedChain> chains;
    for (uint32_t i = 0u; i < 2u * kLayers; ++i) chains.push_back(card.make([] {}));
    FlatSource s;
    s.fill = [&chains](const Place& at, Listed& out, std::string*) {
        out.segments.push_back({&chains[at.layer * 2u + at.part], at.layer, at.part, 0u, true});
        return true;
    };
    FlatShape shape = compact_shape(false);
    Doorbells counts;
    std::string why;
    const auto   drain = [&] { (void)card.wait_chain(&why); };
    const double flat  = median_us([&] {
        FlatChain<SimCard> chain(card, s, shape, {}, counts);
        check(chain.build({}, &why) && chain.ring(&why), "timed flat step " + why);
    }, drain);
    const double each  = median_us([&] {
        for (const auto& c : chains) (void)card.launch_chain_async(c, &why);
    }, drain);
    std::printf("HOST chains=80 one_doorbell_us=%.1f doorbell_a_chain_us=%.1f (packets only, no card's submit)\n", flat, each);
}

void report() {
    const SubmitCost cost;
    std::printf("DOORBELLS reference=one doorbell a chain, %.3f us each (upper bound, desk1_arc fit)\n", cost.doorbell_us);
    for (const FlatRow& f : g_flat) {
        std::printf("DOORBELLS b=%u before=%u after_route_on_card=%u after_route_listed=%u submit_ms_saved_route_on_card=%.3f\n", f.rows,
                    f.before, f.on_card, f.listed, f.saved_ms);
    }
    std::printf("PARITY sequences=%llu mismatches=%llu windows=%llu tokens=%llu\n", static_cast<unsigned long long>(g_parity.sequences),
                static_cast<unsigned long long>(g_parity.mismatches), static_cast<unsigned long long>(g_parity.windows),
                static_cast<unsigned long long>(g_parity.tokens));
    std::printf("ROLLBACK cases_passed=%d\n", g_rollbacks);
    std::printf("%s checks=%d failed=%d\n", g_failed == 0 ? "PASS" : "FAIL", g_checks, g_failed);
}

}  // namespace

// The real card has every call the adapter makes.
template class banz::dsv41::multistep::FlatChain<::ge::DirectScalCard>;
template class banz::dsv41::multistep::Window<::ge::DirectScalCard>;
template struct banz::dsv41::multistep::FlatLane<::ge::DirectScalCard>;

int main() {
    test_core_units();
    test_plain_parity();
    test_terminal_steps();
    test_boundaries();
    test_rollbacks();
    test_cut_position();
    test_failed_cut();
    test_single_only_recovery();
    test_rank_consensus();
    test_flat_steps();
    test_readback_gate();
    test_flat_refusals();
    test_direct_segments();
    test_window_sum_ring();
    test_window_needs();
    test_lane();
    time_host_side();
    report();
    return g_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
