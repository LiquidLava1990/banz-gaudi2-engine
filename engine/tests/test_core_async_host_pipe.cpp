// SPDX-License-Identifier: Apache-2.0
// CTest core_async_host_pipe: BANZ_CORE_ASYNC_HOST_PIPE (core/async_host_pipe.hpp). The two parts alone: a prepared step
// is taken for its own key only, a build that throws or is cancelled costs nothing, lines leave in their order and all of
// them. Then what uses them, held against the same without: the tables of a session's launches on the toy card, the row
// decoder on simulated memory with a cancel between its steps, and a chat's token lines before its last one.
#include "banz/core/async_host_pipe.hpp"
#include "banz/core/decoder/card_room.hpp"
#include "banz/core/decoder/decoder_crew.hpp"
#include "banz/core/decoder/decoder_rank.hpp"
#include "banz/core/decoder/decoder_routes.hpp"
#include "banz/core/decoder/decoder_serve.hpp"
#include "banz/rank_reduce.hpp"
#include "again.hpp"
#include "core_session_toy.hpp"
#include "functional_port.hpp"
#define check decoder_check  // the decoder's rig counts its own
#include "decoder_serve_rig.hpp"
#undef check

#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <random>
#include <stdexcept>
#include <thread>

namespace {

namespace pipe = banz::core::pipe;
namespace cs   = banz::core::session;
using toy::check;
using Prep = pipe::NextPrep<int, std::vector<int>>;

bool fill(const int& key, std::vector<int>& out) { return out.assign(1000u, key), true; }

void one_step_ahead() {
    Prep p;
    check(p.take(1) == nullptr, "nothing prepared");
    p.start(1, fill);
    std::vector<int>* front = p.take(1);
    check(front != nullptr && *front == std::vector<int>(1000u, 1), "the step it was made for");
    p.start(2, fill);  // the back buffer: the running step's stays as it is until the next take
    p.cancel();
    check(*front == std::vector<int>(1000u, 1), "the running step's tables are not touched");
    check(p.take(2) == nullptr, "cancelled");
    p.start(3, fill);
    check(p.take(4) == nullptr && p.take(3) == nullptr, "another step: made there, and the old one is gone");
    p.start(5, fill), p.start(6, fill);
    front = p.take(6);
    check(front != nullptr && front->front() == 6, "the later of two");
    check(p.hits() == 2u && p.misses() == 4u, "counted");
}

void builds_that_fail() {
    Prep p;
    p.start(1, [](const int&, std::vector<int>&) -> bool { throw std::runtime_error("toy"); });
    check(p.take(1) == nullptr, "a build that threw is not taken");
    p.start(2, [](const int&, std::vector<int>&) { return false; });
    check(p.take(2) == nullptr, "nor one that said no");
    p.start(3, fill);
    check(p.take(3) != nullptr, "the next one is");
    std::atomic<bool> ended{false};
    {
        Prep q;
        q.start(1, [&](const int&, std::vector<int>&) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            return ended = true, true;
        });
    }
    check(ended, "the end of the owner waits for its build");
}

// The build runs beside its caller: the caller gets on while it is held, and take() waits for it.
void beside_the_caller() {
    Prep               p;
    std::promise<void> go;
    std::atomic<bool>  built{false};
    p.start(7, [&, held = go.get_future().share()](const int& k, std::vector<int>& out) {
        held.wait();
        return built = true, fill(k, out);
    });
    check(!built, "start() returns before the build ends");
    go.set_value();
    check(p.take(7) != nullptr && built, "take() waits for it");
}

void many_steps() {  // hits, misses and cancels in any order: what is taken is always the step's own
    Prep         p;
    std::mt19937 rng(5u);
    bool         right = true;
    for (int step = 0; step < 5000; ++step) {
        const int guess = step + int(rng() % 8u == 0u);
        p.start(guess, fill);
        if (rng() % 16u == 0u) p.cancel();
        const std::vector<int>* got = p.take(step);
        right = right && (got == nullptr || (got->front() == step && got->back() == step)) && (got == nullptr || guess == step);
    }
    check(right && p.hits() > 3500u, std::to_string(p.hits()) + " of 5000 steps were ready");
}

void lines() {
    std::string text;
    size_t      most = 0u;
    {
        pipe::LogBehind log([&](const std::string& s) { text += s; }, 64u);
        for (int i = 0; i < 5000; ++i) {
            log.add([i] { return std::to_string(i) + "\n"; });
            most = std::max(most, log.waiting());
        }
        log.drain();
        check(log.waiting() == 0u, "drained");
        std::string want;
        for (int i = 0; i < 5000; ++i) want += std::to_string(i) + "\n";
        check(text == want, "every line once, in its order");
        log.add([]() -> std::string { throw std::runtime_error("toy"); });
        log.add([] { return std::string("after\n"); });
        log.drain();
        check(text == want + "after\n", "a line that throws takes no other with it");
        log.add([] { return std::string("last\n"); });
    }
    check(text.size() > 5u && text.substr(text.size() - 5u) == "last\n", "the end writes the rest");
    check(most <= 64u, "at most 64 wait: " + std::to_string(most));
}

// ---- a session's launches ----

struct Rules {
    bool row(const toy::Kv&, int32_t, bool, std::vector<int32_t>&, std::vector<int32_t>&, std::string& err) const {
        return (err = "the whole slab asks no row", false);
    }
};
using Bucket = cs::BucketPlan<toy::Views, toy::Driver, toy::Write>;

struct PipeRank : toy::Rank {
    std::unordered_map<uint32_t, std::unique_ptr<Bucket>> buckets;
    std::unique_ptr<cs::MetaPrep>                         meta_prep;
};

template <class R>
struct Side {
    toy::Config cfg;
    R           r;
    Bucket      b;
    std::string err;
    Side() {
        cfg.max_slots = 3u, cfg.positions = 4096u;
        check(toy::open(r, cfg, err), "toy memory: " + err);
        const cs::TakeFn take = [&](uint64_t n) { return r.card.alloc(n, err); };
        check(cs::bucket_views(r.views, r.list_slice, 4u, take, 16u, b, err), "bucket views: " + err);
    }
    ~Side() {
        if constexpr (requires { r.meta_prep; }) {
            if (r.meta_prep != nullptr) r.meta_prep->cancel();
        }
    }
    std::vector<int32_t> step(const std::vector<int32_t>& positions, bool defer = false, const std::vector<uint32_t>* tree = nullptr) {
        check(cs::write_batch_meta(r, b, positions, true, Rules{}, err, defer, tree), "tables: " + err);
        if (defer) check(cs::put_deferred_meta(r, b, true, positions.data(), positions.size(), err), "sent: " + err);
        std::vector<int32_t> v(b.slab->size() / 4u);
        std::memcpy(v.data(), r.card.d.at(b.meta_va), v.size() * 4u);
        return v;
    }
};

// The card's tables of 400 steps, chats that go on, start anew, end and go back, a tree and a late copy among them.
void session_tables() {
    Side<PipeRank>  ahead;
    Side<toy::Rank> plain;
    check(ahead.b.spare != nullptr, "the second slab");
    std::vector<int32_t> pos = {9, 0, 300, -1};
    std::mt19937         rng(3u);
    bool                 same = true, still = true;
    for (int step = 0; step < 400; ++step) {
        const bool                  late = rng() % 16u == 0u, branched = !late && rng() % 16u == 0u;
        const std::vector<uint32_t> tree = {0u, 5u, 0u, 0u};
        same = same && ahead.step(pos, late, branched ? &tree : nullptr) == plain.step(pos, late, branched ? &tree : nullptr);
        const std::vector<uint8_t> live(ahead.b.slab->data(), ahead.b.slab->data() + ahead.b.slab->size());
        cs::prepare_next_meta(ahead.r, ahead.b, pos);
        if (rng() % 8u == 0u && ahead.r.meta_prep != nullptr) ahead.r.meta_prep->cancel();  // a step that failed or was cancelled
        still = still && std::equal(live.begin(), live.end(), ahead.b.slab->data());
        pos = cs::next_positions(pos);
        if (rng() % 8u == 0u) pos[rng() % 3u] = int32_t(rng() % 2000u);
        if (rng() % 16u == 0u) pos[rng() % 3u] = -1;
    }
    check(same, "the card holds the same tables with and without");
    check(still, "the slab the running step reads is never written");
    check(ahead.r.meta_prep != nullptr && ahead.r.meta_prep->hits() > 100u, "steps were ready");
    if (ahead.r.meta_prep != nullptr) {
        std::printf("[INFO] session: %llu of 400 steps had their tables ready\n", static_cast<unsigned long long>(ahead.r.meta_prep->hits()));
    }
}

// ---- parts run in a process of their own ----

int tables_part() { return session_tables(), toy::g_fails; }

int lines_part() {
    ::dup2(1, 2);
    std::string name = "a name that goes";
    for (int i = 0; i < 200; ++i) pipe::log_line("[PROF] step=%d ms=%.2f of=%s\n", i, i * 0.5, name);
    name = "gone";
    pipe::drain_log();
    std::_Exit(0);  // as the runners end
}

int exit_part() {
    ::dup2(1, 2);
    for (int i = 0; i < 200; ++i) pipe::log_line("[PROF] step=%d\n", i);
    return 0;  // main's end drains
}

// Chats on the row decoder, one cancelled while it writes: the texts, then on stderr the steps that were ready.
int texts_part() {
    Shape m;
    m.theta = {500000.0, 0.0};
    Engine  e(m, 1u);
    Session s(e, {});
    if (pipe::on()) s.wire.tokens_behind();
    for (uint32_t c = 0u; c < 5u; ++c) s.ask(c + 1u, prompt_of(c, m.vocab), "", 24u);
    for (int i = 0; i < 12; ++i) check(s.tick(), "a step");
    s.inbox.line("{\"cmd\":\"cancel\",\"id\":2}");
    check(s.finish(), "the chats end");
    s.wire.settle();
    for (const auto& [id, r] : s.replies) {
        std::printf("%llu %s", static_cast<unsigned long long>(id), r.end.c_str());
        for (const int32_t t : r.tokens) std::printf(" %d", t);
        std::printf("\n");
    }
    const uint64_t ready = e.rigs[0]->rank.prepared_steps();
    std::fprintf(stderr, "[INFO] decoder: %llu steps had their tables ready\n", static_cast<unsigned long long>(ready));
    check(pipe::on() ? ready >= 10u : ready == 0u, "steps ready: " + std::to_string(ready));
    return toy::g_fails + g_failures;
}

// Token lines wait behind a slow reader, and still every one stands before its chat's last line and in its order.
int wire_part() {
    std::string text;
    {
        serve::Wire w([&](const std::string& s) { std::this_thread::sleep_for(std::chrono::microseconds(200)), text += s + "\n"; });
        if (pipe::on()) w.tokens_behind();
        for (int chat = 0; chat < 20; ++chat) {
            for (int i = 0; i < 20; ++i) w.put_token("tok " + std::to_string(chat) + " " + std::to_string(i));
            w.put("done " + std::to_string(chat));
        }
        w.put_token("tok last");
        w.settle();
        check(text.size() > 9u && text.substr(text.size() - 9u) == "tok last\n", "settled");
    }
    std::printf("%s", text.c_str());
    return toy::g_fails;
}

void with_and_without() {
    const auto start = [](const char* part, const char* value) {
        return std::async(std::launch::async, [=] { return again::run(part, {{pipe::kSwitch, value}}); });
    };
    auto                                                               tables_run = start("tables", "1");
    std::map<std::string, std::array<std::future<again::Out>, 2u>> runs;
    for (const char* part : {"lines", "exit", "texts", "wire"}) runs[part] = {start(part, "0"), start(part, "1")};
    for (auto& [part, both] : runs) {
        const again::Out off = both[0].get(), on = both[1].get();
        check(off.code == 0 && on.code == 0, std::string(part) + ": " + off.text + on.text);
        check(off.text.size() > 200u && off.text == on.text, std::string(part) + ": the same with and without the switch");
    }
    const again::Out tables = tables_run.get();
    check(tables.code == 0, "a session's tables: " + tables.text);
    std::printf("%s", tables.text.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    const std::string part = argc > 1 ? argv[1] : "";
    if (part == "tables") return tables_part();
    if (part == "lines") return lines_part();
    if (part == "exit") return exit_part();
    if (part == "texts") return texts_part();
    if (part == "wire") return wire_part();
    check(!pipe::on(), "off when not set");
    one_step_ahead();
    builds_that_fail();
    beside_the_caller();
    many_steps();
    lines();
    with_and_without();
    return toy::done("core async host pipe");
}
