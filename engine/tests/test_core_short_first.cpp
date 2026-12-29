// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_SHORT_FIRST (banz/core/serve/short_first.hpp) in the request loop: a lone reader's short prompt piece is
// read first, so its last piece is a full one and the piece before it needs fewer upper layers. A fake stepper keeps,
// for every upper layer, the first row from which that layer's window is right; every last prompt row and every
// resumed row must find right windows. Real sizes: pieces of 2,048 rows, a window of 128, 1, 2 and 16 chats. No card.
#include "banz/core/serve/batch_loop.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace cs = banz::core::serve;

constexpr const char* kSwitch = "BANZ_CORE_SHORT_FIRST";
constexpr uint32_t    kPiece = 2048u, kSlots = 16u, kWindow = 128u, kRing = 2176u, kTaps = 160u;
constexpr uint32_t    kLayers = 40u, kUpper = 21u;
constexpr size_t      kVocab = 256u;

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

struct Launch {
    uint32_t rows = 0u, layers = 0u;
    std::vector<std::array<uint32_t, 3u>> parts;  // {slot, first position, rows}
};

// The upper layers' windows of each slot as a card holds them: layer j's keys are right from right[j] on (its input is
// right and it ran); a launch that stops below j leaves j's keys unwritten.
class WindowStepper final : public cs::BatchStepper {
public:
    std::vector<Launch>   launches;
    std::vector<uint64_t> resumed;
    std::vector<size_t>   hints;  // rows of each look ahead
    size_t                wrong = 0u;

    WindowStepper() : right_(kSlots), next_(kSlots, 0u) {}
    uint32_t                 max_prefix_truncate_room() const override { return kRing - kWindow - 17u; }
    uint64_t                 free_hbm_bytes() const override { return 48ull << 30; }
    banz::core::PromptLadder prompt_ladder() const override { return ladder_; }
    uint32_t                 prompt_piece_rows() const override { return kPiece; }
    void set_next_prefill_hint(std::span<const cs::BatchRow> rows, uint32_t) override {
        if (!rows.empty()) hints.push_back(rows.size());
    }
    bool reset_slot(uint32_t slot, std::string&) override {
        right_[slot].fill(0u);
        next_[slot] = 0u;
        return true;
    }
    bool resume_slot(uint32_t slot, std::span<const int32_t>, uint64_t at, bool, std::string&) override {
        resumed.push_back(at);
        uint32_t in = 0u;
        for (uint32_t j = kUpper; j < kLayers; ++j) {  // the resumed row reads the window's keys before it
            const uint32_t keys = std::max(in, right_[slot][j]);
            wrong += keys > 0u && keys + kWindow > at + 1u ? 1u : 0u;
            in = keys == 0u ? 0u : keys + kWindow - 1u;
        }
        next_[slot] = uint32_t(at);
        return true;
    }
    bool step_batch(const std::vector<cs::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& out,
                    std::string&) override {
        out.assign(rows.size(), {});
        Launch                             l{uint32_t(rows.size()), 0u, {}};
        std::vector<banz::core::LadderRow> need;
        for (const cs::BatchRow& r : rows) {
            need.push_back({uint32_t(r.ladder_from), uint64_t(r.position), r.want_logits});
            if (l.parts.empty() || l.parts.back()[0] != r.slot_id) {
                l.parts.push_back({r.slot_id, uint32_t(r.position), 0u});
            }
            ++l.parts.back()[2];
        }
        l.layers = banz::core::ladder_launch_layers(ladder_, need);
        for (const auto& p : l.parts) feed(p[0], p[1], p[2], l.layers);
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            wrong += top_right(rows[i].slot_id) > uint32_t(rows[i].position) ? 1u : 0u;
            out[i].assign(kVocab, 0.0f);
            out[i][size_t(rows[i].token + 1) % kVocab] = 10.0f;
        }
        launches.push_back(std::move(l));
        return true;
    }

private:
    // Rows [first, first + n) of `slot` through `layers` layers. Layer j's output is right a window less one after its
    // keys; a slot fed from 0 is right from 0.
    void feed(uint32_t slot, uint32_t first, uint32_t n, uint32_t layers) {
        wrong += first != next_[slot] ? 1u : 0u;
        next_[slot] = first + n;
        for (uint32_t j = layers; j < kLayers; ++j) right_[slot][j] = first + n;
    }
    // The first row whose top layer output is right.
    uint32_t top_right(uint32_t slot) const {
        uint32_t in = 0u;
        for (uint32_t j = kUpper; j < kLayers; ++j) {
            const uint32_t keys = std::max(in, right_[slot][j]);
            in                  = keys == 0u ? 0u : keys + kWindow - 1u;
        }
        return in;
    }

    banz::core::PromptLadder                   ladder_{kLayers, kUpper, kWindow, kTaps, 0u};
    std::vector<std::array<uint32_t, kLayers>> right_;
    std::vector<uint32_t>                      next_;
};

std::vector<int32_t> prompt(uint32_t len, int32_t seed) {
    std::vector<int32_t> ids(len);
    for (uint32_t i = 0u; i < len; ++i) ids[i] = int32_t((i * 7u + uint32_t(seed) * 31u + i / 97u) % 200u) + 10;
    return ids;
}

std::string enqueue(uint64_t id, const std::vector<int32_t>& ids, uint32_t tokens, const std::string& extra = "") {
    std::string s;
    for (const int32_t t : ids) s += (s.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + s + "],\"max_tokens\":" +
           std::to_string(tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[]," +
           "\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}" + extra + "}";
}

// A loop over a WindowStepper with the switch at `value` (nullptr: unset) and per launch ladder layers at `layers`.
struct Rig {
    WindowStepper            step;
    std::vector<std::string> frames;
    cs::Wire                 wire{[this](const std::string& l) { frames.push_back(l); }};
    cs::Inbox                inbox{wire, true, false};
    std::unique_ptr<cs::BatchLoop> loop;

    explicit Rig(const char* value, const char* layers = "3", uint32_t concurrent = kPiece) {
        cs::sched::SchedConfig cfg{};
        cfg.max_slots                        = kSlots;
        cfg.max_positions                    = 65536u;
        cfg.solo_prefill_budget              = kPiece;
        cfg.concurrent_prefill_budget        = concurrent;
        cfg.shortest_remaining_prefill_first = true;
        if (value != nullptr) ::setenv(kSwitch, value, 1);
        if (layers != nullptr) ::setenv("BANZ_CORE_LADDER_LAYERS", layers, 1);
        loop = std::make_unique<cs::BatchLoop>(step, wire, inbox, kVocab, cfg);
        ::unsetenv(kSwitch);
        ::unsetenv("BANZ_CORE_LADDER_LAYERS");
        loop->set_prefix_reuse(true);
        loop->set_max_batch_rows(kPiece);
    }
    bool idle() const { return loop->scheduler().empty() && loop->pending_count() == 0u; }
    void drain() {
        for (int i = 0; i < 4000; ++i) {
            check(loop->tick(), "tick ok");
            if (idle()) return;
        }
        check(false, "the loop drains");
    }
    void ask(uint64_t id, const std::vector<int32_t>& ids, uint32_t tokens = 2u, const std::string& extra = "") {
        inbox.line(enqueue(id, ids, tokens, extra));
    }
    // The prompt launches from launch `from` on, "rows/layers ...".
    std::string pieces(size_t from = 0u) const {
        std::string out;
        for (size_t i = from; i < step.launches.size(); ++i) {
            const Launch& l = step.launches[i];
            if (l.rows > kSlots) out += std::to_string(l.rows) + "/" + std::to_string(l.layers) + " ";
        }
        return out;
    }
};

std::string alone(uint32_t len, const char* value, const char* layers = "3") {
    Rig rig(value, layers);
    rig.ask(1u, prompt(len, 1));
    rig.drain();
    check(rig.step.wrong == 0u, std::to_string(len) + " tokens alone: every read finds a right window");
    return rig.pieces();
}

std::string repeat(const std::string& s, int n) {
    std::string out;
    while (n-- > 0) out += s;
    return out;
}

// alone(), spelled out for 13,975 tokens: a Rig made while the switch takes turns would follow the turns.
std::string order_14k(uint32_t side) {
    const std::string low = repeat("2048/21 ", side != 0u ? 4 : 5);
    return side != 0u ? "1792/21 " + low + "2048/27 1943/40 " : low + "2048/29 1687/40 ";
}

void test_one_chat() {
    for (const uint32_t len : {100u, 2047u, 2048u, 2049u, 4096u, 4600u, 14336u, 14337u, 14400u}) {
        check(alone(len, "1") == alone(len, nullptr), std::to_string(len) + " tokens: today's pieces");
    }
    const std::string low = "2048/21 ";
    check(alone(13975u, nullptr) == repeat(low, 5) + "2048/29 1687/40 ", "14K off: " + alone(13975u, nullptr));
    check(alone(13975u, "1") == "1792/21 " + repeat(low, 4) + "2048/27 1943/40 ", "14K on: " + alone(13975u, "1"));
    check(alone(39723u, nullptr) == repeat(low, 18) + "2048/35 811/40 ", "40K off: " + alone(39723u, nullptr));
    check(alone(39723u, "1") == "896/21 " + repeat(low, 17) + "2048/26 1963/40 ", "40K on: " + alone(39723u, "1"));
}

void test_switch_values() {
    const std::string off = alone(39723u, nullptr);
    for (const char* v : {"0", "", "2", "on"}) check(alone(39723u, v) == off, std::string("switch at '") + v + "': off");
    check(alone(39723u, "1", nullptr) == alone(39723u, nullptr, nullptr), "no layer cut by launch: today's pieces");
}

// Both orders in turns in one loop (BANZ_CORE_AB): the side at a prompt's admission is its order to its end.
void test_turns() {
    std::string why;
    check(cs::short_first::g_turns.open("0", "1", why), "the switch may take turns: " + why);
    Rig rig(nullptr);
    for (const uint32_t side : {0u, 1u, 1u, 0u}) {
        const size_t from = rig.step.launches.size();
        cs::short_first::g_turns.turn(side);
        rig.ask(from + 1u, prompt(13975u, int32_t(from) + 1), 1u);
        check(rig.loop->tick(), "tick ok");
        cs::short_first::g_turns.turn(1u - side);
        rig.drain();
        const std::string got = rig.pieces(from);
        check(got == order_14k(side), "side " + std::to_string(side) + ": " + got);
    }
    cs::short_first::g_turns.close();
}

// Every length over two whole pieces: as many launches as today, the same row buckets, never more layers in all.
void test_every_rest() {
    const auto bucket = [](uint32_t n) {
        for (const uint32_t b : {1u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 72u, 96u, 128u, 256u, 512u}) if (n <= b) return b;
        return 2048u;
    };
    for (uint32_t len = 6144u; len < 8192u; len += 37u) {
        Rig off(nullptr), on("1");
        for (Rig* r : {&off, &on}) {
            r->ask(1u, prompt(len, 1), 1u);
            r->drain();
        }
        uint32_t              layers[2] = {0u, 0u};
        std::vector<uint32_t> sizes[2];
        for (int k = 0; k < 2; ++k) {
            for (const Launch& l : (k == 0 ? off : on).step.launches) {
                layers[k] += l.layers;
                sizes[k].push_back(bucket(l.rows));
            }
            std::sort(sizes[k].begin(), sizes[k].end());
        }
        check(sizes[0] == sizes[1], std::to_string(len) + ": same launches and row buckets");
        check(layers[1] <= layers[0], std::to_string(len) + ": no more layers");
        check(on.step.wrong == 0u, std::to_string(len) + ": right windows");
    }
}

// The look ahead names the rows the next piece really has.
void test_next_piece_hint() {
    Rig rig("1");
    rig.ask(1u, prompt(13975u, 1), 1u);
    rig.drain();
    check(rig.step.hints.size() == 6u, "a look ahead after every piece but the last");
    for (size_t i = 0u; i < rig.step.hints.size() && i + 1u < rig.step.launches.size(); ++i) {
        check(rig.step.hints[i] == rig.step.launches[i + 1u].rows, "look ahead " + std::to_string(i));
    }
}

// Chats that come together share launches as today; no chat waits for more launches than today.
void test_many_chats() {
    for (const uint32_t chats : {2u, 16u}) {
        for (const uint32_t len : {100u, 2047u, 2048u, 2049u, 13975u, 39723u}) {
            if (chats == 16u && len > 20000u) continue;
            Rig off(nullptr), on("1");
            for (Rig* r : {&off, &on}) {
                for (uint32_t c = 0u; c < chats; ++c) r->ask(c + 1u, prompt(len, int32_t(c) + 1));
                r->drain();
            }
            const std::string what = std::to_string(chats) + " chats of " + std::to_string(len);
            check(on.pieces() == off.pieces(), what + ": today's launches");
            check(on.step.wrong == 0u && off.step.wrong == 0u, what + ": right windows");
        }
    }
}

// A chat that writes beside the reader cuts the reader's budget: today's pieces there.
void test_beside_a_writer() {
    std::string got[2];
    for (int k = 0; k < 2; ++k) {
        Rig rig(k == 0 ? nullptr : "1", "3", 512u);
        rig.ask(1u, prompt(40u, 3), 64u);
        for (int i = 0; i < 3; ++i) check(rig.loop->tick(), "writer tick");
        rig.ask(2u, prompt(6500u, 1));
        rig.drain();
        got[k] = rig.pieces();
        check(rig.step.wrong == 0u, "beside a writer: right windows");
    }
    check(got[0] == got[1], "beside a writer: today's pieces");
}

// The second question, a retry, an edited last message and another chat go on from where they do today.
void test_reuse() {
    const std::vector<int32_t> first = prompt(13975u, 1);
    std::vector<int32_t>       next = first, edit(first.begin(), first.begin() + 13400);
    std::vector<int32_t>       other(first.begin(), first.begin() + 9000);
    next.push_back((first.back() + 1) % int32_t(kVocab));
    for (int32_t t = 0; t < 300; ++t) next.push_back(20 + t % 90);
    for (int32_t t = 0; t < 300; ++t) edit.push_back(30 + t % 70), other.push_back(40 + t % 60);
    const std::string turn = ",\"last_turn_start\":13400";
    for (const auto& second : {next, first, edit, other}) {
        std::vector<uint64_t> resumed[2];
        for (int k = 0; k < 2; ++k) {
            Rig rig(k == 0 ? nullptr : "1");
            rig.ask(1u, first, 2u, turn);
            rig.drain();
            rig.ask(2u, second);
            rig.drain();
            resumed[k] = rig.step.resumed;
            check(rig.step.wrong == 0u, "second question of " + std::to_string(second.size()) + ": right windows");
        }
        check(resumed[0] == resumed[1], "second question of " + std::to_string(second.size()) + ": as much reused");
    }
}

// A cancel after `ticks` pieces, then the same prompt again: right windows, and the retry's pieces as a first read.
void test_cancel() {
    for (const int ticks : {1, 2, 6}) {
        Rig rig("1");
        rig.ask(1u, prompt(13975u, 1));
        for (int i = 0; i < ticks; ++i) check(rig.loop->tick(), "cancel tick");
        rig.inbox.line("{\"cmd\":\"cancel\",\"id\":1}");
        rig.drain();
        const size_t from = rig.step.launches.size();
        rig.ask(2u, prompt(13975u, 1));
        rig.drain();
        check(rig.step.wrong == 0u, "after a cancel: right windows");
        check(rig.step.resumed.empty() ? rig.pieces(from) == alone(13975u, "1") : true, "after a cancel: a first read");
    }
}

}  // namespace

int main() {
    ::setenv("BANZ_PROMPT_LADDER", "1", 1);  // read once
    test_one_chat();
    test_switch_values();
    test_turns();
    test_every_rest();
    test_next_piece_hint();
    test_many_chats();
    test_beside_a_writer();
    test_reuse();
    test_cancel();
    std::printf("test_core_short_first: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
