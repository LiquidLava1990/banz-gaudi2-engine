// SPDX-License-Identifier: Apache-2.0
// CTest core_card_pick: the greedy tokens the cards find (core/decoder/card_pick.hpp) against the host's search through
// the logits. The merge of parts and ranks on made up rows with ties, infinities and values that are not numbers; then
// chats on the serve loop on one card and on four: the same texts, drawn chats among them, and logits read back only for
// the rows that asked for them. Last BANZ_CORE_ONCARD_SAMPLE: its two launches behind the head name every row's token, read
// back as 4 bytes a row; without one of its kernels, or on more cards, no launch is added and the host finds the same
// tokens in the logits. The bits of every logit stay.
#include "decoder_serve_rig.hpp"

#include <cstdio>
#include <limits>
#include <unistd.h>

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
constexpr uint64_t kMem = 0x100000000ull, kText = 0x1000ull;

int32_t by_host(const std::vector<float>& row) {
    const auto it = std::max_element(row.begin(), row.end());
    return std::isfinite(*it) ? int32_t(it - row.begin()) : -1;
}

// One row's lists as the kernel leaves them, `ranks` equal parts of it.
int32_t by_cards(const std::vector<float>& row, uint32_t ranks) {
    const auto                words = static_cast<uint32_t>(row.size()) / ranks;
    std::vector<dec::RowPeak> of;
    for (uint32_t k = 0u; k < ranks; ++k) {
        std::vector<uint8_t>          mem(uint64_t(words) * 4u + dec::peak_bytes(1u), 0xFFu);
        banz::testing::FunctionalPort port([&](uint64_t va, uint64_t n) { return va >= kMem && va - kMem + n <= mem.size() ? &mem[va - kMem] : nullptr; });
        ge::TpcLaunchParams           p{};
        std::string                   err;
        const uint64_t                lists = uint64_t(words) * 4u;
        std::memcpy(mem.data(), row.data() + k * words, lists);
        port.name_kernel(kText, ge::kRowPeakKernel);
        const bool ok = dec::peak_launch({kMem, kMem + lists, 1u, words, words, k * words}, {kText, 1u, false}, p, &err) && port.launch_tpc_sync(p, nullptr, &err);
        if (!ok) return check(false, "the launch runs: " + err), -2;
        of.push_back(dec::peak_of(std::span<const uint8_t>(mem).subspan(lists), 1u, 0u));
    }
    return dec::picked(of);
}

void made_up_rows() {
    std::mt19937                    rng(5u);
    std::normal_distribution<float> d(0.0f, 4.0f);
    const auto                      row = [&] {
        std::vector<float> v(4096u);
        for (float& x : v) x = d(rng);
        return v;
    };
    std::vector<std::pair<std::string, std::vector<float>>> rows;
    for (int i = 0; i < 6; ++i) rows.emplace_back("random", row());
    const auto with = [&](const std::string& what, std::vector<std::pair<size_t, float>> put) {
        std::vector<float> v = row();
        for (const auto& [at, x] : put) v[at] = x;
        rows.emplace_back(what, std::move(v));
    };
    with("two equal ones in two parts", {{3000u, 99.0f}, {70u, 99.0f}});
    with("two equal ones in one part", {{65u, 99.0f}, {64u, 99.0f}});
    with("equal ones on two cards", {{1023u, 99.0f}, {1024u, 99.0f}});
    with("the last id", {{4095u, 99.0f}});
    with("no number first", {{0u, kNan}});
    with("no number later", {{0u, 99.0f}, {900u, kNan}, {2100u, kNan}});
    with("an infinity", {{77u, kInf}});
    rows.emplace_back("minus infinity all over", std::vector<float>(4096u, -kInf));
    rows.emplace_back("all below zero", std::vector<float>(4096u, -3.0f));
    for (const auto& [what, v] : rows) {
        for (const uint32_t ranks : {1u, 4u}) {
            const int32_t host = by_host(v), cards = by_cards(v, ranks);
            check(host == cards, what + " on " + std::to_string(ranks) + ": " + std::to_string(cards) + ", the host finds " + std::to_string(host));
        }
    }
}

struct Told {
    std::map<uint64_t, std::vector<int32_t>> texts;
    uint32_t                                 rows = 0u, read = 0u;  // logits rows, and those read back
};

constexpr const char *kCardPick = "BANZ_CORE_DECODER_CARD_PICK", *kSample = "BANZ_CORE_ONCARD_SAMPLE";

Told told(const Shape& m, uint32_t world, bool on_cards, const std::string& by = kCardPick) {
    if (on_cards) setenv(by.c_str(), "1", 1);
    Told   out;
    Engine e(m, world);
    if (on_cards) {
        e.stepper->pick_on_cards([&](std::span<const dec::StepRow> rows, uint32_t logit_rows, std::span<const uint8_t> full,
                                     std::vector<std::vector<float>>& logits, std::vector<int32_t>& picks, std::string* err) {
            out.rows += logit_rows;
            for (const uint8_t f : full) out.read += f;
            return e.crew.step_picked(rows, logit_rows, full, logits, picks, err);
        });
    }
    Session s(e, {});
    for (uint32_t c = 0u; c < 5u; ++c) {
        s.ask(c + 1u, prompt_of(c, m.vocab), c == 3u ? ",\"temperature\":0.8,\"seed\":11" : ",\"temperature\":0");
    }
    check(s.finish(), "the loop comes to its end");
    for (const auto& [id, r] : s.replies) out.texts[id] = r.tokens, check(r.end == "length", "chat " + std::to_string(id) + " ends: " + r.end);
    e.crew.stop();
    unsetenv(by.c_str());
    return out;
}

void same_texts() {
    Shape m;
    m.theta = {500000.0, 0.0, 500000.0};
    for (const uint32_t world : {1u, 4u}) {
        const Told host = told(m, world, false);
        for (const char* by : {kCardPick, kSample}) {  // on four cards kSample leaves the search to the host
            const Told        cards = told(m, world, true, by);
            const std::string at    = std::to_string(world) + " cards, " + by + ": ";
            check(host.texts.size() == 5u && host.texts == cards.texts, at + "the same five texts");
            check(cards.rows > 0u && cards.read < cards.rows, at + std::to_string(cards.read) + " of " + std::to_string(cards.rows) + " rows read back whole");
        }
    }
}

// A planted fault: the lists of another row or a shifted id must not pass for this row's.
void faults_seen() {
    std::vector<float> a(4096u, 0.0f), b(4096u, 0.0f);
    a[100] = 5.0f, b[3000] = 5.0f;
    check(by_cards(a, 1u) != by_host(b) && by_cards(b, 1u) == 3000, "another row's peak is seen");
}

// What `run` writes to stderr.
std::string log_of(const std::function<void()>& run) {
    std::FILE* file = std::tmpfile();
    if (file == nullptr) return check(false, "a file for the log"), "";
    std::fflush(stderr);
    const int kept = dup(2);
    dup2(fileno(file), 2);
    run();
    std::fflush(stderr);
    dup2(kept, 2), close(kept);
    std::string text;
    std::rewind(file);
    for (int c = std::fgetc(file); c != EOF; c = std::fgetc(file)) text += char(c);
    std::fclose(file);
    return text;
}

struct OneStep {
    std::vector<std::vector<float>> logits;
    std::vector<int32_t>            tokens;  // of peaks(); empty when it refuses
    std::vector<uint64_t>           reads;   // the sizes of what peaks() reads back
    std::map<std::string, int>      launches;
    uint64_t                        free_bytes = 0u;
    std::string                     log;
};

// A step of 6 rows, 3 with logits. `lost`: a kernel that is not loaded; `both`: the other card pick is on too.
OneStep one_step(const char* sample, const char* lost = nullptr, bool both = false) {
    Shape m;
    m.theta = {500000.0, 0.0, 500000.0};
    const MemorySource w(m);
    dec::RankOptions   o;
    o.context = 64u, o.slots = 2u, o.max_rows = 8u;
    Rig                          rig;
    std::string                  err;
    OneStep                      out;
    if (sample != nullptr) setenv(kSample, sample, 1);
    if (both) setenv(kCardPick, "1", 1);
    out.log = log_of([&] {
        check(rig.start(spec_text(m), w, o, err, [&](banz::weights::DmaOps& d) {
            d.read_back = [&out, read = d.read_back](uint64_t va, uint8_t* to, uint64_t n, std::string* e) { return out.reads.push_back(n), read(va, to, n, e); };
        }), "a rank: " + err);
        if (lost != nullptr) const_cast<ge::TpcKernelSlot*>(rig.rank.kernels().find(lost))->loaded = false;
        const std::vector<dec::StepRow> rows = rows_of(text_of(6u, 3u, m.vocab), 0u, 6u, 0);
        check(rig.rank.step(rows, 3u, rig.port, {}, {}, &err), "a step: " + err);
    });
    unsetenv(kSample), unsetenv(kCardPick);
    std::vector<dec::RowPeak> peaks;
    out.reads.clear();
    if (rig.rank.peaks(3u, peaks, &err)) for (const dec::RowPeak& p : peaks) out.tokens.push_back(dec::picked({&p, 1u}));
    const std::vector<uint64_t> reads = out.reads;
    out.logits.resize(3u);
    for (uint32_t r = 0u; r < 3u; ++r) check(rig.rank.logits(r, out.logits[r], &err) && !out.logits[r].empty(), "its logits: " + err);
    out.reads = reads;
    for (const auto& [name, n] : rig.port.launches) out.launches[std::string(name)] = int(n);
    out.free_bytes = rig.room.free_bytes();
    return out;
}

bool same_logits(const OneStep& a, const OneStep& b) {
    bool ok = a.logits.size() == b.logits.size();
    for (size_t r = 0u; ok && r < a.logits.size(); ++r) ok = a.logits[r].size() == b.logits[r].size() && std::memcmp(a.logits[r].data(), b.logits[r].data(), a.logits[r].size() * 4u) == 0;
    return ok;
}

void sampled_on_the_card() {
    const char *const part = dec::oncard::kArgmaxPartKernel, *const finish = dec::oncard::kArgmaxFinishKernel;
    const std::string kLine = "decoder on-card sample: rank 0, 6 rows, 3 with logits: ";
    const OneStep     off = one_step(nullptr), zero = one_step("0"), on = one_step("1");
    std::vector<int32_t> want;
    for (const auto& row : off.logits) want.push_back(by_host(row));
    check(off.log.find("on-card sample") == std::string::npos && zero.log == off.log, "switch off: not a word");
    check(off.launches == zero.launches && off.free_bytes == zero.free_bytes && off.launches.count(part) == 0u && off.tokens.empty(), "switch off: no launch, no memory, no tokens");
    check(on.log.find(kLine + "greedy rows are picked on the card") != std::string::npos && on.log.find(" 4 B in place of ") != std::string::npos, "switch on: said so: " + on.log);
    std::map<std::string, int> more = off.launches;
    more[part] = more[finish] = 1;
    check(on.launches == more, "switch on: the two launches and no other");
    check(on.tokens == want, "the card's tokens are the host's");
    check(on.reads == std::vector<uint64_t>{12u}, "three rows cost 12 bytes");
    for (const char* lost : {part, finish}) {
        const OneStep bare = one_step("on", lost);
        check(bare.log.find(kLine + "the host picks: no " + (lost == part ? "argmax" : "merge") + " kernel is loaded") != std::string::npos, std::string(lost) + " missing: said so: " + bare.log);
        check(bare.launches == off.launches && bare.free_bytes == off.free_bytes, std::string(lost) + " missing: nothing launched or placed");
        check(bare.tokens == want && bare.reads.size() == 3u && bare.reads[0] == off.logits[0].size() * 4u, std::string(lost) + " missing: the same tokens from whole rows");
        check(same_logits(off, bare), std::string(lost) + " missing: the same logits");
        const OneStep other = one_step("1", lost, true);
        check(other.launches.count(ge::kRowPeakKernel) == 1u && other.tokens == want, std::string(lost) + " missing: the other card pick takes over");
    }
    const OneStep both = one_step("1", nullptr, true);
    check(both.launches == more && both.tokens == want, "with the other card pick on: one search, not two");
    check(same_logits(off, zero) && same_logits(off, on), "the same logits");
    OneStep bent = on;
    bent.logits[1][2] = std::nextafter(bent.logits[1][2], kInf);
    check(!same_logits(off, bent), "planted: one bit of one logit is seen");
}

}  // namespace

int main() {
    made_up_rows();
    faults_seen();
    same_texts();
    sampled_on_the_card();
    std::printf("%s test_core_card_pick: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
