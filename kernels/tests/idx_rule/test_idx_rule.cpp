// Vendor simulator test for banz_qwen4_idx_rule_bf16: one chat is written in prompt pieces, single tokens and checked drafts
// with rejected tail tokens, is continued from an older position, and shares steps with a second chat. Every finished
// group's key and every query must be what the model's own code gives (make_reference.py). The kernel in use today runs the
// same schedule as a control and must differ. The picks of every kept row are compared with the model's own. No card.
// usage: test_idx_rule <libtpcsim.so> <new.o> <live qsa_sparse_idx.o> <reference folder> <pick.o>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <string>

#include "tpcsim.hpp"

namespace {

constexpr uint32_t kTokens = 6000, kGroups = kTokens / 4, kSlots = 3, kWidth = 640, kDim = 128, kRing = 64, kMaxRows = 4096;
constexpr uint32_t kUseSlots = 1, kOne = 2, kQueries = 4, kKeys = 8, kSave = 16;
int g_failures = 0;

struct Row { int pos; int slot; bool rejected; };
struct Diff { size_t values = 0, off = 0, far = 0; };
constexpr uint32_t kBudget = 2048, kTable = kBudget + 64, kPicks = 2051, kFirstPicks = 2040, kPickRows = 32, kLines = 1536, kSplits = 5;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "[FAIL]", what.c_str());
    g_failures += !ok;
}
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// BF16 values one step apart may differ by the rounding of the norm; more is another rule.
Diff compare(const uint16_t* got, const uint16_t* want, size_t n) {
    Diff d;
    d.values = n;
    const auto line = [](uint16_t v) { return v & 0x8000 ? -int(v & 0x7FFF) : int(v); };
    for (size_t i = 0; i < n; ++i) {
        const int gap = std::abs(line(got[i]) - line(want[i]));
        d.off += gap == 1;
        d.far += gap > 1;
    }
    return d;
}

class Chat {
public:
    Chat(const tsim::Api& api, const std::string& elf, const std::string& dir, bool live)
        : api_(api), live_(live), text_(tsim::elf_text(elf.c_str())), raw_(read_file(dir + "/raw.bf16")),
          q_want_(read_file(dir + "/q.bf16")), k_want_(read_file(dir + "/keys.bf16")) {
        const auto norms = read_file(dir + "/norms.bf16"), rope = read_file(dir + "/rope.f32");
        qk_ = mem_.add(size_t(kMaxRows) * kWidth * 2, false, 0);
        q_ln_ = put(norms.data(), 256);
        k_ln_ = put(norms.data() + 256, 256);
        rope_ = put(rope.data(), rope.size());
        q_out_ = mem_.add(size_t(kMaxRows) * 4 * kDim * 2, true, 0xEE);
        ring_ = mem_.add(size_t(kSlots) * kRing * kDim * 2, true, 0x3C);
        keys_ = mem_.add(size_t(kSlots) * kGroups * kDim * 2, true, 0x3C);
        pos_ = mem_.add(kMaxRows * 4, false, 0);
        slot_ = mem_.add(kMaxRows * 4, false, 0);
        seen_ = mem_.add(kMaxRows * 4, true, 0xEE);
        scores_ = mem_.add(size_t(kPickRows) * kLines * 4, true, 0x7F);
        gt_ = mem_.add(size_t(kPickRows) * kLines / 8, true, 0xEE);
        eq_ = mem_.add(size_t(kPickRows) * kLines / 8, true, 0xEE);
        tau_ = mem_.add(size_t(kPickRows) * 16, true, 0xEE);
        table_ = mem_.add(size_t(kPickRows) * kTable * 4, true, 0xEE);
    }
    void pick_with(const std::string& pick_elf, const std::string& live_elf, const std::string& dir) {
        pick_text_ = tsim::elf_text(pick_elf.c_str());
        live_text_ = tsim::elf_text(live_elf.c_str());
        picks_want_ = read_file(dir + "/picks.i32");
    }

    void prompt(int from, int rows, int slot) {
        std::vector<Row> r;
        for (int i = 0; i < rows; ++i) r.push_back({from + i, slot, false});
        fill(r);
        i32(pos_)[0] = from;
        i32(slot_)[0] = slot;
        const uint32_t n = uint32_t(rows), tail = std::min(n, kRing);
        if (live_) return run_live(n, kUseSlots | kOne, uint32_t((from + rows - 1) / 4 - from / 4 + 1));
        run_new(n, 0, n, kUseSlots | kOne | kKeys);
        run_new(n, n - tail, tail, kUseSlots | kOne | kSave);
    }
    void step(const std::vector<Row>& rows) {
        fill(rows);
        for (size_t i = 0; i < rows.size(); ++i) { i32(pos_)[i] = rows[i].pos; i32(slot_)[i] = rows[i].slot; }
        const uint32_t n = uint32_t(rows.size());
        if (live_) return run_live(n, kUseSlots | (n > 1 ? kOne : 0u), n > 1 ? uint32_t(rows.back().pos / 4 - rows[0].pos / 4 + 1) : 1u);
        run_new(n, 0, n, kUseSlots | kQueries | kKeys | kSave);
        check_queries(rows);
        run_pick(n);
        check_picks(rows);
    }
    // One chat writes `n` rows from `from`; the last `rejected` hold drafts that the next step replaces.
    void drafts(int from, int n, int rejected, int slot) {
        std::vector<Row> r;
        for (int i = 0; i < n; ++i) r.push_back({from + i, slot, i >= n - rejected});
        step(r);
    }
    // A chat restored in another slot: the finished groups' keys are copied, the unfinished group's raw keys come from the host.
    void move_chat(int pos, int from, int to) {
        std::memcpy(u16(keys_) + size_t(to) * kGroups * kDim, u16(keys_) + size_t(from) * kGroups * kDim, size_t(pos / 4) * kDim * 2);
        restore_ring(pos, to);
    }
    // What a continued chat gets back: the raw keys of its unfinished group, written by the host.
    void restore_ring(int pos, int slot) {
        for (int p = pos & ~3; p < pos; ++p)
            std::memcpy(u16(ring_) + (size_t(slot) * kRing + size_t(p) % kRing) * kDim,
                        reinterpret_cast<const uint16_t*>(raw_.data()) + size_t(p) * kWidth + 512, kDim * 2);
    }
    Diff keys(int slot, int tokens) {
        return compare(u16(keys_) + size_t(slot) * kGroups * kDim, reinterpret_cast<const uint16_t*>(k_want_.data()), size_t(tokens / 4) * kDim);
    }
    int other_groups(Chat& b, int from, int to) {
        int n = 0;
        for (int g = from / 4; g < to / 4; ++g) {
            const size_t at = (size_t(kGroups) + size_t(g)) * kDim;  // slot 1
            n += std::memcmp(u16(keys_) + at, b.u16(b.keys_) + at, kDim * 2) != 0;
        }
        return n;
    }
    Diff queries() const { return q_diff_; }
    double share() const { return picks_ ? 100.0 * double(found_) / double(picks_) : 0.0; }
    size_t pick_rows() const { return pick_rows_; }
    size_t worst() const { return worst_; }
    bool seen_ok() const { return seen_ok_; }
    bool clean() const { return clean_; }
    void print_costs() const {
        for (const auto& [name, c] : cost_)
            std::printf("slowest engine, %s: %llu bundles, grid %u x %u\n", name.c_str(), static_cast<unsigned long long>(c.first), c.second[0], c.second[1]);
    }

private:
    int put(const uint8_t* p, size_t n) {
        const int r = mem_.add(n, false, 0);
        std::memcpy(mem_.regions[size_t(r)].data(), p, n);
        return r;
    }
    int32_t* i32(int r) { return reinterpret_cast<int32_t*>(mem_.regions[size_t(r)].data()); }
    uint16_t* u16(int r) { return reinterpret_cast<uint16_t*>(mem_.regions[size_t(r)].data()); }
    void fill(const std::vector<Row>& rows) {
        const auto* raw = reinterpret_cast<const uint16_t*>(raw_.data());
        for (size_t i = 0; i < rows.size(); ++i) {
            const int pos = std::max(rows[i].pos, 0);
            const size_t from = rows[i].rejected ? size_t(pos * 7 + 13) % kTokens : size_t(pos);
            std::memcpy(u16(qk_) + i * kWidth, raw + from * kWidth, kWidth * 2);
        }
    }
    static tsim::Tensor ten(int region, tsim::Dt dt, std::initializer_list<uint32_t> dims) {
        tsim::Tensor t;
        t.region = region; t.dt = dt; t.rank = uint32_t(dims.size());
        std::copy(dims.begin(), dims.end(), t.size.begin());
        return t;
    }
    void launch(tsim::Launch& l, uint32_t grid) {
        l.grid = {grid, 1, 1, 1, 1};
        launch(l, text_, "keys and queries");
    }
    void launch(tsim::Launch& l, const std::vector<uint8_t>& text, const std::string& name) {
        const auto st = tsim::run_grid(api_, mem_, text, l, 24u);
        clean_ = clean_ && mem_.violations.empty();
        for (const auto& s : mem_.violations) std::printf("    %s\n", s.c_str());
        for (const auto& r : mem_.regions) clean_ = clean_ && r.guards_ok();
        if (st.max_instr > cost_[name].first) cost_[name] = {st.max_instr, l.grid};
    }
    void run_new(uint32_t rows, uint32_t first, uint32_t grid, uint32_t flags) {
        using tsim::Dt;
        const uint32_t given = flags & kOne ? 1u : rows;
        tsim::Launch l;
        l.tensors = {ten(qk_, Dt::BF16, {kWidth, rows}), ten(q_ln_, Dt::BF16, {kDim}), ten(k_ln_, Dt::BF16, {kDim}),
                     ten(rope_, Dt::F32, {kDim, kTokens}), ten(q_out_, Dt::BF16, {kDim, 4, rows}),
                     ten(ring_, Dt::BF16, {kDim, kRing, kSlots}), ten(keys_, Dt::BF16, {kDim, kGroups, kSlots}),
                     ten(pos_, Dt::I32, {given}), ten(slot_, Dt::I32, {given})};
        l.srfs = {rows, first, flags, bits(1e-6f)};
        launch(l, grid);
    }
    // Scores, threshold and marks, then the live kernel's mode 3 writes the table.
    void run_pick(uint32_t rows) {
        using tsim::Dt;
        const auto pos = ten(pos_, Dt::I32, {rows}), slot = ten(slot_, Dt::I32, {rows}), seen = ten(seen_, Dt::I32, {rows});
        const auto gt = ten(gt_, Dt::I32, {kLines / 32, rows}), eq = ten(eq_, Dt::I32, {kLines / 32, rows});
        const auto tau = ten(tau_, Dt::I32, {4, rows}), table = ten(table_, Dt::I32, {kTable, rows});
        const auto q = ten(q_out_, Dt::BF16, {kDim, 4, rows}), keys = ten(keys_, Dt::BF16, {kDim, kGroups, kSlots});
        for (uint32_t mode = 0; mode < 2; ++mode) {
            tsim::Launch l;
            l.tensors = {q, keys, pos, slot, ten(scores_, Dt::F32, {kLines, rows}), gt, eq, tau, table, seen};
            l.srfs = {mode, rows, kSplits, kBudget};
            l.grid = {mode ? rows : kSplits, mode ? 1u : rows, 1, 1, 1};
            launch(l, pick_text_, mode ? "threshold" : "scores");
        }
        const auto ln = ten(q_ln_, Dt::BF16, {kDim});
        tsim::Launch l;
        l.tensors = {ten(qk_, Dt::BF16, {kWidth, rows}), ln, ln, q, ten(ring_, Dt::BF16, {kDim, 4, kSlots}), keys, seen, slot,
                     ten(scores_, Dt::BF16, {kLines, rows}), gt, eq, tau, table};
        l.srfs = {3u, rows, 1u, kBudget, 0u, kUseSlots, bits(1e-6f), bits(1.f), bits(1.f / 128.f)};
        l.grid = {rows, 1, 1, 1, 1};
        launch(l, live_text_, "table");
    }
    void check_picks(const std::vector<Row>& rows) {
        const auto* want = reinterpret_cast<const int32_t*>(picks_want_.data());
        for (size_t i = 0; i < rows.size(); ++i) {
            seen_ok_ = seen_ok_ && (rows[i].pos < 0 || i32(seen_)[i] == ((rows[i].pos + 1) & ~3));
            if (rows[i].pos < int(kFirstPicks) || rows[i].rejected) continue;
            const int32_t* got = i32(table_) + i * kTable;
            const int32_t* ref = want + size_t(rows[i].pos - int(kFirstPicks)) * kPicks;
            std::vector<int32_t> a(got, got + kTable), b(ref, ref + kPicks), both;
            for (auto* v : {&a, &b}) { v->erase(std::remove(v->begin(), v->end(), -1), v->end()); std::sort(v->begin(), v->end()); }
            std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
            const size_t missed = std::max(a.size(), b.size()) - both.size();
            picks_ += b.size(); found_ += b.size() - std::min(b.size(), missed); ++pick_rows_;
            worst_ = std::max(worst_, missed);
        }
    }
    void run_live(uint32_t rows, uint32_t flags, uint32_t grid) {
        using tsim::Dt;
        const auto none = ten(seen_, Dt::I32, {1});
        tsim::Launch l;
        l.tensors = {ten(qk_, Dt::BF16, {kWidth, rows}), ten(q_ln_, Dt::BF16, {kDim}), ten(k_ln_, Dt::BF16, {kDim}),
                     ten(q_out_, Dt::BF16, {kDim, 4, rows}), ten(ring_, Dt::BF16, {kDim, 4, kSlots}),
                     ten(keys_, Dt::BF16, {kDim, kGroups, kSlots}), ten(pos_, Dt::I32, {rows}), ten(slot_, Dt::I32, {rows}),
                     none, none, none, none, none};
        l.srfs = {0u, rows, 1u, 2048u, 16u, flags, bits(1e-6f), bits(1.f), bits(1.f / 128.f)};
        launch(l, grid);
    }
    void check_queries(const std::vector<Row>& rows) {
        const auto* want = reinterpret_cast<const uint16_t*>(q_want_.data());
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].pos < 0) continue;
            if (rows[i].rejected) continue;
            const Diff d = compare(u16(q_out_) + i * 4 * kDim, want + size_t(rows[i].pos) * 4 * kDim, 4 * kDim);
            q_diff_.values += d.values; q_diff_.off += d.off; q_diff_.far += d.far;
        }
    }

    const tsim::Api& api_;
    bool live_;
    std::vector<uint8_t> text_, raw_, q_want_, k_want_, pick_text_, live_text_, picks_want_;
    tsim::Memory mem_;
    int qk_, q_ln_, k_ln_, rope_, q_out_, ring_, keys_, pos_, slot_, seen_, scores_, gt_, eq_, tau_, table_;
    Diff q_diff_;
    bool clean_ = true, seen_ok_ = true;
    std::map<std::string, std::pair<uint64_t, std::array<uint32_t, 5>>> cost_;
    size_t picks_ = 0, found_ = 0, pick_rows_ = 0, worst_ = 0;
};

std::string show(const Diff& d) {
    return std::to_string(d.values) + " values, " + std::to_string(d.off) + " one BF16 step off, " + std::to_string(d.far) + " different";
}
bool same_rule(const Diff& d) { return d.far * 10000 <= d.values && d.off * 100 <= d.values; }

// Prompt pieces that end inside a group, then drafts of 8 rows of which 1 to 8 are kept, then single tokens.
int write_chat(Chat& c, bool reject) {
    c.prompt(0, 4096, 1);
    c.prompt(4096, 501, 1);
    c.prompt(4597, 2, 1);
    int pos = 4599;
    for (int i = 0; i < 24; ++i) {
        const int keep = 1 + (i * 5) % 8;
        if (reject) c.drafts(pos, 8, 8 - keep, 1); else c.drafts(pos, keep, 0, 1);
        pos += keep;
    }
    for (int i = 0; i < 6; ++i) c.drafts(pos++, 1, 0, 1);
    return pos;
}

void three_chats_in_one_step(Chat& c) {
    c.prompt(0, 1030, 2);
    c.prompt(0, 333, 0);
    std::vector<Row> rows;
    for (int i = 0; i < 8; ++i) rows.push_back({4607 + i, 1, i > 4});
    for (int i = 0; i < 8; ++i) rows.push_back({1030 + i, 2, false});
    for (int i = 0; i < 8; ++i) rows.push_back({i ? -1 : 333, 0, false});
    c.step(rows);
    check(same_rule(c.keys(1, 4612)) && same_rule(c.keys(2, 1038)) && same_rule(c.keys(0, 334)), "three chats in one step");
}

// Slot 0 takes the chat of slot 1 from token 4302 on, then finishes the group and writes on with drafts.
void restored_in_another_slot(Chat& c) {
    c.move_chat(4302, 1, 0);
    c.drafts(4302, 1, 0, 0);
    c.drafts(4303, 8, 3, 0);
    c.drafts(4308, 8, 0, 0);
    check(same_rule(c.keys(0, 4316)), "group keys of a chat restored in another slot: " + show(c.keys(0, 4316)));
}

// Around the first row that drops a group (token 2,052), and a chat too short to drop any.
void near_the_budget(Chat& c) {
    c.prompt(0, 2045, 2);
    c.drafts(2045, 8, 2, 2);
    c.drafts(2051, 8, 0, 2);
}

void control(const tsim::Api& api, char** argv) {
    Chat old(api, argv[3], argv[4], true), kept_only(api, argv[3], argv[4], true);
    const int end = write_chat(old, true);
    write_chat(kept_only, false);
    const Diff rule = old.keys(1, 4096);
    check(rule.far > rule.values / 2, "control, today's kernel on the prompt: " + show(rule));
    std::printf("today's kernel: %d of %d groups written after the prompt depend on rejected drafts\n",
                old.other_groups(kept_only, 4600, end), (end - 4600) / 4);
}

}  // namespace

// Bundles of the slowest engine for one step's index launches at a long context, today's kernel and the new one. Random vectors.
void step_costs(const tsim::Api& api, char** argv, uint32_t tokens, uint32_t rows) {
    using tsim::Dt;
    const uint32_t groups = (tokens / 4 + 127) / 128 * 128, splits = std::max(1u, 24u / rows);
    tsim::Memory mem;
    const auto random = [&](size_t values, bool bf16) {
        const int r = mem.add(values * (bf16 ? 2 : 4), true, 0);
        auto* p = reinterpret_cast<uint16_t*>(mem.regions[size_t(r)].data());
        for (size_t i = 0; bf16 && i < values; ++i) p[i] = uint16_t((std::rand() & 0x80FF) | 0x3F00);
        return r;
    };
    const auto ten = [](int region, Dt dt, std::vector<uint32_t> dims) {
        tsim::Tensor t;
        t.region = region; t.dt = dt; t.rank = uint32_t(dims.size());
        std::copy(dims.begin(), dims.end(), t.size.begin());
        return t;
    };
    const auto q = ten(random(size_t(rows) * 512, true), Dt::BF16, {kDim, 4, rows}), keys = ten(random(size_t(groups) * kDim, true), Dt::BF16, {kDim, groups, 1});
    const auto ln = ten(random(kDim, true), Dt::BF16, {kDim}), pos = ten(random(64, false), Dt::I32, {rows}), slot = ten(random(64, false), Dt::I32, {rows});
    const auto seen = ten(random(64, false), Dt::I32, {rows}), tau = ten(random(256, false), Dt::I32, {4, rows}), table = ten(random(size_t(rows) * kTable, false), Dt::I32, {kTable, rows});
    const auto gt = ten(random(size_t(rows) * groups / 32, false), Dt::I32, {groups / 32, rows}), eq = ten(random(size_t(rows) * groups / 32, false), Dt::I32, {groups / 32, rows});
    const int s = random(size_t(rows) * groups, false);
    for (uint32_t r = 0; r < rows; ++r) reinterpret_cast<int32_t*>(mem.regions[size_t(pos.region)].data())[r] = int32_t(tokens - rows + r);
    const auto picks = tsim::elf_text(argv[5]), live = tsim::elf_text(argv[3]);
    const auto run = [&](const std::vector<uint8_t>& text, const std::vector<tsim::Tensor>& tensors, const std::vector<uint32_t>& srfs, bool scoring) {
        tsim::Launch l;
        l.tensors = tensors; l.srfs = srfs;
        l.grid = {scoring ? splits : rows, scoring ? rows : 1u, 1, 1, 1};
        return static_cast<unsigned long long>(tsim::run_grid(api, mem, text, l, 24u).max_instr);
    };
    const auto new_part = [&](uint32_t mode) {
        return run(picks, {q, keys, pos, slot, ten(s, Dt::F32, {groups, rows}), gt, eq, tau, table, seen}, {mode, rows, splits, kBudget}, mode == 0);
    };
    const auto old_part = [&](uint32_t mode, uint32_t tail) {
        return run(live, {q, ln, ln, q, keys, keys, seen, slot, ten(s, Dt::BF16, {groups, rows}), gt, eq, tau, table},
                   {mode, rows, splits, kBudget, tail, kUseSlots, bits(1e-6f), bits(1.f), bits(1.f / 128.f)}, mode == 1);
    };
    const auto score = new_part(0), threshold = new_part(1), emit = old_part(3, 0), score0 = old_part(1, 16), threshold0 = old_part(2, 16), emit0 = old_part(3, 16);
    std::printf("%u tokens, %u rows: scores %llu, threshold %llu, table %llu bundles; today %llu, %llu, %llu\n", tokens, rows, score, threshold, emit,
                score0, threshold0, emit0);
}

int main(int argc, char** argv) {
    if (argc < 6) return 2;
    tsim::Api api;
    api.load(argv[1]);
    Chat c(api, argv[2], argv[4], false);
    c.pick_with(argv[5], argv[3], argv[4]);
    const int end = write_chat(c, true);
    check(same_rule(c.keys(1, end)), "group keys after pieces, drafts and rejects: " + show(c.keys(1, end)));
    c.restore_ring(4302, 1);
    c.prompt(4302, 300, 1);
    c.drafts(4602, 7, 2, 1);
    check(same_rule(c.keys(1, 4607)), "group keys of a chat continued from token 4302: " + show(c.keys(1, 4607)));
    three_chats_in_one_step(c);
    restored_in_another_slot(c);
    near_the_budget(c);
    check(same_rule(c.queries()), "queries: " + show(c.queries()));
    check(c.seen_ok(), "tokens in finished groups");
    check(c.pick_rows() > 100 && c.share() >= 99.9, "picks of " + std::to_string(c.pick_rows()) + " written rows: " + std::to_string(c.share()) +
          " percent of the model's, worst row misses " + std::to_string(c.worst()) + " tokens");
    check(c.clean(), "no access outside the tensors");
    c.print_costs();
    control(api, argv);
    for (uint32_t rows : {1u, 8u}) { step_costs(api, argv, 40000, rows); step_costs(api, argv, 90000, rows); }
    std::printf(g_failures ? "FAILED %d\n" : "PASSED\n", g_failures);
    return g_failures != 0;
}
