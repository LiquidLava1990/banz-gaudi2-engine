// The model side of core steering (engine/include/banz/core/steer/steer_session.hpp). No card. Checked: the start log
// line says off, or on with the settings, once; on without its file, with a bad vector, with a rule this session
// cannot run or with a path open that bypasses the step chain is refused with a text that names it; every row of a
// chat takes the chat's one value, so a draft row and a plain row judge the same; padding is never steered; the gate
// row goes to the card only when it changes; each steered layer gets its own rows' address, and none fails the step;
// off adds no hook and asks the card for nothing; a chat that is off never shares a cached prefix with one that is on.
#include "banz/core/steer/steer_session.hpp"

#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

namespace st = banz::core::steer;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

constexpr uint32_t kH = 8u;

const char* kAdd   = R"({"id": "a", "layers": "1,3", "op": "add", "vector": "d", "strength": 0.5})";
const char* kLatch = R"({"id": "a", "layers": "1", "op": "add", "vector": "d", "strength": 1.0, "when": {"probe": "p", "gt": 0.5}})";
const char* kThink = R"({"id": "a", "layers": "1", "op": "add", "vector": "d", "strength": 0.5, "scope": "after_think"})";

std::string settings(const std::string& rules, const std::string& vec = "[1,0,0,0,0,0,0,0]") {
    return R"({"format": "banz-patch-1", "vectors": {"d": {"values": )" + vec + R"(, "normalize": true}, "p": {"values": )" +
           vec + R"(}}, "dynamic_rules": [)" + rules + "]}";
}

std::string file_of(const std::string& text, const char* name) {
    const std::string path = std::string("steer_session_") + name + ".json";
    std::ofstream(path) << text;
    return path;
}

st::ModelShape shape() { return st::ModelShape{kH, 4u, 2u, 16u}; }

struct Read {
    bool        ok = false;
    st::Start   start;
    std::string line, err;
};

Read read(const std::string& path, const st::SessionForm& form = {}) {
    Read r;
    r.ok = st::read_start(path, shape(), {}, form, r.start, r.line, r.err);
    return r;
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

void test_start() {
    st::SessionForm open;
    open.paths = {{true, "the direct path", "FAST=0"}, {false, "a closed one", "OTHER=0"}};
    const Read off = read("", open);
    check(off.ok && off.start.plan == nullptr && off.line.empty(), "start: unset says nothing, whatever paths are open: " + off.line);
    const std::string good = file_of(settings(kAdd), "good");
    const Read on = read(good);
    check(on.ok && on.start.plan != nullptr && has(on.line, "[STEER] on: ") && has(on.line, good.c_str()) &&
              on.line.find('\n') == std::string::npos,
          "start: on is one line with the settings: " + on.line + on.err);
    const Read none = read("no_such_file.json");
    check(!none.ok && none.line.empty() && none.start.plan == nullptr && has(none.err, "BANZ_CORE_STEER names no_such_file.json"),
          "start: a missing file is refused: " + none.err);
    check(!read("1").ok, "start: a bare 1 names no settings and is refused");
    const Read vec = read(file_of(settings(R"({"id": "a", "layers": "1", "op": "add", "vector": "gone", "strength": 0.5})"), "novec"));
    check(!vec.ok && has(vec.err, "gone"), "start: a rule without its vector is refused by name: " + vec.err);
    check(!read(file_of(settings(kAdd, "[1,0,0]"), "short")).ok, "start: a vector of the wrong length is refused");
    check(!read(file_of(settings(""), "norules")).ok, "start: settings without a rule are refused");
    const Read path = read(good, open);
    check(!path.ok && has(path.err, "the direct path") && has(path.err, "FAST=0") && !has(path.err, "OTHER"),
          "start: an open path that bypasses the chain is refused with its fix: " + path.err);
}

void test_forms() {
    const std::string latch = file_of(settings(kLatch), "latch"), think = file_of(settings(kThink), "think");
    st::SessionForm one;
    one.one_row_a_chat = true;
    const Read l = read(latch);
    check(!l.ok && has(l.err, "latch"), "form: a latch is refused when a chat has several rows a step: " + l.err);
    check(read(latch, one).ok, "form: a latch runs with one row a chat");
    st::SessionForm knows;
    knows.row_thinking = true;
    const Read t = read(think);
    check(!t.ok && has(t.err, "after_think"), "form: a thinking scope is refused without the state of each row: " + t.err);
    check(read(think, knows).ok, "form: a thinking scope runs when the session knows it");
}

banz::OpDispatchRecord rec(int32_t layer, const std::string& name) {
    banz::OpDispatchRecord r{};
    r.layer_idx = layer;
    r.op_kind   = banz::StepOpKind::TPC;
    r.op_name   = name;
    return r;
}

struct Bench {
    std::vector<banz::OpDispatchRecord>    records;
    std::map<uint64_t, std::vector<float>> puts;
    uint64_t                               allocs = 0u, put_count = 0u;
    st::Card                               card;
    std::string                            err;

    explicit Bench(const std::shared_ptr<const st::Plan>& plan) {
        for (int32_t l = 0; l < 4; ++l) {
            records.push_back(rec(l, "in"));
            records.push_back(rec(l, "out"));
        }
        records.push_back(rec(-2, "final_norm"));
        st::CardPort port;
        port.alloc = [this](uint64_t, uint64_t& va, std::string*) { return (++allocs, va = 0x100000u, true); };
        port.put   = [this](uint64_t va, const void* p, uint64_t bytes, std::string*) {
            const float* f = static_cast<const float*>(p);
            puts[va].assign(f, f + bytes / 4u);
            return (++put_count, true);
        };
        check(card.open(plan, {st::kKernelName, 0x7000u, false, 0u}, 24u, port, &err), "card: opens " + err);
    }

    st::StepView view(std::vector<int32_t> chats) {
        return {&records, 1u, [](uint32_t l) { return 0x900000ull + l * 0x1000ull; }, std::move(chats)};
    }
};

std::vector<uint32_t> led_rows(const banz::StepOpHooks& h, const banz::OpDispatchRecord& r, bool& ok) {
    std::vector<::ge::ChainOpSpec> ops;
    uint8_t last = 0u;
    std::string why;
    ok = h.lead_fn(r, 0u, ops, last, &why);
    std::vector<uint32_t> at;
    for (const auto& o : ops) at.push_back(o.tpc.tensors.empty() ? 0u : o.tpc.tensors[0].base_addr_low);
    return at;
}

void test_card() {
    const Read on = read(file_of(settings(kAdd), "card"));
    Bench b(on.start.plan);
    st::Chats chats(4u);
    check(chats.on(0u) && chats.on(3u) && !chats.on(4u), "chats: a new slot is on, one past the slots is not");
    chats.set(1u, false);
    // Chat 0: a decode row and two draft rows; chat 1 (off): one row; then padding, whose slot says chat 0.
    const int32_t slots[] = {0, 0, 0, 1, 0}, positions[] = {5, 6, 7, 9, -1};
    const std::vector<int32_t> rows = st::step_chats(slots, 5u, positions, 5u, 5u);
    check(rows == std::vector<int32_t>{0, 0, 0, 1, -1}, "rows: each row's chat, -1 for padding");
    const uint64_t before = b.put_count;
    banz::StepOpHooks h;
    check(b.card.begin(b.view(rows), chats, h, &b.err), "step: begins " + b.err);
    size_t seen = 0;
    for (const auto& [va, f] : b.puts) seen += f == std::vector<float>{1.0f, 1.0f, 1.0f, 0.0f, 0.0f} ? 1u : 0u;
    check(seen == 2u && b.put_count == before + 2u, "step: each rule's gates: plain and draft rows alike, off chat and padding 0");
    size_t leads = 0;
    for (const auto& r : b.records) leads += h.lead_pred(r) ? 1u : 0u;
    check(leads == 2u && h.lead_pred(b.records[4]) && h.lead_pred(b.records.back()), "step: led are layer 2's first record and the final norm");
    bool ok = false;
    check(led_rows(h, b.records[4], ok) == std::vector<uint32_t>{0x901000u} && ok, "step: layer 1's steer op reads layer 1's rows");
    check(led_rows(h, b.records.back(), ok) == std::vector<uint32_t>{0x903000u} && ok, "step: layer 3's steer op reads layer 3's rows");
    banz::StepOpHooks h2;
    check(b.card.begin(b.view(rows), chats, h2, &b.err) && b.put_count == before + 2u, "step: the same chats upload nothing");
    check(b.card.begin(b.view({0, 0}), chats, h2, &b.err) && b.put_count == before + 2u, "step: a shorter step whose rows match uploads nothing");
    chats.set(0u, false);
    check(b.card.begin(b.view(rows), chats, h2, &b.err) && b.put_count == before + 4u, "step: a chat switched off uploads its gates");
    st::StepView lost = b.view(rows);
    lost.hidden_of    = [](uint32_t) { return 0ull; };
    banz::StepOpHooks h3;
    check(b.card.begin(lost, chats, h3, &b.err), "step: begins without addresses");
    led_rows(h3, b.records[4], ok);
    check(!ok, "step: a layer without its rows' address fails, it is not skipped");
    check(!b.card.begin(b.view(std::vector<int32_t>(17u, 0)), chats, h3, &b.err), "step: more rows than the tables hold is refused");
    st::Card no_kernel;
    check(!no_kernel.open(on.start.plan, {}, 24u, {}, &b.err) && has(b.err, st::kKernelName), "card: a missing kernel is refused by name");
}

void test_off_and_prefix() {
    Bench b(nullptr);
    banz::StepOpHooks h;
    check(b.card.begin(b.view({0}), st::Chats(1u), h, &b.err) && !h.lead_pred && !h.lead_fn, "off: no hook is set");
    check(!b.card.on() && b.allocs == 0u && b.put_count == 0u, "off: no card memory, no upload");
    const std::vector<int32_t> ids = {0, 7, 9};
    const st::Chats one(1u, 7u), other(1u, 8u);
    std::vector<int32_t> on = ids, off = ids, again = ids, others = ids;
    one.key_prefix(on, true);
    one.key_prefix(again, true);
    one.key_prefix(off, false);
    other.key_prefix(others, true);
    check(off == ids && on.front() < 0 && on == again && on != others && on.size() == ids.size(),
          "prefix: a steered chat has keys of its own per settings, a chat that is off keeps the plain ids");
}

}  // namespace

int main() {
    test_start();
    test_forms();
    test_card();
    test_off_and_prefix();
    std::printf("core_steer_session: %d checks, %d failures\n", g_pass + g_fail, g_fail);
    return g_fail == 0 ? 0 : 1;
}
