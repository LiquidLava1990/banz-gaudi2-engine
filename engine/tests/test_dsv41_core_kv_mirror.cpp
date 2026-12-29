// L4 step 4 hook 3: the bookkeeping copy of the core KV slot pool beside the DeepSeek serve
// (banz/core/serve/kv_mirror.hpp). It follows the serve's row events and compares rows, fed mark, cut floor and
// the window save gate. Faults: the core LESS strict than the serve, or rows that differ. Known difference: the core
// floor above the serve's because it counts rejected draft rows (logged, never a stop). kStop aborts on a fault only.
#include "banz/core/serve/kv_mirror.hpp"
#include "banz_dsv41_serve.hpp"

#include <csignal>
#include <cstdio>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace ck = banz::core::serve::kv_mirror;
namespace sv = banz::core::serve;
using Ev     = sv::KvRowEvent;
using View   = sv::KvSlotView;

int g_fails = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

const banz::core::KvShape kShape = banz::dsv41::core_kv::shape();
constexpr uint32_t kRoom = 100u;  // the serve's truncate room, the copy's ring room

std::unique_ptr<ck::ExtentMirror> mirror(ck::OnFault on_fault = ck::OnFault::kLog) {
    std::string err;
    auto        m = ck::make_mirror("1", kShape, 2u, 1024u, kRoom, on_fault, err);
    check(m != nullptr, "mirror starts: " + err);
    return m;
}

// A chat of 300 prompt rows, then one verify step that keeps `kept` and writes up to `fed_end`, then trim.
void chat_then_trim(ck::ExtentMirror& m, uint32_t kept, uint32_t fed_end) {
    m.admitted(0u, 0u, 600u);
    m.check(Ev::kAdmit, 0u, View{0u, 0u, 0u});
    m.fed(Ev::kPrefill, 0u, 300u, 300u, View{300u, 300u, 0u});
    m.fed(Ev::kVerify, 0u, kept, fed_end, View{kept, kept, 0u});
    m.trimmed(0u, kept, View{kept, kept, 0u});
}

void test_switch() {
    std::string err;
    check(ck::make_mirror(nullptr, kShape, 2u, 1024u, kRoom, ck::OnFault::kLog, err) == nullptr, "off when unset");
    check(ck::make_mirror("0", kShape, 2u, 1024u, kRoom, ck::OnFault::kLog, err) == nullptr, "off on 0");
    check(err.empty(), "off is no error");
    check(ck::make_mirror("1", kShape, 2u, 0u, kRoom, ck::OnFault::kLog, err) == nullptr &&
              err.find("BANZ_CORE_KV_POOL=1") != std::string::npos,
          "a copy that cannot start names the switch: " + err);
}

void test_equal_chat_has_no_difference() {
    auto m = mirror();
    chat_then_trim(*m, 301u, 301u);
    m->window(0u, 256u, true);
    m->admitted(0u, 250u, 700u);
    m->check(Ev::kCut, 0u, View{250u, 301u, 201u});  // serve note_cut: 301 - 100
    m->check(Ev::kAdmit, 0u, View{250u, 301u, 201u});
    m->check(Ev::kResume, 0u, View{250u, 250u, 201u});
    const ck::MirrorStats& s = m->stats();
    check(s.events >= 8u, "events counted: " + std::to_string(s.events));
    check(s.rows == 300u + 301u + 301u + 250u + 250u + 250u, "rows compared: " + std::to_string(s.rows));
    check(s.faults() == 0u && s.of(ck::Diff::kDraftRows) == 0u, "no difference on an equal chat");
    check(m->extent(0u).cut_floor == 201u && m->extent(0u).device_len == 250u, "core extents follow the cut");
}

void test_rejected_draft_rows_are_the_known_difference() {
    auto m = mirror();
    chat_then_trim(*m, 302u, 310u);  // 8 rejected draft rows
    check(m->extent(0u).high_mark == 310u, "rejected draft rows raise the core high mark");
    m->admitted(0u, 250u, 700u);
    m->check(Ev::kCut, 0u, View{250u, 302u, 202u});
    check(m->stats().faults() == 0u, "a stricter core floor is no fault");
    check(m->stats().of(ck::Diff::kDraftRows) == 1u && m->extent(0u).cut_floor == 210u,
          "core floor 210 above the serve's 202: the known difference");
}

void test_cut_the_core_refuses_leaves_the_compare() {
    auto m = mirror();
    chat_then_trim(*m, 302u, 310u);
    m->admitted(0u, 205u, 700u);  // serve: 302 - 205 = 97 <= 100; core: 205 + 100 < 310
    m->check(Ev::kCut, 0u, View{205u, 302u, 202u});
    m->check(Ev::kResume, 0u, View{205u, 205u, 202u});
    check(m->stats().faults() == 0u && m->stats().of(ck::Diff::kDraftRows) == 1u, "refused cut: known difference");
    check(m->stats().suspended == 2u, "refused cut: the chat leaves the compare");
    check(m->stats().left == 1u && m->stats().chats == 1u, "one chat compared, and it left");
    const std::string r = ck::report(m->stats());
    check(r.find("chats 1") != std::string::npos && r.find("left 1") != std::string::npos &&
              r.find("rows") != std::string::npos,
          "the report names what was compared: " + r);
    m->cleared(0u, View{});
    m->admitted(0u, 0u, 400u);
    m->fed(Ev::kPrefill, 0u, 10u, 10u, View{11u, 10u, 0u});
    check(m->stats().of(ck::Diff::kRows) == 1u, "after a clear the slot is compared again");
}

void test_rows_that_differ_are_a_fault() {
    auto m = mirror();
    m->admitted(1u, 0u, 600u);
    m->fed(Ev::kPrefill, 1u, 300u, 300u, View{299u, 300u, 0u});
    check(m->stats().of(ck::Diff::kRows) == 1u && m->stats().faults() == 1u, "rows 300 vs 299: fault");
    m->fed(Ev::kPrefill, 1u, 400u, 400u, View{401u, 400u, 0u});
    check(m->stats().of(ck::Diff::kRows) == 2u, "each difference counts, logged once");
}

void test_core_less_strict_is_a_fault() {
    auto m = mirror();
    chat_then_trim(*m, 300u, 300u);
    m->admitted(0u, 250u, 700u);
    m->check(Ev::kCut, 0u, View{250u, 300u, 230u});
    check(m->stats().of(ck::Diff::kFloor) == 1u, "core floor 200 below the serve's 230: fault");
    m->check(Ev::kResume, 0u, View{250u, 400u, 230u});
    check(m->stats().of(ck::Diff::kFedMark) == 1u, "serve fed 400 past the core high mark 300: fault");
}

void test_window_save_gate() {
    auto m = mirror();
    chat_then_trim(*m, 302u, 310u);
    m->window(0u, 256u, false);  // core: 256 >= 0 and 256 + 100 >= 310, resumable
    check(m->stats().of(ck::Diff::kSave) == 1u, "core resumable where the serve saves none: fault");
    m->window(0u, 128u, true);  // core: 128 + 100 < 310
    check(m->stats().of(ck::Diff::kDraftRows) == 1u, "serve saves where the core refuses: known difference");
    m->window(0u, 0u, true);
    check(m->stats().of(ck::Diff::kDraftRows) == 1u, "row 0 is never compared");
}

void test_restore_sets_the_floor() {
    auto m = mirror();
    m->cleared(1u, View{});
    m->admitted(1u, 0u, 600u);
    m->restored(1u, 256u, View{256u, 256u, 256u});
    m->admitted(1u, 256u, 700u);
    m->check(Ev::kCut, 1u, View{256u, 256u, 256u});
    check(m->stats().faults() == 0u && m->stats().of(ck::Diff::kDraftRows) == 0u, "restore: floor 256 on both sides");
    check(m->extent(1u).cut_floor == 256u && m->extent(1u).high_mark == 256u, "restore: core floor and mark 256");
}

// A ladder prompt raises the serve's floor at admission, before any row is fed (release 1 and 2: "core floor below the
// serve's at admission, slot 0: core 0, serve 10624"). The serve is right: the upper windows below it were never
// written. The copy follows it through laddered(): no fault, the same floor all the way.
void test_ladder_floor_is_followed() {
    auto m = mirror();
    m->admitted(0u, 0u, 600u);
    m->laddered(0u, 200u);
    m->check(Ev::kAdmit, 0u, View{0u, 0u, 200u});
    m->fed(Ev::kPrefill, 0u, 300u, 300u, View{300u, 300u, 200u});
    m->trimmed(0u, 300u, View{300u, 300u, 200u});
    check(m->stats().faults() == 0u && m->stats().of(ck::Diff::kDraftRows) == 0u, "a ladder floor is no difference");
    check(m->extent(0u).floor() == 200u, "the copy's floor is the serve's 200");
}

void test_fed_past_the_reservation_is_a_fault() {
    auto m = mirror();
    m->admitted(0u, 0u, 100u);
    m->fed(Ev::kPrefill, 0u, 95u, 95u, View{95u, 95u, 0u});
    m->fed(Ev::kVerify, 0u, 97u, 110u, View{97u, 97u, 0u});
    check(m->stats().of(ck::Diff::kRows) >= 1u, "a step past the admitted request: fault");
}

// kStop aborts on a fault and only on a fault (run in a child process).
int run_child(bool fault) {
    const pid_t pid = fork();
    if (pid == 0) {
        auto m = mirror(ck::OnFault::kStop);
        chat_then_trim(*m, 302u, 310u);
        m->admitted(0u, 250u, 700u);
        m->check(Ev::kCut, 0u, View{fault ? 249u : 250u, 302u, 202u});
        std::_Exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return status;
}

void test_stop_on_fault() {
    const int bad = run_child(true);
    check(WIFSIGNALED(bad) && WTERMSIG(bad) == SIGABRT, "kStop: a fault stops");
    const int known = run_child(false);
    check(WIFEXITED(known) && WEXITSTATUS(known) == 0, "kStop: the known difference does not stop");
}

}  // namespace

int main() {
    test_switch();
    test_equal_chat_has_no_difference();
    test_rejected_draft_rows_are_the_known_difference();
    test_cut_the_core_refuses_leaves_the_compare();
    test_rows_that_differ_are_a_fault();
    test_core_less_strict_is_a_fault();
    test_window_save_gate();
    test_restore_sets_the_floor();
    test_ladder_floor_is_followed();
    test_fed_past_the_reservation_is_a_fault();
    test_stop_on_fault();
    std::printf("test_dsv41_core_kv_mirror: %d failures\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
