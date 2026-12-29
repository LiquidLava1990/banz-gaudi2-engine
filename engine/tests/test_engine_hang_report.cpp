// Host test for the engine report after a step that never completed (banz/engine_hang_report.hpp). No card needed.
#include "banz/engine_hang_report.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::printf("[FAIL] %s\n", what);
    }
}

constexpr const char* kStatus =
    "\nCORE  TPC   is_idle  QM_GLBL_STS0  QM_CGM_STS  STATUS\n"
    "----  ---  -------  ------------  ----------  ------\n"
    "0     0    Y        0xf00ff00     0x0         0x40a\n"
    "1     3    N        0xf00ff00     0x0         0x48b\n"
    "\nDCORE  MME  is_idle  QM_GLBL_STS0  MME_ARCH_STATUS\n"
    "0      -    Y        0xf00ff00     0x0\n";

// Three cores as gaudi2.c:8170 prints them: every idle bit (0xee); the driver's idle with the vector pipe not empty
// (0xea: its mask has no bit 2); busy (0x4a). Then an MME table, which is no TPC table.
constexpr const char* kTpcStatus =
    "\nCORE  TPC  is_idle  QM_GLBL_STS0  QM_CGM_STS  STATUS\n"
    "0     0    Y        0x1f1f1f      0x100       0xee\n"
    "0     6    Y        0x1f1f1f      0x100       0xea\n"
    "0     7    Y        zz            0x100       0xq\n"
    "1     2    N        0x1f1f1f      0x100       0x4a\n"
    "\nMME  Stub  is_idle  QM_GLBL_STS0  MME_ARCH_STATUS\n"
    "0    N     Y        0x1f1f1f      0x0\n";

constexpr const char* kAllIdle =
    "\nCORE  TPC  is_idle  QM_GLBL_STS0  QM_CGM_STS  STATUS\n"
    "0     0    Y        0x1f1f1f      0x100       0xee\n"
    "3     5    Y        0x1f1f1f      0x100       0xfe\n";

int fake_status(int fd, char* buf, uint32_t size, int* actual) {
    if (fd != 7 || size < std::strlen(kStatus)) return -1;
    std::memcpy(buf, kStatus, std::strlen(kStatus));
    *actual = int(std::strlen(kStatus));
    return 0;
}
int fake_tpc(int, char* buf, uint32_t size, int* actual) {
    if (size < std::strlen(kTpcStatus)) return -1;
    std::memcpy(buf, kTpcStatus, std::strlen(kTpcStatus));
    *actual = int(std::strlen(kTpcStatus));
    return 0;
}
int fake_too_long(int, char*, uint32_t size, int* actual) {
    *actual = int(size) + 100;
    return 0;
}

// The driver's text as hl_engine_data_sprintf writes it (habanalabs common/device.c:497): every header and every row is
// its own string with its NUL, and the size counts the NULs.
std::string driver_pieces() {
    const char* pieces[] = {
        "\nCORE  EDMA  is_idle  QM_GLBL_STS0  DMA_CORE_STS0  DMA_CORE_STS1\n"
        "----  ----  -------  ------------  -------------  -------------\n",
        "0     0     Y        0x1f1f1f      0x0            0x0\n",
        "\nCORE  TPC  is_idle  QM_GLBL_STS0  QM_CGM_STS  STATUS\n"
        "----  ---  -------  ------------  ----------  ------\n",
        "0     0    Y        0x1f1f1f      0x100       0xee\n",
        "1     2    N        0x1f1f1f      0x100       0x4a\n",
    };
    std::string out;
    for (const char* p : pieces) out.append(p, std::strlen(p) + 1u);
    return out;
}
int fake_driver_pieces(int, char* buf, uint32_t size, int* actual) {
    const std::string text = driver_pieces();
    if (size < text.size()) return -1;
    std::memcpy(buf, text.data(), text.size());
    *actual = int(text.size());
    return 0;
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

void test_only_busy_engines_are_listed() {
    const std::string out = banz::busy_engine_lines(kStatus);
    check(has(out, "1     3    N"), "the busy engine is listed");
    check(!has(out, "0     0    Y"), "idle engines are left out");
    check(has(out, "CORE  TPC"), "its table's header is kept");
    check(!has(out, "MME_ARCH_STATUS"), "a table without a busy engine is left out");
}

void test_all_idle_says_so() {
    check(banz::busy_engine_lines("CORE  TPC  is_idle  STATUS\n0  0  Y  0x0\n") == "", "nothing busy, nothing listed");
    check(has(banz::engine_hang_report(8, nullptr), "not available"), "a missing driver call is named");
}

void test_report_from_the_driver_call() {
    check(has(banz::engine_hang_report(7, &fake_status), "1     3    N"), "the driver's text is read");
    check(has(banz::engine_hang_report(8, &fake_status), "failed"), "a failed driver call is named");
    check(banz::engine_hang_report(7, &fake_too_long).size() < banz::kEngineStatusBytes + 200u, "a too long size is cut to the buffer");
}

void test_missing_idle_bits_are_named() {
    check(banz::tpc_missing_idle_bits(0xeeu).empty(), "0xee has every idle bit");
    check(banz::tpc_missing_idle_bits(0xeau) == "vector_pipe_empty", "0xea lacks only the vector pipe bit");
    check(banz::tpc_missing_idle_bits(0x0u) == "scalar_pipe_empty,vector_pipe_empty,iq_empty,sb_empty,qm_idle,qm_rdy",
          "0 lacks all six, in bit order");
}

void test_tpc_rows_are_parsed() {
    const std::vector<banz::TpcRow> rows = banz::tpc_rows(kTpcStatus);
    check(rows.size() == 3u, "three TPC rows: the unreadable row and the MME table are left out");
    check(rows.size() == 3u && rows[0].status == 0xeeu && rows[1].status == 0xeau && rows[2].status == 0x4au,
          "each row's STATUS is read as hex");
    check(banz::tpc_rows(kStatus).size() == 2u, "the dashes under the header are no row");
}

void test_tpc_report_names_the_unfinished_core() {
    const std::string out = banz::tpc_status_report(kTpcStatus);
    check(has(out, "0     6    Y        0x1f1f1f      0x100       0xea  NOT vector_pipe_empty"),
          "the core the driver calls idle with its vector pipe not empty is named");
    check(has(out, "0     0    Y        0x1f1f1f      0x100       0xee  all idle bits"), "a fully idle core says so");
    check(has(out, "TPC VERDICT: 2 core(s) lack an idle bit"), "the verdict counts the cores that never finished");
    check(has(banz::tpc_status_report(kAllIdle), "every core has all six idle bits"), "all idle: launch never ran or signal dropped");
    check(has(banz::tpc_status_report(""), "no TPC table"), "no table is named");
}

void test_tpc_rows_only_behind_the_switch() {
    const std::string off = banz::engine_hang_report(7, &fake_tpc);
    const std::string on = banz::engine_hang_report(7, &fake_tpc, true);
    check(!has(off, "TPC STATUS"), "switch off: the report is as before");
    check(on.compare(0, off.size(), off) == 0, "switch on: the busy part comes first, unchanged");
    check(has(on, "TPC STATUS of every core") && has(on, "TPC VERDICT"), "switch on: every TPC row and the verdict");
}

void test_driver_strings_are_joined() {
    const std::string out = banz::engine_hang_report(7, &fake_driver_pieces, true);
    check(has(out, "busy engines:") && has(out, "1     2    N"), "a busy row behind the first NUL is seen");
    check(!has(out, "every engine is idle"), "a busy core is never reported as all idle");
    check(has(out, "TPC STATUS of every core") && has(out, "NOT "), "the TPC table behind the first NUL is parsed");
    check(has(banz::engine_hang_report(7, &fake_too_long), "no engine table"), "no table gives no idle verdict");
}

}  // namespace

int main() {
    test_only_busy_engines_are_listed();
    test_all_idle_says_so();
    test_report_from_the_driver_call();
    test_missing_idle_bits_are_named();
    test_tpc_rows_are_parsed();
    test_tpc_report_names_the_unfinished_core();
    test_tpc_rows_only_behind_the_switch();
    test_driver_strings_are_joined();
    std::printf("engine hang report: %d failed\n", g_failures);
    return g_failures ? 1 : 0;
}
