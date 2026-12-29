#pragma once

// Which engines are still busy after a step that never completed (BANZ_HANG_REPORT=1). A busy TPC points to a kernel
// that does not end, a busy MME to the matrix engine or its firmware, and no busy engine to a lost completion signal.
// With the I-cache bulk load on (BANZ_TPC_CODE_LOAD 32 or 64) every TPC row follows with its STATUS bit by bit: the
// Gaudi 2 driver's idle mask (habanalabs gaudi2/gaudi2_masks.h:81) leaves out VECTOR_PIPE_EMPTY (bit 2), which the
// Gaudi 1 mask holds (include/gaudi/gaudi_masks.h:313) and which Intel polls after its I-cache prefetch, before
// TPC_EXECUTE (gaudi/gaudi.c:8755 gaudi_run_tpc_kernel), so a core whose load never finished can read idle there.
// Read only: one driver query on a path where the card is already given up.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#endif

namespace banz {

// int hlthunk_get_engine_status(int fd, char* status_buf, uint32_t status_buf_size, int* actual_size)
using EngineStatusFn = int (*)(int, char*, uint32_t, int*);

inline constexpr uint32_t kEngineStatusBytes = 1u << 20;  // HL_ENGINES_DATA_MAX_SIZE

inline bool has_field(const std::string& line, const char* want) {
    std::istringstream fields(line);
    for (std::string f; fields >> f;) {
        if (f == want) return true;
    }
    return false;
}

// The rows of the driver's engine tables whose is_idle column is N, each table with its header.
inline std::string busy_engine_lines(const std::string& status) {
    std::istringstream lines(status);
    std::string out, header;
    for (std::string line; std::getline(lines, line);) {
        if (has_field(line, "is_idle")) header = line + "\n";
        if (!has_field(line, "N")) continue;
        out += header + line + "\n";
        header.clear();
    }
    return out;
}

// TPC CFG_STATUS bits that read 1 on an idle core (gaudi2 asic_reg/dcore0_tpc0_cfg_masks.h:324 to 334).
struct TpcIdleBit {
    uint32_t mask;
    const char* name;
};
inline constexpr TpcIdleBit kTpcIdleBits[] = {{0x02u, "scalar_pipe_empty"}, {0x04u, "vector_pipe_empty"},
                                              {0x08u, "iq_empty"},          {0x20u, "sb_empty"},
                                              {0x40u, "qm_idle"},           {0x80u, "qm_rdy"}};

// The names of the idle bits `status` lacks, comma separated ("" on a fully idle core).
inline std::string tpc_missing_idle_bits(uint32_t status) {
    std::string out;
    for (const TpcIdleBit& b : kTpcIdleBits) {
        if ((status & b.mask) != 0u) continue;
        out += (out.empty() ? "" : ",") + std::string(b.name);
    }
    return out;
}

// One row of the driver's TPC table: dcore, instance, is_idle, QM_GLBL_STS0, QM_CGM_STS, STATUS (gaudi2.c:8170).
struct TpcRow {
    std::string line;
    uint32_t status = 0u;
};

inline bool parse_tpc_row(const std::string& line, TpcRow& out) {
    std::istringstream fields(line);
    std::vector<std::string> f;
    for (std::string s; fields >> s;) f.push_back(s);
    if (f.size() != 6u || (f[2] != "Y" && f[2] != "N")) return false;
    char* end = nullptr;
    const unsigned long v = std::strtoul(f[5].c_str(), &end, 16);
    if (end == f[5].c_str() || *end != '\0') return false;
    out = TpcRow{line, static_cast<uint32_t>(v)};
    return true;
}

// The rows of the TPC table, header "CORE  TPC  is_idle  QM_GLBL_STS0  QM_CGM_STS  STATUS" (gaudi2.c:8182).
inline std::vector<TpcRow> tpc_rows(const std::string& status) {
    std::istringstream lines(status);
    std::vector<TpcRow> rows;
    bool in_tpc = false;
    for (std::string line; std::getline(lines, line);) {
        if (has_field(line, "is_idle")) {
            in_tpc = has_field(line, "TPC") && has_field(line, "STATUS");
            continue;
        }
        TpcRow row;
        if (in_tpc && parse_tpc_row(line, row)) rows.push_back(row);
    }
    return rows;
}

// Every TPC row with the idle bits its STATUS lacks, then what they say about the lost completion.
inline std::string tpc_status_report(const std::string& status) {
    const std::vector<TpcRow> rows = tpc_rows(status);
    if (rows.empty()) return "TPC STATUS: no TPC table in the driver's text\n";
    std::string out = "TPC STATUS of every core (dcore, instance, is_idle, QM_GLBL_STS0, QM_CGM_STS, STATUS):\n";
    size_t short_rows = 0;
    for (const TpcRow& r : rows) {
        const std::string missing = tpc_missing_idle_bits(r.status);
        short_rows += missing.empty() ? 0u : 1u;
        out += r.line + (missing.empty() ? "  all idle bits\n" : "  NOT " + missing + "\n");
    }
    if (short_rows != 0u) {
        return out + "TPC VERDICT: " + std::to_string(short_rows) +
               " core(s) lack an idle bit: a kernel or an I-cache load there never finished\n";
    }
    return out + "TPC VERDICT: every core has all six idle bits: the lost completion is of a launch that never ran "
                 "or whose signal was dropped\n";
}

// Whether `text` holds an engine table at all (a header with the is_idle column): with none, no idle verdict.
inline bool has_table(const std::string& text) {
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        if (has_field(line, "is_idle")) return true;
    }
    return false;
}

// The driver's engine tables, or "" with `err` set. The driver writes every header and row as its own string
// with its NUL and counts the NULs (habanalabs common/device.c:497 hl_engine_data_sprintf): the strings are
// joined here, a read up to the first NUL saw the first header only.
inline std::string engine_status_text(int fd, EngineStatusFn status_fn, std::string& err) {
    if (status_fn == nullptr) {
        err = "engine status not available in this driver library";
        return {};
    }
    std::vector<char> buf(kEngineStatusBytes, '\0');
    int size = 0;
    if (const int rc = status_fn(fd, buf.data(), kEngineStatusBytes, &size); rc != 0) {
        err = "engine status query failed, rc=" + std::to_string(rc);
        return {};
    }
    const size_t used = size > 0 ? std::min<size_t>(size_t(size), buf.size()) : 0u;
    std::string text(buf.data(), used);
    text.erase(std::remove(text.begin(), text.end(), '\0'), text.end());
    return text;
}

// The busy engines; with `with_tpc_rows` (the code load's switch is on) every TPC's STATUS after them.
inline std::string engine_hang_report(int fd, EngineStatusFn status_fn, bool with_tpc_rows = false) {
    std::string err;
    const std::string text = engine_status_text(fd, status_fn, err);
    if (!err.empty()) return err;
    if (!has_table(text)) return "no engine table in the driver's text (" + std::to_string(text.size()) + " bytes)";
    const std::string busy = busy_engine_lines(text);
    const std::string out =
        busy.empty() ? "every engine is idle: a completion signal was lost" : "busy engines:\n" + busy;
    return with_tpc_rows ? out + "\n" + tpc_status_report(text) : out;
}

inline bool hang_report_enabled() {
    const char* v = std::getenv("BANZ_HANG_REPORT");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// The driver's status call from its already loaded library, or null.
inline EngineStatusFn engine_status_fn([[maybe_unused]] void* hlthunk_library) {
#ifdef __linux__
    if (hlthunk_library != nullptr) return reinterpret_cast<EngineStatusFn>(dlsym(hlthunk_library, "hlthunk_get_engine_status"));
#endif
    return nullptr;
}

}  // namespace banz
