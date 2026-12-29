// SPDX-License-Identifier: Apache-2.0
#pragma once
// Keeping host tables (banz/core/ngram_table.hpp) in host memory across restarts, for every model that has one:
//   - the residency modes and the lock budget: 2 MiB pieces, never past MemAvailable less a reserve,
//   - finding a running keeper, a process of a given name that maps every file of the table (/proc/<pid>/comm and maps),
//   - the system calls behind it (map, advise, mlock, mincore, touch) as functions a test can replace,
//   - the records of a mapped file, its locked pieces and an audit of its resident pages.
// The model brings its switch names, its keeper's process name and the files of its table.
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <new>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace banz::core::session::residency {

inline constexpr uint64_t    kKiB                 = 1024ull;
inline constexpr uint64_t    kMiB                 = 1024ull * 1024ull;
inline constexpr uint64_t    kGiB                 = 1024ull * 1024ull * 1024ull;
inline constexpr size_t      kChunkBytes          = 2u * 1024u * 1024u;  // 2 MiB coarse-grained lock/rewarm span
inline constexpr size_t      kDefaultPageBytes    = 4096u;
inline constexpr uint64_t    kDefaultReserveGiB   = 32ull;
inline constexpr uint32_t    kDefaultWatchdogSecs = 30u;

enum class ResidencyMode : uint8_t {
    Off     = 0,
    Prewarm = 1,
    Mlock   = 2,
    Keeper  = 3,
};

enum class Advice : uint8_t {
    Hugepage     = 0,
    WillNeed     = 1,
    Sequential   = 2,
    PopulateRead = 3,
};

inline const char* mode_name(ResidencyMode m) noexcept {
    switch (m) {
        case ResidencyMode::Off:     return "off";
        case ResidencyMode::Prewarm: return "prewarm";
        case ResidencyMode::Mlock:   return "mlock";
        case ResidencyMode::Keeper:  return "keeper";
    }
    return "off";
}

namespace detail {

inline std::string_view trim_view(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

inline std::string normalize_path_slashes(std::string_view p) {
    std::string out(p);
    for (char& c : out) {
        if (c == '\\') c = '/';
    }
    while (out.size() > 1u && out.back() == '/') out.pop_back();
    return out;
}

inline int64_t current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<int64_t>(::_getpid());
#else
    return static_cast<int64_t>(::getpid());
#endif
}

inline bool set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
}

inline bool read_small_text_file(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

inline bool is_all_digits(std::string_view s) noexcept {
    if (s.empty()) return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

}  // namespace detail

inline bool parse_residency_mode(std::string_view raw, ResidencyMode& out) noexcept {
    const std::string low = detail::to_lower_ascii(detail::trim_view(raw));
    if (low.empty() || low == "off" || low == "0" || low == "false" || low == "none") {
        out = ResidencyMode::Off;
        return true;
    }
    if (low == "prewarm" || low == "warm") {
        out = ResidencyMode::Prewarm;
        return true;
    }
    if (low == "mlock" || low == "lock") {
        out = ResidencyMode::Mlock;
        return true;
    }
    if (low == "keeper" || low == "attach") {
        out = ResidencyMode::Keeper;
        return true;
    }
    return false;
}

inline bool parse_reserve_gib(std::string_view raw, uint64_t& out_gib) noexcept {
    const std::string_view trimmed = detail::trim_view(raw);
    if (trimmed.empty()) return false;
    uint64_t val = 0u;
    for (char c : trimmed) {
        if (c < '0' || c > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10ull) return false;
        val = val * 10ull + digit;
    }
    out_gib = val;
    return true;
}

// Parses `MemAvailable:` from Linux /proc/meminfo text into bytes.
// Fails closed (returns false) if MemAvailable is absent or malformed.
inline bool parse_mem_available_bytes(std::string_view meminfo_text, uint64_t& out_bytes) noexcept {
    size_t pos = 0u;
    while (pos < meminfo_text.size()) {
        const size_t           nl   = meminfo_text.find('\n', pos);
        const std::string_view line = meminfo_text.substr(pos, nl == std::string_view::npos ? meminfo_text.size() - pos : nl - pos);
        pos                         = (nl == std::string_view::npos) ? meminfo_text.size() : nl + 1u;

        constexpr std::string_view kKey = "MemAvailable:";
        if (line.size() < kKey.size() || line.substr(0, kKey.size()) != kKey) continue;

        std::string_view rest = detail::trim_view(line.substr(kKey.size()));
        size_t           num_end = 0u;
        while (num_end < rest.size() && rest[num_end] >= '0' && rest[num_end] <= '9') ++num_end;
        if (num_end == 0u) return false;

        uint64_t value = 0u;
        if (!parse_reserve_gib(rest.substr(0, num_end), value)) return false;

        const std::string unit = detail::to_lower_ascii(detail::trim_view(rest.substr(num_end)));
        uint64_t          mult = kKiB;
        if (unit.empty() || unit == "kb") {
            mult = kKiB;
        } else if (unit == "b") {
            mult = 1ull;
        } else if (unit == "mb") {
            mult = kMiB;
        } else if (unit == "gb") {
            mult = kGiB;
        } else {
            return false;
        }
        if (value > std::numeric_limits<uint64_t>::max() / mult) return false;
        out_bytes = value * mult;
        return true;
    }
    return false;
}

inline bool read_mem_available_bytes(const std::string& meminfo_path, uint64_t& out_bytes, std::string* err = nullptr) {
    std::string text;
    if (!detail::read_small_text_file(meminfo_path, text)) {
        return detail::set_err(err, "failed to read meminfo: " + meminfo_path);
    }
    if (!parse_mem_available_bytes(text, out_bytes)) {
        return detail::set_err(err, "MemAvailable entry missing or malformed in " + meminfo_path);
    }
    return true;
}

inline uint64_t compute_lockable_bytes(uint64_t mem_available_bytes, uint64_t reserve_gib) noexcept {
    if (reserve_gib > std::numeric_limits<uint64_t>::max() / kGiB) return 0ull;
    const uint64_t reserve_bytes = reserve_gib * kGiB;
    if (mem_available_bytes <= reserve_bytes) return 0ull;
    return mem_available_bytes - reserve_bytes;
}

struct ChunkSpan {
    size_t file_index = 0u;
    size_t offset     = 0u;
    size_t length     = 0u;
};

struct LockPlan {
    std::vector<ChunkSpan> chunks;
    uint64_t               planned_bytes = 0ull;
    uint64_t               total_bytes   = 0ull;
    bool                   partial       = false;
};

// Plans 2 MiB coarse-grained mlock spans without ever exceeding (MemAvailable - reserve_gib).
inline LockPlan plan_chunked_mlock(uint64_t file_bytes, uint64_t mem_available_bytes, uint64_t reserve_gib,
                                   size_t chunk_bytes = kChunkBytes, size_t file_index = 0u) {
    LockPlan plan{};
    plan.total_bytes = file_bytes;
    if (file_bytes == 0ull || chunk_bytes == 0u) return plan;

    const uint64_t budget    = compute_lockable_bytes(mem_available_bytes, reserve_gib);
    uint64_t       remaining = budget;
    uint64_t       offset    = 0ull;

    while (offset < file_bytes) {
        const size_t len = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, file_bytes - offset));
        if (remaining < static_cast<uint64_t>(len)) {
            plan.partial = true;
            break;
        }
        plan.chunks.push_back(ChunkSpan{file_index, static_cast<size_t>(offset), len});
        plan.planned_bytes += static_cast<uint64_t>(len);
        remaining -= static_cast<uint64_t>(len);
        offset += static_cast<uint64_t>(len);
    }
    if (plan.planned_bytes < file_bytes) plan.partial = true;
    return plan;
}

// Linux truncates /proc/<pid>/comm to TASK_COMM_LEN - 1 = 15 characters.
inline bool comm_matches(std::string_view comm, std::string_view expected_comm) noexcept {
    const std::string_view clean = detail::trim_view(comm);
    if (clean.empty() || expected_comm.empty()) return false;
    if (clean == expected_comm) return true;
    constexpr size_t kLinuxCommMax = 15u;
    if (expected_comm.size() > kLinuxCommMax && clean == expected_comm.substr(0, kLinuxCommMax)) {
        return true;
    }
    return false;
}

// Extracts the mapped file path from a single /proc/<pid>/maps line.
// Rejects deleted mappings (" (deleted)") so stale unlinked tables never trigger a false hit.
inline bool extract_maps_line_path(std::string_view line, std::string& out_path) {
    size_t pos = 0u;
    auto   skip_ws = [&]() {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    };
    auto skip_tok = [&]() -> bool {
        skip_ws();
        const size_t start = pos;
        while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t' && line[pos] != '\r' && line[pos] != '\n') {
            ++pos;
        }
        return pos > start;
    };

    // Standard /proc/<pid>/maps format: addr perms offset dev inode [pathname]
    for (int col = 0; col < 5; ++col) {
        if (!skip_tok()) return false;
    }
    skip_ws();
    if (pos >= line.size()) return false;

    std::string_view raw_path = line.substr(pos);
    while (!raw_path.empty() && (raw_path.back() == '\r' || raw_path.back() == '\n' || raw_path.back() == ' ')) {
        raw_path.remove_suffix(1);
    }
    if (raw_path.empty() || raw_path.front() == '[') return false;

    constexpr std::string_view kDeleted = " (deleted)";
    if (raw_path.size() >= kDeleted.size() &&
        raw_path.substr(raw_path.size() - kDeleted.size()) == kDeleted) {
        return false;
    }
    out_path = detail::normalize_path_slashes(raw_path);
    return true;
}

inline bool maps_contains_all_paths(std::string_view maps_text, const std::vector<std::string>& target_paths,
                                    std::string* first_matched_path = nullptr) {
    if (target_paths.empty()) return false;
    std::vector<std::string> targets;
    targets.reserve(target_paths.size());
    for (const auto& p : target_paths) targets.push_back(detail::normalize_path_slashes(p));
    std::vector<uint8_t> matched(targets.size(), 0u);
    size_t               remaining = targets.size();

    size_t pos = 0u;
    while (pos < maps_text.size() && remaining > 0u) {
        const size_t           nl   = maps_text.find('\n', pos);
        const std::string_view line = maps_text.substr(pos, nl == std::string_view::npos ? maps_text.size() - pos : nl - pos);
        pos                         = (nl == std::string_view::npos) ? maps_text.size() : nl + 1u;

        std::string mapped;
        if (!extract_maps_line_path(line, mapped)) continue;
        for (size_t i = 0u; i < targets.size(); ++i) {
            if (!matched[i] && mapped == targets[i]) {
                matched[i] = 1u;
                --remaining;
                if (first_matched_path != nullptr && first_matched_path->empty()) {
                    *first_matched_path = mapped;
                }
            }
        }
    }
    return remaining == 0u;
}

struct KeeperMatch {
    bool        found = false;
    int64_t     pid   = 0;
    std::string comm;
    std::string matched_path;
};

// Scans <proc_root>/<pid>/comm and <proc_root>/<pid>/maps to locate a running
// `expected_comm` process holding every path in `target_paths` mapped in RAM.
inline KeeperMatch find_keeper(const std::vector<std::string>& target_paths,
                               const std::string&              proc_root,
                               const std::string&              expected_comm,
                               int64_t                         self_pid = -1) {
    KeeperMatch result{};
    if (target_paths.empty()) return result;

    const int64_t   ignore_pid = (self_pid >= 0) ? self_pid : detail::current_pid();
    std::error_code ec;
    const auto      root = std::filesystem::path(proc_root);
    if (!std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec)) {
        return result;
    }

    // Collect and sort numeric PIDs deterministically.
    std::vector<std::pair<int64_t, std::filesystem::path>> pids;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        const std::string name = entry.path().filename().string();
        if (!detail::is_all_digits(name)) continue;
        uint64_t parsed_pid = 0u;
        if (!parse_reserve_gib(name, parsed_pid)) continue;
        const int64_t pid = static_cast<int64_t>(parsed_pid);
        if (pid == ignore_pid) continue;
        pids.emplace_back(pid, entry.path());
    }
    std::sort(pids.begin(), pids.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    for (const auto& [pid, pid_dir] : pids) {
        std::string comm;
        if (!detail::read_small_text_file((pid_dir / "comm").string(), comm)) continue;
        if (!comm_matches(comm, expected_comm)) continue;

        std::string maps;
        if (!detail::read_small_text_file((pid_dir / "maps").string(), maps)) continue;

        std::string matched_path;
        if (maps_contains_all_paths(maps, target_paths, &matched_path)) {
            result.found        = true;
            result.pid          = pid;
            result.comm         = std::string(detail::trim_view(comm));
            result.matched_path = std::move(matched_path);
            return result;
        }
    }
    return result;
}

// Pluggable OS virtual-memory operations (real Linux syscalls under __linux__,
// injectable mocks for deterministic cross-platform unit tests).
struct SystemOps {
    size_t page_size = kDefaultPageBytes;

    std::function<bool(uint64_t& out_bytes, std::string* err)>                              query_mem_available;
    std::function<bool(const std::string& path, void*& base, size_t& bytes, int& fd, std::string* err)> map_file;
    std::function<void(void* base, size_t bytes, int fd)>                                   unmap_file;
    std::function<bool(void* addr, size_t len, Advice advice, std::string* err)>            advise_range;
    std::function<bool(const void* addr, size_t len, std::string* err)>                     lock_range;
    std::function<void(const void* addr, size_t len)>                                       unlock_range;
    std::function<bool(const void* addr, size_t len, std::vector<uint8_t>& vec, std::string* err)> query_mincore;
    std::function<bool(const void* addr, size_t len, std::string* err)>                     touch_range;
};

inline SystemOps make_default_system_ops(const std::string& meminfo_path = "/proc/meminfo") {
    SystemOps ops{};

#if defined(__linux__)
    const long ps = ::sysconf(_SC_PAGESIZE);
    ops.page_size = (ps > 0) ? static_cast<size_t>(ps) : kDefaultPageBytes;

    ops.query_mem_available = [meminfo_path](uint64_t& out_bytes, std::string* err) -> bool {
        return read_mem_available_bytes(meminfo_path, out_bytes, err);
    };

    ops.map_file = [](const std::string& path, void*& base, size_t& bytes, int& fd, std::string* err) -> bool {
        base  = nullptr;
        bytes = 0u;
        fd    = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return detail::set_err(err, "open(" + path + ") failed: " + std::strerror(errno));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int e = errno;
            ::close(fd);
            fd = -1;
            return detail::set_err(err, "fstat(" + path + ") failed: " + std::strerror(e));
        }
        if (st.st_size <= 0) {
            bytes = 0u;
            base  = nullptr;
            return true;
        }
        bytes     = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) {
            const int e = errno;
            ::close(fd);
            fd    = -1;
            bytes = 0u;
            return detail::set_err(err, "mmap(" + path + ") failed: " + std::strerror(e));
        }
        base = ptr;
        return true;
    };

    ops.unmap_file = [](void* base, size_t bytes, int fd) {
        if (base != nullptr && bytes > 0u) ::munmap(base, bytes);
        if (fd >= 0) ::close(fd);
    };

    ops.advise_range = [](void* addr, size_t len, Advice advice, std::string* err) -> bool {
        if (addr == nullptr || len == 0u) return true;
        int flag = MADV_WILLNEED;
        switch (advice) {
            case Advice::Hugepage:
#ifdef MADV_HUGEPAGE
                flag = MADV_HUGEPAGE;
#else
                return true;
#endif
                break;
            case Advice::WillNeed:
                flag = MADV_WILLNEED;
                break;
            case Advice::Sequential:
                flag = MADV_SEQUENTIAL;
                break;
            case Advice::PopulateRead:
                flag = 22;  // MADV_POPULATE_READ (Linux 5.14+)
                break;
        }
        if (::madvise(addr, len, flag) != 0) {
            if (advice == Advice::Hugepage || advice == Advice::PopulateRead) {
                return true;  // Best-effort advisory on older kernels or THP=never
            }
            return detail::set_err(err, std::string("madvise failed: ") + std::strerror(errno));
        }
        return true;
    };

    ops.lock_range = [](const void* addr, size_t len, std::string* err) -> bool {
        if (addr == nullptr || len == 0u) return true;
        if (::mlock(addr, len) != 0) {
            return detail::set_err(err, std::string("mlock failed: ") + std::strerror(errno));
        }
        return true;
    };

    ops.unlock_range = [](const void* addr, size_t len) {
        if (addr != nullptr && len > 0u) (void)::munlock(addr, len);
    };

    ops.query_mincore = [page_size = ops.page_size](const void* addr, size_t len, std::vector<uint8_t>& vec,
                                                    std::string* err) -> bool {
        if (addr == nullptr || len == 0u) {
            vec.clear();
            return true;
        }
        const size_t pages = (len + page_size - 1u) / page_size;
        vec.assign(pages, 0u);
        if (::mincore(const_cast<void*>(addr), len, vec.data()) != 0) {
            return detail::set_err(err, std::string("mincore failed: ") + std::strerror(errno));
        }
        return true;
    };

    ops.touch_range = [page_size = ops.page_size](const void* addr, size_t len, std::string* err) -> bool {
        (void)err;
        if (addr == nullptr || len == 0u) return true;
        const auto*           bytes = static_cast<const volatile uint8_t*>(addr);
        volatile uint8_t      sink  = 0u;
        for (size_t off = 0u; off < len; off += page_size) {
            sink = static_cast<uint8_t>(sink ^ bytes[off]);
        }
        sink = static_cast<uint8_t>(sink ^ bytes[len - 1u]);
        (void)sink;
        return true;
    };
#else
    ops.page_size = kDefaultPageBytes;

    ops.query_mem_available = [meminfo_path](uint64_t& out_bytes, std::string* err) -> bool {
        return read_mem_available_bytes(meminfo_path, out_bytes, err);
    };

    ops.map_file = [](const std::string& path, void*& base, size_t& bytes, int& fd, std::string* err) -> bool {
        base = nullptr;
        bytes = 0u;
        fd = -1;
        std::error_code ec;
        if (!std::filesystem::exists(path, ec) || ec) {
            return detail::set_err(err, "file does not exist: " + path);
        }
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec) return detail::set_err(err, "file_size failed: " + path);
        bytes = static_cast<size_t>(sz);
        if (bytes == 0u) return true;
        auto* buf = new (std::nothrow) uint8_t[bytes];
        if (buf == nullptr) return detail::set_err(err, "allocation failed for fallback map: " + path);
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open() || !in.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(bytes))) {
            delete[] buf;
            bytes = 0u;
            return detail::set_err(err, "failed to read file: " + path);
        }
        base = buf;
        return true;
    };

    ops.unmap_file = [](void* base, size_t /*bytes*/, int /*fd*/) {
        delete[] static_cast<uint8_t*>(base);
    };

    ops.advise_range = [](void* /*addr*/, size_t /*len*/, Advice /*advice*/, std::string* /*err*/) -> bool {
        return true;
    };

    ops.lock_range = [](const void* /*addr*/, size_t /*len*/, std::string* err) -> bool {
        return detail::set_err(err, "mlock is only supported on Linux hosts");
    };

    ops.unlock_range = [](const void* /*addr*/, size_t /*len*/) {};

    ops.query_mincore = [page_size = ops.page_size](const void* addr, size_t len, std::vector<uint8_t>& vec,
                                                    std::string* /*err*/) -> bool {
        if (addr == nullptr || len == 0u) {
            vec.clear();
            return true;
        }
        const size_t pages = (len + page_size - 1u) / page_size;
        vec.assign(pages, 1u);
        return true;
    };

    ops.touch_range = [page_size = ops.page_size](const void* addr, size_t len, std::string* /*err*/) -> bool {
        if (addr == nullptr || len == 0u) return true;
        const auto*      bytes = static_cast<const volatile uint8_t*>(addr);
        volatile uint8_t sink  = 0u;
        for (size_t off = 0u; off < len; off += page_size) {
            sink = static_cast<uint8_t>(sink ^ bytes[off]);
        }
        sink = static_cast<uint8_t>(sink ^ bytes[len - 1u]);
        (void)sink;
        return true;
    };
#endif

    return ops;
}

struct MincoreAudit {
    uint64_t               resident_pages = 0ull;
    uint64_t               total_pages    = 0ull;
    uint64_t               resident_bytes = 0ull;
    uint64_t               total_bytes    = 0ull;
    double                 resident_pct   = 100.0;
    std::vector<ChunkSpan> evicted_chunks;
};

struct MappedFile {
    std::string            path;
    void*                  base         = nullptr;
    size_t                 bytes        = 0u;
    int                    fd           = -1;
    uint64_t               locked_bytes = 0ull;
    std::vector<ChunkSpan> locked_chunks;
};

}  // namespace banz::core::session::residency
