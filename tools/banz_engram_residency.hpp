#pragma once
// Persistent Host-RAM Engram Residency Keeper & mincore() Watchdog.
//
// Keeps read-only Engram host tables resident in host RAM across inference worker
// restarts via 2 MiB coarse-grained mlock() with strict MemAvailable reserve-GiB
// OOM protection, /proc/<pid>/maps keeper discovery for zero-second warm attach,
// and an optional low-priority background mincore() audit & rewarm watchdog.
//
// The model-agnostic half (modes, lock budget, keeper search, system calls, records) is in
// banz/core/session/ngram_residency.hpp; the names here are its names. This file keeps the Engram's own: switch and
// process names, shard file names, and the table and watchdog that report under them.

#include "banz/core/session/ngram_residency.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace banz::engram {

namespace residency = ::banz::core::session::residency;
namespace detail    = residency::detail;
using residency::kKiB;
using residency::kMiB;
using residency::kGiB;
using residency::kChunkBytes;
using residency::kDefaultPageBytes;
using residency::kDefaultReserveGiB;
using residency::kDefaultWatchdogSecs;
using residency::ResidencyMode;
using residency::Advice;
using residency::mode_name;
using residency::parse_residency_mode;
using residency::parse_reserve_gib;
using residency::parse_mem_available_bytes;
using residency::read_mem_available_bytes;
using residency::compute_lockable_bytes;
using residency::ChunkSpan;
using residency::LockPlan;
using residency::plan_chunked_mlock;
using residency::extract_maps_line_path;
using residency::maps_contains_all_paths;
using residency::KeeperMatch;
using residency::SystemOps;
using residency::make_default_system_ops;
using residency::MincoreAudit;
using residency::MappedFile;

inline constexpr const char* kKeeperProcessName   = "banz_engram_keeper";
inline constexpr const char* kEnvResidencyMode    = "BANZ_ENGRAM_RESIDENCY";
inline constexpr const char* kEnvReserveGiB       = "BANZ_ENGRAM_RESERVE_GIB";

struct ResidencyConfig {
    ResidencyMode mode             = ResidencyMode::Off;
    uint64_t      reserve_gib      = kDefaultReserveGiB;
    size_t        chunk_bytes      = kChunkBytes;
    uint32_t      watchdog_secs    = kDefaultWatchdogSecs;
    bool          force_local_lock = false;  // Set true by banz_engram_keeper daemon itself
    std::string   proc_root        = "/proc";
    std::string   meminfo_path     = "/proc/meminfo";
    std::string   keeper_comm      = kKeeperProcessName;
};

inline ResidencyConfig config_from_env(
    const std::function<const char*(const char*)>& getenv_fn = nullptr,
    std::string*                                   warn      = nullptr) {
    ResidencyConfig cfg{};
    auto            lookup = [&](const char* key) -> const char* {
        if (getenv_fn) return getenv_fn(key);
        return std::getenv(key);
    };

    if (const char* raw_mode = lookup(kEnvResidencyMode)) {
        ResidencyMode parsed = ResidencyMode::Off;
        if (parse_residency_mode(raw_mode, parsed)) {
            cfg.mode = parsed;
        } else if (warn != nullptr) {
            *warn = std::string("invalid ") + kEnvResidencyMode + "='" + raw_mode + "', defaulting to off";
        }
    }

    if (const char* raw_res = lookup(kEnvReserveGiB)) {
        uint64_t parsed_gib = kDefaultReserveGiB;
        if (parse_reserve_gib(raw_res, parsed_gib)) {
            cfg.reserve_gib = parsed_gib;
        } else if (warn != nullptr) {
            if (!warn->empty()) *warn += "; ";
            *warn += std::string("invalid ") + kEnvReserveGiB + "='" + raw_res + "', defaulting to " +
                     std::to_string(kDefaultReserveGiB);
        }
    }

    return cfg;
}

inline bool comm_matches_keeper(std::string_view comm, std::string_view expected_comm = kKeeperProcessName) noexcept {
    return residency::comm_matches(comm, expected_comm);
}

// The running banz_engram_keeper that holds every path in `target_paths` mapped in RAM.
inline KeeperMatch detect_running_keeper(const std::vector<std::string>& target_paths,
                                         const std::string&              proc_root     = "/proc",
                                         const std::string&              expected_comm = kKeeperProcessName,
                                         int64_t                         self_pid      = -1) {
    return residency::find_keeper(target_paths, proc_root, expected_comm, self_pid);
}

inline KeeperMatch detect_running_keeper(const std::string& target_path,
                                         const std::string& proc_root     = "/proc",
                                         const std::string& expected_comm = kKeeperProcessName,
                                         int64_t            self_pid      = -1) {
    return detect_running_keeper(std::vector<std::string>{target_path}, proc_root, expected_comm, self_pid);
}

// Discovers Engram table shard files in `dir_path` in deterministic sorted order.
// Prefers files matching `engram*.bin` or `*.engram`; if none exist, falls back to `*.bin`.
inline bool discover_engram_files(const std::string& dir_path, std::vector<std::string>& out_paths,
                                  std::string* err = nullptr) {
    out_paths.clear();
    std::error_code ec;
    const auto      dir = std::filesystem::path(dir_path);
    if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
        return detail::set_err(err, "engram directory does not exist: " + dir_path);
    }

    std::vector<std::string> preferred;
    std::vector<std::string> fallback_bin;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) return detail::set_err(err, "failed to scan engram directory: " + dir_path);
        std::error_code st_ec;
        if (!entry.is_regular_file(st_ec) || st_ec) continue;
        const std::string fname = entry.path().filename().string();
        const std::string low   = detail::to_lower_ascii(fname);

        std::error_code canon_ec;
        const auto      resolved = std::filesystem::canonical(entry.path(), canon_ec);
        const std::string full   = detail::normalize_path_slashes(canon_ec ? entry.path().string() : resolved.string());

        const bool ends_bin    = low.size() >= 4u && low.substr(low.size() - 4u) == ".bin";
        const bool ends_engram = low.size() >= 7u && low.substr(low.size() - 7u) == ".engram";
        const bool has_engram  = low.find("engram") != std::string::npos;

        if ((has_engram && ends_bin) || ends_engram) {
            preferred.push_back(full);
        } else if (ends_bin) {
            fallback_bin.push_back(full);
        }
    }

    out_paths = !preferred.empty() ? std::move(preferred) : std::move(fallback_bin);
    std::sort(out_paths.begin(), out_paths.end());
    if (out_paths.empty()) {
        return detail::set_err(err, "no engram shard files found in " + dir_path);
    }
    return true;
}

struct AttachReport {
    ResidencyMode effective_mode      = ResidencyMode::Off;
    bool          keeper_attached     = false;
    int64_t       keeper_pid          = 0;
    uint64_t      total_bytes         = 0ull;
    uint64_t      locked_bytes        = 0ull;
    uint64_t      prewarmed_bytes     = 0ull;
    uint64_t      mem_available_start = 0ull;
    uint64_t      mem_available_end   = 0ull;
    bool          budget_capped       = false;
    double        resident_pct        = 0.0;
    std::string   note;
};

class HostTableResidency {
public:
    explicit HostTableResidency(ResidencyConfig cfg = {}, SystemOps ops = {})
        : cfg_(std::move(cfg)), ops_(std::move(ops)) {
        const SystemOps defaults = make_default_system_ops(cfg_.meminfo_path);
        if (ops_.page_size == 0u) ops_.page_size = defaults.page_size;
        if (cfg_.chunk_bytes == 0u) cfg_.chunk_bytes = kChunkBytes;
        if (ops_.page_size > 0u && (cfg_.chunk_bytes % ops_.page_size) != 0u) {
            cfg_.chunk_bytes = ((cfg_.chunk_bytes + ops_.page_size - 1u) / ops_.page_size) * ops_.page_size;
        }
        if (!ops_.query_mem_available) ops_.query_mem_available = defaults.query_mem_available;
        if (!ops_.map_file) ops_.map_file = defaults.map_file;
        if (!ops_.unmap_file) ops_.unmap_file = defaults.unmap_file;
        if (!ops_.advise_range) ops_.advise_range = defaults.advise_range;
        if (!ops_.lock_range) ops_.lock_range = defaults.lock_range;
        if (!ops_.unlock_range) ops_.unlock_range = defaults.unlock_range;
        if (!ops_.query_mincore) ops_.query_mincore = defaults.query_mincore;
        if (!ops_.touch_range) ops_.touch_range = defaults.touch_range;
    }

    ~HostTableResidency() { close(); }

    HostTableResidency(const HostTableResidency&)            = delete;
    HostTableResidency& operator=(const HostTableResidency&) = delete;

    const ResidencyConfig&        config() const noexcept { return cfg_; }
    const std::vector<MappedFile>& files() const noexcept { return files_; }

    uint64_t total_bytes() const noexcept {
        uint64_t sum = 0ull;
        for (const auto& f : files_) sum += static_cast<uint64_t>(f.bytes);
        return sum;
    }

    uint64_t locked_bytes() const noexcept {
        uint64_t sum = 0ull;
        for (const auto& f : files_) sum += f.locked_bytes;
        return sum;
    }

    bool open_files(const std::vector<std::string>& paths, std::string* err = nullptr) {
        close();
        if (paths.empty()) return detail::set_err(err, "no engram files provided");
        files_.reserve(paths.size());
        for (const auto& p : paths) {
            MappedFile mf{};
            mf.path = detail::normalize_path_slashes(p);
            if (!ops_.map_file(p, mf.base, mf.bytes, mf.fd, err)) {
                close();
                return false;
            }
            if (mf.base != nullptr && mf.bytes > 0u) {
                (void)ops_.advise_range(mf.base, mf.bytes, Advice::Hugepage, nullptr);
                (void)ops_.advise_range(mf.base, mf.bytes, Advice::WillNeed, nullptr);
            }
            files_.push_back(std::move(mf));
        }
        return true;
    }

    bool open_file(const std::string& path, std::string* err = nullptr) {
        return open_files(std::vector<std::string>{path}, err);
    }

    bool open_directory(const std::string& dir_path, std::string* err = nullptr) {
        std::vector<std::string> found;
        if (!discover_engram_files(dir_path, found, err)) return false;
        return open_files(found, err);
    }

    void close() noexcept {
        for (auto& mf : files_) {
            if (mf.base != nullptr) {
                for (const auto& chunk : mf.locked_chunks) {
                    const auto* ptr = static_cast<const uint8_t*>(mf.base) + chunk.offset;
                    ops_.unlock_range(ptr, chunk.length);
                }
            }
            ops_.unmap_file(mf.base, mf.bytes, mf.fd);
            mf.base         = nullptr;
            mf.bytes        = 0u;
            mf.fd           = -1;
            mf.locked_bytes = 0ull;
            mf.locked_chunks.clear();
        }
        files_.clear();
    }

    // Applies the configured residency mode (`off`, `prewarm`, `mlock`, `keeper`).
    // Workers automatically attach to an already-running banz_engram_keeper when
    // present, skipping redundant mlock/rewarm for 0-second warm startup.
    bool apply_policy(AttachReport& report, std::string* err = nullptr) {
        report                = AttachReport{};
        report.effective_mode = cfg_.mode;
        report.total_bytes    = total_bytes();

        if (files_.empty()) {
            return detail::set_err(err, "no engram tables mapped");
        }
        if (cfg_.mode == ResidencyMode::Off) {
            return true;
        }

        if (!cfg_.force_local_lock) {
            std::vector<std::string> paths;
            paths.reserve(files_.size());
            for (const auto& f : files_) paths.push_back(f.path);
            const KeeperMatch km = detect_running_keeper(paths, cfg_.proc_root, cfg_.keeper_comm);
            if (km.found) {
                report.keeper_attached = true;
                report.keeper_pid      = km.pid;
                report.note            = "attached to running " + km.comm + " (pid=" + std::to_string(km.pid) + ")";
                MincoreAudit audit{};
                if (audit_mincore(audit, nullptr)) report.resident_pct = audit.resident_pct;
                return true;
            }
        }

        if (cfg_.mode == ResidencyMode::Prewarm) {
            if (!prewarm_all(report.prewarmed_bytes, err)) return false;
            MincoreAudit audit{};
            if (audit_mincore(audit, nullptr)) report.resident_pct = audit.resident_pct;
            return true;
        }

        if (cfg_.mode == ResidencyMode::Keeper) {
            // Keeper requested but not running: fall back cleanly to sequential prewarm
            // without requiring CAP_IPC_LOCK on worker processes.
            report.effective_mode = ResidencyMode::Prewarm;
            report.note           = "keeper not running; fell back to sequential prewarm";
            if (!prewarm_all(report.prewarmed_bytes, err)) return false;
            MincoreAudit audit{};
            if (audit_mincore(audit, nullptr)) report.resident_pct = audit.resident_pct;
            return true;
        }

        // ResidencyMode::Mlock: chunked 2 MiB mlock with live MemAvailable check before EVERY chunk.
        uint64_t avail_start = 0ull;
        if (ops_.query_mem_available(avail_start, nullptr)) {
            report.mem_available_start = avail_start;
        }
        std::string lock_note;
        if (!lock_chunks(report.locked_bytes, report.budget_capped, &lock_note)) {
            return detail::set_err(err, lock_note);
        }
        if (!lock_note.empty()) report.note = std::move(lock_note);
        uint64_t avail_end = 0ull;
        if (ops_.query_mem_available(avail_end, nullptr)) {
            report.mem_available_end = avail_end;
        }
        MincoreAudit audit{};
        if (audit_mincore(audit, nullptr)) report.resident_pct = audit.resident_pct;
        return true;
    }

    // Locks mapped Engram files in 2 MiB coarse-grained chunks, checking MemAvailable
    // before EVERY single chunk so host RAM can never dip below `reserve_gib`.
    // Gracefully caps on budget exhaustion or mlock RLIMIT without failing startup.
    bool lock_chunks(uint64_t& out_locked_bytes, bool& out_budget_capped, std::string* note_or_err = nullptr) {
        out_locked_bytes  = locked_bytes();
        out_budget_capped = false;

        for (size_t fi = 0u; fi < files_.size(); ++fi) {
            auto& mf = files_[fi];
            if (mf.base == nullptr || mf.bytes == 0u) continue;
            size_t offset = 0u;
            while (offset < mf.bytes) {
                const size_t len = std::min<size_t>(cfg_.chunk_bytes, mf.bytes - offset);

                uint64_t    mem_avail = 0ull;
                std::string mem_err;
                if (!ops_.query_mem_available(mem_avail, &mem_err)) {
                    out_budget_capped = true;
                    if (note_or_err != nullptr) *note_or_err = "stopped mlock (meminfo unavailable): " + mem_err;
                    return true;
                }
                const uint64_t lockable = compute_lockable_bytes(mem_avail, cfg_.reserve_gib);
                if (lockable < static_cast<uint64_t>(len)) {
                    out_budget_capped = true;
                    if (note_or_err != nullptr) {
                        *note_or_err = "mlock gracefully capped by reserve_gib=" + std::to_string(cfg_.reserve_gib) +
                                       " GiB (MemAvailable=" + std::to_string(mem_avail / kMiB) + " MiB)";
                    }
                    return true;
                }

                auto* ptr = static_cast<uint8_t*>(mf.base) + offset;
                (void)ops_.advise_range(ptr, len, Advice::Hugepage, nullptr);
                (void)ops_.advise_range(ptr, len, Advice::WillNeed, nullptr);

                std::string lock_err;
                if (!ops_.lock_range(ptr, len, &lock_err)) {
                    out_budget_capped = true;
                    if (note_or_err != nullptr) *note_or_err = "mlock gracefully capped: " + lock_err;
                    return true;
                }

                mf.locked_chunks.push_back(ChunkSpan{fi, offset, len});
                mf.locked_bytes += static_cast<uint64_t>(len);
                out_locked_bytes += static_cast<uint64_t>(len);
                offset += len;
            }
        }
        return true;
    }

    bool prewarm_all(uint64_t& out_prewarmed_bytes, std::string* err = nullptr) {
        out_prewarmed_bytes = 0ull;
        for (auto& mf : files_) {
            if (mf.base == nullptr || mf.bytes == 0u) continue;
            size_t offset = 0u;
            while (offset < mf.bytes) {
                const size_t len = std::min<size_t>(cfg_.chunk_bytes, mf.bytes - offset);
                auto*        ptr = static_cast<uint8_t*>(mf.base) + offset;
                (void)ops_.advise_range(ptr, len, Advice::Sequential, nullptr);
                (void)ops_.advise_range(ptr, len, Advice::WillNeed, nullptr);
                if (!ops_.touch_range(ptr, len, err)) return false;
                out_prewarmed_bytes += static_cast<uint64_t>(len);
                offset += len;
            }
        }
        return true;
    }

    // Audits page residency via mincore() in 2 MiB chunks (bounded O(512 B) scratch buffer
    // even for 200+ GiB Engram tables) and identifies exact evicted 2 MiB spans.
    bool audit_mincore(MincoreAudit& out, std::string* err = nullptr) const {
        out = MincoreAudit{};
        std::vector<uint8_t> vec;
        const size_t         ps = ops_.page_size;

        for (size_t fi = 0u; fi < files_.size(); ++fi) {
            const auto& mf = files_[fi];
            if (mf.base == nullptr || mf.bytes == 0u) continue;
            out.total_bytes += static_cast<uint64_t>(mf.bytes);

            size_t offset = 0u;
            while (offset < mf.bytes) {
                const size_t len = std::min<size_t>(cfg_.chunk_bytes, mf.bytes - offset);
                const auto*  ptr = static_cast<const uint8_t*>(mf.base) + offset;
                if (!ops_.query_mincore(ptr, len, vec, err)) return false;

                const size_t expected_pages = (len + ps - 1u) / ps;
                const size_t count          = std::min<size_t>(vec.size(), expected_pages);
                uint64_t     chunk_res      = 0ull;
                for (size_t i = 0u; i < count; ++i) {
                    if ((vec[i] & 1u) != 0u) ++chunk_res;
                }
                out.total_pages += static_cast<uint64_t>(expected_pages);
                out.resident_pages += chunk_res;
                if (chunk_res < static_cast<uint64_t>(expected_pages)) {
                    out.evicted_chunks.push_back(ChunkSpan{fi, offset, len});
                }
                offset += len;
            }
        }

        if (out.total_pages == 0ull) {
            out.resident_bytes = 0ull;
            out.resident_pct   = 100.0;
        } else {
            const uint64_t approx_bytes = out.resident_pages * static_cast<uint64_t>(ps);
            out.resident_bytes          = std::min<uint64_t>(approx_bytes, out.total_bytes);
            out.resident_pct            = 100.0 * static_cast<double>(out.resident_pages) /
                                          static_cast<double>(out.total_pages);
        }
        return true;
    }

    // Sequentially rewarms only the evicted 2 MiB spans reported by audit_mincore().
    uint64_t rewarm_evicted(const MincoreAudit& audit, std::string* err = nullptr) {
        uint64_t rewarmed = 0ull;
        for (const auto& span : audit.evicted_chunks) {
            if (span.file_index >= files_.size()) continue;
            auto& mf = files_[span.file_index];
            if (mf.base == nullptr || span.offset >= mf.bytes) continue;
            const size_t len = std::min<size_t>(span.length, mf.bytes - span.offset);
            auto*        ptr = static_cast<uint8_t*>(mf.base) + span.offset;
            (void)ops_.advise_range(ptr, len, Advice::Sequential, nullptr);
            (void)ops_.advise_range(ptr, len, Advice::WillNeed, nullptr);
            if (!ops_.touch_range(ptr, len, err)) break;
            ++rewarmed;
        }
        return rewarmed;
    }

private:
    ResidencyConfig         cfg_;
    SystemOps               ops_;
    std::vector<MappedFile> files_;
};

struct ResidencyTelemetry {
    uint64_t resident_bytes  = 0ull;
    uint64_t total_bytes     = 0ull;
    uint64_t locked_bytes    = 0ull;
    uint64_t rewarm_events   = 0ull;
    uint64_t rewarmed_chunks = 0ull;
    uint64_t audit_cycles    = 0ull;
    bool     keeper_attached = false;

    double resident_pct() const noexcept {
        if (total_bytes == 0ull) return 100.0;
        return 100.0 * static_cast<double>(resident_bytes) / static_cast<double>(total_bytes);
    }

    std::string format_json() const {
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      "{\"resident_bytes\":%llu,\"total_bytes\":%llu,\"locked_bytes\":%llu,"
                      "\"resident_pct\":%.2f,\"rewarm_events\":%llu,\"rewarmed_chunks\":%llu,"
                      "\"audit_cycles\":%llu,\"keeper_attached\":%s}",
                      static_cast<unsigned long long>(resident_bytes),
                      static_cast<unsigned long long>(total_bytes),
                      static_cast<unsigned long long>(locked_bytes),
                      resident_pct(),
                      static_cast<unsigned long long>(rewarm_events),
                      static_cast<unsigned long long>(rewarmed_chunks),
                      static_cast<unsigned long long>(audit_cycles),
                      keeper_attached ? "true" : "false");
        return std::string(buf);
    }

    std::string format_prometheus() const {
        std::ostringstream os;
        os << "banz_engram_resident_bytes " << resident_bytes << "\n"
           << "banz_engram_total_bytes " << total_bytes << "\n"
           << "banz_engram_locked_bytes " << locked_bytes << "\n"
           << "banz_engram_rewarm_events_total " << rewarm_events << "\n"
           << "banz_engram_rewarmed_chunks_total " << rewarmed_chunks << "\n"
           << "banz_engram_keeper_attached " << (keeper_attached ? 1 : 0) << "\n";
        return os.str();
    }
};

// Optional low-priority background thread that periodically polls mincore(),
// auto-rewarms any evicted 2 MiB spans, and publishes lock-free atomic telemetry.
class ResidencyWatchdog {
public:
    explicit ResidencyWatchdog(HostTableResidency& residency, bool keeper_attached = false) noexcept
        : residency_(residency) {
        total_bytes_.store(residency_.total_bytes(), std::memory_order_relaxed);
        locked_bytes_.store(residency_.locked_bytes(), std::memory_order_relaxed);
        keeper_attached_.store(keeper_attached, std::memory_order_relaxed);
    }

    ~ResidencyWatchdog() { stop(); }

    ResidencyWatchdog(const ResidencyWatchdog&)            = delete;
    ResidencyWatchdog& operator=(const ResidencyWatchdog&) = delete;

    void set_keeper_attached(bool attached) noexcept {
        keeper_attached_.store(attached, std::memory_order_release);
    }

    bool running() const noexcept { return running_.load(std::memory_order_acquire); }

    bool start(std::chrono::milliseconds interval) {
        if (interval.count() <= 0) return false;
        std::lock_guard<std::mutex> lock(mu_);
        if (thread_.joinable()) return false;
        stop_requested_ = false;
        interval_       = interval;
        running_.store(true, std::memory_order_release);
        thread_ = std::thread([this]() { run_loop(); });
        return true;
    }

    bool start_seconds(uint32_t interval_secs = kDefaultWatchdogSecs) {
        if (interval_secs == 0u) return false;
        return start(std::chrono::milliseconds(static_cast<int64_t>(interval_secs) * 1000ll));
    }

    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_requested_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        running_.store(false, std::memory_order_release);
    }

    // Executes one mincore() audit + targeted 2 MiB rewarm cycle and updates atomic telemetry.
    void poll_once() {
        MincoreAudit audit{};
        if (!residency_.audit_mincore(audit, nullptr)) return;

        total_bytes_.store(audit.total_bytes, std::memory_order_relaxed);
        locked_bytes_.store(residency_.locked_bytes(), std::memory_order_relaxed);
        resident_bytes_.store(audit.resident_bytes, std::memory_order_release);

        if (!audit.evicted_chunks.empty()) {
            const uint64_t count = residency_.rewarm_evicted(audit, nullptr);
            if (count > 0ull) {
                rewarm_events_.fetch_add(1ull, std::memory_order_relaxed);
                rewarmed_chunks_.fetch_add(count, std::memory_order_relaxed);
                MincoreAudit post{};
                if (residency_.audit_mincore(post, nullptr)) {
                    resident_bytes_.store(post.resident_bytes, std::memory_order_release);
                    total_bytes_.store(post.total_bytes, std::memory_order_relaxed);
                }
            }
        }
        audit_cycles_.fetch_add(1ull, std::memory_order_release);
    }

    ResidencyTelemetry snapshot() const noexcept {
        ResidencyTelemetry t{};
        t.audit_cycles    = audit_cycles_.load(std::memory_order_acquire);
        t.resident_bytes  = resident_bytes_.load(std::memory_order_acquire);
        t.total_bytes     = total_bytes_.load(std::memory_order_relaxed);
        t.locked_bytes    = locked_bytes_.load(std::memory_order_relaxed);
        t.rewarm_events   = rewarm_events_.load(std::memory_order_relaxed);
        t.rewarmed_chunks = rewarmed_chunks_.load(std::memory_order_relaxed);
        t.keeper_attached = keeper_attached_.load(std::memory_order_acquire);
        return t;
    }

private:
    void lower_thread_priority() noexcept {
#if defined(__linux__) && defined(SCHED_BATCH)
        struct sched_param sp{};
        sp.sched_priority = 0;
        (void)::pthread_setschedparam(::pthread_self(), SCHED_BATCH, &sp);
#endif
    }

    void run_loop() {
        lower_thread_priority();
        poll_once();
        std::unique_lock<std::mutex> lock(mu_);
        while (!stop_requested_) {
            cv_.wait_for(lock, interval_, [this]() { return stop_requested_; });
            if (stop_requested_) break;
            lock.unlock();
            poll_once();
            lock.lock();
        }
        running_.store(false, std::memory_order_release);
    }

    HostTableResidency&       residency_;
    std::mutex                mu_;
    std::condition_variable   cv_;
    bool                      stop_requested_ = false;
    std::chrono::milliseconds interval_{30000};
    std::thread               thread_;

    std::atomic<bool>     running_{false};
    std::atomic<uint64_t> resident_bytes_{0ull};
    std::atomic<uint64_t> total_bytes_{0ull};
    std::atomic<uint64_t> locked_bytes_{0ull};
    std::atomic<uint64_t> rewarm_events_{0ull};
    std::atomic<uint64_t> rewarmed_chunks_{0ull};
    std::atomic<uint64_t> audit_cycles_{0ull};
    std::atomic<bool>     keeper_attached_{false};
};

}  // namespace banz::engram
