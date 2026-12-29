// The page cache of a pack once a card has read it (see banz/load/pack_cache.hpp).
#include "banz/load/pack_cache.hpp"

#include "banz/load/weight_upload.hpp"

#include <filesystem>

#ifdef __linux__
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <unistd.h>
#endif

namespace banz::load {
#ifdef __linux__
namespace {

constexpr uint64_t kDefaultFadviseMinFreeGib = 16ull;
constexpr uint64_t kKibPerGib                = 1024ull * 1024ull;

enum class FadviseMode : uint8_t { Auto, Always, Off };

FadviseMode parse_fadvise_mode(const char* raw) {
    if (raw == nullptr || *raw == '\0') return FadviseMode::Auto;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "always") return FadviseMode::Always;
    if (s == "off") return FadviseMode::Off;
    return FadviseMode::Auto;
}

uint64_t parse_min_free_gib(const char* raw) {
    if (raw == nullptr || !std::isdigit(static_cast<unsigned char>(raw[0]))) return kDefaultFadviseMinFreeGib;
    char*                    end = nullptr;
    errno                        = 0;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    constexpr uint64_t       kMaxGib = std::numeric_limits<uint64_t>::max() / kKibPerGib;
    if (errno == ERANGE || end == raw || *end != '\0' || val > kMaxGib) return kDefaultFadviseMinFreeGib;
    return static_cast<uint64_t>(val);
}

bool parse_meminfo_line_kib(const std::string& line, const char* key, uint64_t& kib_out) {
    const size_t key_len = std::strlen(key);
    if (line.size() <= key_len || line.compare(0u, key_len, key) != 0) return false;
    size_t pos = key_len;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size() || !std::isdigit(static_cast<unsigned char>(line[pos]))) return false;
    char*                    end = nullptr;
    errno                        = 0;
    const unsigned long long val = std::strtoull(line.c_str() + pos, &end, 10);
    if (errno == ERANGE || end == line.c_str() + pos) return false;
    kib_out = static_cast<uint64_t>(val);
    return true;
}

bool parse_meminfo_free_kib(const std::string& text, uint64_t& kib_out) {
    bool     has_free = false;
    uint64_t free_kib = 0u;
    size_t   start    = 0u;
    while (start < text.size()) {
        const size_t      nl   = text.find('\n', start);
        const std::string line = (nl == std::string::npos) ? text.substr(start) : text.substr(start, nl - start);
        if (parse_meminfo_line_kib(line, "MemAvailable:", kib_out)) return true;
        if (!has_free && parse_meminfo_line_kib(line, "MemFree:", free_kib)) has_free = true;
        if (nl == std::string::npos) break;
        start = nl + 1u;
    }
    if (!has_free) return false;
    kib_out = free_kib;
    return true;
}

bool read_proc_meminfo_free_kib(uint64_t& kib_out) {
    const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    std::string text;
    char        buf[4096];
    while (text.size() < 65536u) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        text.append(buf, static_cast<size_t>(n));
    }
    (void)::close(fd);
    return parse_meminfo_free_kib(text, kib_out);
}

bool should_drop(const CacheRule& rule, uint32_t rank) {
    const FadviseMode mode = parse_fadvise_mode(rule.mode);
    if (mode == FadviseMode::Always) {
        if (rank == 0u) std::fprintf(stderr, "[INFO] rank %u fadvise=always: dropping page cache\n", rank);
        return true;
    }
    if (mode == FadviseMode::Off) {
        if (rank == 0u) std::fprintf(stderr, "[INFO] rank %u fadvise=off: keeping page cache\n", rank);
        return false;
    }
    const uint64_t min_gib  = parse_min_free_gib(rule.min_free_gib);
    uint64_t       free_kib = 0u;
    if (!read_proc_meminfo_free_kib(free_kib)) {
        if (rank == 0u) {
            std::fprintf(stderr, "[INFO] rank %u fadvise=auto: /proc/meminfo unreadable, dropping page cache\n", rank);
        }
        return true;
    }
    const bool drop = free_kib < min_gib * kKibPerGib;
    if (rank == 0u || drop) {
        std::fprintf(stderr, "[INFO] rank %u fadvise=auto: %s page cache (free=%.1f GiB, min=%llu GiB)\n", rank,
                     drop ? "dropping" : "keeping", static_cast<double>(free_kib) / static_cast<double>(kKibPerGib),
                     static_cast<unsigned long long>(min_gib));
    }
    return drop;
}

void drop_file_cache(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    (void)::close(fd);
}

} // namespace

void drop_pack_cache(const std::string& pack, uint32_t world, uint32_t rank, const CacheRule& rule) {
    if (!should_drop(rule, rank)) return;
    weights::PackManifest manifest;
    std::string           ignored;
    if (!weights::read_pack_manifest(pack, manifest, &ignored)) {
        drop_file_cache(pack);
        return;
    }
    for (uint32_t r = 0; r < world; ++r) {
        const weights::PackRankFile* shard = manifest.rank_entry(r);
        if (shard != nullptr) drop_file_cache(std::filesystem::path(manifest.dir) / shard->file);
    }
}
#else
void drop_pack_cache(const std::string&, uint32_t, uint32_t, const CacheRule&) {}
#endif

} // namespace banz::load
