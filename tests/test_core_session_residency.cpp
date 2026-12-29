// SPDX-License-Identifier: Apache-2.0
// Host test of banz/core/session/ngram_residency.hpp on a made up table and keeper name: the lock budget, the keeper
// search over a made up /proc, and the system calls on a small file. The table and watchdog on top: test_engram_residency.
#include "banz/core/session/ngram_residency.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

namespace rs = banz::core::session::residency;
namespace fs = std::filesystem;

int g_fail = 0;
#define CHECK(c) ((c) ? void() : (++g_fail, void(std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, #c))))

void put(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << text;
}

void test_budget() {
    uint64_t bytes = 0u;
    CHECK(rs::parse_mem_available_bytes("MemTotal: 9 kB\nMemAvailable:  2048 kB\n", bytes) && bytes == 2u * rs::kMiB);
    CHECK(!rs::parse_mem_available_bytes("MemTotal: 9 kB\n", bytes));  // absent: refused, not guessed
    CHECK(rs::compute_lockable_bytes(3u * rs::kGiB, 2u) == rs::kGiB && rs::compute_lockable_bytes(rs::kGiB, 2u) == 0u);
    const auto part = rs::plan_chunked_mlock(10u * rs::kMiB, rs::kGiB + 5u * rs::kMiB, 1u);
    CHECK(part.partial && part.chunks.size() == 2u && part.planned_bytes == 4u * rs::kMiB);
    const auto whole = rs::plan_chunked_mlock(5u * rs::kMiB, 2u * rs::kGiB, 1u);
    CHECK(!whole.partial && whole.chunks.size() == 3u && whole.chunks.back().length == rs::kMiB);
}

void test_keeper(const fs::path& dir) {
    const std::string name = "toy_table_keeper_process", row = "7f00-7f01 r--s 00000000 08:01 7 ";
    const std::string proc = (dir / "proc").string();
    put(dir / "proc/41/comm", "other\n");
    put(dir / "proc/41/maps", row + "/data/a.bin\n" + row + "/data/b.bin\n");
    put(dir / "proc/42/comm", name.substr(0, 15) + "\n");  // the kernel cuts comm at 15 characters
    put(dir / "proc/42/maps", row + "/data/a.bin\n" + row + "/data/b.bin\n" + row + "/data/c.bin (deleted)\n");
    const auto hit = rs::find_keeper({"/data/a.bin", "/data/b.bin"}, proc, name);
    CHECK(hit.found && hit.pid == 42);
    CHECK(!rs::find_keeper({"/data/a.bin", "/data/c.bin"}, proc, name).found);              // an unlinked file is no hit
    CHECK(!rs::find_keeper({"/data/a.bin"}, proc, name, 42).found);                         // never the asker itself
    CHECK(!rs::find_keeper({}, proc, name).found && !rs::find_keeper({"/data/a.bin"}, proc, "").found);
}

void test_calls(const fs::path& dir) {
    put(dir / "table.bin", std::string(10000u, 'x'));
    const auto           ops = rs::make_default_system_ops();
    rs::MappedFile       f{};
    std::string          err;
    std::vector<uint8_t> pages;
    CHECK(ops.map_file((dir / "table.bin").string(), f.base, f.bytes, f.fd, &err) && f.bytes == 10000u);
    CHECK(ops.advise_range(f.base, f.bytes, rs::Advice::WillNeed, &err) && ops.touch_range(f.base, f.bytes, &err));
    CHECK(ops.query_mincore(f.base, f.bytes, pages, &err) && pages.size() == (f.bytes + ops.page_size - 1u) / ops.page_size);
    ops.unmap_file(f.base, f.bytes, f.fd);
    CHECK(!ops.map_file((dir / "missing.bin").string(), f.base, f.bytes, f.fd, &err) && !err.empty());
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("core_residency_" + std::to_string(rs::detail::current_pid()));
    test_budget();
    test_keeper(dir);
    test_calls(dir);
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("core session residency: %d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
