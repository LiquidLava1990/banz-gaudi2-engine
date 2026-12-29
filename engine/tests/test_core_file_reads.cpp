// Core file reads (banz/core/file_reads.hpp) and the weight upload with BANZ_CORE_UPLOAD_READS=1: several reads in
// flight land the same bytes as one pread, an uncached aligned range goes past the page cache (O_DIRECT) and a
// resident or unaligned one reads buffered, a read past the end fails with the file named, and upload_rank puts the
// same bytes, CRC count and read-back on the device with the switch on as with it off.
// Needs BANZ_TEST_SCRATCH: a throwaway folder on a disk file system (O_DIRECT is refused on tmpfs).
#include "banz/core/file_reads.hpp"
#include "banz/load/weight_upload.hpp"
#include "pack_writer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace bc = banz::core;
namespace bw = banz::weights;
namespace fs = std::filesystem;
using namespace banz::testing;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

std::vector<uint8_t> pattern(size_t n) {
    std::vector<uint8_t> v(n);
    uint32_t             x = 2463534242u;
    for (auto& b : v) {
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        b = static_cast<uint8_t>(x);
    }
    return v;
}

// Written, flushed and dropped from the page cache, so the next read of it is not resident.
void write_cold(const std::string& path, const std::vector<uint8_t>& bytes) {
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    (void)::fdatasync(fd);
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

struct Aligned {
    explicit Aligned(size_t n) : bytes(n), p(static_cast<uint8_t*>(std::aligned_alloc(4096u, n))) {}
    ~Aligned() { std::free(p); }
    Aligned(const Aligned&)            = delete;
    Aligned& operator=(const Aligned&) = delete;
    size_t   bytes;
    uint8_t* p;
};

void test_switch() {
    ::unsetenv("BANZ_CORE_UPLOAD_READS");
    check(!bc::upload_reads_on() && bc::upload_read_slots(2u) == 2u, "switch off: base slots");
    ::setenv("BANZ_CORE_UPLOAD_READS", "true", 1);
    check(!bc::upload_reads_on(), "switch takes exactly 1");
    ::setenv("BANZ_CORE_UPLOAD_READS", "1", 1);
    check(bc::upload_reads_on() && bc::upload_read_slots(2u) == bc::kUploadReadSlots &&
              bc::upload_read_slots(9u) == 9u,
          "switch on: at least kUploadReadSlots slots");
    ::unsetenv("BANZ_CORE_UPLOAD_READS");
}

void test_reads(const std::string& dir) {
    const size_t               size  = (3u << 20) + 777u;
    const std::vector<uint8_t> bytes = pattern(size);
    const std::string          path  = dir + "/cold.bin";
    write_cold(path, bytes);
    bc::FileReads r(3u);
    std::string   err;
    const int     id = r.open(path, &err);
    check(id >= 0 && r.open(path, &err) == id, "open once, same id: " + err);
    Aligned a(1u << 20), b(1u << 20), c(1u << 20), d(1u << 20), e(1u << 20);
    const uint64_t tail = (3u << 20);
    check(!r.mostly_resident(id, 0u, 1u << 20), "a dropped range is not resident");
    const uint64_t ta = r.post(id, 0u, 1u << 20, a.p, a.bytes); // aligned, cold: direct
    const uint64_t tc = r.post(id, tail, 777u, c.p, c.bytes);   // aligned tail, short of a block: direct
    check(r.wait(tc, &err) && std::memcmp(c.p, bytes.data() + tail, 777u) == 0, "tail read equal: " + err);
    check(r.wait(ta, &err) && std::memcmp(a.p, bytes.data(), 1u << 20) == 0, "aligned read equal: " + err);
    // Posted after the direct ones landed: a buffered read fills the cache around it.
    const uint64_t tb = r.post(id, 1000u, 1u << 20, b.p, b.bytes);       // unaligned offset: buffered
    const uint64_t td = r.post(id, 1u << 20, 1u << 20, d.p + 16, 4096u); // more than the buffer holds: refused
    const uint64_t te = r.post(id, size - 10u, 20u, e.p, e.bytes);       // past the end: fails
    check(r.wait(tb, &err) && std::memcmp(b.p, bytes.data() + 1000u, 1u << 20) == 0, "unaligned read equal: " + err);
    std::string why;
    check(!r.wait(td, &why) && why.find("buffer of 4096") != std::string::npos, "oversize read refused: " + why);
    why.clear();
    check(!r.wait(te, &why) && why.find("cold.bin") != std::string::npos, "read past the end names the file: " + why);
    const bc::FileReadCounts n = r.counts();
    std::printf("reads: direct %llu bytes, cached %llu bytes, %llu reads\n",
                static_cast<unsigned long long>(n.direct_bytes), static_cast<unsigned long long>(n.cached_bytes),
                static_cast<unsigned long long>(n.reads));
    check(n.direct_bytes == (1u << 20) + 777u, "the cold aligned reads went past the page cache");
    check(n.cached_bytes == (1u << 20) && n.reads == 3u, "the unaligned read went buffered");
    // Now resident (a buffered read of the whole file): the same aligned range reads buffered.
    std::vector<uint8_t> warm(size);
    std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(warm.data()), static_cast<std::streamsize>(size));
    check(r.mostly_resident(id, 0u, 1u << 20) && r.mostly_resident(-5, 0u, 1u), "resident after a buffered read");
    const uint64_t tw = r.post(id, 0u, 1u << 20, a.p, a.bytes);
    check(r.wait(tw, &err) && std::memcmp(a.p, bytes.data(), 1u << 20) == 0, "warm read equal: " + err);
    check(r.counts().cached_bytes == (2u << 20), "a resident range reads buffered");
    check(r.open(dir + "/missing.bin", &why) < 0 && why.find("missing.bin") != std::string::npos,
          "a missing file names itself");
    check(!r.wait(99u, &why), "an unposted ticket is refused");
}

void test_many_in_flight(const std::string& dir) {
    const size_t               size  = 8u << 20;
    const std::vector<uint8_t> bytes = pattern(size);
    const std::string          path  = dir + "/many.bin";
    write_cold(path, bytes);
    bc::FileReads r(4u);
    std::string   err;
    const int     id = r.open(path, &err);
    std::vector<std::unique_ptr<Aligned>> bufs;
    std::vector<uint64_t>                 t;
    for (uint32_t k = 0; k < 8u; ++k) {
        bufs.push_back(std::make_unique<Aligned>(1u << 20));
        t.push_back(r.post(id, uint64_t(k) << 20, 1u << 20, bufs.back()->p, 1u << 20));
    }
    bool all = true;
    for (int k = 7; k >= 0; --k) {
        all = all && r.wait(t[static_cast<size_t>(k)], &err) &&
              std::memcmp(bufs[static_cast<size_t>(k)]->p, bytes.data() + (size_t(k) << 20), 1u << 20) == 0;
    }
    r.wait_all();
    check(all, "8 reads in flight, waited out of order, all equal: " + err);
}

// Work on the landed bytes runs on the read thread before wait() returns; its refusal fails the read with its text.
void test_after_read(const std::string& dir) {
    const size_t               size  = 2u << 20;
    const std::vector<uint8_t> bytes = pattern(size);
    const std::string          path  = dir + "/after.bin";
    write_cold(path, bytes);
    bc::FileReads r(2u);
    std::string   err;
    const int     id = r.open(path, &err);
    Aligned       a(1u << 20), b(1u << 20);
    uint64_t      sum_a = 0u;
    const auto    summer = [](uint64_t& out) {
        return [&out](const uint8_t* p, uint64_t n, std::string*) {
            for (uint64_t i = 0; i < n; ++i) out += p[i];
            return true;
        };
    };
    const uint64_t ta = r.post(id, 0u, 1u << 20, a.p, a.bytes, summer(sum_a));
    const uint64_t tb = r.post(id, 1u << 20, 1u << 20, b.p, b.bytes, [](const uint8_t*, uint64_t, std::string* why) {
        *why = "work refused the bytes";
        return false;
    });
    uint64_t want = 0u;
    for (size_t i = 0; i < (1u << 20); ++i) want += bytes[i];
    check(r.wait(ta, &err) && sum_a == want, "work after the read saw the landed bytes: " + err);
    std::string why;
    check(!r.wait(tb, &why) && why.find("work refused the bytes") != std::string::npos,
          "refused work fails the read with its text: " + why);
    const uint64_t tc = r.post(id, 0u, 4096u, a.p, a.bytes, [](const uint8_t*, uint64_t, std::string*) -> bool {
        throw std::runtime_error("boom in the step");
    });
    why.clear();
    check(!r.wait(tc, &why) && why.find("boom in the step") != std::string::npos,
          "a throwing step fails its read, the process goes on: " + why);
}

bool upload_once(const bw::PlacementPlan& plan, const char* sw, uint64_t chunk, uint32_t slots,
                 std::vector<std::vector<uint8_t>>& dev, bw::UploadReport& rep, std::string& err);

// Half the pack dropped from the page cache: the upload takes cached and uncached pieces interleaved, and the device
// bytes, CRC count and read-back are still those of the switch off; a damaged byte in the dropped half is refused.
void test_upload_half_cold(const std::string& dir) {
    std::vector<PackTensor> ts;
    for (uint32_t k = 0; k < 24u; ++k) {
        const size_t n = 9000u + 2311u * k;
        ts.push_back(tensor("model.layers." + std::to_string(k) + ".w", "I8", {int64_t(n)}, n, 70u + k));
    }
    const std::string path = dir + "/half.bnzw";
    write_pack(path, ts);
    bw::PlanRequest req;
    req.pack                  = path;
    req.budget.capacity_bytes = 1ull << 30;
    req.budget.reserved_bytes = 1ull << 20;
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(req, plan, &err) && !plan.spans.empty(), "plan: " + err);
    const auto drop_head = [&] {
        const int fd = ::open(path.c_str(), O_RDONLY);
        (void)::fdatasync(fd);
        (void)::posix_fadvise(fd, 0, static_cast<off_t>(plan.spans[0].file_offset + plan.spans[0].bytes / 2u),
                              POSIX_FADV_DONTNEED);
        ::close(fd);
    };
    std::vector<std::vector<uint8_t>> off_dev, on_dev;
    bw::UploadReport                  off_rep, on_rep;
    std::string                       e1, e2;
    const bool                        off = upload_once(plan, nullptr, 8192u, 4u, off_dev, off_rep, e1);
    drop_head();
    const bool on    = upload_once(plan, "1", 8192u, 4u, on_dev, on_rep, e2);
    bool       exact = on_dev.size() == ts.size();
    for (size_t k = 0; exact && k < ts.size(); ++k) exact = on_dev[k] == ts[k].data && off_dev[k] == ts[k].data;
    check(off && on && exact, "half cold pack: every tensor byte equal, switch on and off: " + e1 + " | " + e2);
    check(on_rep.crc_verified == ts.size() && on_rep.read_back_verified == off_rep.read_back_verified,
          "half cold pack: same CRC count and read-back");
    {
        const auto   at = static_cast<std::streamoff>(plan.spans[0].file_offset + 3000u);
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(at);
        const int old = f.get();
        f.seekp(at);
        f.put(static_cast<char>(old ^ 0x01));
    }
    drop_head();
    std::vector<std::vector<uint8_t>> dev;
    bw::UploadReport                  rep;
    std::string                       why;
    check(!upload_once(plan, "1", 8192u, 4u, dev, rep, why) && why.find("CRC32 mismatch") != std::string::npos,
          "a damaged byte in the dropped half is refused: " + why);
}

// A copy wait that times out while reads (and their CRC steps) are still in flight: the upload fails, holds the region
// like the plain path, and nothing writes into freed piece state (run under a sanitizer to see the last part).
void test_upload_timeout_mid_stream(const std::string& dir) {
    std::vector<PackTensor> ts;
    for (uint32_t k = 0; k < 8u; ++k) {
        ts.push_back(tensor("model.layers." + std::to_string(k) + ".w", "I8", {20000}, 20000u, 40u + k));
    }
    const std::string path = dir + "/timeout.bnzw";
    write_pack(path, ts);
    bw::PlanRequest req;
    req.pack                  = path;
    req.budget.capacity_bytes = 1ull << 30;
    req.budget.reserved_bytes = 1ull << 20;
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(req, plan, &err), "plan: " + err);
    ::setenv("BANZ_CORE_UPLOAD_READS", "1", 1);
    const uint64_t   base = 0x1000000000ull;
    bw::SimulatedHbm hbm(base, 1ull << 30, 8192u, 4u);
    bw::UploadReport rep;
    hbm.time_out_waits(1u);
    const bool ok = bw::upload_rank(plan, hbm.ops(), true, rep, &err);
    ::unsetenv("BANZ_CORE_UPLOAD_READS");
    check(!ok && err.find("timed out") != std::string::npos && rep.held_va == base && hbm.live_allocations() == 1u,
          "a timed-out copy mid stream with reads in flight holds the region: " + err);
    hbm.complete_in_flight();
    check(hbm.stray_copies() == 0u && hbm.live_allocations() == 0u, "the late copies land inside the held region");
}

bool upload_once(const bw::PlacementPlan& plan, const char* sw, uint64_t chunk, uint32_t slots,
                 std::vector<std::vector<uint8_t>>& dev, bw::UploadReport& rep, std::string& err) {
    if (sw != nullptr) ::setenv("BANZ_CORE_UPLOAD_READS", sw, 1);
    else ::unsetenv("BANZ_CORE_UPLOAD_READS");
    bw::SimulatedHbm hbm(0x1000000000ull, 1ull << 30, chunk, slots);
    const bool       ok = bw::upload_rank(plan, hbm.ops(), true, rep, &err);
    ::unsetenv("BANZ_CORE_UPLOAD_READS");
    dev.clear();
    for (const auto& t : plan.tensors) {
        const ge::BnzwTensorView* v = rep.weights.find(t.name);
        const uint8_t*            d = v != nullptr ? hbm.at(v->addr, t.bytes) : nullptr;
        dev.emplace_back(d != nullptr ? std::vector<uint8_t>(d, d + t.bytes) : std::vector<uint8_t>{});
    }
    return ok;
}

void test_upload_same_bytes(const std::string& dir) {
    std::vector<PackTensor> ts;
    for (uint32_t k = 0; k < 12u; ++k) {
        const size_t n = 3000u + 1777u * k;
        ts.push_back(tensor("model.layers." + std::to_string(k) + ".w", "I8", {int64_t(n)}, n, 10u + k));
    }
    const std::string path = dir + "/pack.bnzw";
    write_pack(path, ts);
    bw::PlanRequest req;
    req.pack                  = path;
    req.budget.capacity_bytes = 1ull << 30;
    req.budget.reserved_bytes = 1ull << 20;
    bw::PlacementPlan plan;
    std::string       err;
    check(bw::plan_rank_upload(req, plan, &err), "plan: " + err);
    std::printf("pack: %zu spans, first file offset %llu (mod 4096 = %llu)\n", plan.spans.size(),
                static_cast<unsigned long long>(plan.spans.empty() ? 0u : plan.spans[0].file_offset),
                static_cast<unsigned long long>(plan.spans.empty() ? 0u : plan.spans[0].file_offset % 4096u));
    for (const uint32_t slots : {2u, 3u, 6u}) {
        std::vector<std::vector<uint8_t>> off_dev, on_dev;
        bw::UploadReport                  off_rep, on_rep;
        std::string                       e1, e2;
        const bool off = upload_once(plan, nullptr, 8192u, slots, off_dev, off_rep, e1);
        const bool on  = upload_once(plan, "1", 8192u, slots, on_dev, on_rep, e2);
        const std::string tag = " (" + std::to_string(slots) + " slots)";
        check(off && on, "upload off and on" + tag + ": " + e1 + " | " + e2);
        bool exact = on_dev.size() == ts.size();
        for (size_t k = 0; exact && k < ts.size(); ++k) exact = on_dev[k] == ts[k].data && off_dev[k] == ts[k].data;
        check(exact, "every tensor byte equal on the device, switch on and off" + tag);
        check(on_rep.crc_verified == off_rep.crc_verified && on_rep.crc_verified == ts.size() &&
                  on_rep.read_back_verified == off_rep.read_back_verified &&
                  on_rep.bytes_copied == off_rep.bytes_copied,
              "same CRC count, read-back and bytes copied" + tag);
    }
    // A damaged byte is still caught with the switch on.
    {
        const auto   at = static_cast<std::streamoff>(plan.spans[0].file_offset + 5000u);
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(at);
        const int old = f.get();
        f.seekp(at);
        f.put(static_cast<char>(old ^ 0xff));
    }
    std::vector<std::vector<uint8_t>> dev;
    bw::UploadReport                  rep;
    std::string                       why;
    const bool                        ok = upload_once(plan, "1", 8192u, 3u, dev, rep, why);
    check(!ok && why.find("CRC32 mismatch") != std::string::npos, "a damaged pack is refused with the switch on: " + why);
}

} // namespace

int main() {
    const char* scratch = std::getenv("BANZ_TEST_SCRATCH");
    if (scratch == nullptr || *scratch == '\0') {
        std::fprintf(stderr, "test_core_file_reads: set BANZ_TEST_SCRATCH to a throwaway folder on a disk\n");
        return 2;
    }
    const std::string dir = std::string(scratch) + "/core_file_reads_tmp";
    fs::remove_all(dir);
    fs::create_directories(dir);
    test_switch();
    test_reads(dir);
    test_many_in_flight(dir);
    test_after_read(dir);
    test_upload_same_bytes(dir);
    test_upload_timeout_mid_stream(dir);
    test_upload_half_cold(dir);
    fs::remove_all(dir);
    std::printf("test_core_file_reads: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
