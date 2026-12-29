// ScratchRegion (engine/include/banz/core/scratch_region.hpp): one region per card, reserved once, lent whole to one
// owner at a time. The trap it closes: each prompt part freed and grew its own scratch, and after a short prompt and
// decode the card's room was gone, so the larger piece fell to a slow path.
#include "banz/core/scratch_region.hpp"

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

using banz::core::ScratchRegion;

int g_failed = 0;

void expect(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

std::string read_all(std::FILE* f) {
    std::fflush(f);
    std::rewind(f);
    std::string text;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), f) != nullptr) text += buf;
    return text;
}

size_t lines_with(const std::string& text, const std::string& needle) {
    size_t n = 0u;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1u)) ++n;
    return n;
}

// A card with `room` free bytes; every allocation and free is counted.
struct FakeCard {
    uint64_t room   = 0u;
    uint64_t next   = 0x1000000u;
    int      allocs = 0;
    int      frees  = 0;

    ScratchRegion::Port port() {
        ScratchRegion::Port p;
        p.alloc = [this](uint64_t bytes, ScratchRegion::Block& out, std::string* err) {
            ++allocs;
            if (bytes > room) {
                if (err != nullptr) *err = "out of HBM";
                return false;
            }
            room -= bytes;
            out = {next, bytes};
            next += bytes;
            return true;
        };
        p.free = [this](const ScratchRegion::Block& b) {
            ++frees;
            room += b.bytes;
        };
        return p;
    }
};

constexpr uint64_t kMiB = 1024u * 1024u;

// The layer order of a prompt and a decode step: experts after the WY GDN, one at a time, the room taken after start.
void check_trap_order_shares_one_region() {
    std::FILE* f = std::tmpfile();
    FakeCard card{2000u * kMiB};
    ScratchRegion r("prompt scratch", f);
    std::string err;
    const bool ok = r.reserve(card.port(), 1900u * kMiB, &err);
    card.room = 0u;
    int ran = 0;
    const uint64_t moe_need[] = {1250u * kMiB, 3u * kMiB, 1880u * kMiB};  // 932 rows, decode, 3,944 rows
    for (uint64_t need : moe_need) {
        for (int layer = 0; layer < 40; ++layer) {
            if (auto wy = r.acquire("WY GDN", 90u * kMiB)) ++ran;
            if (auto moe = r.acquire("grouped MoE", need)) ++ran;
        }
    }
    expect(ok, "trap: one region reserved at start");
    expect(ran == 240, "trap: WY GDN and the experts get the region on all 40 layers, 3 pieces (" +
                           std::to_string(ran) + " of 240)");
    expect(card.allocs == 1 && card.frees == 0, "trap: one allocation at start, nothing freed or grown after");
    expect(r.overlaps() == 0u && lines_with(read_all(f), "[FAULT]") == 0u, "trap: no two owners at once");
    std::fclose(f);
}

void check_two_owners_refused() {
    std::FILE* f = std::tmpfile();
    FakeCard card{1u << 30};
    ScratchRegion r("prompt scratch", f);
    std::string err;
    r.reserve(card.port(), 64u * kMiB, &err);
    ScratchRegion::Lease moe = r.acquire("grouped MoE", kMiB);
    ScratchRegion::Lease wy  = r.acquire("WY GDN", kMiB);
    ScratchRegion::Lease again = r.acquire("grouped MoE", kMiB);
    const std::string text = read_all(f);
    expect(bool(moe) && !wy && wy.refusal() == ScratchRegion::Refusal::kHeld, "owners: a second owner is refused");
    expect(!again && r.overlaps() == 2u, "owners: the holder asking again is refused too, both counted");
    expect(text.find("[FAULT] prompt scratch: WY GDN asked while grouped MoE holds it") != std::string::npos,
           "owners: the fault line names both owners");
    moe.release();
    expect(bool(r.acquire("WY GDN", kMiB)), "owners: after release the next owner gets it");
    std::fclose(f);
}

void check_fresh_tells_who_wrote_last() {
    std::FILE* f = std::tmpfile();
    FakeCard card{1u << 30};
    ScratchRegion r("prompt scratch", f);
    std::string err;
    r.reserve(card.port(), 64u * kMiB, &err);
    bool first = false, same = true, other = false, back = false;
    { auto l = r.acquire("WY GDN", kMiB); first = l.fresh(); }
    { auto l = r.acquire("WY GDN", kMiB); same = l.fresh(); }
    { auto l = r.acquire("grouped MoE", kMiB); other = l.fresh(); }
    { auto l = r.acquire("WY GDN", kMiB); back = l.fresh(); }
    expect(first && !same && other && back, "fresh: true unless the same owner held it last");
    std::fclose(f);
}

void check_too_small_splits() {
    std::FILE* f = std::tmpfile();
    FakeCard card{1u << 30};
    ScratchRegion r("prompt scratch", f);
    std::string err;
    r.reserve(card.port(), 100u * kMiB, &err);
    auto big = r.acquire("grouped MoE", 150u * kMiB);
    expect(!big && big.refusal() == ScratchRegion::Refusal::kTooSmall && r.overlaps() == 0u,
           "split: a need over the region is refused as too small, not as an overlap");
    for (int i = 0; i < 5; ++i) r.note_split("grouped MoE", 150u * kMiB, 2u);
    r.note_split("WY GDN", 120u * kMiB, 2u);
    const std::string text = read_all(f);
    expect(r.splits() == 6u && lines_with(text, "split into") == 2u, "split: counted every time, printed once per owner");
    expect(r.largest_need() == 150u * kMiB, "split: the largest need is kept");
    expect(bool(r.acquire("grouped MoE", 50u * kMiB)), "split: a part that fits gets the region");
    std::fclose(f);
}

void check_reserve_and_release_rules() {
    std::FILE* f = std::tmpfile();
    ScratchRegion r("prompt scratch", f);
    std::string err;
    auto none = r.acquire("grouped MoE", 1u);
    expect(!none && none.refusal() == ScratchRegion::Refusal::kNotReserved, "rules: nothing to lend before a reservation");
    FakeCard small{1000u};
    expect(!r.reserve(small.port(), kMiB, &err) && err.find("out of HBM") != std::string::npos,
           "rules: no room gives false with the card's reason");
    FakeCard card{1u << 30};
    err.clear();
    expect(r.reserve(card.port(), 5000u, &err) && r.bytes() == 8192u, "rules: rounded up to 4 KiB");
    expect(!r.reserve(card.port(), 9000u, &err) && card.allocs == 1, "rules: a second reservation is refused");
    {
        auto l = r.acquire("WY GDN", 8192u);
        expect(bool(l) && !r.release_all() && card.frees == 0, "rules: the block is not given back while lent");
    }
    expect(r.release_all() && card.frees == 1 && !r.reserved(), "rules: given back once at card close");
    std::fclose(f);
}

void check_threads_never_share() {
    std::FILE* f = std::tmpfile();
    FakeCard card{1u << 30};
    ScratchRegion r("prompt scratch", f);
    std::string err;
    r.reserve(card.port(), kMiB, &err);
    std::vector<std::thread> ts;
    std::vector<int> got(4, 0);
    for (int t = 0; t < 4; ++t) {
        ts.emplace_back([&r, &got, t] {
            for (int i = 0; i < 2000; ++i) {
                if (auto l = r.acquire(t % 2 == 0 ? "grouped MoE" : "WY GDN", 64u)) ++got[size_t(t)];
            }
        });
    }
    for (auto& t : ts) t.join();
    const uint64_t granted = uint64_t(got[0] + got[1] + got[2] + got[3]);
    expect(granted + r.overlaps() == 8000u && r.leases() == granted, "threads: every ask is granted or refused, never both");
    std::fclose(f);
}

}  // namespace

int main() {
    check_trap_order_shares_one_region();
    check_two_owners_refused();
    check_fresh_tells_who_wrote_last();
    check_too_small_splits();
    check_reserve_and_release_rules();
    check_threads_never_share();
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
