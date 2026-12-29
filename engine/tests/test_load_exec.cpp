// Copying a planned image to a simulated card (banz/load/execute_image.hpp): every block lands at its planned address with
// its planned bytes, small staging chunks cut blocks in two, a Computed block with no producer is refused before any
// allocation, a failed or damaged copy leaves no allocation held.
// Use: test_load_exec <scratch folder>
#include "banz/load/execute_image.hpp"
#include "mini_pack.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace minipack;
namespace bw = banz::weights;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// What the test's stand-in for the model's quantizer writes into a Computed block.
void computed_bytes(const bl::Block& b, uint64_t from, uint64_t n, uint8_t* out) {
    for (uint64_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>((b.offset + from + i) * 7u + b.bytes);
}

bool stand_in_quantizer(const bl::Block& b, uint64_t from, uint64_t n, uint8_t* out, std::string*) {
    computed_bytes(b, from, n, out);
    return true;
}

struct Planned {
    bl::ImagePlan   plan;
    bl::ImageHashes hashes;
};

bool plan_and_hash(const Fixture& f, Planned& out) {
    std::string  err;
    bl::PackFiles files;
    const bool   ok = bl::plan_card_image(mini_input(f.file), out.plan, &err) && files.open(out.plan, &err) &&
                    bl::hash_image(out.plan, files, 2u, out.hashes, &err);
    if (!ok) std::printf("[FAIL] plan and hash: %s\n", err.c_str());
    return ok;
}

bool device_holds(const bw::SimulatedHbm& hbm, const bl::ExecReport& rep, const bl::Block& b, const std::vector<uint8_t>& want) {
    const uint8_t* d = hbm.at(bl::block_address(rep, b), b.bytes);
    return d != nullptr && std::memcmp(d, want.data(), want.size()) == 0;
}

void test_every_block_lands(const Fixture& f, uint32_t threads) {
    Planned pl;
    if (!plan_and_hash(f, pl)) return;
    bw::SimulatedHbm hbm(0x1000000000ull, 1ull << 30, 4096u, 3u);
    bl::ExecOptions  opt;
    opt.dma              = hbm.ops();
    opt.hashes           = &pl.hashes;
    opt.computed         = stand_in_quantizer;
    opt.verify_read_back = true;
    opt.threads          = threads;
    bl::PackFiles  files;
    bl::ExecReport rep;
    std::string    err;
    check(files.open(pl.plan, &err) && bl::execute_image(pl.plan, files, opt, rep, &err), "the image is copied with " + std::to_string(threads) + " threads: " + err);
    check(rep.region_va.size() == pl.plan.regions.size(), "one card region per planned region");
    check(hbm.live_allocations() == pl.plan.regions.size(), "the card holds one allocation per region");
    uint32_t checked = 0u;
    for (size_t i = 0; i < pl.plan.blocks.size(); ++i) {
        const bl::Block& b    = pl.plan.blocks[i];
        const bool       made = pl.plan.regions[b.region].kind != bl::RegionKind::Stored;
        checked += (b.has_crc || (made && pl.hashes.known[i] != 0u)) ? 1u : 0u;
    }
    check(rep.crc_verified == checked && checked > 30u, "every block with a planned CRC32 was checked as it streamed: " +
                                                              std::to_string(rep.crc_verified) + " of " + std::to_string(checked));
    size_t wrong = 0u, computed = 0u;
    for (const bl::Block& b : pl.plan.blocks) {
        std::vector<uint8_t> want(b.bytes);
        if (b.op == bl::Op::Computed) {
            computed_bytes(b, 0u, b.bytes, want.data());
            ++computed;
        } else if (!bl::produce_block(files, b, want.data(), &err)) {
            ++wrong;
            continue;
        }
        if (!device_holds(hbm, rep, b, want)) ++wrong;
    }
    check(wrong == 0u, "every block is on the card at its address with the planned bytes (" + std::to_string(wrong) + " wrong)");
    check(computed > 0u, "the test covers Computed blocks: " + std::to_string(computed));
    check(hbm.stray_copies() == 0u, "no copy landed outside a region");
    check(rep.bytes_copied > 0u, "bytes were copied: " + std::to_string(rep.bytes_copied));
    bl::release_image(opt.dma, rep);
    check(hbm.live_allocations() == 0u, "release_image frees every region");
}

void test_refusals_before_the_first_byte(const Fixture& f) {
    Planned pl;
    if (!plan_and_hash(f, pl)) return;
    bw::SimulatedHbm hbm(0x1000000000ull, 1ull << 30, 4096u, 2u);
    bl::ExecOptions  opt;
    opt.dma = hbm.ops();
    bl::PackFiles  files;
    bl::ExecReport rep;
    std::string    err;
    check(files.open(pl.plan, &err), "pack maps: " + err);
    check(!bl::execute_image(pl.plan, files, opt, rep, &err) && has(err, "ExecOptions::computed") && has(err, "nothing was copied"),
          "a Computed block with no producer is refused: " + err);
    check(hbm.allocations() == 0u, "nothing was allocated before the refusal");

    int calls = 0;
    opt.computed = [&calls](const bl::Block&, uint64_t, uint64_t, uint8_t*, std::string* e) {
        ++calls;
        if (e != nullptr) *e = "the quantizer stopped";
        return false;
    };
    check(!bl::execute_image(pl.plan, files, opt, rep, &err) && has(err, "the quantizer stopped") && has(err, "region "),
          "a failing producer names its region and cause: " + err);
    check(calls > 0 && hbm.live_allocations() == 0u, "a failed copy holds no card memory (" + std::to_string(hbm.live_allocations()) + " held)");
    check(rep.region_va.empty() || rep.region_va[0] == 0u, "the report keeps no region address of a failed copy");
}

void flip_byte(const std::string& file, uint64_t at) {
    std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
    char         c = 0;
    f.seekg(static_cast<std::streamoff>(at));
    f.read(&c, 1);
    c = static_cast<char>(c ^ 0x5a);
    f.seekp(static_cast<std::streamoff>(at));
    f.write(&c, 1);
}

void test_damage_after_planning(const Fixture& f) {
    Planned pl;
    if (!plan_and_hash(f, pl)) return;
    const bl::Block* gate = nullptr;
    for (const bl::Block& b : pl.plan.blocks) {
        if (b.name == "L0.E1.gate_up") gate = &b;
    }
    check(gate != nullptr && !gate->srcs.empty(), "an expert block to damage exists");
    if (gate == nullptr) return;
    const uint64_t at = gate->srcs[0].offset + 3u;
    flip_byte(f.file, at); // the pack file is damaged after the plan and its hashes were made
    bw::SimulatedHbm hbm(0x1000000000ull, 1ull << 30, 4096u, 2u);
    bl::ExecOptions  opt;
    opt.dma      = hbm.ops();
    opt.hashes   = &pl.hashes;
    opt.computed = stand_in_quantizer;
    bl::PackFiles  files;
    bl::ExecReport rep;
    std::string    err;
    check(files.open(pl.plan, &err) && !bl::execute_image(pl.plan, files, opt, rep, &err) && has(err, "CRC32 mismatch") && has(err, "L0.E1.gate_up"),
          "a block that differs from its planned CRC32 stops the copy and is named: " + err);
    check(hbm.live_allocations() == 0u, "the damaged copy holds no card memory");
    flip_byte(f.file, at); // put the byte back
    bl::ExecOptions loose = opt;
    loose.hashes          = nullptr;
    bl::PackFiles again;
    check(again.open(pl.plan, &err), "pack maps again: " + err);
    bl::ExecReport rep2;
    check(bl::execute_image(pl.plan, again, loose, rep2, &err), "the repaired pack copies without hashes: " + err);
    bl::release_image(loose.dma, rep2);
}

void test_card_too_small(const Fixture& f) {
    Planned pl;
    if (!plan_and_hash(f, pl)) return;
    bw::SimulatedHbm hbm(0x1000000000ull, 64u * 1024u, 4096u, 2u);
    bl::ExecOptions  opt;
    opt.dma      = hbm.ops();
    opt.computed = stand_in_quantizer;
    bl::PackFiles  files;
    bl::ExecReport rep;
    std::string    err;
    check(files.open(pl.plan, &err) && !bl::execute_image(pl.plan, files, opt, rep, &err) && has(err, "region "),
          "a card that cannot hold a region fails with the region named: " + err);
    check(hbm.live_allocations() == 0u, "a refused copy holds no card memory");
}

// The pack file shrinks after the image was mapped: the copy stops before its first read and holds nothing.
void test_pack_shrinks(const Fixture& f, const std::string& root) {
    const std::string copy = root + "/shrink.bnzw";
    fs::copy_file(f.file, copy, fs::copy_options::overwrite_existing);
    bl::ImagePlan p;
    std::string   err;
    check(bl::plan_card_image(mini_input(copy), p, &err), "the copy plans: " + err);
    bl::PackFiles files;
    check(files.open(p, &err), "the copy maps: " + err);
    fs::resize_file(copy, fs::file_size(copy) - 4096u);
    bw::SimulatedHbm hbm(0x1000000000ull, 1ull << 30, 4096u, 2u);
    bl::ExecOptions  opt;
    opt.dma      = hbm.ops();
    opt.computed = stand_in_quantizer;
    bl::ExecReport rep;
    check(!bl::execute_image(p, files, opt, rep, &err) && has(err, "changed since it was mapped"), "a pack that shrank stops the copy: " + err);
    check(hbm.allocations() == 0u, "nothing was allocated for it");
}

} // namespace

// A runner's own card memory and staging rotation for stream_region: two slots, a send copies its slot into `mem` at
// once (memory starts as 0xAB so an unwritten gap shows), and the end of the highest write is kept.
struct OwnCard {
    static constexpr uint64_t kBase = 0x4000000000ull;
    std::vector<uint8_t>      mem;
    std::vector<uint8_t>      slots[2];
    uint64_t                  high  = 0u;
    bool                      stray = false;
    bool                      wait_ok = true;

    OwnCard(uint64_t bytes, uint64_t chunk) : mem(bytes, 0xABu) {
        slots[0].assign(chunk, 0xEEu);
        slots[1].assign(chunk, 0xEEu);
    }
    banz::core::StagedCopy stage() {
        return banz::core::StagedCopy({[this](int s) { return slots[s].data(); },
                                       [this](int s, uint64_t va, uint64_t n) { return land(s, va, n); },
                                       [this](int) { return wait_ok; }, 2});
    }
    bool land(int s, uint64_t va, uint64_t n) {
        if (va < kBase || va - kBase + n > mem.size() || n > slots[s].size()) return !(stray = true);
        std::memcpy(mem.data() + (va - kBase), slots[s].data(), n);
        high = std::max(high, va - kBase + n);
        return true;
    }
};

// The region's bytes as the plan makes them: blocks by produce_block (Computed ones by the stand-in), gaps zero.
std::vector<uint8_t> region_want(const bl::ImagePlan& plan, uint32_t region, const bl::PackFiles& files) {
    std::vector<uint8_t> want(bl::region_end(plan, region), 0u);
    std::string          err;
    for (const bl::Block& b : plan.blocks) {
        if (b.region != region) continue;
        if (b.op == bl::Op::Computed) computed_bytes(b, 0u, b.bytes, want.data() + b.offset);
        else check(bl::produce_block(files, b, want.data() + b.offset, &err), "block " + b.name + " is made: " + err);
    }
    return want;
}

// Every Transpose16 block against the plain element by element transpose of its source.
void check_transposes(const bl::ImagePlan& plan, const bl::PackFiles& files) {
    uint32_t seen = 0u, wrong = 0u;
    for (const bl::Block& b : plan.blocks) {
        if (b.op != bl::Op::Transpose16) continue;
        ++seen;
        std::vector<uint8_t> got(b.bytes), want(b.bytes);
        std::string          err;
        const auto*          s = reinterpret_cast<const uint16_t*>(files.at(b.srcs[0].file, b.srcs[0].offset, b.srcs[0].bytes));
        auto*                d = reinterpret_cast<uint16_t*>(want.data());
        for (uint32_t r = 0; s != nullptr && r < b.rows; ++r) {
            for (uint32_t c = 0; c < b.w0; ++c) d[static_cast<size_t>(c) * b.rows + r] = s[static_cast<size_t>(r) * b.w0 + c];
        }
        if (s == nullptr || !bl::produce_block(files, b, got.data(), &err) || got != want) ++wrong;
    }
    check(seen > 0u && wrong == 0u, "the tiled transpose equals the plain one on " + std::to_string(seen) + " blocks (" +
                                        std::to_string(wrong) + " differ)");
}

// Every Interleave block made in three row ranges equals the block made whole; rows past the block are refused.
void check_interleave_rows(const bl::ImagePlan& plan, const bl::PackFiles& files) {
    uint32_t seen = 0u, wrong = 0u;
    for (const bl::Block& b : plan.blocks) {
        if (b.op != bl::Op::Interleave || b.rows < 3u) continue;
        ++seen;
        std::vector<uint8_t> whole(b.bytes), parts(b.bytes);
        std::string          err;
        const uint64_t       row = uint64_t(b.w0) + b.w1;
        const uint32_t       cut[] = {0u, 1u, b.rows / 2u, b.rows};
        bool                 ok = bl::produce_block(files, b, whole.data(), &err);
        for (int i = 0; ok && i < 3; ++i) ok = bl::produce_interleave_rows(files, b, cut[i], cut[i + 1], parts.data() + cut[i] * row, &err);
        if (!ok || whole != parts) ++wrong;
        if (bl::produce_interleave_rows(files, b, 0u, b.rows + 1u, parts.data(), &err) || !has(err, "outside")) ++wrong;
    }
    check(seen > 0u && wrong == 0u, "interleave blocks made by row ranges equal the whole block on " + std::to_string(seen) +
                                        " blocks (" + std::to_string(wrong) + " wrong)");
}

void test_stream_region(const Fixture& f, uint64_t chunk, uint32_t threads) {
    Planned pl;
    if (!plan_and_hash(f, pl)) return;
    bl::PackFiles files;
    std::string   err;
    check(files.open(pl.plan, &err), "pack maps: " + err);
    check_transposes(pl.plan, files);
    check_interleave_rows(pl.plan, files);
    uint32_t made = 0u;
    for (uint32_t r = 0; r < pl.plan.regions.size(); ++r) {
        if (pl.plan.regions[r].kind == bl::RegionKind::Stored) continue;
        ++made;
        const std::string name = pl.plan.regions[r].name + " (chunk " + std::to_string(chunk) + ", " + std::to_string(threads) + " threads)";
        OwnCard           card(pl.plan.regions[r].bytes, chunk);
        auto              stage = card.stage();
        bl::StreamOptions opt;
        opt.computed    = stand_in_quantizer;
        opt.threads     = threads;
        opt.chunk_bytes = chunk;
        check(bl::stream_region(pl.plan, r, files, opt, stage, OwnCard::kBase, &err), "region " + name + " streams: " + err);
        const std::vector<uint8_t> want = region_want(pl.plan, r, files);
        check(!card.stray && card.high == want.size(), "region " + name + ": writes end at its last block, none stray");
        check(std::memcmp(card.mem.data(), want.data(), want.size()) == 0, "region " + name + " holds the planned bytes, gaps zero");
        check(card.high == card.mem.size() || card.mem[card.high] == 0xABu, "region " + name + ": nothing written past its last block");
    }
    check(made >= 3u, "the test streams the made regions: " + std::to_string(made));
}

void test_stream_refusals(const Fixture& f) {
    Planned pl;
    if (!plan_and_hash(f, pl)) return;
    bl::PackFiles files;
    std::string   err;
    check(files.open(pl.plan, &err), "pack maps: " + err);
    OwnCard           card(1u << 20, 4096u);
    auto              stage = card.stage();
    bl::StreamOptions opt;
    opt.computed    = stand_in_quantizer;
    opt.chunk_bytes = 4096u;
    check(!bl::stream_region(pl.plan, 0u, files, opt, stage, OwnCard::kBase, &err) && has(err, "upload_rank"),
          "a stored region is refused: " + err);
    const uint32_t made = bl::region_index(pl.plan, "experts");
    check(made < pl.plan.regions.size(), "the plan has an experts region");
    card.wait_ok = false;
    check(!bl::stream_region(pl.plan, made, files, opt, stage, OwnCard::kBase, &err) && has(err, "wait for a staging slot failed") &&
              has(err, "experts"), "a failed wait stops the stream, naming the region: " + err);
    uint64_t off = 1u;
    check(!bl::block_offset(pl.plan, made, "no such block", off) && off == 1u, "an unknown block name has no offset");
    check(bl::region_index(pl.plan, "no such region") == pl.plan.regions.size(), "an unknown region name has no index");
}

int main(int argc, char** argv) {
    if (argc < 2) return std::printf("use: test_load_exec <scratch folder>\n"), 2;
    fs::remove_all(argv[1]);
    const Fixture f = make_fixture(argv[1]);
    test_every_block_lands(f, 1u);
    test_every_block_lands(f, 4u);
    test_refusals_before_the_first_byte(f);
    test_damage_after_planning(f);
    test_card_too_small(f);
    test_pack_shrinks(f, argv[1]);
    test_stream_region(f, 4096u, 1u);
    test_stream_region(f, 1000u, 4u);
    test_stream_region(f, 4ull << 20, 2u);
    test_stream_refusals(f);
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
