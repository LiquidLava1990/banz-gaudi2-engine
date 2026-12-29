// PackLoad (banz/load/pack_load.hpp) and the plan parts it brought: the dense tensors as blocks (order, joins), a card's
// part of a vector stored whole, gaps left alone, producers on any thread, one byte tables, CRC32 before a copy, and the
// reads ahead of BANZ_CORE_UPLOAD_READS against the plain stream. No card: a port over host memory stands in.
#include "../src/load/read_window.hpp"
#include "banz/load/pack_cache.hpp"
#include "banz/load/pack_load.hpp"
#include "mini_pack.hpp"

#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <tuple>
#include <unistd.h>
#include <vector>

using namespace minipack;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// Card memory on the host: allocation i starts at (i + 1) << 32 and is filled with 0xAB, so an unwritten byte shows.
struct HostCard {
    static constexpr uint64_t              kChunk = 4ull << 20;
    std::map<uint64_t, std::vector<uint8_t>> mem;
    std::vector<uint8_t>                   slots[2] = {std::vector<uint8_t>(kChunk), std::vector<uint8_t>(kChunk)};
    uint64_t                               room = ~0ull;
    uint32_t                               freed = 0u;

    bl::LoadPort port() {
        bl::LoadPort p;
        p.alloc = [this](uint64_t bytes, std::string* err) {
            ge::HbmAlloc a;
            if (bytes > room) return *err = "full", a;
            a.dev_va = (mem.size() + 1u) << 32u;
            a.bytes  = bytes;
            mem[a.dev_va].assign(bytes, 0xABu);
            return a;
        };
        p.release     = [this](ge::HbmAlloc& a) { ++freed, a = ge::HbmAlloc{}; };
        p.slots.host  = [this](int s) { return slots[s].data(); };
        p.slots.wait  = [](int) { return true; };
        p.slots.fire  = [this](int s, uint64_t va, uint64_t n) {
            auto it = std::prev(mem.upper_bound(va));
            if (va - it->first + n > it->second.size()) return false;
            std::memcpy(it->second.data() + (va - it->first), slots[s].data(), n);
            return true;
        };
        p.slots.slots = 2;
        return p;
    }
    const uint8_t* at(uint64_t va) const {
        auto it = std::prev(mem.upper_bound(va));
        return it->second.data() + (va - it->first);
    }
};

bool table_bytes(const bl::Block&, uint64_t from, uint64_t n, uint8_t* out, std::string*) {
    for (uint64_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>((from + i) * 7u + 3u);
    return true;
}

bl::PlanInput dense_input(const std::string& pack) {
    bl::PlanInput in      = mini_input(pack);
    in.opts.dense_blocks  = true;
    return in;
}

// ----------------------------------------------------------------------------------- the dense tensors as blocks

void test_dense_order(const Fixture& f) {
    bl::ImagePlan stored, blocks, first;
    std::string   err;
    bl::PlanInput in = dense_input(f.file);
    check(bl::plan_card_image(mini_input(f.file), stored, &err) && bl::plan_card_image(in, blocks, &err), "both forms plan: " + err);
    check(blocks.regions[0].name == "own" && blocks.regions[0].kind == bl::RegionKind::Built, "the dense region is a made one");
    check(blocks.regions[0].bytes == stored.regions[0].bytes, "of the same size");
    size_t same = 0u, own = 0u;
    for (size_t i = 0; i < stored.blocks.size() && stored.blocks[i].region == 0u; ++i) {
        const bl::Block &a = stored.blocks[i], &b = blocks.blocks[i];
        ++own;
        same += a.name == b.name && a.offset == b.offset && a.srcs[0].offset == b.srcs[0].offset && b.has_crc && a.crc == b.crc;
    }
    check(own == 16u && same == own, "block for block the stored placement: " + std::to_string(same) + " of " + std::to_string(own));
    in.rules.dense_first   = {"no.such.tensor", kM + "layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight", "lm_head.weight"};
    in.opts.dense_first_on = true;
    check(bl::plan_card_image(in, first, &err), "a dense order plans: " + err);
    const std::string want[] = {"lm_head.weight", kM + "layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
                                kM + "layers.1.mlp_hyper_connection.input_mix_weight_down.weight", kM + "embed_tokens.weight"};
    for (size_t i = 0; i < 4u; ++i) check(first.blocks[i].name == want[i], "place " + std::to_string(i) + ": " + first.blocks[i].name);
    check(first.regions[0].bytes == blocks.regions[0].bytes, "nothing is placed twice");
}

void test_joins(const Fixture& f) {
    bl::ImagePlan     p;
    std::string       err;
    bl::PlanInput     in = dense_input(f.file);
    const std::string hc = kM + "layers.{L}.mlp_hyper_connection.input_mix_weight_", at = kM + "layers.{L}.attn_hyper_connection.input_mix_weight_";
    in.rules.joins = {{"side.{L}", hc + "up.weight", hc + "down.weight"}, {"apart.{L}", at + "up.weight", hc + "down.weight"},
                      {"none.{L}", "missing", hc + "up.weight"}};
    check(bl::plan_card_image(in, p, &err), "joins plan: " + err);
    check(find_block(p, "side.0") == nullptr && find_block(p, "none.0") == nullptr, "a pair already side by side, or not in the pack, adds nothing");
    const bl::Block* b = find_block(p, "apart.1");
    bl::PackFiles    files;
    check(b != nullptr && b->bytes == 2048u && files.open(p, &err), "a pair held apart gets a block of both: " + err);
    if (b == nullptr) return;
    std::vector<uint8_t> got(b->bytes), want = f.pack.get(kM + "layers.1.attn_hyper_connection.input_mix_weight_up.weight").data;
    const auto&          tail = f.pack.get(kM + "layers.1.mlp_hyper_connection.input_mix_weight_down.weight").data;
    want.insert(want.end(), tail.begin(), tail.end());
    check(bl::produce_block(files, *b, got.data(), &err) && got == want, "with the first table, then the second");
}

// ----------------------------------------------------------------------------------- a card's part of a whole vector

void test_per_card(const std::string& root) {
    const std::string dir = root + "/pair";
    fs::create_directories(dir);
    const PackTensor vec = tensor("layers.0.a", "F32", {8}, 32u, 7u), half = tensor("layers.0.b", "BF16", {8}, 16u, 8u);
    std::string      ranks;
    for (uint32_t r = 0; r < 2u; ++r) {
        const PackInfo i = write_pack(dir + "/rank" + std::to_string(r) + ".bnzw", {vec, half}, r, 2u);
        ranks += std::string(r ? "," : "") + "{\"rank\":" + std::to_string(r) + ",\"file\":\"rank" + std::to_string(r) +
                 ".bnzw\",\"file_bytes\":" + std::to_string(i.file_bytes) + "}";
    }
    std::ofstream(dir + "/manifest.json") << "{\"format\":\"bnzw\",\"world_size\":2,\"ep\":false,\"ranks\":[" + ranks + "]}\n";
    for (uint32_t r = 0; r < 2u; ++r) {
        bl::PlanInput in;
        in.pack                  = dir;
        in.rank                  = r;
        in.spec.supported_tp     = {2u};
        in.spec.layers           = 1u;
        in.spec.recurrent_layers = {0u};
        in.rules.prep_recurrent  = {{"layers.{L}.a", bl::PrepKind::F32Vec, true}, {"layers.{L}.b", bl::PrepKind::F32Vec, true},
                                    {"layers.{L}.a", bl::PrepKind::F32Vec, false}};
        in.budget.capacity_bytes = 1ull << 30;
        bl::parse_layout("TP2", in.layout, nullptr);
        bl::ImagePlan p;
        bl::PackFiles files;
        std::string   err;
        check(bl::plan_card_image(in, p, &err) && files.open(p, &err), "the pair plans: " + err);
        std::vector<const bl::Block*> prep;
        for (const bl::Block& b : p.blocks) if (p.regions[b.region].name == "prep") prep.push_back(&b);
        check(prep.size() == 3u && prep[0]->bytes == 16u && prep[1]->bytes == 16u && prep[2]->bytes == 32u, "a part, a part widened, a whole vector");
        if (prep.size() != 3u) return;
        std::vector<uint8_t> got(16u), wide(16u, 0u);
        check(bl::produce_block(files, *prep[0], got.data(), &err) && std::memcmp(got.data(), vec.data.data() + r * 16u, 16u) == 0, "rank " + std::to_string(r) + " takes its own F32 values");
        for (size_t i = 0; i < 4u; ++i) std::memcpy(&wide[i * 4u + 2u], &half.data[r * 8u + i * 2u], 2u);
        check(bl::produce_block(files, *prep[1], got.data(), &err) && got == wide, "rank " + std::to_string(r) + " takes its own BF16 values, widened");
    }
}

// ----------------------------------------------------------------------------------- the load

// Every block of `region` as the plan makes it, and every byte between blocks 0xAB (left alone) or 0.
bool region_holds(const bl::PackLoad& load, const bl::ImagePlan& plan, const std::string& region, const HostCard& card, const ge::HbmAlloc& arena, uint8_t gap) {
    std::vector<uint8_t> want(arena.bytes, gap), one;
    const uint32_t       r = bl::region_index(plan, region);
    if (gap == 0u) std::fill(want.begin() + static_cast<long>(bl::region_end(plan, r)), want.end(), 0xABu);
    std::string err;
    for (const bl::Block& b : plan.blocks) {
        if (b.region != r) continue;
        one.resize(b.bytes);
        if (b.op == bl::Op::Computed) table_bytes(b, 0u, b.bytes, one.data(), nullptr);
        else if (!bl::produce_block(load.files(), b, one.data(), &err)) return false;
        std::copy(one.begin(), one.end(), want.begin() + static_cast<long>(b.offset));
    }
    return std::memcmp(card.at(arena.dev_va), want.data(), want.size()) == 0;
}

void load_all(const Fixture& f, bool gaps, uint32_t threads, uint64_t chunk) {
    HostCard      card;
    bl::PackLoad  load(card.port());
    std::string   err;
    bl::PlanInput in = dense_input(f.file);
    check(load.open(in, &err), "the pack opens: " + err);
    bl::StreamOptions opt;
    opt.computed           = table_bytes;
    opt.computed_any_order = threads > 1u;
    opt.threads            = threads;
    opt.chunk_bytes        = chunk;
    std::atomic<uint32_t> started{0u}; // one bit a worker
    opt.worker_start = [&](uint32_t i) { started |= 1u << i; };
    opt.zero_gaps          = gaps;
    const std::string how = " (gaps " + std::to_string(gaps) + ", " + std::to_string(threads) + " threads, chunk " + std::to_string(chunk) + ")";
    for (const char* name : {"own", "prep", "experts", "expert_scales_c2", "pair_up_t", "pair_down_split", "pair_fp8", "head_fp8"}) {
        ge::HbmAlloc arena;
        check(load.region_bytes(name) != 0u && load.va(name, "any") == 0u && !load.fill(name, opt, &err), std::string(name) + " is planned and has no memory yet");
        check(load.place(name, arena, &err) && load.fill(name, opt, &err, true), std::string(name) + " loads: " + err + how);
        check(region_holds(load, load.plan(), name, card, arena, gaps ? 0u : 0xABu), std::string(name) + " holds the planned bytes" + how);
    }
    check(started.load() == (1u << (threads - 1u)) - 1u, "each worker ran its start hook" + how);
    const bl::Block* b = load.block("experts", "L1.E2.down");
    check(b != nullptr && load.va("experts", "L1.E2.down") != 0u && load.va("experts", "L1.E2.down") % (1ull << 32) == b->offset, "a block's address is its region's plus its offset");
    check(load.block("own", "L1.E2.down") == nullptr && load.va("nowhere", "x") == 0u, "names are looked up in their region");
}

void test_refusals(const std::string& root) {
    Fixture f = make_fixture(root + "/damaged");
    f.pack.ts.front().bad_crc = true;
    write_pack(f.file, f.pack.ts);
    HostCard     card;
    bl::PackLoad load(card.port());
    std::string  err;
    ge::HbmAlloc arena;
    check(load.open(dense_input(f.file), &err), "a pack with a wrong CRC32 opens: " + err);
    check(!load.place("nowhere", arena, &err) && has(err, "nowhere"), "an unplanned region is refused: " + err);
    check(load.place("own", arena, &err) && !load.fill("own", {}, &err, true) && has(err, "embed_tokens"), "the damaged tensor is named: " + err);
    check(load.fill("own", {}, &err), "without the check it loads: " + err);
    load.drop("own", arena);
    check(card.freed == 1u && load.va("own", kM + "embed_tokens.weight") == 0u, "a dropped region has no addresses");
    card.room = 16u;
    check(!load.place("own", arena, &err) && has(err, "no card memory"), "a full card is said: " + err);
}

// A tensor that is only a source of an interleaved, cut or computed block is checked too; the refusal names the block it goes into.
void test_damaged_expert(const std::string& root) {
    for (const std::string part : {"gate", "up", "down"}) {
        Fixture     f    = make_fixture(root + "/damaged_" + part);
        std::string name;
        for (PackTensor& t : f.pack.ts) {
            if (!name.empty() || !has(t.name, "layers.1.") || !has(t.name, "experts.2." + part)) continue;
            t.bad_crc = true;
            name      = t.name;
        }
        write_pack(f.file, f.pack.ts);
        HostCard     card;
        bl::PackLoad load(card.port());
        std::string  err;
        ge::HbmAlloc arena;
        check(!name.empty() && load.open(dense_input(f.file), &err) && load.place("experts", arena, &err), "the pack with a damaged " + part + " opens: " + err);
        const bool refused = !load.fill("experts", {}, &err, true);
        check(refused && has(err, part == "down" ? "L1.E2.down:" : "L1.E2.gate_up:"), "the block of the damaged " + name + " is named: " + err);
        check(load.fill("experts", {}, &err), "without the check it loads: " + err);
    }
}

// ----------------------------------------------------------------------------------- 16 bit tables

void test_tables(const Fixture& f) {
    bl::ImagePlan p;
    bl::PackFiles files;
    std::string   err;
    check(bl::plan_card_image(mini_input(f.file), p, &err) && files.open(p, &err), "plan: " + err);
    const bl::Block* b = find_block(p, "lm_head.weight", "head_fp8");
    if (b == nullptr) return check(false, "the plan has a head block");
    std::vector<uint8_t> table(65536u), got(b->bytes), want(b->bytes);
    for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<uint8_t>(i * 31u >> 5u);
    const auto* v   = reinterpret_cast<const uint16_t*>(f.pack.get("lm_head.weight").data.data());
    uint16_t    top = 0u, bits = 0u;
    for (size_t i = 0; i < want.size(); ++i) {
        want[i]            = table[v[i]];
        const uint16_t mag = v[i] & 0x7FFFu;
        if (mag < 0x7F80u) top = std::max(top, mag);
    }
    check(bl::map16_range(files, *b, table.data(), 0u, 50u, got.data(), &err) &&
              bl::map16_range(files, *b, table.data(), 50u, b->bytes - 50u, got.data() + 50u, &err) && got == want, "each value's byte, in two ranges: " + err);
    for (uint32_t t : {1u, 3u}) check(bl::abs_max16(files, *b, t, bits, &err) && bits == top, "the largest finite magnitude");
    check(!bl::map16_range(files, *find_block(p, kM + "embed_tokens.weight"), table.data(), 0u, 1u, got.data(), &err), "a block that is not one byte a value is refused");
}

// A head made through the byte table of a scale: every card byte is the rounding of its value over the scale.
uint8_t round_to_byte(float x) noexcept { return static_cast<uint8_t>(std::bit_cast<uint32_t>(x * 3.0f) >> 21u); }

void test_mapped_fill(const Fixture& f) {
    HostCard     card;
    bl::PackLoad load(card.port());
    std::string  err;
    ge::HbmAlloc arena;
    const auto   table = bl::fp8_table(0.25f, round_to_byte);
    check(load.open(dense_input(f.file), &err) && !load.fill_mapped("head_fp8", table.data(), {}, &err), "a region without memory is refused");
    check(load.place("head_fp8", arena, &err) && load.fill_mapped("head_fp8", table.data(), {}, &err), "the head loads: " + err);
    const auto& raw = f.pack.get("lm_head.weight").data;
    const auto* v   = reinterpret_cast<const uint16_t*>(raw.data());
    const auto* got = reinterpret_cast<const uint8_t*>(card.at(load.va("head_fp8", "lm_head.weight")));
    bool        ok  = true;
    for (size_t i = 0; i < raw.size() / 2u; ++i) ok = ok && got[i] == round_to_byte(std::bit_cast<float>(uint32_t(v[i]) << 16u) * 4.0f);
    check(ok, "each card byte is its value over the scale, rounded");
}

// ----------------------------------------------------------------------------------- reads ahead

void drop_from_cache(const std::string& file) {
    const int fd = ::open(file.c_str(), O_RDONLY);
    (void)::fsync(fd);
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

// Pages of `file` in the page cache.
size_t cached_pages(const std::string& file) {
    const size_t               bytes = fs::file_size(file), page = 4096u;
    const int                  fd    = ::open(file.c_str(), O_RDONLY);
    void*                      p     = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    std::vector<unsigned char> in((bytes + page - 1u) / page, 0u);
    const bool                 ok = p != MAP_FAILED && ::mincore(p, bytes, in.data()) == 0;
    if (p != MAP_FAILED) ::munmap(p, bytes);
    ::close(fd);
    return ok ? static_cast<size_t>(std::count_if(in.begin(), in.end(), [](unsigned char c) { return (c & 1u) != 0u; })) : ~size_t(0);
}

// "off" and an auto with room keep a loaded pack cached, "always" and an auto that wants more than any host has free it.
void test_cache_rule(const std::string& root) {
    const Fixture f = make_fixture(root + "/cache");
    drop_from_cache(f.file);
    const std::vector<std::tuple<const char*, const char*, bool>> rules = {
        {"off", "9999999", true}, {"auto", "0", true}, {"always", "0", false}, {nullptr, "9999999", false}};
    for (const auto& [mode, min_gib, kept] : rules) {
        const auto bytes = std::ifstream(f.file, std::ios::binary).seekg(0, std::ios::end).tellg();
        std::vector<char> all(static_cast<size_t>(bytes));
        std::ifstream(f.file, std::ios::binary).read(all.data(), bytes);
        check(cached_pages(f.file) > 0u, "the read put the pack in the page cache");
        bl::drop_pack_cache(f.file, 1u, 0u, {mode, min_gib});
        check((cached_pages(f.file) > 0u) == kept, std::string("mode ") + (mode == nullptr ? "unset" : mode) + " with " + min_gib + " GiB");
    }
}

// The window alone, on a file no page of which is cached: the bytes come from reads past the cache, not from the map.
void test_window(const std::string& root) {
    const std::string dir = root + "/window";
    fs::create_directories(dir);
    const std::string    file = dir + "/data.bin";
    const auto           data = random_bytes((3u << 20) + 777u, 5u);
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    bl::ImagePlan p;
    p.files = {file};
    bl::PackFiles files;
    std::string   err;
    check(files.open(p, &err), "the file maps: " + err);
    drop_from_cache(file);
    bl::ReadWindow w(files, p.files);
    const std::vector<bl::Source> one = {{0u, 2u << 20, 5000u}, {0u, 100u, 300u}, {0u, 90000u, 10u}}, two = {{0u, data.size() - 1000u, 1000u}};
    check(w.post(one, &err) && w.post(two, &err) && w.waiting() == 2u, "two chunks are posted: " + err);
    for (const auto* chunk : {&one, &two}) {
        check(w.take(&err), "a chunk lands: " + err);
        for (const bl::Source& s : *chunk) {
            const uint8_t* got = w.at(0u, s.offset, s.bytes);
            check(got != nullptr && got != files.at(0u, s.offset, s.bytes) && std::memcmp(got, data.data() + s.offset, s.bytes) == 0,
                  "range " + std::to_string(s.offset) + " comes from the window with the file's bytes");
        }
    }
    check(w.counts().direct_bytes > 0u, "the reads went past the page cache");
    check(w.at(0u, 1u << 20, 64u) == files.at(0u, 1u << 20, 64u), "a range outside the chunk comes from the mapped file");
    check(w.at(0u, data.size(), 1u) == nullptr, "a range outside the file does not");
}

void test_reads_ahead(const Fixture& f) {
    ::setenv("BANZ_CORE_UPLOAD_READS", "1", 1);
    for (uint64_t chunk : {uint64_t(4096u), uint64_t(100000u), uint64_t(HostCard::kChunk)}) {
        drop_from_cache(f.file);
        load_all(f, false, 3u, chunk);
        load_all(f, true, 1u, chunk);
    }
    ::unsetenv("BANZ_CORE_UPLOAD_READS");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return std::printf("use: test_pack_load <scratch folder>\n"), 2;
    fs::remove_all(argv[1]);
    const Fixture f = make_fixture(argv[1]);
    test_dense_order(f);
    test_joins(f);
    test_per_card(argv[1]);
    for (uint64_t chunk : {uint64_t(1000u), uint64_t(HostCard::kChunk)}) {
        load_all(f, true, 1u, chunk);
        load_all(f, false, 4u, chunk);
    }
    test_refusals(argv[1]);
    test_damaged_expert(argv[1]);
    test_tables(f);
    test_mapped_fill(f);
    test_window(argv[1]);
    test_cache_rule(argv[1]);
    test_reads_ahead(f);
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
