// The card image plan of the live packs against what today's loaders put on the card, block by block (address, length,
// CRC32), plus the planned sizes against the sizes the runners log. Reads pack tables and tensor bytes read only; never
// touches a card.
//   dsv41 <spec.json> <pack folder> <golden folder>   golden = tools/dump_ds_golden output of the old code, 4 ranks
//   qwen4 <spec.json> <pack folder> <rope positions> [threads]
//   qwen4exec <spec.json> <pack folder> <rope positions> [threads]   copies the planned image to a card that keeps nothing
//   dryrun <spec.json> <qwen4|dsv41> <reference pack> <layout>[=<pack at that layout>] ...
#include "banz/layer_graph.hpp"
#include "banz/load/dry_run.hpp"
#include "banz/load/execute_image.hpp"
#include "banz/load/image_blocks.hpp"
#include "banz/load/plan_card.hpp"
#include "banz/load/rules_set.hpp"
#include "oracle_qwen4.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace bl = banz::load;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

constexpr double kGib = 1024.0 * 1024.0 * 1024.0;

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool load_spec(const std::string& path, bl::LoadSpec& out) {
    ge::ModelGraphSpec spec;
    std::string        err;
    if (!ge::ModelGraphSpec::load_file(path, spec, &err)) return std::printf("[FAIL] spec %s: %s\n", path.c_str(), err.c_str()), false;
    out = bl::load_spec_of(spec);
    return true;
}

// ----------------------------------------------------------------------------------- DeepSeek against the old code

struct GTensor {
    std::string name;
    uint64_t    offset = 0u, bytes = 0u;
    bool        has_crc = false;
    uint32_t    crc = 0u;
};
struct GSpan {
    uint64_t file_offset = 0u, bytes = 0u, hbm_offset = 0u;
};
struct GFile {
    uint64_t             weights = 0u;
    std::vector<GTensor> tensors;
    std::vector<GSpan>   spans;
};

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream        ss(line);
    std::string              cell;
    while (std::getline(ss, cell, '\t')) out.push_back(cell);
    return out;
}

std::vector<GFile> read_golden(const std::string& path) {
    std::vector<GFile> files;
    std::ifstream      in(path);
    std::string        line;
    while (std::getline(in, line)) {
        const std::vector<std::string> c = split_tabs(line);
        if (c.empty()) continue;
        if (c[0] == "REQ") files.push_back({std::stoull(c[3]), {}, {}});
        else if (c[0] == "T") files.back().tensors.push_back({c[2], std::stoull(c[3]), std::stoull(c[4]), c[5] == "1", static_cast<uint32_t>(std::stoul(c[6]))});
        else if (c[0] == "S") files.back().spans.push_back({std::stoull(c[2]), std::stoull(c[3]), std::stoull(c[4])});
    }
    return files;
}

// Where a tensor starts in its file, from the old plan's own spans.
uint64_t golden_file_offset(const GFile& f, const GTensor& t) {
    for (const GSpan& s : f.spans) {
        if (t.offset >= s.hbm_offset && t.offset - s.hbm_offset < s.bytes) return s.file_offset + (t.offset - s.hbm_offset);
    }
    return UINT64_MAX;
}

std::string untagged(const std::string& name) {
    const size_t at = name.rfind("@r");
    return at == std::string::npos ? name : name.substr(0, at);
}

size_t compare_file(const GFile& g, const bl::ImagePlan& p, uint32_t region, uint32_t rank, size_t idx) {
    size_t bad = 0u, n = 0u;
    check(p.regions[region].bytes == (g.weights + 4095u) / 4096u * 4096u, "rank " + std::to_string(rank) + " file " + std::to_string(idx) + ": region size");
    for (const bl::Block& b : p.blocks) {
        if (b.region != region) continue;
        if (n >= g.tensors.size()) return ++bad, bad;
        const GTensor& t  = g.tensors[n++];
        const bool     ok = untagged(b.name) == t.name && b.offset == t.offset && b.bytes == t.bytes && b.has_crc == t.has_crc &&
                        (!t.has_crc || b.crc == t.crc) && b.srcs.size() == 1u && b.srcs[0].offset == golden_file_offset(g, t);
        if (!ok && ++bad <= 3u) std::printf("       differs: %s vs %s at %llu\n", b.name.c_str(), t.name.c_str(), static_cast<unsigned long long>(t.offset));
    }
    check(n == g.tensors.size(), "rank " + std::to_string(rank) + " file " + std::to_string(idx) + ": tensor count " + std::to_string(n) + " of " + std::to_string(g.tensors.size()));
    return bad;
}

int prove_dsv41(const std::string& spec_path, const std::string& pack, const std::string& golden) {
    bl::LoadSpec spec;
    if (!load_spec(spec_path, spec)) return 1;
    uint64_t total_blocks = 0u;
    for (uint32_t rank = 0; rank < 4u; ++rank) {
        bl::PlanInput in;
        in.pack = pack;
        in.rank = rank;
        in.spec = spec;
        in.rules = bl::rules_dsv41();
        in.opts.staging_slot_bytes = 64ull << 20;
        in.budget.capacity_bytes   = 94ull << 30;
        bl::parse_layout("TP4", in.layout, nullptr);
        bl::ImagePlan p;
        std::string   err;
        const auto    t0 = std::chrono::steady_clock::now();
        check(bl::plan_card_image(in, p, &err), "rank " + std::to_string(rank) + " plans: " + err);
        const double plan_s = seconds_since(t0);
        const std::vector<GFile> g = read_golden(golden + "/ds_rank" + std::to_string(rank) + ".tsv");
        check(g.size() == p.regions.size() && g.size() == 4u, "rank " + std::to_string(rank) + ": four files, own and three pieces");
        size_t bad = 0u;
        for (size_t i = 0; i < g.size() && i < p.regions.size(); ++i) bad += compare_file(g[i], p, static_cast<uint32_t>(i), rank, i);
        check(bad == 0u, "rank " + std::to_string(rank) + ": every block equals the old plan (" + std::to_string(bad) + " differ)");
        total_blocks += p.blocks.size();
        std::printf("rank %u: %s; planned in %.2f s, staging %.0f MiB, host tables %.1f GiB (%s)\n", rank, bl::summary_line(p).c_str(), plan_s,
                    static_cast<double>(p.host.staging_bytes) / (1024.0 * 1024.0), static_cast<double>(p.host.table_bytes) / kGib,
                    p.host_tables.empty() ? "none" : (p.host_tables[0].shared ? "shared" : "per rank"));
    }
    std::printf("dsv41: %llu blocks over 4 ranks compared with the old code's plan\n", static_cast<unsigned long long>(total_blocks));
    return 0;
}

// ----------------------------------------------------------------------------------- Qwen4 against the runner's loader

bl::PlanInput qwen4_input(const bl::LoadSpec& spec, const std::string& pack, uint32_t rope_positions) {
    bl::PlanInput in;
    in.pack                  = pack;
    in.spec                  = spec;
    in.rules                 = bl::rules_qwen4();
    in.opts.rope_positions   = rope_positions;
    in.opts.split_down_pairs = true;
    in.opts.quantize_pairs   = true;
    in.opts.quantize_head    = true;
    in.budget.capacity_bytes = 94ull << 30;
    bl::parse_layout("TP1", in.layout, nullptr);
    return in;
}

struct Key {
    std::string arena;
    uint64_t    offset;
    bool operator<(const Key& o) const { return arena != o.arena ? arena < o.arena : offset < o.offset; }
};

void compare_sizes(const bl::ImagePlan& p, const oracle::Sizes& sz) {
    const std::map<std::string, uint64_t> want = {{"own", sz.dense},       {"prep", sz.prep},         {"experts", sz.experts},
                                                  {"expert_scales_c2", sz.c2}, {"pair_up_t", sz.up_t}, {"pair_down_split", sz.down_s2},
                                                  {"pair_fp8", sz.hc_fp8}, {"head_fp8", sz.head_fp8}};
    for (const bl::Region& r : p.regions) {
        const auto it = want.find(r.name);
        check(it != want.end() && it->second == r.bytes, "region " + r.name + " is " + std::to_string(r.bytes) + " bytes, the runner allocates " +
                                                              std::to_string(it == want.end() ? 0u : it->second));
        std::printf("  %-18s %12llu bytes %9.3f GiB\n", r.name.c_str(), static_cast<unsigned long long>(r.bytes), static_cast<double>(r.bytes) / kGib);
    }
}

void compare_blocks(const bl::ImagePlan& p, const bl::ImageHashes& h, const std::vector<oracle::Block>& o) {
    std::map<Key, size_t> by_key;
    size_t                hashed = 0u;
    for (size_t i = 0; i < p.blocks.size(); ++i) {
        if (h.known[i] == 0u) continue;
        by_key[{p.regions[p.blocks[i].region].name, p.blocks[i].offset}] = i;
        ++hashed;
    }
    size_t bad = 0u;
    for (const oracle::Block& b : o) {
        const auto it = by_key.find({b.arena, b.offset});
        const bool ok = it != by_key.end() && p.blocks[it->second].bytes == b.bytes && h.crc[it->second] == b.crc;
        if (!ok && ++bad <= 5u) std::printf("       differs: %s at %llu (%llu bytes)\n", b.arena.c_str(), static_cast<unsigned long long>(b.offset), static_cast<unsigned long long>(b.bytes));
    }
    check(bad == 0u, "every block of the runner's loader is in the plan with the same length and CRC32 (" + std::to_string(bad) + " differ)");
    check(hashed == o.size(), "the plan hashes " + std::to_string(hashed) + " blocks, the runner's loader makes " + std::to_string(o.size()));
    check(h.toc_mismatches == 0u, "no copied block disagrees with its TOC CRC32");
    std::printf("qwen4: %zu blocks equal (address, length, CRC32); %.2f GiB hashed\n", o.size(), static_cast<double>(h.hashed_bytes) / kGib);
}

int prove_qwen4(const std::string& spec_path, const std::string& pack, uint32_t rope, uint32_t threads) {
    bl::LoadSpec spec;
    if (!load_spec(spec_path, spec)) return 1;
    bl::ImagePlan p;
    std::string   err;
    const auto    t0 = std::chrono::steady_clock::now();
    check(bl::plan_card_image(qwen4_input(spec, pack, rope), p, &err), "plans: " + err);
    std::printf("%s; planned in %.2f s (table reads only)\n", bl::summary_line(p).c_str(), seconds_since(t0));
    if (p.regions.empty()) return 1;
    bl::PackFiles files;
    bl::ImageHashes h;
    check(files.open(p, &err), "pack file maps: " + err);
    const auto t1 = std::chrono::steady_clock::now();
    check(bl::hash_image(p, files, threads, h, &err), "hashes: " + err);
    std::printf("planned image hashed in %.1f s on %u threads\n", seconds_since(t1), threads);
    std::vector<oracle::Block> o;
    oracle::Sizes              sz;
    const auto                 t2 = std::chrono::steady_clock::now();
    check(oracle::build(p.files[0], rope, threads, o, sz, &err), "the runner's loader port: " + err);
    std::printf("runner's loader worked out in %.1f s\n", seconds_since(t2));
    compare_sizes(p, sz);
    compare_blocks(p, h, o);
    std::printf("planned copy %.1f s at %.2f GB/s; host: staging %.0f MiB, working %.1f MiB\n", bl::planned_copy_seconds(p, 3.59e9), 3.59,
                static_cast<double>(p.host.staging_bytes) / (1024.0 * 1024.0), static_cast<double>(p.host.working_bytes) / (1024.0 * 1024.0));
    return 0;
}


// ----------------------------------------------------------------------------------- the copy to a card that keeps nothing

// DMA hooks of a card that discards what it is sent: allocations get addresses, staging buffers are real, so the
// streaming pass still produces and CRC-checks every byte of the image against its planned hash.
class NullCard {
public:
    explicit NullCard(uint64_t chunk) : chunk_(chunk), staging_(2u, std::vector<uint8_t>(static_cast<size_t>(chunk))) {}

    banz::weights::DmaOps ops() {
        banz::weights::DmaOps d;
        d.alloc         = [this](uint64_t bytes, uint64_t& va, std::string*) { va = next_; next_ += (bytes + 0xFFFFFu) & ~0xFFFFFull; return true; };
        d.release       = [](uint64_t) {};
        d.staging       = [this](uint32_t slot) { return staging_[slot].data(); };
        d.submit_h2d    = [this](uint32_t, uint64_t, uint64_t bytes, uint64_t& ticket, std::string*) { sent_ += bytes; ticket = ++tickets_; return true; };
        d.wait          = [](uint64_t, std::string*) { return true; };
        d.read_back     = [](uint64_t, uint8_t*, uint64_t, std::string* e) { if (e) *e = "the null card keeps nothing"; return false; };
        d.abort         = [](uint64_t, std::string*) { return true; };
        d.release_after = [](uint64_t, uint64_t) {};
        d.slots         = 2u;
        d.chunk_bytes   = chunk_;
        return d;
    }
    uint64_t sent() const { return sent_; }

private:
    uint64_t                          chunk_;
    std::vector<std::vector<uint8_t>> staging_;
    uint64_t                          next_    = 0x1000000000ull;
    uint64_t                          tickets_ = 0u;
    uint64_t                          sent_    = 0u;
};

// Anonymous resident memory of this process in bytes (mapped pack files not counted), from /proc/self/status.
uint64_t rss_anon_bytes() {
    std::ifstream in("/proc/self/status");
    std::string   line;
    while (std::getline(in, line)) {
        if (line.rfind("RssAnon:", 0) == 0) return std::stoull(line.substr(8)) * 1024ull;
    }
    return 0u;
}

// Highest anonymous memory seen while `work` runs, sampled every 20 ms.
uint64_t peak_anon_during(const std::function<void()>& work) {
    std::atomic<bool> done{false};
    std::atomic<uint64_t> peak{rss_anon_bytes()};
    std::thread sampler([&] {
        while (!done.load()) {
            peak.store(std::max(peak.load(), rss_anon_bytes()));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });
    work();
    done.store(true);
    sampler.join();
    return peak.load();
}

bool zero_producer(const bl::Block&, uint64_t, uint64_t n, uint8_t* out, std::string*) {
    std::fill(out, out + n, static_cast<uint8_t>(0));
    return true;
}

uint32_t blocks_with_hash(const bl::ImagePlan& p, const bl::ImageHashes& h) {
    uint32_t n = 0u;
    for (size_t i = 0; i < p.blocks.size(); ++i) n += (p.blocks[i].has_crc || (p.regions[p.blocks[i].region].kind != bl::RegionKind::Stored && h.known[i] != 0u)) ? 1u : 0u;
    return n;
}

// One copy of the plan to the null card; `hashes` set = every planned CRC32 is checked while streaming.
void exec_once(const char* label, const bl::ImagePlan& p, const bl::PackFiles& files, const bl::ImageHashes* hashes, bool check_crc,
               uint32_t threads, uint64_t chunk) {
    NullCard        card(chunk);
    bl::ExecOptions opt;
    opt.threads  = threads;
    opt.check_crc = check_crc;
    opt.dma      = card.ops();
    opt.hashes   = hashes;
    opt.computed = zero_producer;
    bl::ExecReport rep;
    std::string    err;
    const uint64_t before = rss_anon_bytes();
    const auto     t0     = std::chrono::steady_clock::now();
    bool           ok     = false;
    const uint64_t peak   = peak_anon_during([&] { ok = bl::execute_image(p, files, opt, rep, &err); });
    const double   secs   = seconds_since(t0);
    check(ok, std::string(label) + ": the image is produced chunk by chunk: " + err);
    check(card.sent() == rep.bytes_copied && rep.bytes_copied > 30ull * 1024 * 1024 * 1024, std::string(label) + ": sent " + std::to_string(card.sent()) + " bytes");
    std::printf("%s: copied %.2f GiB in %.1f s (%u producer threads, %.0f MiB chunks; %.1f s of it making bytes), %u blocks checked while streaming; host anonymous memory %.1f MiB before, "
                "peak %.1f MiB (+%.1f MiB; planned staging already held + scratch %.1f MiB)\n",
                label, static_cast<double>(rep.bytes_copied) / kGib, secs, threads, static_cast<double>(chunk) / (1024.0 * 1024.0), rep.produce_seconds, rep.crc_verified, static_cast<double>(before) / (1024.0 * 1024.0),
                static_cast<double>(peak) / (1024.0 * 1024.0), static_cast<double>(peak - std::min(peak, before)) / (1024.0 * 1024.0),
                static_cast<double>(p.host.working_bytes) / (1024.0 * 1024.0));
}

int prove_qwen4_exec(const std::string& spec_path, const std::string& pack, uint32_t rope, uint32_t threads, uint64_t chunk) {
    bl::LoadSpec spec;
    if (!load_spec(spec_path, spec)) return 1;
    bl::ImagePlan p;
    std::string   err;
    check(bl::plan_card_image(qwen4_input(spec, pack, rope), p, &err), "plans: " + err);
    bl::PackFiles files;
    bl::ImageHashes h;
    check(files.open(p, &err) && bl::hash_image(p, files, threads, h, &err), "the plan is hashed: " + err);
    exec_once("proof run (planned CRC32 of every hashable block checked)", p, files, &h, true, threads, chunk);
    std::printf("  expected %u checked blocks\n", blocks_with_hash(p, h));
    exec_once("TOC run (the pack's CRC32 of copied blocks checked)", p, files, nullptr, true, threads, chunk);
    exec_once("fast run (no CRC32 pass, as the runner's own loader)", p, files, nullptr, false, threads, chunk);
    return 0;
}

// ----------------------------------------------------------------------------------- dry runs of other layouts

struct HeldCounts {
    uint64_t once = 0u, every_card = 0u, spread = 0u;
};

HeldCounts count_held(const std::vector<bl::RefTensor>& ref, const bl::DryRun& r) {
    HeldCounts c;
    for (const bl::RefTensor& t : ref) {
        uint32_t holders = 0u;
        for (const auto& card : r.held) holders += card.count(t.name) != 0u ? 1u : 0u;
        if (holders == 1u) ++c.once;
        else if (holders == r.layout.world && t.mode == "rep") ++c.every_card;
        else ++c.spread;
    }
    return c;
}

void report_cut(const std::vector<bl::RefTensor>& ref, const bl::DryRun& r, uint64_t host_shared, uint64_t host_each) {
    const HeldCounts c = count_held(ref, r);
    uint64_t lo = UINT64_MAX, hi = 0u;
    for (uint64_t b : r.card_bytes) { lo = std::min(lo, b); hi = std::max(hi, b); }
    std::printf("    %zu tensors: %llu on one card, %llu whole on every card on purpose, %llu cut over the cards; per card %.2f to %.2f GiB; "
                "host tables %.1f GiB once (%.1f GiB if each rank mapped its own)\n",
                ref.size(), static_cast<unsigned long long>(c.once), static_cast<unsigned long long>(c.every_card),
                static_cast<unsigned long long>(c.spread), static_cast<double>(lo) / kGib, static_cast<double>(hi) / kGib,
                static_cast<double>(host_shared) / kGib, static_cast<double>(host_each) / kGib);
}

void dry_layout(const std::vector<bl::RefTensor>& ref, const bl::LoadSpec& spec, const bl::LoadRules& rules, const std::string& ref_pack,
                const std::string& arg) {
    const size_t      eq   = arg.find('=');
    const std::string name = arg.substr(0, eq), pack = eq == std::string::npos ? "" : arg.substr(eq + 1);
    bl::Layout        layout;
    std::string       err;
    check(bl::parse_layout(name, layout, &err), name + " is a layout: " + err);
    const bool supported = bl::layout_supported(layout, spec.supported_tp, spec.model_id, nullptr);
    bl::DryRun r;
    const bool cut = bl::dry_run(ref, spec, layout, false, r, &err);
    if (!supported) {
        const std::string geometry = cut ? "the cut is possible" : err;
        std::string       refusal;
        check(!bl::dry_run(ref, spec, layout, true, r, &refusal), name + ": the spec's supported_tp refuses it");
        std::printf("  %s: refused (%s); geometry alone: %s\n", name.c_str(), refusal.c_str(), geometry.c_str());
        return;
    }
    check(cut, name + " cuts: " + err);
    if (!cut) return;
    check(bl::check_coverage(ref, r, &err), name + " covers every tensor exactly once or whole on purpose: " + err);
    const auto tables = bl::find_host_tables(ref_pack, rules.host_table_files, true);
    std::printf("  %s: cut and covered\n", name.c_str());
    report_cut(ref, r, bl::host_tables_total(tables, layout.world), bl::host_tables_total(bl::find_host_tables(ref_pack, rules.host_table_files, false), layout.world));
    if (pack.empty()) return;
    uint64_t compared = 0u;
    check(bl::same_as_pack(r, pack, &compared, &err), name + " equals the real pack: " + err);
    std::printf("    equals the real %s: %llu tensor placements compared\n", pack.c_str(), static_cast<unsigned long long>(compared));
}

int prove_dryrun(int argc, char** argv) {
    bl::LoadSpec spec;
    if (!load_spec(argv[2], spec)) return 1;
    const std::string kind = argv[3];
    const bl::LoadRules rules = kind == "qwen4" ? bl::rules_qwen4() : bl::rules_dsv41();
    std::vector<bl::RefTensor> ref;
    std::string                err;
    if (!bl::read_reference(argv[4], ref, &err)) return std::printf("[FAIL] %s\n", err.c_str()), 1;
    std::printf("dry runs of %s from the tables of %s (%zu tensors)\n", spec.model_id.c_str(), argv[4], ref.size());
    for (int i = 5; i < argc; ++i) dry_layout(ref, spec, rules, argv[4], argv[i]);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) return std::printf("use: test_load_real dsv41 <spec> <pack> <golden> | qwen4 <spec> <pack> <rope positions> [threads] | dryrun <spec> <qwen4|dsv41> <reference pack> <layout>[=<pack>]...\n"), 2;
    const std::string kind = argv[1];
    int               rc   = 2;
    if (kind == "dsv41") rc = prove_dsv41(argv[2], argv[3], argv[4]);
    if (kind == "qwen4exec") rc = prove_qwen4_exec(argv[2], argv[3], static_cast<uint32_t>(std::atoi(argv[4])), argc > 5 ? static_cast<uint32_t>(std::atoi(argv[5])) : 8u,
                                                  (argc > 6 ? static_cast<uint64_t>(std::atoi(argv[6])) : 4u) << 20);
    if (kind == "dryrun") rc = prove_dryrun(argc, argv);
    if (kind == "qwen4") rc = prove_qwen4(argv[2], argv[3], static_cast<uint32_t>(std::atoi(argv[4])), argc > 5 ? static_cast<uint32_t>(std::atoi(argv[5])) : 8u);
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return rc != 0 ? rc : (g_failures == 0 ? 0 : 1);
}
