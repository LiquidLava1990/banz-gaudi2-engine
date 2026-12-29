// SPDX-License-Identifier: Apache-2.0
// Host test of the block draft sidecar (dspine2_sidecar.hpp) and its direct chain verify (dspine2_verify_adapter.hpp).
//   (a) BANZ_CORE_DSPINE2 is off by default and a no-op when off
//   (b) manifest and rank pack parsing, native MXFP4 expert budget, exact HBM freed when the built-in drafter is skipped
//   (c) expanded FP8 or BF16 expert packs and oversized ranks are refused
//   (d) the 3 stage block_size 8 / gamma 8 chain [anchor, y0 .. y7] through direct_chain_tree.hpp at accept depths 0 .. 8,
//       with exact KV rollback (compressed groups, blocks, RNG) and bit exact token state against a fresh replay
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -I refs -I c_runtime c_runtime/test_w38_dspine2_runtime.cpp
// Run:   ./a.out "<scratch folder>"   (default: ./w38_dspine2_scratch, removed at the end)
#include "dspine2_verify_adapter.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace sc = banz::core::drafts::sidecar;
namespace sv = banz::core::drafts::spine_verify;
namespace dc = banz::core::drafts::direct_chain;
using Token  = dc::Token;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
}
#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv((std::string(name) + "=" + (value == nullptr ? "" : value)).c_str());  // "NAME=" removes it
#else
    if (value == nullptr) unsetenv(name);
    else setenv(name, value, 1);
#endif
}

std::span<const uint8_t> bytes_of(const std::string& s) { return {reinterpret_cast<const uint8_t*>(s.data()), s.size()}; }

// ------------------------------------------------------------------------------------------------ checksums and JSON

void test_checksums() {
    CHECK(sc::crc32(bytes_of("123456789")) == 0xCBF43926u);
    CHECK(sc::sha256_hex(bytes_of("")) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sc::sha256_hex(bytes_of("abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sc::sha256_hex(bytes_of("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(sc::sha256_hex(bytes_of(std::string(1000000, 'a'))) ==
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

void test_json() {
    const auto j = sc::JsonReader(R"( {"a": [1, 2, {"b": "x\"yA"}], "t": true, "n": null, "big": 18446744073709551615} )").read();
    CHECK(j.has_value());
    uint64_t big = 0u;
    CHECK(j && j->get("big") != nullptr && j->get("big")->u64(big) && big == UINT64_MAX);
    CHECK(j && j->get("a")->items.size() == 3u && j->get("a")->items[2].get("b")->text == "x\"yA");
    CHECK(j && j->get("t")->text == "true" && j->get("n")->kind == sc::Json::Kind::null);
    CHECK(!sc::JsonReader("{\"a\": 1,}").read().has_value());
    CHECK(!sc::JsonReader("{\"a\": 1} trailing").read().has_value());
    CHECK(!sc::JsonReader(std::string(64, '[') + std::string(64, ']')).read().has_value());  // depth guard
}

// ------------------------------------------------------------------------------------------------ (a) off by default

struct Filter {
    std::vector<std::string> prefixes;
};

void test_off_by_default(const fs::path& scratch) {
    set_env(sc::kSwitch, nullptr);
    set_env(sc::kDirSwitch, nullptr);
    CHECK(!sc::DSpine2Config::from_env().enabled);
    for (const char* v : {"", "0", "true", "on", "1 ", " 1", "11", "yes"}) {
        set_env(sc::kSwitch, v);
        CHECK(!sc::DSpine2Config::from_env().enabled);
    }
    set_env(sc::kSwitch, "1");
    CHECK(sc::DSpine2Config::from_env().enabled);
    set_env(sc::kSwitch, nullptr);

    const sc::DSpine2Config off = sc::DSpine2Config::from(nullptr, (scratch / "absent").string().c_str());
    CHECK(!off.enabled && off.dir.empty());
    CHECK(sc::config_refusal(off, 4u).empty() && sc::geometry_refusal(off).empty());
    CHECK(sc::most_drafts(off, 5u) == 4u && sc::most_drafts(off, 0u) == 0u && sc::most_drafts(off, 16u) == 15u);
    Filter skip;
    sc::skip_builtin_draft(off, skip);
    CHECK(skip.prefixes.empty());
    sc::DSpine2SidecarState st;
    std::string             err = "untouched";
    CHECK(sc::load_sidecar(off, {0u, 4u, true}, st, &err) && !st.loaded && err == "untouched" && st.rank_path.empty());
    CHECK(st.hbm.freed_bytes == 0 && st.summary.card_bytes == 0u);
    CHECK(!sc::plan_stages(off, 8u, 9u).ok);

    const sc::DSpine2Config on = sc::DSpine2Config::from("1", nullptr);
    CHECK(on.enabled && !sc::config_refusal(on, 4u).empty());  // on without a folder fails loudly, never silently
}

// ------------------------------------------------------------------------------------------------ synthetic packs

struct FakeTensor {
    std::string name, dtype;
    uint64_t    nbytes = 0u;
};

struct RankPack {
    std::vector<uint8_t> file;
    uint32_t             toc_crc = 0u;
    uint64_t             data_bytes = 0u;
};

void put_le(std::vector<uint8_t>& out, uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

uint64_t align256(uint64_t n) { return (n + 255u) / 256u * 256u; }

// A .bnzw v2 rank file laid out as the sidecar packers write it.
RankPack make_rank(uint32_t rank, uint32_t world, const std::vector<FakeTensor>& ts) {
    std::string toc = "{\"tensors\":[";
    uint64_t    off = 0u;
    for (size_t i = 0u; i < ts.size(); ++i) {
        toc += (i ? "," : "") + std::string("{\"name\":\"") + ts[i].name + "\",\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[" +
               std::to_string(ts[i].nbytes) + "],\"offset\":" + std::to_string(off) + ",\"nbytes\":" + std::to_string(ts[i].nbytes) + "}";
        off = align256(off + ts[i].nbytes);
    }
    toc += "]}";
    RankPack p;
    p.data_bytes             = off;
    p.toc_crc                = sc::crc32(bytes_of(toc));
    const uint64_t data_off  = align256(72u + toc.size());
    p.file.insert(p.file.end(), sc::kMagic, sc::kMagic + 8);
    for (const uint32_t v : {2u, 1u, rank, world, 256u, static_cast<uint32_t>(ts.size())}) put_le(p.file, v, 4);
    for (const uint64_t v : {uint64_t(72u), uint64_t(toc.size()), data_off, p.data_bytes}) put_le(p.file, v, 8);
    put_le(p.file, p.toc_crc, 4);
    put_le(p.file, 0u, 4);
    p.file.insert(p.file.end(), toc.begin(), toc.end());
    p.file.resize(data_off + p.data_bytes);
    for (uint64_t i = data_off; i < p.file.size(); ++i) p.file[i] = static_cast<uint8_t>(i * 131u + rank);
    return p;
}

std::vector<FakeTensor> rank_tensors(uint32_t rank, const std::string& expert_dtype, uint64_t expert_bytes) {
    const std::string e = "mtp.0.ffn.experts." + std::to_string(rank) + ".";
    return {{"aux_hidden_fusion.down.weight", "BF16", 1000u},
            {e + "w1.weight", expert_dtype, expert_bytes},
            {e + "w1.scale", "F8_E8M0", 128u},
            {"mtp.0.ffn.shared_experts.w1.weight", "F8_E4M3", 512u},
            {"selected_prefix_bridge.core_ids", "I64", 64u}};
}

struct Case {
    fs::path dir;
    uint64_t card_bytes = 0u, aligned_bytes = 0u;
};

void write_file(const fs::path& p, std::span<const uint8_t> data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

std::string rank_row(uint32_t r, const RankPack& p, uint64_t tensors) {
    char crc[16];
    std::snprintf(crc, sizeof(crc), "0x%08x", p.toc_crc);
    const std::string crc_field = r == 0u ? "\"" + std::string(crc) + "\"" : std::to_string(p.toc_crc);  // both spellings
    return "{\"rank\":" + std::to_string(r) + ",\"file\":\"" + sc::rank_file_name(r) + "\",\"file_bytes\":" + std::to_string(p.file.size()) +
           ",\"data_bytes\":" + std::to_string(p.data_bytes) + ",\"tensor_count\":" + std::to_string(tensors) +
           ",\"toc_crc32\":" + crc_field + ",\"sha256\":\"" + sc::sha256_hex(p.file) + "\"}";
}

// A 4 rank sidecar folder; `extra_freed` is how much the built-in drafter took beyond rank 0's tensors.
Case write_case(const fs::path& dir, const std::string& expert_dtype, uint64_t expert_bytes, int64_t extra_freed) {
    fs::create_directories(dir);
    Case        c{dir};
    std::string rows;
    for (uint32_t r = 0u; r < 4u; ++r) {
        const auto     ts = rank_tensors(r, expert_dtype, expert_bytes);
        const RankPack p  = make_rank(r, 4u, ts);
        write_file(dir / sc::rank_file_name(r), p.file);
        rows += (r ? "," : "") + rank_row(r, p, ts.size());
    }
    for (const auto& t : rank_tensors(0u, expert_dtype, expert_bytes)) {  // every rank holds the same sizes
        c.card_bytes += t.nbytes;
        c.aligned_bytes += align256(t.nbytes);
    }
    const std::string man = "{\"format\":\"bnzw\",\"version\":2,\"magic\":\"BNZW0001\",\"align_bytes\":256,\"world_size\":4,"
                            "\"block_size\":8,\"gamma\":8,\"verify_num_draft_tokens\":9,\"num_stages\":3,\"zero_draft_kv\":true,"
                            "\"replaces_card_bytes\":" + std::to_string(int64_t(c.card_bytes) + extra_freed) +
                            ",\"replaces_aligned_bytes\":" + std::to_string(int64_t(c.aligned_bytes) + extra_freed) +
                            ",\"ranks\":[" + rows + "]}";
    write_file(dir / sc::kManifestName, bytes_of(man));
    return c;
}

sc::DSpine2Config on_at(const fs::path& dir) { return sc::DSpine2Config::from("1", dir.string().c_str()); }

std::vector<uint8_t> read_all(const fs::path& p) {
    std::ifstream        in(p, std::ios::binary);
    std::vector<uint8_t> v((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return v;
}

// ------------------------------------------------------------------------------------------------ (b) parse and budget

void test_sidecar_load(const fs::path& scratch) {
    const Case c = write_case(scratch / "native", "I8", 2048u, 10000);
    for (uint32_t r = 0u; r < 4u; ++r) {
        sc::DSpine2SidecarState st;
        std::string             err;
        CHECK(sc::load_sidecar(on_at(c.dir), {r, 4u, true}, st, &err));
        if (!err.empty()) std::fprintf(stderr, "  rank %u: %s\n", r, err.c_str());
        CHECK(st.loaded && st.header.rank == r && st.header.world == 4u && st.summary.tensors == 5u);
        CHECK(st.summary.card_bytes == c.card_bytes && st.summary.expert_tensors == 2u && st.summary.expert_bytes == 2048u + 128u);
        CHECK(st.hbm.builtin_skipped && st.hbm.freed_bytes == 10000 && st.hbm.freed_aligned_bytes == 10000);
    }
    Filter skip;
    sc::skip_builtin_draft(on_at(c.dir), skip);
    CHECK(skip.prefixes.size() == 1u && skip.prefixes[0] == "mtp.");
    CHECK(sc::config_refusal(on_at(c.dir), 4u).empty());

    sc::DSpine2SidecarState st;
    std::string             err;
    CHECK(!sc::load_sidecar(on_at(c.dir), {0u, 8u, true}, st, &err) && err.find("packed for 4 cards") != std::string::npos);
    CHECK(!sc::load_sidecar(on_at(c.dir), {0u, 4u, false}, st, &err) && err.find("never load two drafters") != std::string::npos);
    sc::DSpine2Config tight = on_at(c.dir);
    tight.card_budget_bytes = c.card_bytes - 1u;
    CHECK(!sc::load_sidecar(tight, {0u, 4u, true}, st, &err) && err.find("card budget") != std::string::npos);
}

// One damaged copy of the native case each: every damage is refused before any DMA.
void test_damage(const fs::path& scratch) {
    const auto damaged = [&](const char* name, const std::function<void(const fs::path&)>& harm, const char* expect) {
        const Case c = write_case(scratch / name, "I8", 2048u, 10000);
        harm(c.dir);
        sc::DSpine2SidecarState st;
        std::string             err;
        const bool              ok = sc::load_sidecar(on_at(c.dir), {0u, 4u, true}, st, &err);
        CHECK(!ok && !st.loaded && err.find(expect) != std::string::npos);
        if (ok || err.find(expect) == std::string::npos) std::fprintf(stderr, "  %s: got '%s'\n", name, err.c_str());
    };
    const auto flip = [](uint64_t at) {
        return [at](const fs::path& d) {
            auto f = read_all(d / sc::rank_file_name(0u));
            f[at < f.size() ? at : f.size() - 1u] ^= 0x01u;
            write_file(d / sc::rank_file_name(0u), f);
        };
    };
    const auto edit_manifest = [](std::string from, std::string to) {
        return [from, to](const fs::path& d) {
            const auto  raw = read_all(d / sc::kManifestName);
            std::string m(raw.begin(), raw.end());
            m.replace(m.find(from), from.size(), to);
            write_file(d / sc::kManifestName, bytes_of(m));
        };
    };
    damaged("payload_byte", flip(4000u), "SHA-256 mismatch");
    damaged("magic", flip(0u), "magic");
    damaged("toc_byte", flip(80u), "TOC CRC-32");
    damaged("gamma", edit_manifest("\"gamma\":8", "\"gamma\":7"), "gamma");
    damaged("file_name", edit_manifest("rank1.dspine2.bnzw", "rank1.bnzw"), "names rank1.bnzw");
    damaged("no_saving_field", edit_manifest("\"replaces_card_bytes\"", "\"replaces_other\""), "replaces_card_bytes");
    damaged("missing_rank_file", [](const fs::path& d) { fs::remove(d / sc::rank_file_name(0u)); }, "cannot open");
    damaged("format", edit_manifest("\"bnzw\"", "\"safetensors\""), "format");
}

void test_toc_overlap() {
    RankPack p = make_rank(0u, 4u, {{"a", "BF16", 300u}, {"b", "BF16", 10u}});
    sc::BnzwHeader h;
    CHECK(sc::read_header(p.file, h, nullptr));
    std::vector<sc::TocTensor> toc;
    CHECK(sc::read_toc(p.file, h, toc, nullptr) && toc.size() == 2u && toc[1].offset == 512u);
    std::string text(p.file.begin() + 72, p.file.begin() + 72 + long(h.toc_bytes));
    text.replace(text.find("\"offset\":512"), 12, "\"offset\":256");  // b now starts inside a
    std::copy(text.begin(), text.end(), p.file.begin() + 72);
    std::string err;
    CHECK(!sc::read_toc(p.file, h, toc, &err) && err.find("overlaps") != std::string::npos);
}

// ------------------------------------------------------------------------------------------------ (c) expanded packs

// Rank 0 of the real pack: 3 stages x 32 local routed experts, w1 w2 w3 each 2304 x 5120 logical values.
std::vector<sc::TocTensor> real_experts(const std::string& weight_dtype, uint64_t value_bytes_per_byte) {
    std::vector<sc::TocTensor> v;
    for (int s = 0; s < 3; ++s) {
        for (int e = 0; e < 128; e += 4) {
            const std::string p = "mtp." + std::to_string(s) + ".ffn.experts." + std::to_string(e) + ".";
            for (const char* w : {"w1", "w2", "w3"}) {
                v.push_back({p + w + ".weight", weight_dtype, 0u, 5898240u * value_bytes_per_byte});  // name, dtype, offset, nbytes
                v.push_back({p + w + ".scale", "F8_E8M0", 0u, 368640u});
            }
        }
    }
    return v;
}

void test_expanded_refused(const fs::path& scratch) {
    sc::PackSummary s;
    CHECK(sc::summarize(real_experts("I8", 1u), s, nullptr) && s.expert_tensors == 576u && s.expert_bytes == 1804861440ull);
    std::string err;
    CHECK(!sc::summarize(real_experts("F8_E4M3", 2u), s, &err) && err.find("expanded pack") != std::string::npos);
    CHECK(!sc::summarize(real_experts("BF16", 4u), s, &err) && err.find("BF16") != std::string::npos);

    const sc::DSpine2Config cfg = sc::DSpine2Config::from("1", "x");
    const auto              at  = [](uint64_t card) { sc::PackSummary p; p.card_bytes = card; return p; };
    CHECK(sc::budget_refusal(at(2116676524ull), cfg).empty());   // native MXFP4, dense FP8, BF16 additions
    CHECK(sc::budget_refusal(at(2040074284ull), cfg).empty());   // new linear matrices FP8 (accuracy arm)
    CHECK(sc::budget_refusal(at(2130000000ull), cfg).empty());   // exactly the budget
    CHECK(!sc::budget_refusal(at(2130000001ull), cfg).empty());
    CHECK(!sc::budget_refusal(at(2576740780ull), cfg).empty());  // new matrices replicated
    CHECK(!sc::budget_refusal(at(3815369644ull), cfg).empty());  // routed experts expanded to FP8
    CHECK(!sc::budget_refusal(at(7248596332ull), cfg).empty());  // everything expanded to BF16

    for (const auto& [name, dtype] : {std::pair{"fp8_experts", "F8_E4M3"}, std::pair{"bf16_experts", "BF16"}}) {
        const Case              c = write_case(scratch / name, dtype, 4096u, 10000);
        sc::DSpine2SidecarState st;
        CHECK(!sc::load_sidecar(on_at(c.dir), {0u, 4u, true}, st, &err) && err.find("expanded pack") != std::string::npos && !st.loaded);
    }
}

void test_hbm_ledger() {
    sc::PackSummary s;
    s.card_bytes    = 2116676524ull;
    s.aligned_bytes = 2116682240ull;
    sc::SidecarManifest m;
    m.replaces_card_bytes    = 2174086536ull;
    m.replaces_aligned_bytes = 2174091264ull;
    const sc::HbmLedger l = sc::hbm_ledger(s, m, true);
    CHECK(l.freed_bytes == 57410012 && l.freed_aligned_bytes == 57409024);  // 57.41 MB a card
    const sc::HbmLedger both = sc::hbm_ledger(s, m, false);
    CHECK(both.freed_bytes == -2116676524ll && !both.builtin_skipped);      // two drafters: a cost, refused by load
}

// ------------------------------------------------------------------------------------------------ stage plan

void test_stage_plan() {
    const sc::DSpine2Config cfg = sc::DSpine2Config::from("1", "x");
    const auto              p9  = sc::plan_stages(cfg, 8u, 9u);
    CHECK(p9.ok && p9.stages == 3u && p9.block_size == 8u && p9.gamma == 8u && p9.verify_rows == 9u && p9.inert_rows == 0u);
    CHECK(p9.hop_after_attention == (std::array<bool, 3>{false, true, true}));
    CHECK(p9.active_rows_total == 72u && p9.physical_rows_total == 72u && p9.scratch_bytes == 3907584u);
    const auto p10 = sc::plan_stages(cfg, 8u, 10u), p12 = sc::plan_stages(cfg, 8u, 12u);
    CHECK(p10.ok && p10.inert_rows == 1u && p10.physical_rows_total == 80u && p10.active_rows_total == 72u);
    CHECK(p12.ok && p12.inert_rows == 3u && p12.physical_rows_total == 96u);
    const auto p8 = sc::plan_stages(cfg, 8u, 8u);
    CHECK(p8.ok && p8.gamma == 7u && p8.verify_rows == 8u);   // b=8: y7 cut after the fixed 8 slot draft
    CHECK(sc::plan_stages(cfg, 16u, 9u).ok);                  // 144 rows, the planner ceiling
    CHECK(!sc::plan_stages(cfg, 17u, 9u).ok && !sc::plan_stages(cfg, 0u, 9u).ok);
    CHECK(!sc::plan_stages(cfg, 1u, 7u).ok && !sc::plan_stages(cfg, 1u, 17u).ok);
    sc::DSpine2Config bad = cfg;
    bad.verify_rows       = 8u;
    CHECK(!sc::plan_stages(bad, 1u, 9u).ok && !sc::geometry_refusal(bad).empty());
}

// ------------------------------------------------------------------------------------------------ (d) chain verify

constexpr Token    kVocab = 1000, kMask = 128799;
constexpr uint32_t kBlock = 8u, kRatio = 4u;

uint64_t mix(uint64_t a, uint64_t b) {
    uint64_t z = a + 0x9E3779B97F4A7C15ull + (b << 6) + (b >> 2);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// One slot of a target with compressed keys (groups of 4 rows), storage blocks of 8 and an RNG it advances a row.
struct HostState {
    std::vector<Token>    tokens;  // input rows, position order
    std::vector<uint64_t> keys;    // a key a row
    std::vector<uint64_t> groups;  // closed compressed key groups
    std::vector<uint64_t> blocks;  // closed storage blocks
    uint64_t              partial = 0u, rng = 0x5EEDull;
    uint32_t              partial_rows = 0u;
    bool                  operator==(const HostState&) const = default;
};

// The target's greedy choice after `toks`, through direct_chain::greedy over dense logits.
Token target_next(const std::vector<Token>& toks) {
    uint64_t h = toks.size();
    for (size_t i = toks.size() > 3u ? toks.size() - 3u : 0u; i < toks.size(); ++i) h = mix(h, uint64_t(toks[i]));
    std::vector<float> logits(kVocab, -1.0f);
    logits[h % kVocab] = 4.0f;
    return dc::greedy(logits);
}

// One exact serial target step; false on any row that is not the next position or carries wrong block or group places.
bool step(HostState& s, const dc::Row& row, Token& next) {
    const auto pos = static_cast<uint32_t>(row.position);
    if (pos != s.tokens.size() || row.block_begin != pos - pos % kBlock || row.group_begin != pos - pos % kRatio ||
        row.closes_group != (pos % kRatio == kRatio - 1u)) {
        return false;
    }
    s.tokens.push_back(row.token);
    s.keys.push_back(mix(uint64_t(row.token), mix(pos, s.keys.empty() ? 0u : s.keys.back())));
    s.partial = mix(s.partial, s.keys.back());
    ++s.partial_rows;
    if (row.closes_group) {
        s.groups.push_back(s.partial);
        s.partial      = 0u;
        s.partial_rows = 0u;
    }
    if ((pos + 1u) % kBlock == 0u) s.blocks.push_back(mix(s.keys.back(), pos));
    s.rng = mix(s.rng, pos);
    next  = row.terminal ? -1 : target_next(s.tokens);
    return true;
}

dc::Row serial_row(uint32_t pos, Token t) {
    return {0u, t, 1u, int32_t(pos), pos - pos % kBlock, pos - pos % kRatio, pos % kRatio == kRatio - 1u, false};
}

// A fresh replay of `toks` from an empty slot, no forks.
HostState replay(const std::vector<Token>& toks) {
    HostState s;
    Token     ignored = -1;
    for (const Token t : toks) step(s, serial_row(uint32_t(s.tokens.size()), t), ignored);
    return s;
}

struct HostPort {
    HostState& slot;
    int        forks = 0, appends = 0, readies = 0, fail_fork_at = -1;
    bool       vote  = true;

    HostState&               live() { return slot; }
    std::optional<HostState> fork(const HostState& parent) {
        return forks++ == fail_fork_at ? std::nullopt : std::optional<HostState>(parent);
    }
    bool append_direct(HostState& view, const dc::Row& row, Token& next) {
        ++appends;
        return step(view, row, next);
    }
    bool ready(const HostState&, const dc::Result&) {
        ++readies;
        return vote;
    }
};

// A host stand in for the three drafter stages: checks the block layout and the hop stages, then proposes the target's
// own continuation with the first wrong token at `wrong_at` (gamma or more: all right).
struct MockDrafter {
    std::vector<std::string> trace;
    std::vector<Token> draft(const sc::DSpine2StagePlan& plan, const std::array<Token, dc::capacity>& in,
                             const std::vector<Token>& truth, uint32_t wrong_at) {
        trace.clear();
        bool layout = in[0] >= 0;
        for (uint32_t i = 1u; i < plan.block_size; ++i) layout = layout && in[i] == kMask;
        for (uint32_t s = 0u; s < plan.stages; ++s) trace.push_back("stage" + std::to_string(s) + (plan.hop_after_attention[s] ? "+hop" : ""));
        std::vector<Token> y(truth.begin(), truth.begin() + plan.gamma);
        if (wrong_at < plan.gamma) y[wrong_at] = (y[wrong_at] + 1) % kVocab;
        if (!layout) y.assign(plan.gamma, -1);
        return y;
    }
};

struct ChainRun {
    std::vector<Token> prompt, truth;  // truth: the target's own tokens after the anchor, gamma + 1 of them
    Token              anchor = -1;
};

ChainRun chain_run(uint32_t prompt_len, uint32_t gamma) {
    ChainRun r;
    for (uint32_t i = 0u; i < prompt_len; ++i) r.prompt.push_back(Token((i * 37u + 11u) % kVocab));
    r.anchor = target_next(r.prompt);
    std::vector<Token> ctx = r.prompt;
    ctx.push_back(r.anchor);
    for (uint32_t j = 0u; j <= gamma; ++j) {
        r.truth.push_back(target_next(ctx));
        ctx.push_back(r.truth.back());
    }
    return r;
}

std::vector<Token> committed(const ChainRun& r, uint32_t accepted) {
    std::vector<Token> t = r.prompt;
    t.push_back(r.anchor);
    t.insert(t.end(), r.truth.begin(), r.truth.begin() + accepted);
    return t;
}

void check_depth(uint32_t prompt_len, uint32_t bucket, uint32_t depth) {
    sc::DSpine2Config cfg = sc::DSpine2Config::from("1", "x");
    const auto        plan = sc::plan_stages(cfg, 1u, bucket);
    CHECK(plan.ok);
    cfg.gamma       = plan.gamma;
    cfg.verify_rows = plan.verify_rows;
    const ChainRun r = chain_run(prompt_len, plan.gamma);
    MockDrafter    drafter;
    const auto     y = drafter.draft(plan, sv::block_inputs(r.anchor, kMask, plan.block_size), r.truth, depth);
    CHECK((drafter.trace == std::vector<std::string>{"stage0", "stage1+hop", "stage2+hop"}));

    HostState      live = replay(r.prompt);
    HostPort       port{live};
    const auto     opts = sv::chain_options(int32_t(prompt_len), kBlock, kRatio, -1);
    const auto     o    = sv::verify_sidecar_chain(cfg, {r.anchor, y, kVocab}, opts, live, port);
    const uint32_t want = std::min(depth, plan.gamma);
    CHECK(o.status == dc::Status::committed && o.accepted == want && o.kv_rows == want + 1u);
    CHECK(o.emitted_count == want + 1u && o.next_anchor == r.truth[want] && !o.stopped);
    for (uint32_t j = 0u; j < want; ++j) CHECK(o.emitted[j] == r.truth[j]);
    CHECK(o.emitted[want] == r.truth[want]);
    CHECK(live == replay(committed(r, want)));                         // bit exact: rows, groups, blocks, partial, RNG
    CHECK(live.tokens.size() == prompt_len + want + 1u);              // the rejected suffix left no row behind
    CHECK(port.appends == int(plan.gamma + 1u) && port.readies == 1); // every chain row was one private serial step
}

void test_chain_depths() {
    for (const uint32_t prompt : {13u, 16u, 7u, 1u}) {   // 13 and 7 cross group and block borders mid chain
        for (uint32_t d = 0u; d <= 8u; ++d) check_depth(prompt, 9u, d);
    }
    for (uint32_t d = 0u; d <= 7u; ++d) check_depth(13u, 8u, d);  // b=8: gamma 7
    for (const uint32_t b : {10u, 12u}) check_depth(13u, b, 8u);  // inert rows change nothing in the chain
}

void test_chain_faults() {
    const sc::DSpine2Config cfg = sc::DSpine2Config::from("1", "x");
    const ChainRun          r   = chain_run(13u, 8u);
    const auto              opts = sv::chain_options(13, kBlock, kRatio, -1);
    std::vector<Token>      y(r.truth.begin(), r.truth.begin() + 8);

    for (const int fail_at : {0, 4, 8}) {                    // a fork that fails aborts and leaves live untouched
        HostState live = replay(r.prompt), before = live;
        HostPort  port{live};
        port.fail_fork_at = fail_at;
        CHECK(sv::verify_sidecar_chain(cfg, {r.anchor, y, kVocab}, opts, live, port).status == dc::Status::aborted && live == before);
    }
    HostState live = replay(r.prompt), before = live;
    HostPort  veto{live};
    veto.vote = false;                                       // a rank votes no: nothing is published
    CHECK(sv::verify_sidecar_chain(cfg, {r.anchor, y, kVocab}, opts, live, veto).status == dc::Status::aborted && live == before);

    std::vector<Token> cut = y;
    cut[3] = -5;                                             // an invalid draft shortens the prefix to y0 .. y2
    HostPort   p2{live};
    const auto o = sv::verify_sidecar_chain(cfg, {r.anchor, cut, kVocab}, opts, live, p2);
    CHECK(o.status == dc::Status::committed && o.accepted == 3u && o.next_anchor == r.truth[3] && p2.appends == 4);
    CHECK(live == replay(committed(r, 3u)));

    HostState  off_live = replay(r.prompt), off_before = off_live;
    HostPort   p3{off_live};
    const auto off = sv::verify_sidecar_chain(sc::DSpine2Config{}, {r.anchor, y, kVocab}, opts, off_live, p3);
    CHECK(off.status == dc::Status::disabled && off_live == off_before && p3.forks == 0 && p3.appends == 0);

    const std::array<Token, 6> arms{r.anchor, 1, 2, 3, 4, 5};
    const auto                 branched = dc::Tree::make(dc::Shape::split_3_2, arms);
    HostState                  b_live   = replay(r.prompt);
    HostPort                   p4{b_live};
    CHECK(branched && sv::verify_chain(*branched, opts, b_live, p4).status == dc::Status::invalid && p4.forks == 0);
    CHECK(sv::verify_sidecar_chain(cfg, {r.anchor, std::vector<Token>(9u, 1), kVocab}, opts, b_live, p4).status == dc::Status::invalid);
    CHECK(sv::verify_sidecar_chain(cfg, {kVocab, y, kVocab}, opts, b_live, p4).status == dc::Status::invalid);
}

void test_chain_eos() {
    const sc::DSpine2Config cfg = sc::DSpine2Config::from("1", "x");
    const ChainRun          r   = chain_run(13u, 8u);
    uint32_t                at  = 1u;                        // the first draft whose token is new in the chain
    while (at < 8u && (r.truth[at] == r.anchor || std::find(r.truth.begin(), r.truth.begin() + at, r.truth[at]) != r.truth.begin() + at)) ++at;
    CHECK(at < 8u);
    const Token        eos = r.truth[at];
    std::vector<Token> y(r.truth.begin(), r.truth.begin() + 8);
    HostState          live = replay(r.prompt);
    HostPort           port{live};
    const auto         o = sv::verify_sidecar_chain(cfg, {r.anchor, y, kVocab}, sv::chain_options(13, kBlock, kRatio, eos), live, port);
    CHECK(o.status == dc::Status::committed && o.stopped && o.accepted == at + 1u && o.next_anchor == -1);
    CHECK(o.emitted_count == at + 1u && o.emitted[at] == eos && live == replay(committed(r, at + 1u)));
}

void test_chain_shape() {
    const auto t = sv::build_chain(5, std::vector<Token>{6, 7, 8, 9, 10, 11, 12, 13}, 8u, kVocab);
    CHECK(t && t->size() == 9u && !t->branched());
    for (unsigned i = 0u; t && i < 9u; ++i) {
        CHECK((*t)[i].parent == int(i) - 1 && t->depth(i) == i && t->mask(i) == uint16_t((1u << (i + 1u)) - 1u));
    }
    const auto in = sv::block_inputs(42, kMask, 8u);
    CHECK(in[0] == 42 && in[7] == kMask && in[8] == -1);
    CHECK(!sv::build_chain(-1, {}, 8u, kVocab) && !sv::build_chain(5, {}, 16u, kVocab));
    CHECK(sv::build_chain(5, {}, 8u, kVocab)->size() == 1u);  // depth 0 ask: the anchor alone, the target's bonus follows
    const auto o = sv::chain_options(3, 128u, 4u, 1);
    CHECK(!o.allow_branches && o.start == 3 && o.block_size == 128u && o.compress_ratio == 4u && o.eos == 1);
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path scratch = fs::absolute(argc > 1 ? fs::path(argv[1]) : fs::path("w38_dspine2_scratch")) / "w38_sidecar_cases";
    std::error_code ec;
    fs::remove_all(scratch, ec);
    fs::create_directories(scratch);
    test_checksums();
    test_json();
    test_off_by_default(scratch);
    test_sidecar_load(scratch);
    test_damage(scratch);
    test_toc_overlap();
    test_expanded_refused(scratch);
    test_hbm_ledger();
    test_stage_plan();
    test_chain_shape();
    test_chain_depths();
    test_chain_faults();
    test_chain_eos();
    fs::remove_all(scratch, ec);
    std::printf("test_w38_dspine2_runtime: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
