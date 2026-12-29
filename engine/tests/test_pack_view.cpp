// CTest test_pack_view: a 4 card pack read by 8 cards through the pack view (banz/load/pack_view.hpp). The test
// writes a small 4 card pack (rep, axis 0 and axis 1 shards in BF16, F8, E8M0 and F32, per expert tensors in the
// layers and in mtp), uploads every 8 card rank to the CPU stand-in and puts the 8 card tensors together again:
// each must equal the 4 card tensor byte for byte, every expert lands once on card e % 8, and nothing else is loaded.
// Also: off without the switch and at equal worlds, refusals, a damaged whole tensor caught by its CRC32, and the
// plan without upload (view_tensors) equal to the upload's.
// With a pack folder as argument it repeats the byte check on real tensors (one layer's attention and expert scales,
// attn.wo_b read row by row), the expert split of that layer and the drafter's tensor check at 8 cards.
// Use: test_pack_view [PACK_DIR]
#include "banz/bnzw_loader.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/load/dsv41_upload.hpp"
#include "banz/load/pack_view.hpp"
#include "banz/load/weight_upload.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

namespace bw = banz::weights;
namespace fs = std::filesystem;
using Shape  = std::vector<int64_t>;
using Bytes  = std::vector<uint8_t>;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

// One tensor of the test pack: its 4 card global shape, dtype, element bytes, mode and axis.
struct Spec {
    std::string name, dtype;
    Shape       global;
    uint64_t    esize = 1u;
    std::string mode  = "rep";
    int32_t     axis  = -1;
};

uint64_t numel(const Shape& s) {
    uint64_t n = 1u;
    for (int64_t d : s) n *= uint64_t(d);
    return n;
}

std::vector<Spec> pack_specs() {
    std::vector<Spec> s = {
        {"embed.weight", "BF16", {16, 8}, 2u},
        {"layers.0.attn.attn_sink", "F32", {16}, 4u, "shard", 0},
        {"layers.0.attn.wq_b.weight", "F8_E4M3", {32, 24}, 1u, "shard", 0},
        {"layers.0.attn.wq_b.scale", "F8_E8M0", {8, 3}, 1u, "shard", 0},
        {"layers.0.attn.wo_b.weight", "F8_E4M3", {12, 32}, 1u, "shard", 1},
        {"layers.0.attn.wo_b.scale", "F8_E8M0", {3, 16}, 1u, "shard", 1},
        {"layers.0.attn.wo_a.weight", "BF16", {16, 8}, 2u, "shard", 0},
        {"layers.0.ffn.shared_experts.w1.weight", "F8_E4M3", {16, 8}, 1u, "shard", 0},
        {"layers.0.ffn.shared_experts.w2.weight", "F8_E4M3", {8, 16}, 1u, "shard", 1},
        {"head.weight", "BF16", {24, 8}, 2u, "shard", 0},
    };
    for (const char* pre : {"layers.0.ffn.experts.", "mtp.0.ffn.experts."}) {
        for (int e = 0; e < 16; ++e) {
            s.push_back({pre + std::to_string(e) + ".w1.weight", "I8", {8, 8}, 1u, "ep", 0});  // MXFP4 [inter, hidden / 2]
            s.push_back({pre + std::to_string(e) + ".w1.scale", "F8_E8M0", {8, 1}, 1u, "ep", 0});
        }
    }
    return s;
}

std::optional<int> expert_of(const std::string& n) {
    const size_t p = n.find(".experts.");
    if (p == std::string::npos) return std::nullopt;
    return std::atoi(n.c_str() + p + 9);
}

// The 4 card slice `rank` of a tensor whose global bytes are `g`.
Bytes slice4(const Spec& s, const Bytes& g, uint32_t rank, Shape& shape) {
    shape = s.global;
    if (s.mode != "shard") return g;
    shape[size_t(s.axis)] /= 4;
    uint64_t outer = 1u, inner = s.esize;
    for (int i = 0; i < s.axis; ++i) outer *= uint64_t(s.global[size_t(i)]);
    for (size_t i = size_t(s.axis) + 1u; i < s.global.size(); ++i) inner *= uint64_t(s.global[i]);
    const uint64_t part = uint64_t(shape[size_t(s.axis)]) * inner, full = part * 4u;
    Bytes out;
    for (uint64_t o = 0; o < outer; ++o) {
        const auto* src = g.data() + o * full + rank * part;
        out.insert(out.end(), src, src + part);
    }
    return out;
}

std::string shape_json(const Shape& s) {
    std::string j = "[";
    for (size_t i = 0; i < s.size(); ++i) j += (i ? "," : "") + std::to_string(s[i]);
    return j + "]";
}

struct RankTensor {
    Spec  spec;
    Shape shape;
    Bytes bytes;
};

// Writes rank `rank` of the 4 card pack (v1 header, JSON TOC, 256 B aligned data).
void write_rank(const fs::path& dir, uint32_t rank, const std::vector<RankTensor>& ts) {
    std::string toc = "{\"format\":\"bnzw\",\"ep\":true,\"tensors\":[";
    Bytes       data;
    for (size_t i = 0; i < ts.size(); ++i) {
        const RankTensor& t = ts[i];
        const uint32_t crc  = ge::bnzw_crc32_update(0u, t.bytes.data(), t.bytes.size());
        char           c[16];
        std::snprintf(c, sizeof(c), "0x%08x", crc);
        toc += std::string(i ? "," : "") + "{\"name\":\"" + t.spec.name + "\",\"dtype\":\"" + t.spec.dtype +
               "\",\"shape\":" + shape_json(t.shape) + ",\"global_shape\":" + shape_json(t.spec.global) +
               ",\"offset\":" + std::to_string(data.size()) + ",\"nbytes\":" + std::to_string(t.bytes.size()) +
               ",\"shard_mode\":\"" + t.spec.mode + "\",\"shard_axis\":" + std::to_string(t.spec.axis) +
               ",\"shard_index\":" + std::to_string(rank) + ",\"crc32\":\"" + c + "\"}";
        data.insert(data.end(), t.bytes.begin(), t.bytes.end());
        data.resize((data.size() + 255u) & ~size_t(255u), 0u);
    }
    toc += "]}";
    ge::BnzwHeader h{};
    std::memcpy(h.magic, "BNZW0001", 8);
    h.version      = 1u;
    h.rank         = rank;
    h.world_size   = 4u;
    h.align_bytes  = 256u;
    h.tensor_count = static_cast<uint32_t>(ts.size());
    h.toc_offset   = sizeof(h);
    h.toc_len      = toc.size();
    h.data_offset  = (sizeof(h) + toc.size() + 255u) & ~uint64_t(255u);
    h.data_bytes   = data.size();
    std::ofstream f(dir / ("rank" + std::to_string(rank) + ".bnzw"), std::ios::binary);
    f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    f.write(toc.data(), std::streamsize(toc.size()));
    f.write(std::string(h.data_offset - sizeof(h) - toc.size(), '\0').data(), std::streamsize(h.data_offset - sizeof(h) - toc.size()));
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
}

// The test pack: global bytes of every tensor by name, and the 4 rank files plus manifest.json.
std::map<std::string, Bytes> write_pack(const fs::path& dir) {
    fs::create_directories(dir);
    std::mt19937                 rng(1214u);
    std::map<std::string, Bytes> global;
    std::vector<RankTensor>      ranks[4];
    for (const Spec& s : pack_specs()) {
        Bytes g(numel(s.global) * s.esize);
        for (auto& b : g) b = uint8_t(rng());
        global[s.name] = g;
        for (uint32_t r = 0; r < 4u; ++r) {
            const auto e = expert_of(s.name);
            if (s.mode == "ep" && uint32_t(*e) % 4u != r) continue;
            RankTensor t{s, {}, {}};
            t.bytes = slice4(s, g, r, t.shape);
            ranks[r].push_back(t);
        }
    }
    std::string man = "{\"format\":\"bnzw\",\"world_size\":4,\"ep\":true,\"ranks\":[";
    for (uint32_t r = 0; r < 4u; ++r) {
        write_rank(dir, r, ranks[r]);
        man += std::string(r ? "," : "") + "{\"rank\":" + std::to_string(r) + ",\"file\":\"rank" + std::to_string(r) + ".bnzw\"}";
    }
    std::ofstream(dir / "manifest.json") << man << "]}";
    return global;
}

bw::PlanRequest request(const std::string& pack, uint32_t world, uint32_t rank, std::vector<std::string> prefixes = {}) {
    bw::PlanRequest req;
    req.pack                      = pack;
    req.only_prefixes             = std::move(prefixes);
    req.sharding.world_size       = world;
    req.sharding.rank             = rank;
    req.sharding.ep_mode          = "ep_local_experts";
    req.budget.capacity_bytes     = 1ull << 34;
    return req;
}

// Uploads card `rank` of `world` through the view to the CPU stand-in; tensor name -> (shape, bytes).
bool load_card(const bw::PlanRequest& req, std::map<std::string, std::pair<Shape, Bytes>>& out, std::string& err) {
    bw::ViewPlan v;
    if (!bw::plan_view_upload(req, v, &err)) return false;
    bw::SimulatedHbm hbm(0x10000000u, v.plan.weights_bytes + (1u << 20), 1u << 16, 2u);
    bw::UploadReport rep;
    if (!bw::upload_rank(v.plan, hbm.ops(), true, rep, &err, bw::view_fill(v))) return false;
    for (const bw::TensorPlacement& t : v.plan.tensors) {
        const uint8_t* p = hbm.at(rep.region_va + t.hbm_offset, t.bytes);
        if (p == nullptr) return (err = "no device bytes for " + t.name, false);
        out[t.name] = {t.shape, Bytes(p, p + t.bytes)};
    }
    return true;
}

// upload_pack takes the view for 8 cards and the file as stored for 4: the bytes of the plan each way gives.
void check_upload_pack(const fs::path& dir) {
    for (const uint32_t world : {8u, 4u}) {
        const bw::PlanRequest req = request(dir.string(), world, world - 1u);
        const std::string     how = std::to_string(world) + " cards: ";
        std::string           err;
        bw::ViewPlan          v;
        const bool planned = world == 8u ? bw::plan_view_upload(req, v, &err) : bw::plan_rank_upload(req, v.plan, &err);
        if (!planned) return check(false, how + err);
        const uint64_t   room = v.plan.weights_bytes + (1u << 20);
        bw::SimulatedHbm a(0x10000000u, room, 1u << 16, 2u), b(0x10000000u, room, 1u << 16, 2u);
        bw::UploadReport ra, rb;
        check(bw::upload_rank(v.plan, a.ops(), false, ra, &err, world == 8u ? bw::view_fill(v) : bw::SpanFill{}), how + err);
        check(bw::upload_pack(req, b.ops(), rb, &err), how + err);
        bool same = !v.plan.tensors.empty() && ra.bytes_copied == rb.bytes_copied && ra.weights.by_name.size() == rb.weights.by_name.size();
        for (const bw::TensorPlacement& t : v.plan.tensors) {
            const uint8_t *pa = a.at(ra.region_va + t.hbm_offset, t.bytes), *pb = b.at(rb.region_va + t.hbm_offset, t.bytes);
            same = same && pa != nullptr && pb != nullptr && std::equal(pa, pa + t.bytes, pb);
        }
        check(same, how + "one call uploads what its plan does");
    }
}

// The 8 card parts of one tensor put together along `axis` (parts of 2 cards 2j and 2j + 1 per 4 card slice j).
Bytes join(const std::vector<const Bytes*>& parts, const Shape& part_shape, int32_t axis, uint64_t esize) {
    uint64_t outer = 1u, inner = esize;
    for (int i = 0; i < axis; ++i) outer *= uint64_t(part_shape[size_t(i)]);
    for (size_t i = size_t(axis) + 1u; i < part_shape.size(); ++i) inner *= uint64_t(part_shape[i]);
    const uint64_t row = uint64_t(part_shape[size_t(axis)]) * inner;
    Bytes          out;
    for (uint64_t o = 0; o < outer; ++o) {
        for (const Bytes* p : parts) out.insert(out.end(), p->begin() + o * row, p->begin() + (o + 1u) * row);
    }
    return out;
}

void check_reassembly(const fs::path& dir, const std::map<std::string, Bytes>& global) {
    std::map<std::string, std::pair<Shape, Bytes>> cards[8];
    for (uint32_t r = 0; r < 8u; ++r) {
        std::string err;
        const bool  ok = load_card(request(dir.string(), 8u, r), cards[r], err);
        check(ok, "card " + std::to_string(r) + " of 8 loads: " + err);
    }
    size_t loaded = 0u;
    for (const auto& c : cards) loaded += c.size();
    size_t want = 0u;
    for (const Spec& s : pack_specs()) {
        const auto e = expert_of(s.name);
        if (s.mode == "ep") {
            ++want;
            for (uint32_t r = 0; r < 8u; ++r) {
                const auto it = cards[r].find(s.name);
                check((it != cards[r].end()) == (uint32_t(*e) % 8u == r), s.name + " on card e % 8 only");
                if (it != cards[r].end()) check(it->second.second == global.at(s.name), s.name + " bytes whole");
            }
            continue;
        }
        want += 8u;
        std::vector<const Bytes*> parts;
        Shape                     shape;
        bool                      all = true;
        for (const auto& c : cards) {
            const auto it = c.find(s.name);
            all = all && it != c.end();
            if (it != c.end()) parts.push_back(&it->second.second), shape = it->second.first;
        }
        check(all, s.name + " on all 8 cards");
        if (!all) continue;
        if (s.mode == "rep") {
            for (const Bytes* p : parts) check(*p == global.at(s.name), s.name + " rep copy equal");
            continue;
        }
        Shape want_shape = s.global;
        want_shape[size_t(s.axis)] /= 8;
        check(shape == want_shape, s.name + " part shape is 1/8 of the axis");
        check(join(parts, shape, s.axis, s.esize) == global.at(s.name), s.name + " 8 parts put together equal the tensor");
        for (uint32_t j = 0; j < 4u; ++j) {
            Shape s4;
            const Bytes four = slice4(s, global.at(s.name), j, s4);
            check(join({parts[2u * j], parts[2u * j + 1u]}, shape, s.axis, s.esize) == four,
                  s.name + " cards " + std::to_string(2u * j) + "+" + std::to_string(2u * j + 1u) + " equal 4 card slice " +
                      std::to_string(j));
        }
    }
    check(loaded == want, "nothing else loaded: " + std::to_string(loaded) + " of " + std::to_string(want));
}

void check_prefixes_and_off(const fs::path& dir, const std::map<std::string, Bytes>& global) {
    std::map<std::string, std::pair<Shape, Bytes>> c;
    std::string                                    err;
    check(load_card(request(dir.string(), 8u, 5u, {"layers.0.ffn.shared_experts."}), c, err) && c.size() == 2u,
          "a piece request loads the shared expert parts only: " + err);
    bw::PackManifest man;
    check(bw::read_pack_manifest(dir.string(), man, &err), "manifest reads: " + err);
    check(bw::pack_view_applies(man, 8u) && !bw::pack_view_applies(man, 4u) && !bw::pack_view_applies(man, 6u) &&
              !bw::pack_view_applies(man, 2u),
          "the view applies at 8 cards only (not 4, 6 or 2)");
    ::unsetenv("BANZ_CORE_PACK_VIEW");
    check(!bw::pack_view_applies(man, 8u), "switch off: the view never applies");
    bw::ViewPlan v;
    check(!bw::plan_view_upload(request(dir.string(), 8u, 0u), v, &err), "switch off: plan refused");
    ::setenv("BANZ_CORE_PACK_VIEW", "1", 1);
    check(!bw::plan_view_upload(request(dir.string(), 4u, 0u), v, &err) && err.find("TP4") != std::string::npos,
          "equal worlds refused, named: " + err);
    check(!bw::plan_view_upload(request(dir.string(), 16u, 0u), v, &err), "16 cards refused (shards do not divide): " + err);
    (void)global;
}

// The hook in read_moe_pack_layout: a 4 card pack is read at 8 cards (EP, 2 experts a card) only with the switch.
void check_layout_hook(const fs::path& dir) {
    const banz::dsv41::MoeModelDims m{8, 16, 8, 16};
    banz::dsv41::MoePackLayout      out;
    std::string                     err;
    for (int32_t r = -1; r < 8; ++r) {
        check(banz::dsv41::read_moe_pack_layout(dir.string(), m, out, &err, r) && !out.tp_sharded_moe &&
                  out.moe_local_experts == 2,
              "layout at 8 cards, rank " + std::to_string(r) + ": " + err);
    }
    ::unsetenv("BANZ_CORE_PACK_VIEW");
    check(!banz::dsv41::read_moe_pack_layout(dir.string(), m, out, &err, 5) && err.find("packed for TP4") != std::string::npos,
          "switch off: the layout at 8 cards refuses as before: " + err);
    ::setenv("BANZ_CORE_PACK_VIEW", "1", 1);
}

void check_damage(const fs::path& dir) {
    // The embedding is the first tensor of rank 0: flip its first data byte; card 1 reads file 0 for it.
    ge::BnzwLoader L;
    std::string    err;
    const fs::path f = dir / "rank0.bnzw";
    check(L.open(f.string(), false, &err), "rank0 opens");
    const uint64_t at = L.header().data_offset;
    L.close();
    std::fstream io(f, std::ios::binary | std::ios::in | std::ios::out);
    io.seekg(std::streamoff(at));
    const char b = char(io.get() ^ 0x5a);
    io.seekp(std::streamoff(at));
    io.put(b);
    io.close();
    std::map<std::string, std::pair<Shape, Bytes>> c;
    check(!load_card(request(dir.string(), 8u, 1u), c, err) && err.find("embed.weight") != std::string::npos,
          "a damaged whole tensor is caught by its CRC32: " + err);
}

// view_tensors: the same tensors and shapes as the upload plan, only the asked prefixes, for a check before any card.
void check_view_tensors(const fs::path& dir) {
    for (uint32_t r = 0; r < 8u; ++r) {
        bw::ViewPlan a, b;
        std::string  err;
        const bool   ok = bw::view_tensors(request(dir.string(), 8u, r, {"mtp."}), a, &err) &&
                        bw::plan_view_upload(request(dir.string(), 8u, r, {"mtp."}), b, &err);
        check(ok && !a.plan.tensors.empty(), "view tensors of card " + std::to_string(r) + ": " + err);
        bool same = ok && a.plan.tensors.size() == b.plan.tensors.size();
        for (size_t i = 0; same && i < a.plan.tensors.size(); ++i) {
            const bw::TensorPlacement &x = a.plan.tensors[i], &y = b.plan.tensors[i];
            same = x.name == y.name && x.shape == y.shape && x.dtype == y.dtype && x.name.rfind("mtp.", 0) == 0;
        }
        check(same, "view tensors equal the upload plan's, mtp only, card " + std::to_string(r));
    }
}

// Real pack: the drafter's check before any card (validate_mtp_pack) reads the shapes through the view at 8 cards,
// refuses at 8 without the switch, and at 4 cards counts as before.
void check_real_mtp(const std::string& pack) {
    size_t      at8 = 0u, at4 = 0u, off = 0u;
    std::string err;
    const bool  ok8 = banz::dsv41::validate_mtp_pack(pack, 8u, at8, &err);
    check(ok8, "real drafter tensors at 8 cards through the view: " + err);
    const bool ok4 = banz::dsv41::validate_mtp_pack(pack, 4u, at4, &err);
    check(ok4 && at4 > 0u, "real drafter tensors at 4 cards: " + err);
    check(at8 > at4, "8 cards match more tensors in all (" + std::to_string(at8) + " against " + std::to_string(at4) + ")");
    ::unsetenv("BANZ_CORE_PACK_VIEW");
    const bool off8 = banz::dsv41::validate_mtp_pack(pack, 8u, off, &err);
    check(!off8 && err.find("mismatched") != std::string::npos, "switch off: 8 cards refuse as before: " + err);
    ::setenv("BANZ_CORE_PACK_VIEW", "1", 1);
}

// Real pack: layer 3's attention parts and expert scales on 8 cards against the 4 card files.
void check_real(const std::string& pack) {
    const std::string L  = "layers.3.";
    const std::vector<std::string> pre = {L + "attn.wo_b.", L + "attn.wq_b.scale", L + "attn.attn_sink"};
    std::map<std::string, std::pair<Shape, Bytes>> cards[8];
    std::set<int>                                   experts;
    for (uint32_t r = 0; r < 8u; ++r) {
        std::string err;
        const bool  ok = load_card(request(pack, 8u, r, pre), cards[r], err);
        check(ok, "real card " + std::to_string(r) + ": " + err);
        bw::ViewPlan v;
        const bool   planned = bw::plan_view_upload(request(pack, 8u, r, {L + "ffn.experts."}), v, &err);
        check(planned, "real expert plan: " + err);
        size_t n = 0u;
        for (const auto& t : v.plan.tensors) {
            if (t.name.size() > 10u && t.name.compare(t.name.size() - 10u, 10u, ".w1.weight") == 0) {
                ++n;
                const int e = *expert_of(t.name);
                check(uint32_t(e) % 8u == r && experts.insert(e).second, t.name + " once, on card e % 8");
            }
        }
        check(n == 48u, "real: 48 experts a card, got " + std::to_string(n));
    }
    check(experts.size() == 384u, "real: all 384 experts of the layer placed");
    for (uint32_t j = 0; j < 4u; ++j) {
        ge::BnzwLoader f;
        std::string    err;
        check(f.open(pack + "/rank" + std::to_string(j) + ".bnzw", false, &err), "real rank file opens: " + err);
        for (const auto& [name, part] : cards[2u * j]) {
            const ge::BnzwTensorEntry* e = f.find_entry(name);
            check(e != nullptr, "real " + name + " in rank file " + std::to_string(j));
            if (e == nullptr) continue;
            Bytes         four(e->nbytes);
            std::ifstream in(pack + "/rank" + std::to_string(j) + ".bnzw", std::ios::binary);
            in.seekg(std::streamoff(f.header().data_offset + e->offset));
            check(bool(in.read(reinterpret_cast<char*>(four.data()), std::streamsize(four.size()))), "read " + name);
            const uint64_t es = e->nbytes / numel(e->shape);
            const Bytes    j2 = join({&part.second, &cards[2u * j + 1u].at(name).second}, part.first, e->shard_axis, es);
            check(j2 == four, "real " + name + ": cards " + std::to_string(2u * j) + "+" + std::to_string(2u * j + 1u) +
                                  " equal rank file " + std::to_string(j));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    ::setenv("BANZ_CORE_PACK_VIEW", "1", 1);
    const fs::path dir = fs::temp_directory_path() / ("test_pack_view_" + std::to_string(::getpid()));
    const auto     global = write_pack(dir);
    check_reassembly(dir, global);
    check_prefixes_and_off(dir, global);
    check_layout_hook(dir);
    check_view_tensors(dir);
    check_upload_pack(dir);
    check_damage(dir);
    fs::remove_all(dir);
    if (argc > 1) check_real(argv[1]);
    if (argc > 1) check_real_mtp(argv[1]);
    std::printf("test_pack_view: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
