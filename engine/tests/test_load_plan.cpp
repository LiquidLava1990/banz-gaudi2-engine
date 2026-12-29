// Card image plan on synthetic packs: regions, block addresses, the bytes and CRC32 of every made block against an
// independent computation, refusals before any copy (layout, card memory, host memory, a pack cut for another layout, a
// missing tensor), expert order, and the stored pieces of other ranks' files.
// Use: test_load_plan <scratch folder>
#include "banz/load/image_blocks.hpp"
#include "banz/load/plan_card.hpp"
#include "banz/load/rules_set.hpp"
#include "mini_pack.hpp"
#include "pack_writer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace banz::testing;
using namespace minipack;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

uint32_t crc_of(const std::vector<uint8_t>& v) { return ge::bnzw_crc32_update(0u, v.data(), v.size()); }

std::vector<uint8_t> made(const bl::PackFiles& f, const bl::Block& b) {
    std::vector<uint8_t> out(b.bytes);
    std::string          err;
    if (!bl::produce_block(f, b, out.data(), &err)) std::printf("[FAIL] produce %s: %s\n", b.name.c_str(), err.c_str());
    return out;
}

// ----------------------------------------------------------------------------------- expected bytes, by hand

std::vector<uint8_t> want_interleave(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t rows) {
    std::vector<uint8_t> out;
    for (size_t r = 0; r < rows; ++r) {
        out.insert(out.end(), a.begin() + r * (a.size() / rows), a.begin() + (r + 1) * (a.size() / rows));
        out.insert(out.end(), b.begin() + r * (b.size() / rows), b.begin() + (r + 1) * (b.size() / rows));
    }
    return out;
}

std::vector<uint8_t> want_transpose16(const std::vector<uint8_t>& in, size_t rows, size_t cols) {
    std::vector<uint8_t> out(in.size());
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) std::memcpy(&out[(c * rows + r) * 2], &in[(r * cols + c) * 2], 2);
    }
    return out;
}

std::vector<uint8_t> want_split(const std::vector<uint8_t>& in, size_t rows, size_t parts) {
    const size_t         row = in.size() / rows, w = row / parts;
    std::vector<uint8_t> out;
    for (size_t p = 0; p < parts; ++p) {
        for (size_t r = 0; r < rows; ++r) out.insert(out.end(), in.begin() + r * row + p * w, in.begin() + r * row + (p + 1) * w);
    }
    return out;
}

std::vector<uint8_t> want_widen(const std::vector<uint8_t>& in) {
    std::vector<uint8_t> out(in.size() * 2u, 0u);
    for (size_t i = 0; i < in.size() / 2u; ++i) std::memcpy(&out[i * 4u + 2u], &in[i * 2u], 2);
    return out;
}

// ----------------------------------------------------------------------------------- the tests

void test_regions_and_addresses(const Fixture& f) {
    bl::ImagePlan p;
    std::string   err;
    const bool    ok = bl::plan_card_image(mini_input(f.file), p, &err);
    check(ok, "the Qwen-like pack plans at TP1: " + err);
    if (!ok) return;
    const char* want[] = {"own", "prep", "experts", "expert_scales_c2", "pair_up_t", "pair_down_split", "pair_fp8", "head_fp8"};
    check(p.regions.size() == 8u, "eight regions, got " + std::to_string(p.regions.size()));
    for (size_t i = 0; i < 8u && i < p.regions.size(); ++i) check(p.regions[i].name == want[i], std::string("region ") + want[i]);
    check(bl::validate_image(p, &err), "the image validates: " + err);
    const uint64_t gu = kHidden * 2u * kInter, dn = kInter * kHidden, stride = kExperts * (gu + 16u + dn + 8u);
    check(p.host.staging_bytes == (8ull << 20) && p.host.working_bytes == gu, "host need: two 4 MiB staging buffers and a scratch of the biggest made block (" +
                                                                         std::to_string(p.host.working_bytes) + " bytes)");
    const bl::Block* b = find_block(p, "L1.E2.gate_up");
    check(b != nullptr && b->offset == stride + 2u * gu && b->bytes == gu, "layer 1 expert 2 gate_up sits at layer base + 2 slots");
    b = find_block(p, "L1.E2.down");
    check(b != nullptr && b->offset == stride + kExperts * gu + kExperts * 16u + 2u * dn, "layer 1 expert 2 down offset");
    b = find_block(p, "L0.E3.down_scale");
    check(b != nullptr && b->bytes == 8u && b->offset == kExperts * (gu + 16u + dn) + 3u * 8u, "layer 0 expert 3 down scale slot");
    check(p.regions[2].bytes == (2u * stride + 4095u) / 4096u * 4096u, "the expert region is both layers, page rounded");
    check(find_block(p, "mtp.layers.0.w") == nullptr, "mtp tensors are not dense blocks");
}

void test_dense_skip(const Fixture& f) {
    bl::ImagePlan p;
    std::string   err;
    check(bl::plan_card_image(mini_input(f.file), p, &err), "plan: " + err);
    size_t own = 0u;
    for (const bl::Block& b : p.blocks) {
        if (b.region != 0u) continue;
        ++own;
        check(b.name.find(".mlp.experts.") == std::string::npos, "no expert tensor in the dense region: " + b.name);
    }
    check(own == 16u, "the dense region holds 16 tensors, got " + std::to_string(own));
}

void test_bytes_and_hashes(const Fixture& f) {
    bl::ImagePlan p;
    std::string   err;
    if (!bl::plan_card_image(mini_input(f.file), p, &err)) return check(false, "plan: " + err);
    bl::PackFiles files;
    check(files.open(p, &err), "pack files map: " + err);
    const std::string ep = kM + "layers.1.mlp.experts.2.";
    const bl::Block*  gu = find_block(p, "L1.E2.gate_up");
    check(gu && made(files, *gu) == want_interleave(f.pack.get(ep + "gate_proj.weight").data, f.pack.get(ep + "up_proj.weight").data, kHidden),
          "gate_up is the gate and up rows side by side");
    const bl::Block* gs = find_block(p, "L1.E2.gate_up_scale");
    check(gs && made(files, *gs) == want_interleave(f.pack.get(ep + "gate_proj.weight_scale_inv").data,
                                                     f.pack.get(ep + "up_proj.weight_scale_inv").data, 2u),
          "the gate and up scales are regrouped per 128 row block");
    const std::string hc = kM + "layers.1.mlp_hyper_connection.";
    const bl::Block*  up = find_block(p, hc + "input_mix_weight_up.weight", "pair_up_t");
    check(up && made(files, *up) == want_transpose16(f.pack.get(hc + "input_mix_weight_up.weight").data, 64u, 8u), "the up mixer is transposed");
    const bl::Block* dn = find_block(p, hc + "input_mix_weight_down.weight", "pair_down_split");
    check(dn && made(files, *dn) == want_split(f.pack.get(hc + "input_mix_weight_down.weight").data, 8u, 2u), "the down mixer is split in K");
    const bl::Block* lg = find_block(p, kM + "layers.0.linear_attn.A_log", "prep");
    check(lg && made(files, *lg) == want_widen(f.pack.get(kM + "layers.0.linear_attn.A_log").data), "BF16 vectors are widened to F32");
    const bl::Block* cv = find_block(p, kM + "layers.1.ple.conv1d.weight", "prep");
    check(cv && cv->op == bl::Op::Transpose16, "channel-first conv taps are transposed");
    cv = find_block(p, kM + "layers.0.linear_attn.conv1d.weight", "prep");
    check(cv && cv->op == bl::Op::Copy, "tap-first conv taps are copied");
}

void test_hash_image(const Fixture& f) {
    bl::ImagePlan p;
    std::string   err;
    if (!bl::plan_card_image(mini_input(f.file), p, &err)) return check(false, "plan: " + err);
    bl::PackFiles files;
    bl::ImageHashes h;
    check(files.open(p, &err) && bl::hash_image(p, files, 3u, h, &err), "hash_image: " + err);
    check(h.toc_mismatches == 0u, "every copied block agrees with its TOC CRC32");
    size_t unknown = 0u, copies_with_crc = 0u;
    for (size_t i = 0; i < p.blocks.size() && i < h.crc.size(); ++i) {
        const bl::Block& b = p.blocks[i];
        unknown += b.op == bl::Op::Computed ? 1u : 0u;
        if (b.op == bl::Op::Computed) continue;
        const std::vector<uint8_t> bytes = made(files, b);
        check(h.known[i] == 1u && h.crc[i] == crc_of(bytes), "CRC32 of " + b.name);
        copies_with_crc += (b.op == bl::Op::Copy && b.has_crc) ? 1u : 0u;
    }
    check(unknown == 12u, "the rope table, both FP8 tables of 5 mixer pairs and the FP8 head are computed, got " + std::to_string(unknown));
    check(copies_with_crc > 20u, "single-tensor copies carry their TOC CRC32 into the plan");
}


bool refused(const bl::PlanInput& in, const char* needle) {
    bl::ImagePlan p;
    std::string   err;
    const bool    no = !bl::plan_card_image(in, p, &err);
    if (!no || err.find(needle) == std::string::npos) std::printf("       wanted \"%s\", got \"%s\"\n", needle, err.c_str());
    return no && err.find(needle) != std::string::npos;
}

void test_refusals(const Fixture& f) {
    bl::PlanInput in = mini_input(f.file);
    in.layout        = {};
    bl::parse_layout("TP2", in.layout, nullptr);
    check(refused(in, "runs at world 1, not TP2"), "a layout the spec does not support is refused");
    in = mini_input(f.file);
    in.budget.capacity_bytes = 1u << 16;
    check(refused(in, "short by") && refused(in, "nothing was copied"), "an image the card cannot hold is refused before any copy");
    in = mini_input(f.file);
    in.spec.expert_inter = 256u;
    check(refused(in, "cut for another layout"), "a pack cut for another layout is refused");
    in = mini_input(f.file);
    in.rules.experts.up = "no.such.{L}.{E}";
    check(refused(in, "has no tensor no.such.0.0"), "a missing expert tensor is named");
    in = mini_input(f.file);
    in.rank = 1u;
    check(refused(in, "outside TP1"), "a rank outside the layout is refused");
    bl::Layout l;
    std::string err;
    check(!bl::parse_layout("TP9", l, &err) && !bl::parse_layout("EP1", l, &err) && !bl::parse_layout("X4", l, &err),
          "layouts outside TP1 to TP8 and EP2 to EP8 are refused");
    check(bl::parse_layout("ep8", l, &err) && l.world == 8u && l.experts == bl::ExpertSplit::Whole && l.name == "EP8", "ep8 parses as EP8");
    bl::ImagePlan p;
    check(bl::plan_card_image(mini_input(f.file), p, &err), "plan: " + err);
    check(!bl::check_host_budget(p, 1u << 10, &err) && err.find("host memory") != std::string::npos, "host memory short is named: " + err);
    check(bl::check_host_budget(p, 1ull << 30, &err), "host memory enough passes");
}

void test_expert_order(const Fixture& f) {
    bl::PlanInput in = mini_input(f.file);
    in.opts.expert_order = {3u, 2u, 1u, 0u};
    bl::ImagePlan p, q;
    std::string   err;
    check(bl::plan_card_image(in, p, &err) && bl::plan_card_image(mini_input(f.file), q, &err), "both orders plan: " + err);
    const bl::Block* a = find_block(p, "L0.E3.gate_up");
    const bl::Block* b = find_block(q, "L0.E3.gate_up");
    check(a && b && a->offset == 0u && b->offset == 3u * a->bytes, "the reordered expert is written first, in place");
    check(a && b && a->srcs[0].offset == b->srcs[0].offset, "its sources are the same pack ranges");
    check(bl::image_bytes(p) == bl::image_bytes(q), "the image is the same size in either order");
    in.opts.expert_order = {0u, 0u, 1u, 2u};
    check(refused(in, "not a permutation"), "an expert order that repeats an expert is refused");
}

// ----------------------------------------------------------------------------------- stored pieces of other ranks

PackTensor shard_tensor(const std::string& name, std::vector<int64_t> shape, size_t bytes, uint32_t seed, uint32_t rank) {
    PackTensor t = tensor(name, "BF16", shape, bytes, seed);
    t.mode       = "shard";
    t.axis       = 0;
    t.global     = {shape[0] * 2, shape[1]};
    t.index      = static_cast<int>(rank);
    return t;
}

std::vector<PackTensor> rank_tensors(uint32_t rank) {
    const uint32_t s = 100u + rank * 10u;
    return {tensor("embed.weight", "BF16", {4, 4}, 32u, s),
            tensor("norm.weight", "F32", {4}, 16u, s + 1u),
            shard_tensor("head.weight", {8, 4}, 64u, s + 2u, rank),
            tensor("layers.0.attn.wq_a.weight", "BF16", {4, 4}, 32u, s + 3u),
            shard_tensor("layers.0.ffn.shared_experts.w1.weight", {4, 4}, 32u, s + 4u, rank),
            tensor("layers.1.attn.wq_a.weight", "BF16", {4, 4}, 32u, s + 5u)};
}

void write_manifest2(const std::string& dir, const std::vector<PackInfo>& infos) {
    std::string j = "{\"format\":\"bnzw\",\"world_size\":2,\"ep\":false,\"model_id\":\"pieces\",\"ranks\":[";
    for (size_t r = 0; r < infos.size(); ++r) {
        j += std::string(r ? "," : "") + "{\"rank\":" + std::to_string(r) + ",\"file\":\"rank" + std::to_string(r) +
             ".bnzw\",\"file_bytes\":" + std::to_string(infos[r].file_bytes) + ",\"toc_crc32\":\"" + hex32(infos[r].toc_crc) +
             "\",\"data_bytes\":" + std::to_string(infos[r].data_bytes) + ",\"tensor_count\":" + std::to_string(infos[r].count) + "}";
    }
    std::ofstream(dir + "/manifest.json") << j << "]}\n";
}

bl::PlanInput pieces_input(const std::string& dir, uint32_t rank) {
    bl::PlanInput in;
    in.pack            = dir;
    in.rank            = rank;
    in.spec.model_id   = "pieces";
    in.spec.supported_tp = {2u};
    in.spec.ep_mode    = "none";
    in.spec.layers     = 2u;
    in.rules           = bl::rules_dsv41();
    in.rules.window_layers = {0u};
    in.budget.capacity_bytes = 1ull << 30;
    bl::parse_layout("TP2", in.layout, nullptr);
    return in;
}

void test_pieces(const std::string& root) {
    const std::string dir = root + "/pieces";
    fs::create_directories(dir);
    std::vector<PackInfo> infos;
    for (uint32_t r = 0; r < 2u; ++r) infos.push_back(write_pack(dir + "/rank" + std::to_string(r) + ".bnzw", rank_tensors(r), r, 2u));
    write_manifest2(dir, infos);
    bl::ImagePlan p;
    std::string   err;
    check(bl::plan_card_image(pieces_input(dir, 0u), p, &err), "rank 0 plans its own window and rank 1's pieces: " + err);
    check(p.regions.size() == 2u && p.regions[0].name == "own" && p.regions[1].name == "pieces@r1", "an own region and one piece region");
    check(p.files.size() == 2u, "two pack files are read");
    size_t own = 0u, pieces = 0u;
    for (const bl::Block& b : p.blocks) (b.region == 0u ? own : pieces) += 1u;
    check(own == 5u && pieces == 1u, "five own tensors (layer 1 is outside the window), one piece");
    const bl::Block* piece = find_block(p, "layers.0.ffn.shared_experts.w1.weight@r1");
    bl::PackFiles    files;
    check(piece != nullptr && files.open(p, &err) && made(files, *piece) == rank_tensors(1u)[4].data, "the piece holds rank 1's bytes: " + err);
    check(piece != nullptr && piece->has_crc && piece->srcs[0].file == 1u, "the piece names its file and carries its CRC32");
    check(bl::plan_card_image(pieces_input(dir, 1u), p, &err) && p.regions[1].name == "pieces@r0", "rank 1 takes rank 0's pieces: " + err);
}

} // namespace

// A pack shorter than its table says: opening refuses and names the file, a file that shrinks after it was mapped is
// found before any read (the read itself would fault the process), and a short read of a block is an error, not a crash.
void test_short_pack(const Fixture& f, const std::string& root) {
    const std::string copy = root + "/short.bnzw";
    fs::copy_file(f.file, copy, fs::copy_options::overwrite_existing);
    bl::ImagePlan p;
    std::string   err;
    check(bl::plan_card_image(mini_input(copy), p, &err), "the copy plans: " + err);
    const uint64_t whole = fs::file_size(copy);

    fs::resize_file(copy, whole / 2);
    bl::PackFiles half;
    check(!half.open(p, &err) && err.find("short or damaged") != std::string::npos && err.find("short.bnzw") != std::string::npos,
          "a pack cut in half is refused at open, the file named: " + err);

    fs::copy_file(f.file, copy, fs::copy_options::overwrite_existing);
    bl::PackFiles files;
    check(files.open(p, &err) && files.unchanged(&err), "the whole copy maps and is unchanged: " + err);
    fs::resize_file(copy, whole - 4096u);
    check(!files.unchanged(&err) && err.find("changed since it was mapped") != std::string::npos, "a pack that shrinks after mapping is found: " + err);
    bl::ImageHashes h;
    check(!bl::hash_image(p, files, 2u, h, &err) && err.find("nothing was read") != std::string::npos, "hashing refuses before reading it: " + err);

    // A block whose source lies past the mapped bytes is an error naming the block.
    bl::PackFiles whole_files;
    fs::copy_file(f.file, copy, fs::copy_options::overwrite_existing);
    check(whole_files.open(p, &err), "maps again: " + err);
    bl::Block past = p.blocks[0];
    past.srcs[0].offset = whole - 4u;
    past.srcs[0].bytes  = 64u;
    past.bytes          = 64u;
    past.op             = bl::Op::Copy;
    std::vector<uint8_t> out(64u);
    err.clear();
    const bool made_it = bl::produce_block(whole_files, past, out.data(), &err);
    check(!made_it && err.find(past.name) != std::string::npos && err.find("short or damaged") != std::string::npos,
          "a read past the end of the file is an error naming the block: " + err);
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "load_plan_scratch";
    fs::remove_all(root);
    fs::create_directories(root);
    const Fixture f = make_fixture(root);
    test_regions_and_addresses(f);
    test_dense_skip(f);
    test_bytes_and_hashes(f);
    test_hash_image(f);
    test_refusals(f);
    test_expert_order(f);
    test_pieces(root);
    test_short_pack(f, root);
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
