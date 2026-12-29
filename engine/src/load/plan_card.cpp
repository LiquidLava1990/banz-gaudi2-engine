// Image planning, the stored regions and the whole-plan checks (banz/load/plan_card.hpp).
#include "banz/load/plan_card.hpp"

#include "plan_internal.hpp"

#include <algorithm>
#include <filesystem>

namespace banz::load {
namespace detail {

bool fail(Ctx& c, const std::string& why) {
    if (c.err != nullptr) *c.err = "image plan: " + why;
    return false;
}

uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

std::string expand(const std::string& text, int64_t layer, int64_t expert) {
    std::string out = text;
    const auto  put = [&out](const char* token, int64_t v) {
        for (size_t at = out.find(token); v >= 0 && at != std::string::npos; at = out.find(token, at)) {
            const std::string s = std::to_string(v);
            out.replace(at, 3u, s);
            at += s.size();
        }
    };
    put("{L}", layer);
    put("{E}", expert);
    return out;
}

std::vector<uint32_t> layers_of(const PlanInput& in) {
    if (!in.rules.window_layers.empty()) return in.rules.window_layers;
    std::vector<uint32_t> all(in.spec.layers);
    for (uint32_t i = 0; i < all.size(); ++i) all[i] = i;
    return all;
}

const ge::BnzwTensorEntry* need(Ctx& c, const std::string& name) {
    const ge::BnzwTensorEntry* e = c.tables.empty() ? nullptr : c.tables[0]->find_entry(name);
    if (e == nullptr) fail(c, "the pack has no tensor " + name + " (the layout or the pack build does not match the spec)");
    return e;
}

Source source_of(const ge::BnzwLoader& table, uint32_t file, const ge::BnzwTensorEntry& e) {
    Source s;
    s.file    = file;
    s.offset  = table.header().data_offset + e.offset;
    s.bytes   = e.nbytes;
    s.has_crc = e.has_crc32;
    s.crc     = e.crc32;
    return s;
}

namespace {

// CRC32 of the sources back to back when every one carries its TOC CRC32.
bool joined_crc(const std::vector<Source>& srcs, uint32_t& out) {
    uint32_t crc = 0u;
    for (size_t i = 0; i < srcs.size(); ++i) {
        if (!srcs[i].has_crc) return false;
        crc = i == 0u ? srcs[i].crc : ge::bnzw_crc32_combine(crc, srcs[i].crc, srcs[i].bytes);
    }
    out = crc;
    return !srcs.empty();
}

} // namespace

Block make_block(const std::string& name, uint32_t region, uint64_t offset, uint64_t bytes, Op op,
                 std::vector<Source> srcs) {
    Block b;
    b.name   = name;
    b.region = region;
    b.offset = offset;
    b.bytes  = bytes;
    b.op     = op;
    b.srcs   = std::move(srcs);
    if (op == Op::Copy) b.has_crc = joined_crc(b.srcs, b.crc);
    return b;
}

namespace {

// Index of the rank file `path` in the plan, with its table.
bool register_file(Ctx& c, const std::string& path, uint32_t& index) {
    std::string why;
    PackTable   t = pack_table(path, &why);
    if (t == nullptr) return fail(c, path + ": " + why);
    c.plan.files.push_back(path);
    c.tables.push_back(std::move(t));
    index = static_cast<uint32_t>(c.tables.size() - 1u);
    return true;
}

// The file offset of tensor `t`: its span starts at or before it (spans are ascending and disjoint).
uint64_t file_offset_of(const weights::PlacementPlan& p, const weights::TensorPlacement& t) {
    auto it = std::upper_bound(p.spans.begin(), p.spans.end(), t.hbm_offset,
                               [](uint64_t off, const weights::UploadSpan& s) { return off < s.hbm_offset; });
    --it;
    return it->file_offset + (t.hbm_offset - it->hbm_offset);
}

void add_stored_blocks(Ctx& c, const weights::PlacementPlan& p, uint32_t file, uint32_t region, const std::string& tag) {
    for (const weights::TensorPlacement& t : p.tensors) {
        Source s{file, file_offset_of(p, t), t.bytes, t.has_crc32, t.crc32};
        c.plan.blocks.push_back(make_block(t.name + tag, region, t.hbm_offset, t.bytes, Op::Copy, {s}));
    }
}

weights::PlanRequest request_of(const PlanInput& in, uint32_t file_rank, std::vector<std::string> prefixes, bool own) {
    weights::PlanRequest req;
    req.pack                      = in.pack;
    req.only_prefixes             = std::move(prefixes);
    if (own) req.skip             = in.rules.dense_skip;
    req.sharding.world_size       = in.layout.world;
    req.sharding.rank             = file_rank;
    req.sharding.ep_mode          = in.spec.ep_mode == "ep_local_experts" ? "ep_local_experts" : "none";
    req.sharding.n_routed_experts = 0u;
    req.sharding.tp_sharded_moe   = in.opts.tp_sharded_moe;
    req.budget                    = in.budget;
    return req;
}

bool add_stored(Ctx& c, const std::string& name, const weights::PlanRequest& req, const std::string& tag) {
    weights::PlacementPlan p;
    std::string            why;
    if (!weights::plan_rank_upload(req, p, &why)) return fail(c, "rank " + std::to_string(req.sharding.rank) + " file: " + why);
    uint32_t file = 0u;
    if (!register_file(c, p.pack_file, file)) return false;
    const uint32_t region = add_region(c.plan, name, p.weights_bytes, RegionKind::Stored);
    add_stored_blocks(c, p, file, region, tag);
    c.plan.placements[region] = std::move(p);
    return true;
}

} // namespace

bool open_own_file(Ctx& c, weights::PlacementPlan& p) {
    const weights::PlanRequest req =
        request_of(c.in, c.in.rank, expand_prefixes(c.in.rules.own_prefixes, layers_of(c.in)), true);
    std::string why;
    if (!weights::plan_rank_upload(req, p, &why)) return fail(c, "rank " + std::to_string(c.in.rank) + " file: " + why);
    uint32_t file = 0u;
    return register_file(c, p.pack_file, file);
}

// The own rank file (rules.own_prefixes, or the whole file) and, when foreign prefixes are named, those tensors of
// every other rank's file as one region each.
bool plan_stored(Ctx& c) {
    const PlanInput&            in     = c.in;
    const std::vector<uint32_t> layers = layers_of(in);
    if (!add_stored(c, "own", request_of(in, in.rank, expand_prefixes(in.rules.own_prefixes, layers), true), "")) return false;
    if (in.rules.foreign_prefixes.empty()) return true;
    for (uint32_t r = 0; r < in.layout.world; ++r) {
        if (r == in.rank) continue;
        const std::string tag = piece_suffix(r);
        if (!add_stored(c, "pieces" + tag, request_of(in, r, expand_prefixes(in.rules.foreign_prefixes, layers), false), tag)) return false;
    }
    return true;
}

} // namespace detail

std::vector<std::string> expand_prefixes(const std::vector<std::string>& templates, const std::vector<uint32_t>& layers) {
    std::vector<std::string> out;
    for (const std::string& t : templates) {
        if (t.find("{L}") == std::string::npos) {
            out.push_back(t);
            continue;
        }
        for (uint32_t l : layers) out.push_back(detail::expand(t, l));
    }
    return out;
}

std::string piece_suffix(uint32_t rank) { return "@r" + std::to_string(rank); }

std::vector<HostTable> find_host_tables(const std::string& pack_dir, const std::vector<std::string>& files, bool shared) {
    std::vector<HostTable> out;
    for (const std::string& file : files) {
        const std::string path  = (std::filesystem::path(pack_dir) / file).string();
        std::error_code   ec;
        const auto        bytes = std::filesystem::file_size(path, ec);
        if (!ec && bytes > 0u) out.push_back({file, path, static_cast<uint64_t>(bytes), shared});
    }
    return out;
}

uint64_t host_tables_total(const std::vector<HostTable>& tables, uint32_t ranks) {
    uint64_t total = 0u;
    for (const HostTable& t : tables) total += t.shared ? t.bytes : t.bytes * ranks;
    return total;
}

namespace {

void add_host_tables(const PlanInput& in, ImagePlan& plan) {
    plan.host_tables = find_host_tables(in.pack, in.rules.host_table_files, in.opts.shared_host_tables);
    for (const HostTable& t : plan.host_tables) plan.host.table_bytes += t.bytes;
}

// A block the executor makes in a scratch buffer when a staging chunk cuts it: every transformed block and every Copy of
// several ranges (a single range is copied from the file straight into the chunk; Computed blocks are made in ranges
// directly in the chunk, so they need none).
bool needs_scratch(const Block& b) { return b.op != Op::Computed && (b.op != Op::Copy || b.srcs.size() > 1u); }

// Staging slots, plus the largest scratch buffer a cut block needs. The producers of Computed blocks keep their own tables
// (a lookup table, a few MiB of quantized rows); the plan does not count those.
void add_host_need(const PlanInput& in, ImagePlan& plan) {
    plan.host.staging_bytes = static_cast<uint64_t>(in.opts.staging_slots) * in.opts.staging_slot_bytes;
    uint64_t work = 0u;
    for (const Block& b : plan.blocks) {
        if (needs_scratch(b)) work = std::max(work, b.bytes);
    }
    plan.host.working_bytes = work;
}

bool check_rank(const PlanInput& in, std::string* err) {
    if (in.rank < in.layout.world) return true;
    if (err != nullptr) *err = "image plan: rank " + std::to_string(in.rank) + " is outside " + in.layout.name;
    return false;
}

} // namespace

bool plan_card_image(const PlanInput& in, ImagePlan& out, std::string* err) {
    out                = ImagePlan{};
    out.model_id       = in.spec.model_id;
    out.layout         = in.layout.name;
    out.rank           = in.rank;
    out.capacity_bytes = in.budget.capacity_bytes;
    out.reserved_bytes = in.budget.reserved_bytes;
    if (!layout_supported(in.layout, in.spec.supported_tp, in.spec.model_id, err) || !check_rank(in, err)) return false;
    const PackTableHold tables; // the upload planner and this plan read one parse of a rank file
    detail::Ctx         c{in, out, err, {}};
    const bool          built = (in.opts.dense_blocks ? detail::plan_dense_blocks(c) : detail::plan_stored(c)) && detail::plan_prep(c) && detail::plan_experts(c) &&
                               detail::plan_pairs(c) && detail::plan_head(c);
    if (!built) return false;
    add_host_tables(in, out);
    add_host_need(in, out);
    return validate_image(out, err) && check_card_budget(out, err);
}

double planned_copy_seconds(const ImagePlan& plan, double h2d_bytes_per_s) {
    uint64_t bytes = 0u;
    for (const Block& b : plan.blocks) bytes += b.bytes;
    return h2d_bytes_per_s > 0.0 ? static_cast<double>(bytes) / h2d_bytes_per_s : 0.0;
}

} // namespace banz::load
