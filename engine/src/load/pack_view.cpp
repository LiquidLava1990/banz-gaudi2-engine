// Pack view: see banz/load/pack_view.hpp.
#include "banz/load/pack_view.hpp"
#include "banz/load/pack_table.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>

#include <fcntl.h>
#include <unistd.h>

namespace banz::weights {

namespace {

namespace fs = std::filesystem;

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

uint64_t align_up(uint64_t v) { return (v + kRegionAlign - 1u) & ~(kRegionAlign - 1u); }

bool wanted(const std::string& name, const PlanRequest& req) {
    const auto& p   = req.only_prefixes;
    const bool  sel = p.empty() || std::any_of(p.begin(), p.end(), [&](const std::string& x) { return name.rfind(x, 0) == 0; });
    return sel && !req.skip.matches(name);
}

// Global expert id of "...experts.<id>...", nullopt when the name has none.
std::optional<uint64_t> expert_id(const std::string& name) {
    const size_t p = name.find(".experts.");
    if (p == std::string::npos) return std::nullopt;
    const size_t b = p + 9u, e = name.find('.', b);
    if (e == b || e == std::string::npos || e - b > 6u) return std::nullopt;
    uint64_t id = 0u;
    for (size_t i = b; i < e; ++i) {
        if (name[i] < '0' || name[i] > '9') return std::nullopt;
        id = id * 10u + uint64_t(name[i] - '0');
    }
    return id;
}

// The card's place in the view: k cards per pack slice, its pack file for TP slices and for experts.
struct Geometry {
    uint32_t pack_world = 0u, card_world = 0u, rank = 0u, k = 0u;
    uint32_t tp_file() const { return rank / k; }
    uint32_t ep_file() const { return rank % pack_world; }
    uint32_t part() const { return rank % k; }
};

struct Builder {
    const PlanRequest& req;
    Geometry           g;
    ViewPlan&          out;
    uint64_t           cursor = 0u;

    void place(const std::string& name, const ge::BnzwTensorEntry& e, std::vector<int64_t> shape, uint64_t bytes,
               bool whole, const ViewRead& read) {
        out.plan.tensors.push_back({name, cursor, bytes, e.dtype, std::move(shape), whole && e.has_crc32, e.crc32});
        out.plan.spans.push_back({read.file, read.file_offset, bytes, cursor});
        out.reads.push_back(read);
        cursor = align_up(cursor + bytes);
    }
};

// Part g.part() of k along e.shard_axis: the rows of the read and the part's shape.
bool part_of(const ge::BnzwTensorEntry& e, const Geometry& g, uint64_t base, const std::string& file, ViewRead& rd,
             std::vector<int64_t>& shape, std::string* err) {
    const auto axis = static_cast<size_t>(e.shard_axis);
    uint64_t   n    = 0u;
    if (e.shard_axis < 0 || axis >= e.shape.size() || !e.checked_numel(n) || n == 0u || e.nbytes % n != 0u ||
        e.shape[axis] % int64_t(g.k) != 0) {
        return fail(err, "pack view: " + e.name + " cannot be split in " + std::to_string(g.k) + " along axis " +
                             std::to_string(e.shard_axis));
    }
    uint64_t outer = 1u, inner = e.nbytes / n;
    for (size_t i = 0; i < axis; ++i) outer *= uint64_t(e.shape[i]);
    for (size_t i = axis + 1u; i < e.shape.size(); ++i) inner *= uint64_t(e.shape[i]);
    shape         = e.shape;
    shape[axis]  /= int64_t(g.k);
    const uint64_t part = uint64_t(shape[axis]) * inner;
    rd = {file, base + e.offset + g.part() * part, part, part * g.k, outer};
    return true;
}

bool add_tp_file(Builder& b, const ge::BnzwLoader& L, const std::string& file, std::string* err) {
    for (const ge::BnzwTensorEntry& e : L.manifest().tensors) {
        if (e.shard_mode == "ep" || !wanted(e.name, b.req)) continue;
        const uint64_t base = L.header().data_offset;
        if (e.shard_mode == "rep") {
            b.place(e.name, e, e.shape, e.nbytes, true, {file, base + e.offset, e.nbytes, e.nbytes, 1u});
            continue;
        }
        if (e.shard_mode != "shard") return fail(err, "pack view: " + e.name + " has shard_mode " + e.shard_mode);
        ViewRead             rd;
        std::vector<int64_t> shape;
        if (!part_of(e, b.g, base, file, rd, shape, err)) return false;
        b.place(e.name, e, std::move(shape), rd.row_bytes * rd.rows, false, rd);
    }
    return true;
}

bool add_ep_file(Builder& b, const ge::BnzwLoader& L, const std::string& file, std::string* err) {
    for (const ge::BnzwTensorEntry& e : L.manifest().tensors) {
        if (e.shard_mode != "ep" || !wanted(e.name, b.req)) continue;
        const std::optional<uint64_t> id = expert_id(e.name);
        if (!id) return fail(err, "pack view: ep tensor " + e.name + " names no expert");
        if (*id % b.g.card_world != b.g.rank) continue;
        b.place(e.name, e, e.shape, e.nbytes, true, {file, L.header().data_offset + e.offset, e.nbytes, e.nbytes, 1u});
    }
    return true;
}

bool open_rank(const PackManifest& man, uint32_t rank, load::PackTable& table, std::string& path, std::string* err) {
    const PackRankFile* f = man.rank_entry(rank);
    if (f == nullptr) return fail(err, "pack view: manifest.json has no rank " + std::to_string(rank));
    path = (fs::path(man.dir) / f->file).string();
    std::string why;
    table = load::pack_table(path, &why);
    return table != nullptr || fail(err, "pack view: " + path + ": " + why);
}

void finish(const PlanRequest& req, uint64_t cursor, ViewPlan& out) {
    PlacementPlan& p = out.plan;
    p.rank           = req.sharding.rank;
    p.world_size     = req.sharding.world_size;
    p.weights_bytes  = align_up(cursor);
    p.reserved_bytes = req.budget.reserved_bytes;
    p.budget_bytes   = req.budget.capacity_bytes;
    p.peak_hbm_bytes = p.weights_bytes + p.reserved_bytes;
    p.fits           = p.weights_bytes != 0u && p.peak_hbm_bytes >= p.weights_bytes && p.peak_hbm_bytes <= p.budget_bytes;
}

// Reads bytes [done, done + n) of one view span into dst.
bool read_span(int fd, const ViewRead& rd, uint64_t done, uint64_t n, uint8_t* dst) {
    while (n > 0u) {
        const uint64_t row = done / rd.row_bytes, in = done % rd.row_bytes;
        const uint64_t len = std::min(n, rd.row_bytes - in);
        const ssize_t  got = ::pread(fd, dst, len, static_cast<off_t>(rd.file_offset + row * rd.row_stride + in));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        dst += got;
        done += uint64_t(got);
        n -= uint64_t(got);
    }
    return true;
}

// Open files of one fill, closed with the last copy of the fill.
struct FileCache {
    std::map<std::string, int> fds;
    ~FileCache() {
        for (const auto& [path, fd] : fds) ::close(fd);
    }
    int get(const std::string& path) {
        auto it = fds.find(path);
        if (it != fds.end()) return it->second;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) fds[path] = fd;
        return fd;
    }
};

}  // namespace

bool pack_view_on() {
    const char* v = std::getenv("BANZ_CORE_PACK_VIEW");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool pack_view_applies(const PackManifest& man, uint32_t card_world) {
    return pack_view_on() && man.world_size != 0u && card_world >= 2u * man.world_size &&
           card_world % man.world_size == 0u;
}

bool plan_view_upload(const PlanRequest& req, ViewPlan& out, std::string* err) {
    if (!view_tensors(req, out, err)) return false;
    std::fprintf(stderr, "[INFO] pack view: rank %u of TP%u reads %zu tensors, TP parts and experts through the view of %s\n",
                 req.sharding.rank, req.sharding.world_size, out.plan.tensors.size(), out.plan.pack_file.c_str());
    return true;
}

bool view_tensors(const PlanRequest& req, ViewPlan& out, std::string* err) {
    out = ViewPlan{};
    PackManifest man;
    if (!read_pack_manifest(req.pack, man, err)) return false;
    const uint32_t world = req.sharding.world_size;
    if (!pack_view_applies(man, world) || req.sharding.rank >= world) {
        return fail(err, "pack view: " + req.pack + " (TP" + std::to_string(man.world_size) + ") is not read at TP" +
                             std::to_string(world) + " rank " + std::to_string(req.sharding.rank) +
                             (pack_view_on() ? "" : " (BANZ_CORE_PACK_VIEW is off)"));
    }
    if (!req.sidecar_dirs.empty()) return fail(err, "pack view: sidecar folders are not read through the view");
    if (!req.rooms.empty()) return fail(err, "pack view: guest records behind " + req.rooms[0].prefix + " are not read through the view");
    const Geometry  g{man.world_size, world, req.sharding.rank, world / man.world_size};
    Builder         b{req, g, out};
    load::PackTable tp, ep;
    std::string     tp_path, ep_path;
    if (!open_rank(man, g.tp_file(), tp, tp_path, err) || !add_tp_file(b, *tp, tp_path, err)) return false;
    if (!open_rank(man, g.ep_file(), ep, ep_path, err) || !add_ep_file(b, *ep, ep_path, err)) return false;
    out.plan.pack_file = tp_path;
    finish(req, b.cursor, out);
    return validate_plan(out.plan, err);
}

SpanFill view_fill(const ViewPlan& view) {
    auto files = std::make_shared<FileCache>();
    auto reads = std::make_shared<std::map<uint64_t, ViewRead>>();
    for (size_t i = 0; i < view.plan.spans.size(); ++i) (*reads)[view.plan.spans[i].hbm_offset] = view.reads[i];
    return [files, reads](const UploadSpan& sp, uint64_t done, uint64_t n, uint8_t* dst, std::string* err) {
        const auto it = reads->find(sp.hbm_offset);
        if (it == reads->end()) return fail(err, "pack view: no read for the span at " + std::to_string(sp.hbm_offset));
        const int fd = files->get(it->second.file);
        if (fd < 0) return fail(err, "pack view: cannot open " + it->second.file);
        return read_span(fd, it->second, done, n, dst) ||
               fail(err, "pack view: short read of " + it->second.file + " for the span at " + std::to_string(sp.hbm_offset));
    };
}

bool upload_pack(const PlanRequest& req, const DmaOps& ops, UploadReport& rep, std::string* err) {
    PackManifest man;
    if (pack_view_on() && read_pack_manifest(req.pack, man, nullptr) && pack_view_applies(man, req.sharding.world_size)) {
        ViewPlan view;
        return plan_view_upload(req, view, err) && upload_rank(view.plan, ops, false, rep, err, view_fill(view));
    }
    PlacementPlan plan;
    return plan_rank_upload(req, plan, err) && upload_rank(plan, ops, false, rep, err);
}

}  // namespace banz::weights
