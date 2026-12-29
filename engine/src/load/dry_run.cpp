// Layout dry runs from a reference pack's tables (banz/load/dry_run.hpp).
#include "banz/load/dry_run.hpp"

#include "banz/bnzw_loader.hpp"
#include "banz/load/weight_upload.hpp"

#include <algorithm>
#include <cctype>
#include <memory>
#include <unordered_set>

namespace banz::load {
namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "dry run: " + why;
    return false;
}

std::string shape_text(const std::vector<int64_t>& s) {
    std::string t = "[";
    for (size_t i = 0; i < s.size(); ++i) t += (i ? "," : "") + std::to_string(s[i]);
    return t + "]";
}

// The expert id of "...experts.<digits>.<more>"; -1 when the name has none.
int64_t expert_id_of(const std::string& name) {
    const std::string marker = ".experts.";
    const size_t      at     = name.find(marker);
    if (at == std::string::npos) return -1;
    size_t i = at + marker.size(), digits = 0u;
    int64_t id = 0;
    for (; i < name.size() && std::isdigit(static_cast<unsigned char>(name[i])); ++i, ++digits) id = id * 10 + (name[i] - '0');
    return (digits > 0u && i < name.size() && name[i] == '.') ? id : -1;
}

uint64_t numel_of(const std::vector<int64_t>& s) {
    uint64_t n = 1u;
    for (int64_t d : s) n *= static_cast<uint64_t>(d);
    return n;
}

uint64_t bytes_of(const RefTensor& t, const std::vector<int64_t>& shape) {
    const uint64_t element_bytes = t.entry_numel == 0u ? 0u : t.nbytes / t.entry_numel; // whole bytes: packed formats store U8
    return numel_of(shape) * element_bytes;
}

std::vector<int64_t> cut_axis(const std::vector<int64_t>& g, int32_t axis, int64_t extent) {
    std::vector<int64_t> s = g;
    s[static_cast<size_t>(axis)] = extent;
    return s;
}

bool axis_ok(const RefTensor& t) { return t.axis >= 0 && static_cast<size_t>(t.axis) < t.global.size(); }

// The shape each card holds of a sharded tensor, or false with the cause.
bool slice_shape(const RefTensor& t, uint32_t world, std::vector<int64_t>& shape, std::string* err) {
    if (!axis_ok(t)) return fail(err, t.name + " is " + t.mode + " but names no axis of " + shape_text(t.global));
    const int64_t extent = t.global[static_cast<size_t>(t.axis)];
    if (t.mode != "kv_rep_shard") {
        if (extent % world != 0) {
            return fail(err, t.name + ": axis " + std::to_string(t.axis) + " of " + shape_text(t.global) + " (" + std::to_string(extent) +
                                 ") does not divide over " + std::to_string(world) + " cards");
        }
        shape = cut_axis(t.global, t.axis, extent / world);
        return true;
    }
    const uint64_t groups = t.unit == 0u ? 0u : static_cast<uint64_t>(extent) / t.unit;
    if (groups == 0u || static_cast<uint64_t>(extent) % t.unit != 0u) return fail(err, t.name + ": its KV groups are not whole in the reference pack");
    const bool ok = world <= groups ? groups % world == 0u : world % groups == 0u;
    if (!ok) return fail(err, t.name + ": " + std::to_string(groups) + " KV groups do not spread over " + std::to_string(world) + " cards");
    shape = cut_axis(t.global, t.axis, world <= groups ? static_cast<int64_t>(extent / world) : static_cast<int64_t>(t.unit));
    return true;
}

void put(DryRun& out, uint32_t card, const RefTensor& t, const std::vector<int64_t>& shape) {
    out.held[card][t.name] = shape;
    out.card_bytes[card] += bytes_of(t, shape);
}

bool cut_one(const RefTensor& t, const LoadSpec& spec, uint32_t world, DryRun& out, std::string* err) {
    const bool whole_expert = t.expert >= 0 && out.experts == ExpertSplit::Whole;
    if (whole_expert) {
        if (spec.experts % world != 0u) return fail(err, std::to_string(spec.experts) + " routed experts do not divide over " + std::to_string(world) + " cards");
        put(out, static_cast<uint32_t>(t.expert % world), t, t.global);
        return true;
    }
    if (t.mode == "ep") return fail(err, t.name + " is stored whole per expert in the reference pack; a sliced expert layout needs a TP-sharded reference");
    if (t.mode == "rep") {
        for (uint32_t r = 0; r < world; ++r) put(out, r, t, t.global);
        ++out.on_purpose;
        return true;
    }
    if (t.mode != "shard" && t.mode != "fused2" && t.mode != "fused3" && t.mode != "kv_rep_shard") return fail(err, t.name + " has the unknown shard mode " + t.mode);
    std::vector<int64_t> shape;
    if (!slice_shape(t, world, shape, err)) return false;
    for (uint32_t r = 0; r < world; ++r) put(out, r, t, shape);
    return true;
}

} // namespace

bool read_reference(const std::string& pack_dir, std::vector<RefTensor>& out, std::string* err) {
    weights::PackManifest man;
    std::string           why;
    if (!weights::read_pack_manifest(pack_dir, man, &why)) return fail(err, why);
    std::unordered_set<std::string> seen;
    for (const weights::PackRankFile& rf : man.ranks) {
        ge::BnzwLoader table;
        if (!table.open(man.dir + "/" + rf.file, false, &why)) return fail(err, rf.file + ": " + why);
        for (const ge::BnzwTensorEntry& e : table.manifest().tensors) {
            if (!seen.insert(e.name).second) continue;
            RefTensor t;
            t.name   = e.name;
            t.mode   = e.shard_mode;
            t.axis   = e.shard_axis;
            t.global = e.global_shape.empty() ? e.shape : e.global_shape;
            t.unit   = (e.shard_axis >= 0 && static_cast<size_t>(e.shard_axis) < e.shape.size()) ? static_cast<uint64_t>(e.shape[static_cast<size_t>(e.shard_axis)]) : 0u;
            t.nbytes = e.nbytes;
            t.entry_numel = numel_of(e.shape);
            t.numel       = numel_of(t.global);
            t.expert      = expert_id_of(e.name);
            out.push_back(std::move(t));
        }
    }
    return true;
}

bool dry_run(const std::vector<RefTensor>& ref, const LoadSpec& spec, const Layout& layout, bool enforce_spec, DryRun& out,
             std::string* err) {
    out         = DryRun{};
    out.layout  = layout;
    out.experts = resolve_experts(layout, spec.ep_mode);
    if (enforce_spec && !layout_supported(layout, spec.supported_tp, spec.model_id, err)) return false;
    out.held.assign(layout.world, {});
    out.card_bytes.assign(layout.world, 0u);
    for (const RefTensor& t : ref) {
        if (!cut_one(t, spec, layout.world, out, err)) return false;
    }
    return true;
}

namespace {

// The extents along `axis` of the shapes `holders` hold, with every other dimension equal to the global one.
bool tiles(const RefTensor& t, const std::vector<const std::vector<int64_t>*>& holders, uint32_t world, std::string* err) {
    uint64_t total = 0u;
    for (const auto* s : holders) {
        for (size_t d = 0; d < s->size(); ++d) {
            if (static_cast<int32_t>(d) != t.axis && (*s)[d] != t.global[d]) return fail(err, t.name + " is cut along a dimension other than its axis");
        }
        total += static_cast<uint64_t>((*s)[static_cast<size_t>(t.axis)]);
    }
    const uint64_t extent = static_cast<uint64_t>(t.global[static_cast<size_t>(t.axis)]);
    const uint64_t copies = t.mode == "kv_rep_shard" && t.unit != 0u && world > extent / t.unit ? world / (extent / t.unit) : 1u;
    return (total == extent * copies) || fail(err, t.name + ": the slices on " + std::to_string(world) + " cards add up to " + std::to_string(total) + " of " + std::to_string(extent * copies));
}

bool covered(const RefTensor& t, const DryRun& run, std::string* err) {
    std::vector<const std::vector<int64_t>*> holders;
    for (const auto& card : run.held) {
        const auto it = card.find(t.name);
        if (it != card.end()) holders.push_back(&it->second);
    }
    const uint32_t world = run.layout.world;
    if (holders.empty()) return fail(err, t.name + " is held by no card");
    if (t.expert >= 0 && run.experts == ExpertSplit::Whole) {
        return (holders.size() == 1u && *holders[0] == t.global) || fail(err, t.name + " is not on exactly one card, whole");
    }
    if (t.mode == "rep") {
        const bool all = holders.size() == world && std::all_of(holders.begin(), holders.end(), [&](const auto* s) { return *s == t.global; });
        return all || fail(err, t.name + " is replicated but not whole on every card");
    }
    if (holders.size() != world) return fail(err, t.name + " is on " + std::to_string(holders.size()) + " of " + std::to_string(world) + " cards");
    return tiles(t, holders, world, err);
}

} // namespace

bool check_coverage(const std::vector<RefTensor>& ref, const DryRun& run, std::string* err) {
    for (const RefTensor& t : ref) {
        if (!covered(t, run, err)) return false;
    }
    return true;
}

bool same_as_pack(const DryRun& run, const std::string& pack_dir, uint64_t* compared, std::string* err) {
    weights::PackManifest man;
    std::string           why;
    if (!weights::read_pack_manifest(pack_dir, man, &why)) return fail(err, why);
    if (man.world_size != run.layout.world) return fail(err, pack_dir + " is a TP" + std::to_string(man.world_size) + " pack, the dry run is " + run.layout.name);
    for (uint32_t r = 0; r < run.layout.world; ++r) {
        const weights::PackRankFile* rf = man.rank_entry(r);
        ge::BnzwLoader               table;
        if (rf == nullptr || !table.open(man.dir + "/" + rf->file, false, &why)) return fail(err, "rank " + std::to_string(r) + " file does not open: " + why);
        const auto& tensors = table.manifest().tensors;
        if (tensors.size() != run.held[r].size()) {
            return fail(err, "card " + std::to_string(r) + " holds " + std::to_string(run.held[r].size()) + " tensors in the dry run, the pack has " + std::to_string(tensors.size()));
        }
        for (const ge::BnzwTensorEntry& e : tensors) {
            const auto it = run.held[r].find(e.name);
            if (it == run.held[r].end() || it->second != e.shape) {
                return fail(err, "card " + std::to_string(r) + " tensor " + e.name + ": the pack has " + shape_text(e.shape) + ", the dry run " +
                                     (it == run.held[r].end() ? std::string("none") : shape_text(it->second)));
            }
        }
        if (compared != nullptr) *compared += tensors.size();
    }
    return true;
}

} // namespace banz::load
