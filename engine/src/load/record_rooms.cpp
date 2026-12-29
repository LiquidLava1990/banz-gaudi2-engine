// Guest records behind evenly spaced record sets (RecordRoom in banz/load/weight_upload.hpp): the plan of a rank's own
// pack file opened up behind each set, the guests read from the files of the ranks that own them.
#include "banz/load/pack_table.hpp"
#include "weight_upload_detail.hpp"

#include <algorithm>
#include <filesystem>

namespace banz::weights::detail {

void add_span(const std::string& file, uint64_t file_off, uint64_t bytes, uint64_t hbm_off, std::vector<UploadSpan>& spans) {
    if (!spans.empty()) {
        UploadSpan& b = spans.back();
        if (b.file == file && hbm_off >= b.hbm_offset && b.file_offset + (hbm_off - b.hbm_offset) == file_off) {
            b.bytes = std::max(b.bytes, hbm_off + bytes - b.hbm_offset);
            return;
        }
    }
    spans.push_back({file, file_off, bytes, hbm_off});
}

namespace {

// The own records of one set: tensors [first, last) of the plan, `parts` tensors a record.
struct RecordSet {
    size_t   first = 0u, last = 0u, parts = 0u, records = 0u;
    uint64_t base = 0u, stride = 0u;
    uint64_t end() const { return base + uint64_t(records) * stride; }
};

// "<id>.<part>" of a tensor name behind the set's prefix: where the part's name begins; npos when it is none.
size_t part_at(const std::string& name, const std::string& prefix) {
    if (name.rfind(prefix, 0) != 0) return std::string::npos;
    const size_t dot = name.find('.', prefix.size());
    const bool   id  = dot != std::string::npos && dot > prefix.size() &&
                    std::all_of(name.begin() + ptrdiff_t(prefix.size()), name.begin() + ptrdiff_t(dot),
                                [](char c) { return c >= '0' && c <= '9'; });
    return id ? dot + 1u : std::string::npos;
}

// Tensor k of the set against the first record: the same part, size and place in its record.
bool same_part(const PlacementPlan& p, const RecordSet& s, size_t k, const std::string& prefix) {
    const TensorPlacement& t = p.tensors[s.first + k];
    const TensorPlacement& a = p.tensors[s.first + k % s.parts];
    const uint64_t         at = a.hbm_offset + uint64_t(k / s.parts) * s.stride;
    return t.hbm_offset == at && t.bytes == a.bytes && t.shape == a.shape && t.dtype == a.dtype &&
           t.name.substr(part_at(t.name, prefix)) == a.name.substr(part_at(a.name, prefix));
}

bool find_set(const PlacementPlan& p, const std::string& prefix, RecordSet& s, std::string* err) {
    const auto in = [&](const TensorPlacement& t) { return part_at(t.name, prefix) != std::string::npos; };
    s.first       = size_t(std::find_if(p.tensors.begin(), p.tensors.end(), in) - p.tensors.begin());
    s.last        = s.first;
    while (s.last < p.tensors.size() && in(p.tensors[s.last])) ++s.last;
    if (s.first == s.last) return fail(err, "no record of " + prefix + " in the plan to lay guests behind");
    const std::string& name = p.tensors[s.first].name;
    const std::string  id   = name.substr(0u, part_at(name, prefix));
    while (s.first + s.parts < s.last && p.tensors[s.first + s.parts].name.rfind(id, 0) == 0) ++s.parts;
    s.records                   = (s.last - s.first) / s.parts;
    s.base                      = p.tensors[s.first].hbm_offset;
    const TensorPlacement& tail = p.tensors[s.first + s.parts - 1u];
    const uint64_t         one  = align_up(tail.hbm_offset + tail.bytes, kRegionAlign) - s.base;
    s.stride                    = s.records > 1u ? p.tensors[s.first + s.parts].hbm_offset - s.base : one;
    bool even = s.records * s.parts == s.last - s.first && s.stride >= one;
    for (size_t k = 0u; even && k < s.last - s.first; ++k) even = same_part(p, s, k, prefix);
    even = even && (s.last == p.tensors.size() || p.tensors[s.last].hbm_offset >= s.end());
    return even || fail(err, "the records of " + prefix + " are not evenly spaced and alike: no room can follow them");
}

struct GuestFile {
    std::string     path;
    load::PackTable table;
};

bool open_guest(const PlanRequest& req, const PackManifest& man, uint32_t rank, GuestFile& f, std::string* err) {
    const PackRankFile* e = man.rank_entry(rank);
    if (e == nullptr) return fail(err, req.pack + "/manifest.json has no entry for rank " + std::to_string(rank));
    f.path = (std::filesystem::path(man.dir) / e->file).string();
    std::string why;
    f.table = load::pack_table(f.path, &why);
    if (f.table == nullptr) return fail(err, f.path + ": " + why);
    const auto& h = f.table->header();
    if (h.rank == rank && h.world_size == req.sharding.world_size) return true;
    return fail(err, f.path + " is not rank " + std::to_string(rank) + " of TP" + std::to_string(req.sharding.world_size));
}

// Guest `id` as the record at region offset `at`, part by part as the set's first record in `own`.
bool place_guest(const std::vector<TensorPlacement>& own, const RecordSet& s, const std::string& prefix, uint32_t id,
                 const GuestFile& f, uint64_t at, PlacementPlan& out, std::string* err) {
    for (size_t k = 0u; k < s.parts; ++k) {
        const TensorPlacement&     like = own[s.first + k];
        const std::string          name = prefix + std::to_string(id) + "." + like.name.substr(part_at(like.name, prefix));
        const ge::BnzwTensorEntry* e    = f.table->find_entry(name);
        if (e == nullptr || e->nbytes != like.bytes || e->shape != like.shape || e->dtype != like.dtype) {
            return fail(err, "guest " + name + " is not in " + f.path + " in the shape of the rank's own records");
        }
        const uint64_t off = at + (like.hbm_offset - s.base);
        out.tensors.push_back({name, off, e->nbytes, e->dtype, e->shape, e->has_crc32, e->crc32});
        add_span(f.path, f.table->header().data_offset + e->offset, e->nbytes, off, out.spans);
    }
    return true;
}

// `spans` cut at region offset `at`: those before stay in `spans`, the rest is returned moved up by `up`.
std::vector<UploadSpan> cut_spans(std::vector<UploadSpan>& spans, uint64_t at, uint64_t up) {
    std::vector<UploadSpan> low, high;
    for (const UploadSpan& s : spans) {
        const uint64_t left = s.hbm_offset >= at ? 0u : std::min(at - s.hbm_offset, s.bytes);
        if (left > 0u) low.push_back({s.file, s.file_offset, left, s.hbm_offset});
        if (left < s.bytes) high.push_back({s.file, s.file_offset + left, s.bytes - left, s.hbm_offset + left + up});
    }
    spans = std::move(low);
    return high;
}

bool place_room(const PlanRequest& req, const PackManifest& man, const RecordRoom& room, PlacementPlan& out, std::string* err) {
    RecordSet s;
    if (!find_set(out, room.prefix, s, err)) return false;
    const std::vector<TensorPlacement> own  = out.tensors;
    const uint64_t                     up   = uint64_t(room.guests.size()) * s.stride;
    const std::vector<UploadSpan>      high = cut_spans(out.spans, s.end(), up);
    out.tensors.resize(s.last);
    for (size_t k = 0u; k < room.guests.size(); ++k) {
        const uint32_t id = room.guests[k], rank = id % req.sharding.world_size;
        if (rank == req.sharding.rank) return fail(err, "guest " + room.prefix + std::to_string(id) + " is the rank's own");
        GuestFile f;
        if (!open_guest(req, man, rank, f, err) ||
            !place_guest(own, s, room.prefix, id, f, s.end() + uint64_t(k) * s.stride, out, err)) {
            return false;
        }
    }
    for (size_t k = s.last; k < own.size(); ++k) {
        out.tensors.push_back(own[k]);
        out.tensors.back().hbm_offset += up;
    }
    out.spans.insert(out.spans.end(), high.begin(), high.end());
    out.weights_bytes = std::max(out.weights_bytes, s.end()) + up;
    return true;
}

}  // namespace

bool place_record_rooms(const PlanRequest& req, PlacementPlan& out, std::string* err) {
    if (std::all_of(req.rooms.begin(), req.rooms.end(), [](const RecordRoom& r) { return r.guests.empty(); })) return true;
    PackManifest man;
    if (!read_pack_manifest(req.pack, man, err)) return false;
    for (const RecordRoom& room : req.rooms) {
        if (!room.guests.empty() && !place_room(req, man, room, out, err)) return false;
    }
    return true;
}

}  // namespace banz::weights::detail
