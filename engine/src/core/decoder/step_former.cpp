// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/step_former.hpp"

#include "decoder_shape.hpp"

#include "banz/core/decoder/decoder_routes.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

namespace banz::core::decoder {
namespace {

constexpr int32_t kOtherToken = 7919;

using player::Kind;
using player::Variant;

constexpr uint64_t kAside     = 1ull << 44u, kAsideStep = 1ull << 28u;  // where buffers are recorded before they have a place
constexpr uint64_t kPlaceStep = 4096u;  // buffers with memory of their own start on whole pages of this size
constexpr uint64_t kTextBytes = 64u << 10u;  // a kernel's code is given whole regions of this size
constexpr uint64_t kRoomsMost = 1ull << 30u;  // of rooms that stay, all together

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "step form: " + why;
    return false;
}

const Variant* part_of(const Variant& v, Kind kind) {
    for (const Variant* p : player::parts_of(v)) if (p->kind == kind) return p;
    return nullptr;
}

// "<layer>.<name>" of a buffer that a layer owns: its name, else empty.
std::string name_in_layer(const std::string& full) {
    const size_t dot = full.find('.');
    const bool   own = full.size() > 1u && full[0] == 'L' && full[1] >= '0' && full[1] <= '9' && dot != std::string::npos;
    return own ? full.substr(dot + 1u) : "";
}

ChainForm form_of(const Variant& v) {
    ChainForm f;
    for (const Variant* p : player::parts_of(v)) {
        if (p->kind == Kind::kSubmit) f.submit = p->number;
        if (p->kind == Kind::kOrder) f.own_order = true, f.order = p->what == "deps" ? chain::StepListOrder::kDeps : chain::StepListOrder::kBarrier;
        if (p->kind != Kind::kStream) continue;
        f.whole  = f.whole || p->what == "whole";
        f.b2b    = f.b2b || p->what == "b2b";
        f.rotate = f.rotate && p->what != "start0";
    }
    return f;
}

}  // namespace

StepFormer::StepFormer(DecoderRank& rank, const LaunchPort& port) : rank_(rank), card_(port) { learn_kernels(); }

void StepFormer::learn_kernels() {
    for (const std::string& name : decoder_kernel_names()) {
        const ge::TpcKernelSlot* slot = rank_.kernels_.find(name);
        if (slot != nullptr && slot->loaded) kernels_.names[slot->hbm_va] = name;
    }
}

bool StepFormer::place_kernel(const std::string& name, const std::string& tag, const ge::TpcKernelImage& img, std::string* err) {
    const ge::TpcKernelSlot* slot = rank_.kernels_.find(name);
    if (slot == nullptr || !slot->loaded) return fail(err, "no kernel " + name + " to stand in for");
    const uint64_t   room = (img.text_bytes.size() / kTextBytes + 2u) * kTextBytes;
    uint64_t         va   = 0u;
    player::KernelAt at;
    if (img.text_bytes.empty() || !rank_.ops_.alloc(room, va, err)) return fail(err, "no room for " + name + " " + tag);
    at.va        = (va + kTextBytes - 1u) / kTextBytes * kTextBytes;
    at.hash      = ge::TpcKernelRegistry::compute_code_hash(img);
    at.small_vlm = img.small_vlm;
    if (!rank_.put(at.va, img.text_bytes.data(), img.text_bytes.size(), err)) return false;
    kernels_.builds[{name, tag}] = at;
    kernels_.names[at.va]        = name;  // the rules ask what a kernel touches by its name, whatever the build
    return true;
}

uint64_t StepFormer::kernel_va(const std::string& name, const std::string& tag) const {
    const auto it = kernels_.builds.find({name, tag});
    return it == kernels_.builds.end() ? 0u : it->second.va;
}

RecordHow StepFormer::how_of(const Variant& v, player::LaunchEdit& edit, bool plain) const {
    RecordHow how{rank_.matrix_cut_, rank_.step_levels_, rank_.kernel_writes(), {}};
    if (edit.any()) how.edit = [&edit](ge::ChainOpSpec& op) { return edit(op); };
    for (const Variant* p : player::parts_of(v)) {
        if (p->kind == Kind::kCut) matrix_cut_from(p->what, how.cut, nullptr);
        if (p->kind == Kind::kOrder) how.levels = p->what != "plain";
        if (p->kind != Kind::kKernel) continue;
        const ge::TpcKernelSlot* slot = rank_.kernels_.find(p->what);
        const auto               own  = slot == nullptr ? how.writes.end() : how.writes.find(slot->hbm_va);
        if (own != how.writes.end()) how.writes[kernel_va(p->what, p->to)] = std::vector<bool>(own->second);
    }
    if (plain) how.levels = false, how.writes.clear();
    return how;
}

// The step into `rec`, with `moved` buffers at their place on chip, or aside while they have none.
bool StepFormer::record(const Variant& v, const Places& moved, bool placed, StepRecorder& rec, std::string* err) {
    auto&                 buffers = step_->plan.buffers;
    std::vector<uint64_t> offsets;
    for (const act::PlannedBuffer& b : buffers) offsets.push_back(b.offset);
    for (const player::Moved& m : moved) {
        const auto it = std::find_if(buffers.begin(), buffers.end(), [&](const act::PlannedBuffer& b) { return b.name == m.name; });
        it->offset    = (placed ? m.to : m.from) - step_->arena_va;  // the sum of the two is the address, also past 2^64
    }
    const bool swap = part_of(v, Kind::kTile) != nullptr;
    if (swap) std::swap(step_->attention, tiles_);
    const SumOverRanks keep = [&rec](uint64_t va, uint64_t n, std::string* e) { return rec.sum(va, n, e); };
    const bool         ok   = rank_.launch_all(*step_, rec, rank_.opts_.world > 1u ? keep : SumOverRanks{}, {}, err, &rec);
    if (swap) std::swap(step_->attention, tiles_);
    for (size_t i = 0u; i < buffers.size(); ++i) buffers[i].offset = offsets[i];
    return ok;
}

player::PlaceNames StepFormer::places(const Places& moved) const {
    player::PlaceNames out;
    std::vector<std::pair<uint64_t, std::string>> weights;
    for (const auto& [key, va] : rank_.weights_.vas) weights.emplace_back(va, key);
    std::sort(weights.begin(), weights.end());
    const uint64_t end = rank_.weights_.region_va + rank_.weights_.bytes;
    for (size_t i = 0u; i < weights.size(); ++i) out.add(weights[i].second, weights[i].first, (i + 1u < weights.size() ? weights[i + 1u].first : end) - weights[i].first);
    std::vector<std::pair<uint64_t, std::string>> kv;
    for (const KvLayer& l : rank_.kv_.layers) {
        kv.emplace_back(l.k_offset, "L" + std::to_string(l.layer) + ".kv_k"), kv.emplace_back(l.v_offset, "L" + std::to_string(l.layer) + ".kv_v");
    }
    std::sort(kv.begin(), kv.end());
    for (size_t i = 0u; i < kv.size(); ++i) out.add(kv[i].second, rank_.kv_va_ + kv[i].first, (i + 1u < kv.size() ? kv[i + 1u].first : rank_.kv_.bytes) - kv[i].first);
    uint32_t rope = 0u;
    for (const auto& [theta, va] : rank_.rope_) out.add("rope" + std::to_string(rope++), va, uint64_t(1u) << 30u);
    for (const act::PlannedBuffer& b : step_->plan.buffers) {
        const auto m = std::find_if(moved.begin(), moved.end(), [&](const player::Moved& x) { return x.name == b.name; });
        out.add(b.name, m == moved.end() ? step_->arena_va + b.offset : m->to, b.bytes);
    }
    const DecoderRank::Side& s = step_->side;
    out.add("side.window_tables", s.window_tables, s.full_tables - s.window_tables), out.add("side.full_tables", s.full_tables, s.meta - s.full_tables);
    out.add("side.meta", s.meta, s.window_pages - s.meta), out.add("side.window_pages", s.window_pages, s.full_pages - s.window_pages);
    out.add("side.full_pages", s.full_pages, s.end - s.full_pages);
    if (step_->peaks_va != 0u) out.add("side.peaks", step_->peaks_va, uint64_t(1u) << 20u);
    if (step_->greedy.tokens_va != 0u) out.add("side.greedy", step_->greedy.tokens_va - step_->greedy.lists.tokens, step_->greedy.lists.bytes);
    if (rank_.ones_va_ != 0u) out.add("side.ones", rank_.ones_va_, uint64_t(rank_.opts_.max_rows) * sizeof(float));
    out.add("chip", rank_.opts_.sram_base, rank_.opts_.sram_bytes);
    return out;
}

// Attention laid out for less on chip memory.
bool StepFormer::tiles_of(const Variant& v, std::string& illegal) {
    if (step_->attention == nullptr) return illegal = "this step has no attention tiles", false;
    const uint64_t all     = rank_.opts_.sram_bytes;
    rank_.opts_.sram_bytes = std::min(all, uint64_t(v.number) << 20u);
    tiles_                 = rank_.matrix_attention(step_->reads, &illegal);
    rank_.opts_.sram_bytes = all;
    return tiles_ != nullptr;
}

// ------------------------------------------------------------------------------------------------ forms by the rules

bool StepFormer::take_apart(const Variant& v, Asked& out, std::string& illegal) const {
    using Order = player::RuleAsk::Order;
    out         = Asked{};
    Variant rest{Kind::kStack, "", "", "", 0u, false, 0u, {}};
    for (const Variant* p : player::parts_of(v)) {
        const bool order = p->kind == Kind::kOrder && (p->what == "tight" || p->what == "path");
        if (order) out.rules.order = p->what == "path" ? Order::kPath : Order::kTight;
        else if (p->kind == Kind::kSplit) out.rules.splits.push_back({p->what, p->number, p->dim < 5u ? int32_t(p->dim) : -1});
        else if (p->kind == Kind::kLate) out.rules.late.insert(p->what);
        else if (p->kind == Kind::kWaits && p->what == "short") out.rules.short_waits = true;
        else if (p->kind == Kind::kWaits) out.rules.free.insert(p->what == "memory" ? "*" : p->what);
        else if (p->kind == Kind::kJoin) out.rules.join = true;
        else if (p->kind == Kind::kMove) out.moves.push_back(p->what);
        else if (p->kind == Kind::kRoom) out.room = p->number;
        else if (p->kind == Kind::kFile) out.from_file = true, out.file.says = p->what;
        else rest.parts.push_back(*p), rest.text += (rest.text.empty() ? "" : " + ") + p->text;
    }
    out.record = rest.parts.empty() ? Variant{} : rest.parts.size() == 1u ? Variant(rest.parts.front()) : rest;
    if (!out.from_file) return true;
    if (v.kind == Kind::kStack) return illegal = "a file is a whole form: nothing goes with it", false;
    std::ifstream     in(v.what);
    std::stringstream text;
    text << in.rdbuf();
    return player::read_step_file(text.str(), out.file, &illegal) && player::parse_variant(out.file.record, out.record, &illegal);
}

StepFormer::Places StepFormer::all_buffers() const {
    Places out;
    for (const act::PlannedBuffer& b : step_->plan.buffers) {
        if (b.kind == act::Role::Out && !name_in_layer(b.name).empty()) out.push_back({b.name, kAside + out.size() * kAsideStep, b.bytes, 0u});
    }
    return out;
}

bool StepFormer::hold_room(uint64_t bytes, std::string& illegal) {
    if (bytes <= room_bytes_) return true;
    if (rooms_stay_) bytes += bytes / 4u;  // the next form may want a little more, and this room can not grow under the steps that use it
    if (rooms_stay_ && rooms_bytes_ + bytes > kRoomsMost) return illegal = "room: the forms would hold more than " + std::to_string(kRoomsMost >> 20u) + " MiB", false;
    if (!rooms_stay_ && room_va_ != 0u) rank_.ops_.release(room_va_), rooms_bytes_ = 0u;
    room_va_ = room_bytes_ = 0u;
    if (!rank_.ops_.alloc(bytes, room_va_, &illegal)) return false;
    return room_bytes_ = bytes, rooms_bytes_ += bytes, true;
}

// Every buffer of a layer beside the others, and the same place again `layers` layers later. Whether the time between is
// enough is not taken for granted: the plan says when each buffer is used first and last.
bool StepFormer::room_places(uint32_t layers, Places& out, std::string& illegal) {
    std::map<int32_t, uint64_t>                      bytes;
    std::map<int32_t, std::pair<uint32_t, uint32_t>> used;
    std::vector<uint64_t>                            at;
    out = all_buffers();
    for (const player::Moved& m : out) {
        const int32_t layer = player::layer_name(m.name).layer;
        const auto    b     = std::find_if(step_->plan.buffers.begin(), step_->plan.buffers.end(), [&](const act::PlannedBuffer& x) { return x.name == m.name; });
        at.push_back(bytes[layer]), bytes[layer] += (m.bytes + kPlaceStep - 1u) / kPlaceStep * kPlaceStep;
        auto& u = used.try_emplace(layer, b->first, b->last).first->second;
        u       = {std::min(u.first, b->first), std::max(u.second, b->last)};
    }
    for (const auto& [layer, u] : used) {
        const auto next = used.find(layer + static_cast<int32_t>(layers));
        if (next != used.end() && next->second.first <= u.second) return illegal = "room: a buffer lives longer than " + std::to_string(layers) + " layers", false;
    }
    uint64_t most = 0u;
    for (const auto& [layer, n] : bytes) most = std::max(most, n);
    if (!hold_room(most * layers, illegal)) return false;
    for (size_t i = 0u; i < out.size(); ++i) out[i].to = room_va_ + uint64_t(player::layer_name(out[i].name).layer) % layers * most + at[i];
    return true;
}

bool StepFormer::file_places(const player::StepFile& f, Places& out, std::string& illegal, bool room) {
    uint64_t     need = 0u;
    const Places own  = all_buffers();
    out.clear();
    for (const player::FilePlace& p : f.places) {
        const auto b = std::find_if(own.begin(), own.end(), [&](const player::Moved& x) { return x.name == p.buffer; });
        if (b == own.end()) return illegal = "file: no layer of this step has a buffer " + p.buffer, false;
        if (p.chip && p.offset + b->bytes > rank_.opts_.sram_bytes) return illegal = "file: " + p.buffer + " does not fit on chip", false;
        if (!p.chip) need = std::max(need, p.offset + b->bytes);
        out.push_back({p.buffer, b->from, b->bytes, p.offset});
    }
    if (!room) return true;
    if (!hold_room(need, illegal)) return false;
    for (size_t i = 0u; i < out.size(); ++i) out[i].to += f.places[i].chip ? rank_.opts_.sram_base : room_va_;
    return true;
}

// Places on chip for the buffers of `chip`, all at once; with `spare` name by name, and a name without room goes back to where it was.
bool StepFormer::chip_places(const Asked& a, Places& chip, std::string& illegal) {
    player::LaunchEdit edit(a.record, kernels_);
    StepRecorder       aside(card_, how_of(a.record, edit, true));
    if (!record(a.record, chip, false, aside, &illegal)) return false;
    const uint64_t lo = rank_.opts_.sram_base, hi = lo + rank_.opts_.sram_bytes;
    if (!a.spare) return player::place_moved(aside.recorded(), lo, hi, chip, illegal);
    Places taken;
    for (const std::string& name : a.moves) {
        Places more = taken;
        for (const player::Moved& m : chip) if (name_in_layer(m.name) == name) more.push_back(m);
        std::string no;
        if (more.size() > taken.size() && player::place_moved(aside.recorded(), lo, hi, more, no)) taken = std::move(more);
    }
    return chip = std::move(taken), true;
}

bool StepFormer::places_asked(const Asked& a, Places& out, std::string& illegal) {
    if (a.from_file) return file_places(a.file, out, illegal);
    if (a.room > 0u && !room_places(a.room, out, illegal)) return false;
    if (a.moves.empty()) return true;
    Places chip;
    for (const player::Moved& m : all_buffers()) {
        if (std::find(a.moves.begin(), a.moves.end(), name_in_layer(m.name)) != a.moves.end()) chip.push_back(m);
    }
    for (const std::string& name : a.moves) {
        if (!a.spare && std::none_of(chip.begin(), chip.end(), [&](const player::Moved& m) { return name_in_layer(m.name) == name; })) return illegal = "no such buffer in this step", false;
    }
    if (!chip_places(a, chip, illegal)) return false;
    std::set<std::string> names;
    for (const player::Moved& m : chip) names.insert(m.name);
    std::erase_if(out, [&](const player::Moved& m) { return names.count(m.name) != 0u; });
    out.insert(out.end(), chip.begin(), chip.end());
    return true;
}

// A name for each launch that is the same in every layer: its kernel with the weight it reads, else with what it writes.
bool StepFormer::kinds_of(const Variant& v, std::vector<std::string>& out, std::string* err) {
    player::LaunchEdit edit(v, kernels_);
    StepRecorder       rec(card_, how_of(v, edit, true));
    Places             aside = all_buffers();
    if (!record(v, aside, false, rec, err)) return false;
    for (player::Moved& m : aside) m.to = m.from;
    const player::PlaceNames names = places(aside);
    std::vector<uint32_t>    groups;
    for (const player::Job& j : player::jobs_of(rec.recorded(), kernels_, groups)) out.push_back(player::launch_kind(j.op, kernels_, names));
    return true;
}

bool StepFormer::plan_of(const Asked& a, const Places& moved, const std::vector<chain::StepListPiece>& step, std::string& illegal) {
    if (a.from_file) {
        std::vector<uint32_t> groups;
        const auto            jobs = player::jobs_of(step, kernels_, groups);
        return player::plan_of_lines(a.file, jobs, kernels_, places(moved), built_.plan, illegal, a.more ? &built_.more : nullptr);
    }
    std::vector<std::string> kinds;
    return kinds_of(a.record, kinds, &illegal) && player::plan_step(step, kinds, kernels_, a.rules, prices_, built_.plan, built_.log, illegal);
}

ChainForm StepFormer::laid(const Asked& a, const Places& moved) {
    ChainForm f = form_of(a.record);
    if (!a.rules.asked() && !a.from_file) return f;
    f.lay = [this, &a, &moved](const std::vector<chain::StepListPiece>& step, uint32_t launches, std::vector<chain::StepListChain>& out, std::string* err) {
        std::string                        why;
        std::vector<std::vector<uint32_t>> jobs;
        if (!plan_of(a, moved, step, why) || !player::chains_of_plan(built_.plan, launches, out, jobs, why)) return fail(err, why);
        built_.groups = static_cast<uint32_t>(built_.plan.groups.size()), built_.launches = static_cast<uint32_t>(built_.plan.jobs.size());
        for (const chain::StepListChain& c : out)
            for (const ge::ChainOpSpec& op : c.ops) if ((op.flags & ge::kChainOpSameGroupAsPrev) == 0u) built_.waits += static_cast<uint32_t>(std::popcount(op.wait_sob_mask));
        return true;
    };
    return f;
}

// Nothing but its own launches touches a buffer's place from its first launch to its last. The waits are proved on the placed
// step (player::waits_hold), so this is what makes that step the same as today's.
bool StepFormer::places_proved(const Asked& a, const Places& moved, std::string& illegal) {
    if (moved.empty()) return true;
    player::LaunchEdit edit(a.record, kernels_);
    StepRecorder       aside(card_, how_of(a.record, edit, true)), placed(card_, how_of(a.record, edit, true));
    return record(a.record, moved, false, aside, &illegal) && record(a.record, moved, true, placed, &illegal) &&
           player::places_hold(aside.recorded(), placed.recorded(), moved, illegal);
}

bool StepFormer::ready(const Asked& a, Places& moved, std::string& illegal) {
    for (const Variant* p : player::parts_of(a.record)) {
        if (p->kind == Kind::kKernel && kernel_va(p->what, p->to) == 0u) return illegal = "no such build on the card: " + p->text, false;
        if (p->kind == Kind::kTile && !tiles_of(*p, illegal)) return false;
    }
    if (places_asked(a, moved, illegal)) return true;
    return illegal = illegal.empty() ? "its buffers find no place" : illegal, false;
}

// The step's tokens, or others in their place: a run over others leaves other bytes, so that a launch lost after it is seen.
bool StepFormer::put_tokens(const std::vector<StepRow>& rows, bool others, std::string* err) {
    const auto           words = static_cast<int32_t>(rank_.graph_.spec().vocab_size);
    std::vector<StepRow> put   = rows;
    if (others) for (StepRow& r : put) r.token = (r.token + kOtherToken) % words;
    return rank_.fill_inputs(*step_, put, err) && (rank_.drafter_ == nullptr || rank_.drafter_->follow_inputs(put, err));
}

bool StepFormer::timed_run(StepChains& chains, ChainLink& link, double& ms, std::string* err) {
    const auto from = std::chrono::steady_clock::now();
    if (!chains.run(link, err)) return false;
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    return true;
}

// The pages of the chat memory a row of the step writes, {address, bytes}, neighbours joined.
std::vector<std::pair<uint64_t, uint64_t>> StepFormer::written_pages(const std::vector<StepRow>& rows) const {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    for (const KvLayer& l : rank_.kv_.layers) {
        const std::vector<int32_t> at = page_rows(rank_.kv_, l.window, rows);
        std::set<int32_t>          pages;
        for (size_t i = 1u; i < at.size(); i += 2u) pages.insert(at[i]);
        for (const uint64_t start : {l.k_offset, l.v_offset}) {
            for (const int32_t page : pages) {
                const uint64_t va = rank_.kv_va_ + start + uint64_t(page) * kKvPageBytes;
                if (!out.empty() && out.back().first + out.back().second == va) out.back().second += kKvPageBytes;
                else out.emplace_back(va, kKvPageBytes);
            }
        }
    }
    return out;
}

bool StepFormer::outputs(const std::vector<StepRow>& rows, uint32_t logit_rows, player::Outputs& out, std::string* err) {
    out       = player::Outputs{};
    out.width = rank_.logits_per_row();
    std::vector<float> row;
    for (uint32_t r = 0u; r < logit_rows; ++r) {
        if (!rank_.logits(r, row, err)) return false;
        out.values.insert(out.values.end(), row.begin(), row.end());
    }
    for (const auto& [va, bytes] : written_pages(rows)) {
        const size_t at = out.memory.size();
        out.memory.resize(at + bytes);
        if (!rank_.ops_.read_back(va, out.memory.data() + at, bytes, err)) return false;
    }
    return true;
}

}  // namespace banz::core::decoder
