// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/decoder_chain.hpp"

#include "banz/core/chain/chain_record.hpp"
#include "banz/core/chain/mme_footprint.hpp"
#include "banz/core/chain/step_levels.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace banz::core::decoder {
namespace {

// The sum's three TPC slots, the last of the sixteen; the launches signal slot 0.
constexpr chain::SumChainSobs kSumSlots{13, 14, 15};

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "decoder chain: " + why;
    return false;
}

bool sum_plan(const StepRecorder& rec, const std::vector<uint64_t>& points, const ChainLink& link, uint32_t world,
              uint32_t rows, chain::SumChainPlan& p, std::string* err) {
    const uint64_t values = rec.sums().front().values;
    for (const StepRecorder::Sum& s : rec.sums()) {
        if (s.values != values) return fail(err, "sums of different sizes in one step");
    }
    p.world_size    = world;
    p.max_rows      = rows;
    p.ring_banks    = chain::kSumChainRingBanks;
    p.max_sum_bytes = static_cast<uint32_t>(link.card.small_rx_peer_stride_bytes);
    p.sum_elems     = static_cast<uint32_t>(values);
    p.sums_per_step = static_cast<uint32_t>(rec.sums().size()) *
                      std::max(1u, chain::step_list_sum_parts(p.sum_elems, p.max_sum_bytes));
    p.num_tpc       = link.backend.num_tpc;
    p.sobs          = kSumSlots;
    p.reduce        = link.reduce;
    for (size_t i = 0u; i < points.size(); ++i) p.point[i] = {points[i], points[i]};
    return true;
}

// Launches a chain holds with small images: a packed image of a step's matrix rows can still pass the compiler's limit
// of 64 MiB an image, and one more submit costs less than a launch.
constexpr uint32_t kSmallImageLaunches = 640u;

// `small` (BANZ_CHAIN_DELTA_COMPACTION): register deltas in place of whole packets, so every step size has room. Only
// for chains the host never patches; a sum's sites are whole packets.
ge::ChainBuildOptions chain_options(bool small, const ChainForm& form) {
    ge::ChainBuildOptions o        = chain::step_chain_options({});
    o.rotate_single_box_tpc        = form.rotate;
    o.enable_qman_delta_compaction = small;
    if (form.b2b) o.enable_mme_b2b_no_eb = true;
    return o;
}

}  // namespace

bool step_levels_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DECODER_STEP_LEVELS");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

uint32_t StepRecorder::groups() const noexcept {
    size_t n = 0u;
    for (const chain::StepListPiece& p : pieces_) n += p.groups.size();
    return static_cast<uint32_t>(n);
}

bool StepRecorder::no(std::string* err) { return fail(err, "only single launches are recorded"); }

// The launch with the memory it reads and writes, where levels are asked for and its kernel and tensors are known.
chain::StepListOp StepRecorder::listed(const ge::ChainOpSpec& op) const {
    chain::StepListOp one;
    one.op = op;
    if (!how_.levels) return one;
    if (op.engine_group == ge::kScalGroupMme) {
        const auto f = ge::mme_footprint::footprint(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c);
        for (const auto& s : f.reads) one.reads.push_back({s.lo, s.hi});
        for (const auto& s : f.writes) one.writes.push_back({s.lo, s.hi});
        one.known = f.unknown.empty();
        return one;
    }
    const auto writes = how_.writes.find(op.tpc.kernel_text_hbm_va);
    one.known         = writes != how_.writes.end() && writes->second.size() >= op.tpc.tensors.size();
    for (size_t i = 0u; one.known && i < op.tpc.tensors.size(); ++i) {
        chain::StepListRange at;
        one.known = ge::chain_record::tpc_tensor_span(op.tpc.tensors[i], at.lo, at.hi);
        (writes->second[i] ? one.writes : one.reads).push_back(at);
    }
    return one;
}

void StepRecorder::keep(ge::ChainOpSpec op) {
    if (!how_.edit || how_.edit(op)) pieces_.back().groups.push_back({listed(op)});
}

void StepRecorder::keep_groups(const LaunchGroups& groups) {
    for (const auto& group : groups) {
        pieces_.back().groups.emplace_back();
        for (ge::ChainOpSpec op : group) {
            if (!how_.edit || how_.edit(op)) pieces_.back().groups.back().push_back(listed(op));
        }
        if (how_.edit && pieces_.back().groups.back().empty()) pieces_.back().groups.pop_back();
    }
}

bool StepRecorder::launch_tpc_sync(const ge::TpcLaunchParams& params, ge::LaunchTimingUs*, std::string*) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc;
    op.tpc          = params;
    keep(std::move(op));
    return true;
}

bool StepRecorder::launch_mme_sync(const ge::MmeDescriptorTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c,
                                   ge::LaunchTimingUs*, std::string* err) {
    if (how_.cut.takes(tmpl.key)) return keep_cut(tmpl.key, a, b, c, err);
    templates_.push_back(tmpl);
    keep(chain::mme_op(&templates_.back(), a, b, c, 0u, -1));
    return true;
}

const ge::MmeDescriptorTemplate* StepRecorder::cut_template(const ge::MmeShapeKey& key, std::string* err) {
    const ge::MmeDescriptorTemplate*& kept = cut_templates_[key];
    if (kept != nullptr) return kept;
    ge::NativeMmeCompileResult made = ge::compile_gaudi2_mme_descriptor(key);
    if (!made.ok || !ge::validate_gaudi2_mme_desc(made.tmpl, err)) {
        fail(err, "no descriptor for a piece of " + std::to_string(key.n) + " outputs: " + made.error);
        return nullptr;
    }
    templates_.push_back(std::move(made.tmpl));
    return kept = &templates_.back();
}

// The pieces of one product, side by side: the weights lie output by output (FP8, k a row), the results are FP32.
bool StepRecorder::keep_cut(const ge::MmeShapeKey& key, uint64_t a, uint64_t b, uint64_t c, std::string* err) {
    LaunchGroups group(1u);
    for (uint32_t first = 0u; first < key.n; first += how_.cut.outputs) {
        const ge::MmeDescriptorTemplate* tmpl = cut_template(how_.cut.piece(key, first), err);
        if (tmpl == nullptr) return false;
        group.front().push_back(chain::mme_op(tmpl, a, b + uint64_t(first) * key.k, c + uint64_t(first) * 4u, 0u, -1));
        ++cut_pieces_;
    }
    keep_groups(group);
    return true;
}

bool StepRecorder::sum(uint64_t va, uint64_t values, std::string* err) {
    if (pieces_.back().groups.empty()) return fail(err, "a sum with no launch before it");
    pieces_.back().sum_after = true;
    sums_.push_back({va, values});
    pieces_.emplace_back();
    return true;
}

bool StepRecorder::take(std::vector<chain::StepListPiece>& pieces, std::vector<uint64_t>& points, std::string* err) {
    points.clear();
    for (size_t i = 0u; i < sums_.size(); ++i) {
        const auto at = std::find(points.begin(), points.end(), sums_[i].va);
        pieces_[i].sum_point = static_cast<uint32_t>(at - points.begin());
        if (at == points.end()) points.push_back(sums_[i].va);
    }
    if (points.size() > 2u) return fail(err, "sums in more than two buffers");
    if (pieces_.back().groups.empty()) pieces_.pop_back();
    if (how_.levels) for (chain::StepListPiece& p : pieces_) chain::level_groups(p.groups);
    pieces = std::move(pieces_);
    return !pieces.empty() || fail(err, "a step without launches");
}

bool StepChains::build(StepRecorder& rec, ChainLink& link, uint32_t world, uint32_t rows, std::string* err, const ChainForm& form) {
    std::vector<chain::StepListPiece> pieces;
    std::vector<uint64_t>             points;
    chain::SumChainPlan               plan{};
    if (!rec.take(pieces, points, err)) return false;
    groups_ = 0u;
    for (const chain::StepListPiece& p : pieces) groups_ += static_cast<uint32_t>(p.groups.size());
    if (!rec.sums().empty() && !sum_plan(rec, points, link, world, rows, plan, err)) return false;
    chain::StepListOptions how{};
    how.order          = form.own_order ? form.order : chain::step_list_order_of(link.mode);
    how.sums_per_chain = link.sums_per_chain;
    const bool small      = rec.sums().empty() && chain_delta_compaction() && !form.whole;
    const bool auto_split = !form.lay && form.submit == 0u;
    uint32_t   limit      = small ? kSmallImageLaunches : 0u;
    if (form.submit > 0u) limit = form.submit;
    std::vector<chain::StepListChain> chains;
    for (;;) {
        how.launches_per_chain = limit;
        chains.clear();
        staged_.clear();
        std::string attempt_err;
        const bool laid = form.lay
                              ? form.lay(pieces, how.launches_per_chain, chains, &attempt_err)
                              : chain::build_step_list_chains(pieces, plan, link.card, how, chains, &attempt_err);
        const bool staged =
            laid && chain::stage_step_list_chains(chains, link.backend, link.arena, chain_options(small, form), world,
                                                  staged_, &attempt_err);
        if (staged) break;
        const bool ecb_overflow = attempt_err.find("64MiB") != std::string::npos ||
                                  attempt_err.find("static ECB") != std::string::npos ||
                                  attempt_err.find("ecb_list overflow") != std::string::npos;
        if (auto_split && ecb_overflow) {
            const uint32_t next_limit = (limit == 0u) ? (kSmallImageLaunches / 2u) : (limit / 2u);
            if (next_limit >= 80u) {
                std::fprintf(stderr, "[INFO] decoder chain: %u rows: splitting chain limit %u -> %u after %s\n",
                             rows, limit, next_limit, attempt_err.c_str());
                limit = next_limit;
                continue;
            }
        }
        if (err != nullptr) *err = attempt_err;
        return false;
    }
    for (const chain::StepListChain& c : chains) launches_ += c.launches, sums_ += c.sums;
    return true;
}

void StepChains::drop(ChainLink& link) noexcept {
    for (chain::StepListStaged& s : staged_) {
        chain::release_hbm_images(link.backend, s.chain);
        chain::release_host_images(link.arena, s.chain);
    }
    *this = StepChains{};
}

bool StepChains::run(ChainLink& link, std::string* err) {
    chain::StepWalkRules rules{};
    rules.timeout_ms = link.timeout_ms;
    chain::StepWalk w(link.backend, link.queue, rules);
    if (!chain::launch_step_list_chains(staged_.data(), staged_.size(), link.card, w, err)) {
        w.give_up();
        return false;
    }
    if (w.wait(err)) return true;
    link.queue.fault();
    if (link.card.abort_collective_fn) link.card.abort_collective_fn("decoder chain: the wait for a step failed");
    return false;
}

}  // namespace banz::core::decoder
