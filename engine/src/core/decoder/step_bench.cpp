// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/step_bench.hpp"

#include "decoder_shape.hpp"

#include "banz/core/decoder/decoder_routes.hpp"
#include "banz/core/player/step_text.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>

namespace banz::core::decoder {
namespace {

using player::Kind;
using player::Variant;

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "step bench: " + why;
    return false;
}

const Variant* part_of(const Variant& v, Kind kind) {
    for (const Variant* p : player::parts_of(v)) if (p->kind == kind) return p;
    return nullptr;
}

}  // namespace

StepBench::StepBench(DecoderRank& rank, LaunchPort& port, std::unique_ptr<ChainLink> base, std::unique_ptr<ChainLink> trial)
    : StepFormer(rank, port), port_(port) {
    base_.link  = std::move(base);
    trial_.link = std::move(trial);
}

bool StepBench::find_step(std::span<const StepRow> rows, uint32_t logit_rows, std::string* err) {
    if (rank_.opts_.world != 1u || rank_.drafter_ != nullptr) return fail(err, "one card without a drafter");
    if (rank_.link_ == nullptr || base_.link == nullptr || trial_.link == nullptr) return fail(err, "steps have to run as chains");
    DecoderRank::RunRows run;
    step_ = rank_.shape_of(rows, logit_rows, run, err);
    if (step_ == nullptr) return false;
    asked_.assign(rows.begin(), rows.end());
    rows_       = std::move(run.rows);
    logit_rows_ = logit_rows;
    return true;
}

bool StepBench::show(std::string& out, std::string* err) {
    player::StepPlan plan;
    if (!today(plan, err)) return false;
    const player::PlaceNames names = places({});
    for (size_t g = 0u; g < plan.groups.size(); ++g) {
        for (const uint32_t j : plan.groups[g].jobs) {
            std::string line;
            player::launch_text(plan.jobs[j].op, kernels_, names, line);
            out += std::to_string(g) + (plan.jobs[j].known ? " " : " ? ") + plan.jobs[j].kind + " | " + line + "\n";
        }
    }
    return true;
}

void StepBench::learn(const StepRecorder& rec) {
    std::set<std::string> names;
    for (const player::Moved& m : all_buffers()) names.insert(player::layer_name(m.name).name);
    player::note_boxes(rec.recorded(), kernels_, largest_);
    facts_ = player::Facts{};
    player::read_facts(rec.recorded(), kernels_, largest_, facts_);
    facts_.rows     = step_->rows;
    facts_.sram_mib = static_cast<uint32_t>(rank_.opts_.sram_bytes >> 20u);
    facts_.tiles    = step_->attention != nullptr;
    facts_.buffers.assign(names.begin(), names.end());
    facts_.works = works_;
}

bool StepBench::survey(std::span<const StepRow> rows, uint32_t logit_rows, std::string* err) {
    if (!find_step(rows, logit_rows, err)) return false;
    StepRecorder rec(port_);
    if (!record(Variant{}, {}, false, rec, err)) return false;
    works_.clear();
    std::vector<std::string>          kinds;
    std::map<std::string, uint32_t>   at;
    std::vector<uint32_t>             groups;
    StepRecorder                      plain(port_);
    if (!kinds_of(Variant{}, kinds, err) || !record(Variant{}, {}, false, plain, err)) return false;
    const auto jobs = player::jobs_of(plain.recorded(), kernels_, groups);
    for (size_t i = 0u; i < jobs.size(); ++i) {
        const auto [it, fresh] = at.try_emplace(kinds[i], static_cast<uint32_t>(works_.size()));
        if (fresh) {
            std::vector<player::Job> parts;
            std::string              why;
            works_.push_back({kinds[i], 0u, jobs[i].matrix(), !jobs[i].matrix() && player::split_job(jobs[i], player::rows_dim(jobs[i]), 2u, kernels_, parts, why)});
        }
        ++works_[it->second].launches;
    }
    learn(rec);
    return true;
}

// The base leaves what the engine's own step left, after a run that left something else.
bool StepBench::base_holds(const player::Outputs& engine, bool results, std::string* err) {
    double ms = 0.0;
    if (!dirty(err) || !outputs(want_, err)) return false;
    if (results && player::compare(engine, want_).equal) return fail(err, "other tokens leave the same bytes: a lost launch would not be seen");
    if (!run(false, ms, err) || !outputs(want_, err)) return false;
    return !results || player::compare(engine, want_).equal || fail(err, "the base does not leave what the engine's own step leaves");
}

bool StepBench::take(std::span<const StepRow> rows, uint32_t logit_rows, std::string* err, bool results) {
    player::Outputs own;
    trial_.chains.drop(*trial_.link), moved_.clear();  // of the step before
    trial_.link->arena.give_back();
    if (!rank_.step(rows, logit_rows, port_, {}, {}, err)) return false;
    if (rank_.last_chains() == nullptr) return fail(err, "the engine ran the step launch by launch");
    if (!survey(rows, logit_rows, err) || !outputs(own, err)) return false;
    base_.chains.drop(*base_.link);
    base_.link->arena.give_back();
    const Variant      same;
    player::LaunchEdit none(same, kernels_);
    StepRecorder       rec(port_, how_of(same, none));
    return record(same, {}, false, rec, err) && base_.chains.build(rec, *base_.link, 1u, step_->rows, err) && base_holds(own, results, err);
}

std::string StepBench::unchanged(const Variant& v, const player::LaunchEdit& edit, const StepRecorder& rec) const {
    if (!edit.idle().empty()) return "changes no launch of this step: " + edit.idle();
    if (part_of(v, Kind::kCut) != nullptr && rec.pieces() == 0u) return "cuts no product of this step";
    if (part_of(v, Kind::kTile) != nullptr && tiles_->shape() == step_->attention->shape()) return "the same tiles as today";
    const bool deps = chain::step_list_order_of(base_.link->mode) == chain::StepListOrder::kDeps;
    const char* today = deps ? "deps" : rank_.step_levels_ ? "levels" : "plain";
    return v.kind == Kind::kOrder && v.what == today ? "today's order" : "";
}

bool StepBench::chains_of(const Asked& a, const Places& moved, StepRecorder& rec, std::string& illegal) {
    if (!trial_.chains.build(rec, *trial_.link, 1u, step_->rows, &illegal, laid(a, moved))) return false;
    const bool same = a.record.kind == Kind::kSubmit && moved.empty() && built_.groups == 0u && trial_.chains.chains() == base_.chains.chains();
    return !same || (illegal = "the same number of submits as today", false);
}

bool StepBench::build(const Variant& v, std::string& illegal, std::string* err) {
    if (step_ == nullptr) return fail(err, "a variant before a step");
    trial_.chains.drop(*trial_.link);
    trial_.link->arena.give_back();
    illegal.clear();
    built_ = Built{}, moved_.clear(), says_ = v.text;
    Asked a;
    if (!take_apart(v, a, illegal)) return true;
    record_ = a.record.text;
    if (!ready(a, moved_, illegal) || (a.from_file && !places_proved(a, moved_, illegal))) return true;
    const bool         ruled = a.rules.asked() || a.from_file;
    player::LaunchEdit edit(a.record, kernels_);
    made_ = std::make_unique<StepRecorder>(port_, how_of(a.record, edit, ruled));
    StepRecorder& rec = *made_;
    if (!record(a.record, moved_, true, rec, &illegal)) return true;
    illegal = unchanged(a.record, edit, rec);
    if (illegal.empty() && !chains_of(a, moved_, rec, illegal) && illegal.empty()) illegal = "its chains do not build";
    return true;
}

bool StepBench::file_text(std::string& out, std::string* err) {
    if (built_.plan.jobs.empty()) return fail(err, "this form was not built by the rules");
    Variant record;
    if (!player::parse_variant(record_, record, err)) return false;
    player::LaunchEdit edit(record, kernels_);
    StepRecorder       rec(port_, how_of(record, edit, true));
    if (!this->record(record, moved_, true, rec, err)) return false;
    player::StepFile      f;
    std::vector<uint32_t> groups;
    std::string           why;
    f.says = says_, f.record = record_;
    for (const player::Moved& m : moved_) {
        const bool chip = m.to >= rank_.opts_.sram_base && m.to < rank_.opts_.sram_base + rank_.opts_.sram_bytes;
        f.places.push_back({m.name, chip, m.to - (chip ? rank_.opts_.sram_base : room_va_)});
    }
    if (!player::lines_of_plan(built_.plan, player::jobs_of(rec.recorded(), kernels_, groups), kernels_, places(moved_), f, why)) return fail(err, why);
    return out = player::step_file_text(f), true;
}

bool StepBench::today(player::StepPlan& out, std::string* err) {
    std::vector<std::string> kinds;
    const Variant            same;
    player::LaunchEdit       none(same, kernels_);
    StepRecorder             plain(port_, how_of(same, none, true));
    shown_ = std::make_unique<StepRecorder>(port_, how_of(same, none));
    StepRecorder& rec = *shown_;
    if (!kinds_of(same, kinds, err) || !record(same, {}, false, plain, err) || !record(same, {}, false, rec, err)) return false;
    // The levels put the launches into another order: a launch is found again by its text.
    const player::PlaceNames           names = places({});
    std::map<std::string, std::string> kind;
    std::vector<uint32_t>              groups;
    std::string                        line;
    const auto                         jobs = player::jobs_of(plain.recorded(), kernels_, groups);
    for (size_t i = 0u; i < jobs.size() && i < kinds.size(); ++i) player::launch_text(jobs[i].op, kernels_, names, line), kind[line] = kinds[i];
    out      = player::StepPlan{};
    out.jobs = player::jobs_of(rec.recorded(), kernels_, groups);
    for (player::Job& j : out.jobs) player::launch_text(j.op, kernels_, names, line), j.kind = kind[line];
    for (uint32_t g = 0u; g + 1u < groups.size(); ++g) {
        std::vector<uint32_t> all(groups[g + 1u] - groups[g]);
        std::iota(all.begin(), all.end(), groups[g]);
        out.groups.push_back({std::move(all), g == 0u ? std::vector<uint32_t>{} : std::vector<uint32_t>{g - 1u}});
    }
    return !out.jobs.empty() || fail(err, "a step without launches");
}

bool StepBench::measure(uint32_t rounds, std::string* err) {
    player::StepPlan plan;
    prices_.clear();
    if (!today(plan, err)) return false;
    std::map<std::string, std::vector<double>> us;
    std::vector<const player::Job*>            order(plan.jobs.size());
    for (const player::Job& j : plan.jobs) order[j.origin] = &j;
    double least[2] = {1e9, 1e9};
    for (uint32_t r = 0u; r < rounds; ++r) {
        for (const player::Job* j : order) {
            const auto from = std::chrono::steady_clock::now();
            const auto& op  = j->op;
            const bool ok   = j->matrix() ? port_.launch_mme_sync(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, nullptr, err) : port_.launch_tpc_sync(op.tpc, nullptr, err);
            if (!ok) return false;
            const double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count();
            us[j->kind].push_back(t), least[j->matrix()] = std::min(least[j->matrix()], t);
        }
    }
    for (auto& [kind, all] : us) {
        std::sort(all.begin(), all.end());
        prices_[kind] = std::max(0.5, all[all.size() / 2u] - least[kind.rfind("matrix", 0u) == 0u] + 0.5);
    }
    return true;
}

bool StepBench::run(bool trial, double& ms, std::string* err) {
    Side& side = trial ? trial_ : base_;
    return side.chains.chains() == 0u ? fail(err, "a run without chains") : timed_run(side.chains, *side.link, ms, err);
}

bool StepBench::dirty(std::string* err) {
    double ms = 0.0;
    // Buffers with a place of their own are not the base's: only the variant itself puts other values there.
    const bool own = !moved_.empty() && trial_.chains.chains() > 0u;
    return put_tokens(rows_, true, err) && run(false, ms, err) && (!own || run(true, ms, err)) && put_tokens(rows_, false, err);
}

bool StepBench::outputs(player::Outputs& out, std::string* err) { return StepFormer::outputs(rows_, logit_rows_, out, err); }

player::Bench StepBench::bench() {
    player::Bench b;
    b.build   = [this](const Variant& v, std::string& illegal, std::string* err) { return build(v, illegal, err); };
    b.run     = [this](bool trial, double& ms, std::string* err) { return run(trial, ms, err); };
    b.dirty   = [this](std::string* err) { return dirty(err); };
    b.outputs = [this](player::Outputs& out, std::string* err) { return outputs(out, err); };
    return b;
}

}  // namespace banz::core::decoder
