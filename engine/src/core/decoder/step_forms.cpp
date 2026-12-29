// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/step_forms.hpp"

#include "decoder_shape.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string_view>
#include <utility>

namespace banz::core::decoder {
namespace {

std::string read_file(const std::filesystem::path& path) {
    std::ifstream     in(path, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

bool part_of(const std::string& form, const std::string& rule) { return form.rfind(rule, 0u) == 0u || form.find("+ " + rule) != std::string::npos; }

}  // namespace

std::string step_forms_folder() {
    const char* v = std::getenv("BANZ_CORE_DECODER_STEP_FORMS");
    return v != nullptr ? v : "";
}

StepFormCheck step_forms_check() noexcept {
    const char*            v = std::getenv("BANZ_CORE_DECODER_STEP_FORMS_CHECK");
    const std::string_view s = v != nullptr ? v : "";
    return s == "1" ? StepFormCheck::kBytes : s == "fast" ? StepFormCheck::kFast : StepFormCheck::kOff;
}

std::unique_ptr<StepForms> StepForms::open(DecoderRank& rank, const LaunchPort& port, const std::string& folder, std::string& why) {
    std::string chosen = folder;
    if (rank.opts_.world != 1u) {
        const std::string rank_dir  = folder + "/rank_" + std::to_string(rank.opts_.rank);
        const std::string world_dir = folder + "/world_" + std::to_string(rank.opts_.world);
        std::error_code   ec;
        if (std::filesystem::is_directory(rank_dir, ec) && !ec) {
            chosen = rank_dir;
        } else if (ec.clear(), std::filesystem::is_directory(world_dir, ec) && !ec) {
            chosen = world_dir;
        } else {
            return why = "multi-card step forms require a rank_<r> or world_<W> folder", nullptr;
        }
    }
    std::error_code                    bad;
    std::vector<std::filesystem::path> files;
    for (std::filesystem::directory_iterator at(chosen, bad), end; !bad && at != end; at.increment(bad)) {
        if (at->path().extension() == ".txt") files.push_back(at->path());
    }
    if (bad) return why = "no folder " + chosen, nullptr;
    std::sort(files.begin(), files.end());
    std::unique_ptr<StepForms> out(new StepForms(rank, port));
    out->rooms_stay_ = true;
    out->check_      = step_forms_check();
    out->by_rows_    = step_forms_by_rows();
    out->row_bucket_ = step_forms_row_bucket();
    for (const std::filesystem::path& path : files) {
        const std::string text = read_file(path), name = path.filename().string();
        std::string       no;
        if (text.rfind("foundry 1\n", 0u) != 0u) continue;
        if (!out->add(chosen, name, text, no)) std::fprintf(stderr, "[STEP_FORM] file=%s left out: %s\n", name.c_str(), no.c_str());
    }
    if (out->forms_.empty()) return why = "no file in " + folder + " can be used", nullptr;
    std::fprintf(stderr, "[STEP_FORM] on: %zu files\n", out->forms_.size());
    return out;
}

bool StepForms::add(const std::string& folder, const std::string& name, const std::string& text, std::string& why) {
    Form f;
    f.name          = name;
    f.ask.from_file = f.ask.more = true;
    if (!player::read_step_file(text, f.ask.file, &why) || !player::parse_variant(f.ask.file.record, f.ask.record, &why)) return false;
    if (check_ == StepFormCheck::kOff && (part_of(f.ask.file.record, "drop ") || part_of(f.ask.file.says, "drop "))) return why = "it leaves a launch out: a planted fault, for the check only", false;
    if (!place_builds(folder, f.ask, why)) return false;
    if (!rules_of(f, why)) std::fprintf(stderr, "[STEP_FORM] file=%s gives no rules: %s\n", name.c_str(), why.c_str());
    read_size(f);
    forms_.push_back(std::move(f));
    return true;
}

bool StepForms::place_builds(const std::string& folder, const Asked& ask, std::string& why) {
    for (const player::Variant* p : player::parts_of(ask.record)) {
        if (p->kind != player::Kind::kKernel || kernel_va(p->what, p->to) != 0u) continue;
        const std::string path = folder + "/builds/" + p->to + "/" + p->what + ".o";
        const auto        img  = ge::load_tpc_elf_text(path, p->what, /*reject_rodata=*/true);
        if (!img.has_value()) return why = "no kernel build " + path, false;
        if (!place_kernel(p->what, p->to, *img, &why)) return false;
    }
    return true;
}

// Whether the step has every launch of the file; its buffers stand aside, so nothing is placed for a file that does not fit.
bool StepForms::fits(const Form& f, Places& moved, std::string& why) {
    if (!file_places(f.ask.file, moved, why, false)) return false;
    player::LaunchEdit edit(f.ask.record, kernels_);
    StepRecorder       rec(card_, how_of(f.ask.record, edit, true));
    if (!record(f.ask.record, moved, false, rec, &why)) return false;
    if (!edit.idle().empty()) return why = "changes no launch of this step: " + edit.idle(), false;
    Places aside = moved;
    for (player::Moved& m : aside) m.to = m.from;
    return plan_of(f.ask, aside, rec.recorded(), why);
}

bool StepForms::make(const Asked& ask, DecoderRank::Shape& s, ChainLink& link, std::string& why) {
    Places moved;
    if (!ready(ask, moved, why) || !places_proved(ask, moved, why)) return false;
    player::LaunchEdit edit(ask.record, kernels_);
    StepRecorder       rec(card_, how_of(ask.record, edit, true));
    built_ = Built{};
    if (!record(ask.record, moved, true, rec, &why)) return false;
    const bool made = s.chains.build(rec, link, rank_.opts_.world, s.rows, &why, laid(ask, moved)) && (built_.launches > 0u || (why = "nothing was laid out and proved", false));
    built_.plan     = player::StepPlan{};  // its matrix jobs go with their recorder
    if (!made) s.chains.drop(link);
    return made;
}

// The rows a file's step has, and those with logits: the sizes of the tokens it reads and of the logits it writes.
void StepForms::read_size(Form& f) {
    const auto last = [](const std::string& launch, const char* name) {
        const size_t at = launch.find(name), end = launch.find(']', at), comma = launch.rfind(',', end), open = launch.find('[', at);
        if (at == std::string::npos || end == std::string::npos || open > end) return 0u;
        const bool rows = std::string_view(name) == "step.token_ids[";  // a single row has no size of its own
        if (comma == std::string::npos || comma < open) return rows ? static_cast<uint32_t>(std::strtoul(launch.c_str() + open + 1u, nullptr, 10)) : 1u;
        return static_cast<uint32_t>(std::strtoul(launch.c_str() + comma + 1u, nullptr, 10));
    };
    for (const auto& group : f.ask.file.groups) {
        for (const player::StepFile::Line& l : group) f.rows = std::max(f.rows, last(l.launch, "step.token_ids[")), f.logit_rows = std::max(f.logit_rows, last(l.launch, "step.logits["));
    }
}

// What the file says it was made by, as an ask of its own.
bool StepForms::rules_of(Form& f, std::string& why) const {
    player::Variant says;
    if (!player::parse_variant(f.ask.file.says, says, &why)) return false;
    player::Variant kept;
    kept.kind = player::Kind::kStack;
    for (const player::Variant* v : player::parts_of(says)) {
        if (v->kind != player::Kind::kBox && v->kind != player::Kind::kCut && v->kind != player::Kind::kTile) kept.parts.push_back(*v);
    }
    if (!take_apart(kept, f.rules, why)) return false;
    if (!f.rules.rules.asked()) return why = "it was made without the rules", false;
    return f.rules.spare = true;
}

// The files with rules, the nearest first: a prompt piece takes a prompt piece's, writers those of the nearest number of rows.
std::vector<const StepForms::Form*> StepForms::nearest(const DecoderRank::Shape& s) const {
    const auto far = [this, &s](const Form* f) {
        return step_form_distance(f->rows, f->logit_rows, s.rows, s.logit_rows, by_rows_, row_bucket_);
    };
    std::vector<const Form*> out;
    for (const Form& f : forms_) if (f.rules.spare) out.push_back(&f);
    std::stable_sort(out.begin(), out.end(), [&](const Form* a, const Form* b) { return far(a) < far(b); });
    return out;
}

// The rules that name a launch or a buffer this step does not have: they change nothing here.
std::string StepForms::skipped(const Asked& a) {
    std::vector<std::string> kinds;
    std::string              out, why;
    if (!kinds_of(a.record, kinds, &why)) return "";
    std::set<std::string> have(kinds.begin(), kinds.end()), buffers;
    for (const player::Moved& m : all_buffers()) buffers.insert(player::layer_name(m.name).name);
    const auto miss = [&](const char* rule, const std::string& name, const std::set<std::string>& all) {
        if (name != "*" && all.count(name) == 0u) out += (out.empty() ? "" : ", ") + std::string(rule) + " " + name;
    };
    for (const auto& split : a.rules.splits) miss("split", split.kind, have);
    for (const std::string& name : a.rules.late) miss("late", name, have);
    for (const std::string& name : a.rules.free) miss("waits", name, have);
    for (const std::string& name : a.moves) miss("move", name, buffers);
    return out;
}

// What `chains` leave of the step's rows after a run over other tokens (`others`: what that one leaves), and the shortest of its runs.
bool StepForms::played(StepChains& chains, ChainLink& link, const std::vector<StepRow>& rows, player::Outputs& others, player::Outputs& out, double& ms, std::string& why) {
    double once = 0.0;
    if (!put_tokens(rows, true, &why) || !timed_run(chains, link, once, &why) || !outputs(rows, step_->logit_rows, others, &why) || !put_tokens(rows, false, &why)) return false;
    ms = std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < kCheckRuns; ++i) {
        if (!timed_run(chains, link, once, &why)) return false;
        ms = std::min(ms, once);
    }
    return outputs(rows, step_->logit_rows, out, &why);
}

// Today's chains and the form over the same rows, nobody's chat in the memory yet: every byte they leave has to be the same.
bool StepForms::checked(DecoderRank::Shape& s, ChainLink& link, const std::vector<StepRow>& rows, std::string& why) {
    const player::Variant same;
    player::LaunchEdit    none(same, kernels_);
    StepRecorder          rec(card_, how_of(same, none));
    StepChains            today;
    player::Outputs       others, want, got, unused;
    double                was = 0.0, now = 0.0;
    const auto*           last = std::exchange(rank_.last_, &s);
    auto                  at   = std::exchange(rank_.last_at_, {});
    const bool            ran  = record(same, {}, false, rec, &why) && today.build(rec, link, 1u, s.rows, &why) && played(today, link, rows, others, want, was, why) &&
                     played(s.chains, link, rows, unused, got, now, why);
    today.drop(link);
    rank_.last_ = last, rank_.last_at_ = std::move(at);
    if (!ran) return why = "check: " + why, false;
    if (player::compare(others, want).equal) return why = "check: other tokens leave the same bytes, so it would see nothing", false;
    if (!player::compare(want, got).equal) {
        std::fprintf(stderr, "[STEP_FORM] rows=%u logits=%u THE FORM LEAVES OTHER BYTES than today's step: it is not used\n", s.rows, s.logit_rows);
        return why = "check: other bytes than today's step", false;
    }
    char line[96];
    std::snprintf(line, sizeof(line), "today %.2f ms, form %.2f ms", was, now);
    if (check_ == StepFormCheck::kFast && now > was) return why = std::string("check: slower, ") + line, false;
    std::fprintf(stderr, "[STEP_FORM] rows=%u logits=%u checked: equal bytes, %s\n", s.rows, s.logit_rows, line);
    return true;
}

bool StepForms::taken(const DecoderRank::Shape& s, const Form& f, const char* how, const std::string& without) const {
    std::fprintf(stderr, "[STEP_FORM] rows=%u logits=%u %s=%s launches=%u own=%u groups=%u waits=%u submits=%u room=%.1f MiB, places and waits proved%s%s\n", s.rows, s.logit_rows, how,
                 f.name.c_str(), built_.launches, built_.more, built_.groups, built_.waits, s.chains.chains(), double(rooms_bytes_) / double(1u << 20u),
                 without.empty() ? "" : "; not in this step: ", without.c_str());
    return true;
}

bool StepForms::build(DecoderRank::Shape& s, ChainLink& link, const std::vector<StepRow>& rows) {
    step_ = &s;
    std::string all, why;
    const auto  holds = [&](const Asked& ask) {
        if (!make(ask, s, link, why)) return false;
        if (check_ == StepFormCheck::kOff || checked(s, link, rows, why)) return true;
        return s.chains.drop(link), false;
    };
    const auto no = [&](const char* how, const Form& f) { all += (all.empty() ? "" : "; ") + std::string(how) + f.name + ": " + why.substr(0u, 500u), why.clear(); };
    for (const Form& f : forms_) {
        Places aside;
        if (fits(f, aside, why) && holds(f.ask)) return taken(s, f, "file", "");
        no("", f);
    }
    for (const Form* f : nearest(s)) {
        if (holds(f->rules)) return taken(s, *f, "rules", skipped(f->rules));
        const bool slow = why.rfind("check: slower", 0u) == 0u;  // measured on this very step: the other files' rules are farther from it
        no("rules of ", *f);
        if (slow) break;
    }
    std::fprintf(stderr, "[STEP_FORM] rows=%u logits=%u as today: %s\n", s.rows, s.logit_rows, all.c_str());
    return false;
}

void StepForms::too_late(const DecoderRank::Shape& s) const {
    std::fprintf(stderr, "[STEP_FORM] rows=%u logits=%u as today: met after the start\n", s.rows, s.logit_rows);
}

}  // namespace banz::core::decoder
