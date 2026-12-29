// SPDX-License-Identifier: Apache-2.0
// The step player on one card (engine/include/banz/core/player): a row decoder with its real pack loaded once, real text in
// its chats, and each asked step run in hundreds of forms, one thing changed at a time. A bench: it serves nobody.
//
//   banz_step_player --spec SPEC.json --pack DIR --elfs DIR --tokens FILE --steps 12,96,p4096 [options]
//   banz_step_player ... --dry      no card: every variant recorded, placed, compiled into chains; nothing runs
//
// --steps      steps to play: N = N rows with logits, over up to --chats chats near --depth tokens; NcM = over M chats, as
//              when M chats check drafts of N/M rows each; pN = a prompt piece of --rows rows behind N tokens of one chat
// --builds     TAG=DIR[,TAG=DIR...]: other builds of the kernels, <DIR>/<kernel>.o; a file equal to today's is left out
// --list FILE  variants (core/player/variant.hpp) in place of the automatic list; --kinds a,b keeps these kinds only
// --first a,b  kernels whose variants, and whose chains, come before all others
// --skeleton A,B,..  launch lists written by hand (core/player/skeleton.hpp) timed against the first; needs --elfs alone. SPEED ONLY
// --runs N     timed runs a side (20); --bar X: logits this far off are still "close" (0: byte for byte)
// --seconds N  no new variant after so many seconds from the first one; the steps share the time
// --out FILE   a line of JSON a variant; the table goes to stdout, sorted by ms saved
// --foundry DIR  a search that stacks changes (core/player/forge_search.hpp), its table and the best form of each step in DIR; the steps take
//              turns of --slice N seconds (60) until --seconds, --tries N ends it sooner; --key TEXT: what a table's lines must come from;
//              --known FILE: variants that won alone before. SIGTERM ends it after the try that runs
// --show FILE  no play: today's launches of each step by name into FILE.<step>
// --world N    cards of a model that runs on several (0: the spec's own default); --parts N: chains of a step that are played, the
//              most frequent first (12)
// The spec alone says how a model runs: a row decoder's step is recorded launch by launch and played whole; any other model's
// step is planned by the fused lowering and played chain by chain, without a card for now (all its cards are needed).
// FILE of --tokens: int32 tokens of a real text, long enough for the deepest step. Exit: 0 played and the controls held,
// 1 a failure, 5 a control failed (then no line of the table counts).
#include "banz/core/decoder/step_bench.hpp"
#include "banz/core/player/chain_bench.hpp"
#include "banz_decoder_card.hpp"
#include "banz_decoder_nocard.hpp"
#include "banz_step_player_chains.hpp"
#include "banz_step_player_foundry.hpp"
#include "banz_step_player_skeleton.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>

namespace {

namespace dec   = banz::core::decoder;
namespace dcard = banz::decoder_card;
namespace pl    = banz::core::player;
using Clock     = std::chrono::steady_clock;

struct Options {
    std::string spec, pack, elfs, tokens, steps = "12", builds, list, kinds, first, skeleton, out, show, foundry, key = "none", known, bar = "0";
    uint32_t    context = 49152u, chats = 16u, rows = 256u, depth = 1024u, runs = 20u, seconds = 300u, world = 0u, parts = 12u, slice = 60u, tries = 0u;
    bool        dry = false;
};

bool parse(int argc, char** argv, Options& o) {
    const std::map<std::string, std::string Options::*> texts{{"--spec", &Options::spec}, {"--pack", &Options::pack},
        {"--elfs", &Options::elfs}, {"--tokens", &Options::tokens}, {"--steps", &Options::steps}, {"--builds", &Options::builds},
        {"--list", &Options::list}, {"--kinds", &Options::kinds}, {"--first", &Options::first}, {"--skeleton", &Options::skeleton}, {"--out", &Options::out}, {"--show", &Options::show},
        {"--foundry", &Options::foundry}, {"--key", &Options::key}, {"--known", &Options::known}, {"--bar", &Options::bar}};
    const std::map<std::string, uint32_t Options::*> numbers{{"--context", &Options::context}, {"--chats", &Options::chats},
        {"--rows", &Options::rows}, {"--depth", &Options::depth}, {"--runs", &Options::runs}, {"--seconds", &Options::seconds}, {"--world", &Options::world},
        {"--parts", &Options::parts}, {"--slice", &Options::slice}, {"--tries", &Options::tries}};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dry") o.dry = true;
        else if (i + 1 < argc && texts.count(a) != 0u) o.*texts.at(a) = argv[++i];
        else if (i + 1 < argc && numbers.count(a) != 0u) o.*numbers.at(a) = static_cast<uint32_t>(std::stoul(argv[++i]));
        else return std::printf("[FAIL] argument %s\n", a.c_str()), false;
    }
    return (!o.spec.empty() || !o.skeleton.empty()) && !o.elfs.empty() && o.chats > 0u && o.rows >= 16u && o.runs > 0u;
}

std::vector<std::string> split(const std::string& text, char at) {
    std::vector<std::string> out;
    std::istringstream       in(text);
    for (std::string part; std::getline(in, part, at);) if (!part.empty()) out.push_back(part);
    return out;
}

std::string read_file(const std::string& path) {
    std::ifstream     f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

struct Play {
    std::string name;
    uint32_t    rows = 0u, behind = 0u;  // of a decode step: rows; of a piece: the tokens before it
    bool        piece = false;
    uint32_t    chats = 0u;  // of a decode step; 0: a row a chat as far as they go
};

bool steps_of(const Options& o, std::vector<Play>& out) {
    for (const std::string& name : split(o.steps, ',')) {
        Play              p{name, 0u, 0u, name[0] == 'p', 0u};
        const size_t      over   = name.find('c');
        const std::string number = name.substr(p.piece ? 1u : 0u, over == std::string::npos ? over : over - (p.piece ? 1u : 0u));
        const auto        digits = [](const std::string& t) { return !t.empty() && t.size() < 10u && t.find_first_not_of("0123456789") == std::string::npos; };
        if (!digits(number) || (over != std::string::npos && (p.piece || !digits(name.substr(over + 1u))))) return false;
        if (over != std::string::npos) p.chats = static_cast<uint32_t>(std::stoul(name.substr(over + 1u)));
        if (over != std::string::npos && (p.chats == 0u || p.chats > o.chats)) return false;
        (p.piece ? p.behind : p.rows) = static_cast<uint32_t>(std::stoul(number));
        if (p.piece ? p.behind + o.rows > o.context || p.behind % o.rows != 0u : p.rows == 0u || p.rows > o.rows) return false;
        out.push_back(p);
    }
    std::stable_sort(out.begin(), out.end(), [](const Play& a, const Play& b) { return !a.piece && b.piece; });
    std::stable_sort(out.begin(), out.end(), [](const Play& a, const Play& b) { return a.piece && b.piece && a.behind < b.behind; });
    return !out.empty();
}

// ---------------------------------------------------------------------------------------- the card, or none

struct Rank {
    dcard::Sums                         sums{1u};
    dec::CrewRank                       open;
    dcard::NoCard                       none;
    dec::DecoderRank*                   model = nullptr;
    banz::LaunchPort*                   port  = nullptr;
    std::unique_ptr<dec::ChainLink>     links[2];
    std::unique_ptr<dec::StepBench>     bench;
};

dec::RankOptions rank_options(const Options& o) {
    dec::RankOptions r;
    r.context = o.context, r.slots = o.chats, r.max_rows = std::max(o.rows, o.chats);
    r.row_buckets = true;
    return r;
}

bool open_dry(const Options& o, const ge::ModelGraphSpec& spec, const dec::PackSource& pack, Rank& r, std::string* err) {
    if (!r.none.open({spec, pack, o.elfs, nullptr}, rank_options(o), err)) return false;
    for (auto& l : r.links) l = dcard::NoCard::link();
    r.model = &r.none.model(), r.port = &r.none.port();
    return true;
}

bool open_card(const Options& o, const ge::ModelGraphSpec& spec, const dec::PackSource& pack, Rank& r, std::string* err) {
    const dcard::Model m{spec, pack, o.elfs};
    if (!ge::open_rank_cards_first(1u, *err) || !dcard::open_rank(m, rank_options(o), r.sums, r.open, err)) return false;
    r.model = r.open.model, r.port = r.open.port;
    ge::DirectScalCard& dev = static_cast<dcard::RankCard*>(r.open.owned.get())->card().dev();
    for (auto& l : r.links) {
        l       = std::make_unique<dec::ChainLink>();
        l->mode = banz::core::chain::tp_step_chain_mode();
        if (!dcard::bind_chain(*l, dev, nullptr, 1u, err)) return false;
    }
    return true;
}

// Other builds of the kernels this decoder names; a file with today's bytes is no variant.
bool place_builds(const Options& o, Rank& r, std::string* err) {
    for (const std::string& one : split(o.builds, ',')) {
        const size_t eq = one.find('=');
        if (eq == std::string::npos || eq == 0u) return *err = "--builds wants TAG=DIR, not " + one, false;
        uint32_t placed = 0u;
        for (const std::string& name : dec::decoder_kernel_names()) {
            const std::string        path = one.substr(eq + 1u) + "/" + name + ".o";
            const ge::TpcKernelSlot* slot = r.model->kernels().find(name);
            if (!std::ifstream(path).good() || slot == nullptr || !slot->loaded) continue;
            const auto img = ge::load_tpc_elf_text(path, name, /*reject_rodata=*/true);
            if (!img.has_value()) return *err = path + " is too large or holds .rodata", false;
            if (ge::TpcKernelRegistry::compute_code_hash(*img) == slot->code_hash) continue;
            if (!r.bench->place_kernel(name, one.substr(0u, eq), *img, err)) return false;
            std::printf("[INFO] build %s of %s\n", one.substr(0u, eq).c_str(), name.c_str());
            ++placed;
        }
        std::printf("[INFO] builds %s: %u kernels differ from today's\n", one.substr(0u, eq).c_str(), placed);
    }
    return true;
}

// ---------------------------------------------------------------------------------------- the play

// Prints one played variant and writes its line of JSON.
void say(const pl::Row& row, double seconds, bool dry, std::ofstream& out) {
    if (dry) {  // nothing ran: no word about results or times
        std::printf("[PLAY] %s | %s | %s | %.2f s%s%s\n", row.step.c_str(), row.variant.text.c_str(), row.verdict == pl::Verdict::kIllegal ? "illegal" : "built",
                    seconds, row.why.empty() ? "" : " | ", row.why.c_str());
        return;
    }
    if (out) out << pl::json(row) << std::endl;
    std::printf("[PLAY] %s | %s | %s | saved %.3f spread %.3f of %.3f ms | %.2f s%s%s\n", row.step.c_str(), row.variant.text.c_str(),
                pl::verdict_name(row.verdict), row.score.saved, row.score.spread, row.score.base_ms, seconds, row.why.empty() ? "" : " | ",
                row.why.c_str());
    std::fflush(stdout);
}

// The list asked for, or every variant the facts allow; the controls stay whatever --kinds keeps.
bool list_of(const Options& o, const pl::Facts& facts, std::vector<pl::Variant>& all, std::string* err) {
    if (!o.list.empty() && !pl::parse_list(read_file(o.list), all, err)) return false;
    if (o.list.empty()) all = pl::automatic_list(facts);
    const std::vector<std::string> kinds = split(o.kinds, ',');
    std::erase_if(all, [&](const pl::Variant& v) {
        const bool control = v.kind == pl::Kind::kSame || v.kind == pl::Kind::kDrop;
        return !kinds.empty() && !control && std::find(kinds.begin(), kinds.end(), v.text.substr(0u, v.text.find(' '))) == kinds.end();
    });
    const std::vector<std::string> first = split(o.first, ',');
    std::stable_partition(all.begin(), all.end(), [&](const pl::Variant& v) {
        return v.kind == pl::Kind::kSame || v.kind == pl::Kind::kDrop || std::find(first.begin(), first.end(), v.what) != first.end();
    });
    return !all.empty() || (*err = "an empty list", false);
}

class Session {
public:
    Session(const Options& o, Rank& r, std::vector<int32_t> text) : o_(o), r_(r), text_(std::move(text)), at_(o.chats, 0u) {}

    bool run(const std::vector<Play>& steps, std::string* err) {
        if (!survey(steps, err)) return false;
        std::ofstream out(o_.out);
        const auto    from = Clock::now();
        for (size_t i = 0u; i < steps.size(); ++i) {
            if (!taken(steps[i], err)) return false;
            if (!o_.show.empty()) {
                std::string text;
                if (!r_.bench->show(text, err)) return false;
                std::ofstream(o_.show + "." + steps[i].name) << text;
                continue;
            }
            const double all = double(o_.seconds) * double(i + 1u) / double(steps.size());
            if (!play(steps[i], from, all, out, err)) return false;
        }
        return true;
    }
    const std::vector<pl::Row>& rows() const noexcept { return played_; }

    // The foundry's turns over the steps, then the best forms of each once more; that part's time is kept free.
    bool forge(const std::vector<Play>& steps, banz::step_player::Forge& f, std::string* err) {
        if (!f.open(err) || !survey(steps, err)) return false;
        const auto   from = Clock::now();
        const double end  = o_.seconds - kFinishS * double(steps.size());
        for (size_t turn = 0u; !f.over() && (turn < steps.size() || since(from) < end); ++turn) {
            const Play&  p    = steps[turn % steps.size()];
            const double left = std::max(0.0, end - since(from));
            if (!taken(p, err) || !f.slice(p.name, std::min<double>(o_.slice, left), err)) return false;
        }
        for (const Play& p : steps) {
            if (banz::step_player::stop_asked() == 0 && (!taken(p, err) || !f.finish(p.name, err))) return false;
        }
        return true;
    }

private:
    static constexpr double kFinishS = 25.0;  // a step, for its best forms at the end

    // A survey reads no chat: a chat fed too deep has lost the window an earlier piece reads.
    bool survey(const std::vector<Play>& steps, std::string* err) {
        feeds_ = false;
        for (const Play& p : steps) {
            if (!ready(p, err) || !r_.bench->survey(rows_, logit_rows_, err)) return *err = "step " + p.name + ": " + *err, false;
        }
        feeds_ = !o_.dry;
        return true;
    }
    bool taken(const Play& p, std::string* err) {
        return (ready(p, err) && r_.bench->take(rows_, logit_rows_, err, !o_.dry)) || (*err = "step " + p.name + ": " + *err, false);
    }
    static double since(Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); }

    // `n` rows of a chat's text from `at` on, the last one first as a serving step has it: its logits are asked for.
    std::vector<dec::StepRow> piece(uint32_t chat, uint32_t at, uint32_t n) const {
        std::vector<dec::StepRow> rows;
        for (uint32_t i = 0u; i < n; ++i) rows.push_back({text_[at + i], int32_t(at + i), int32_t(chat)});
        std::rotate(rows.begin(), rows.end() - 1, rows.end());
        return rows;
    }

    // Feeds a chat its text up to `until` tokens, whole prompt pieces first; a deeper chat keeps what it has.
    bool feed(uint32_t chat, uint32_t until, std::string* err) {
        if (!feeds_) return true;
        for (uint32_t& at = at_[chat]; at < until;) {
            const uint32_t            n = std::min(o_.rows, until - at);
            if (!r_.model->step(piece(chat, at, n), 1u, *r_.port, {}, {}, err)) return false;
            at += n;
        }
        return true;
    }

    // The rows of a step, with the chats filled up to it. Chat c holds --depth + 37 c tokens: no two are at one place.
    bool ready(const Play& p, std::string* err) {
        rows_.clear();
        if (p.piece) {
            if (!feed(o_.chats - 1u, p.behind, err)) return false;
            rows_ = piece(o_.chats - 1u, p.behind, o_.rows);
            return logit_rows_ = 1u, true;
        }
        const uint32_t chats = p.chats > 0u ? std::min(p.chats, p.rows) : std::min(p.rows, std::max(1u, o_.chats - 1u)), each = (p.rows + chats - 1u) / chats;
        for (uint32_t c = 0u; c < chats && rows_.size() < p.rows; ++c) {
            const uint32_t behind = o_.depth + 37u * c;
            if (!feed(c, behind, err)) return false;
            for (uint32_t i = 0u; i < each && rows_.size() < p.rows; ++i) rows_.push_back({text_[behind + i], int32_t(behind + i), int32_t(c)});
        }
        return logit_rows_ = p.rows, true;
    }

    bool play(const Play& p, Clock::time_point from, double until, std::ofstream& out, std::string* err) {
        std::vector<pl::Variant> all;
        if (!list_of(o_, r_.bench->facts(), all, err)) return false;
        const auto&  c     = r_.bench->base_chains();
        const double begun = since(from);
        std::printf("[STEP] %s: %zu rows, %u launches in %u groups and %u submits, %zu variants\n", p.name.c_str(), rows_.size(), c.launches(),
                    c.groups(), c.chains(), all.size());
        size_t done = 0u;
        for (const pl::Variant& v : all) {
            if (since(from) > until) break;
            pl::Row    row;
            const auto t0 = Clock::now();
            row.step      = p.name;
            if (!pl::play_one(r_.bench->bench(), v, r_.bench->base(), {o_.dry ? 1u : o_.runs, std::stod(o_.bar)}, row, err)) {
                return *err = "step " + p.name + ", variant '" + v.text + "': " + *err + " (nothing more is played)", false;
            }
            played_.push_back(row);
            ++done;
            say(row, since(t0), o_.dry, out);
        }
        std::printf("[STEP] %s: %zu of %zu variants in %.1f s\n", p.name.c_str(), done, all.size(), since(from) - begun);
        return true;
    }

    const Options&            o_;
    Rank&                     r_;
    std::vector<int32_t>      text_;
    std::vector<uint32_t>     at_;  // tokens a chat holds
    std::vector<dec::StepRow> rows_;
    uint32_t                  logit_rows_ = 0u;
    bool                      feeds_ = false;
    std::vector<pl::Row>      played_;
};

bool text_of(const Options& o, uint32_t vocab, std::vector<int32_t>& out, std::string* err) {
    const std::string raw = read_file(o.tokens);
    out.resize(raw.size() / 4u);
    std::copy_n(raw.data(), out.size() * 4u, reinterpret_cast<char*>(out.data()));
    if (out.empty() || std::any_of(out.begin(), out.end(), [&](int32_t t) { return t < 0 || uint32_t(t) >= vocab; })) {
        return *err = "tokens " + o.tokens, false;
    }
    return true;
}

bool long_enough(const Options& o, const std::vector<Play>& steps, size_t tokens, std::string* err) {
    size_t need = 0u;
    for (const Play& p : steps) need = std::max<size_t>(need, p.piece ? p.behind + o.rows : o.depth + 37u * o.chats + p.rows);
    return need <= tokens || (*err = std::to_string(tokens) + " tokens, the steps need " + std::to_string(need), false);
}

// The chains of one step of the fused lowering, played one by one with no card.
class ChainSession {
public:
    ChainSession(const Options& o, const ge::ModelGraphSpec& spec) : o_(o), layers_(spec.num_hidden_layers) {
        world_ = o.world > 0u ? o.world : std::max(1u, spec.sharding.default_tp);
    }

    bool run(const Play& p, std::string* err) {
        banz::step_player::FusedStep step;
        const uint32_t rows = p.piece ? o_.rows : p.rows, context = (std::max(p.behind + rows, 4096u) + 1023u) / 1024u * 1024u;
        if (!step.open({o_.spec, o_.elfs, layers_, world_, rows, context}, err)) return *err = "step " + p.name + ": " + *err, false;
        std::vector<const pl::HeldChain*> all;
        for (const auto& c : step.held().chains()) all.push_back(c.get());
        const pl::Kernels names = step.names();
        const auto        front = [&](const pl::HeldChain& c) { return std::any_of(c.ops.begin(), c.ops.end(), [&](const auto& op) { return asked_first(op, names); }); };
        std::stable_sort(all.begin(), all.end(), [&](const auto* a, const auto* b) {
            const bool x = front(*a), y = front(*b);
            return x != y ? x : a->times * a->ops.size() > b->times * b->ops.size();
        });
        std::printf("[STEP] %s: %u rows, %u cards, %zu forms of chain, %u single launches\n", p.name.c_str(), rows, world_, all.size(), step.held().singles());
        pl::LargestBoxes largest;
        for (size_t i = 0u; i < all.size() && i < o_.parts; ++i) {
            if (!part(p.name + "/" + std::to_string(i), *all[i], step, names, largest, err)) return false;
        }
        return true;
    }
    const std::vector<pl::Row>& rows() const noexcept { return played_; }

private:
    bool asked_first(const ge::ChainOpSpec& op, const pl::Kernels& names) const {
        const std::vector<std::string> first = split(o_.first, ',');
        const auto                     it    = names.names.find(op.engine_group == ge::kScalGroupTpc ? op.tpc.kernel_text_hbm_va : 0u);
        return it != names.names.end() && std::find(first.begin(), first.end(), it->second) != first.end();
    }
    static std::string told(const pl::HeldChain& c, const pl::Kernels& names) {
        std::map<std::string, uint32_t> count;
        for (const ge::ChainOpSpec& op : c.ops) {
            const auto it = names.names.find(op.engine_group == ge::kScalGroupTpc ? op.tpc.kernel_text_hbm_va : 0u);
            ++count[op.engine_group != ge::kScalGroupTpc ? "matrix" : it == names.names.end() ? "unnamed" : it->second];
        }
        std::string text;
        for (const auto& [name, n] : count) text += " " + name + " x" + std::to_string(n);
        return text;
    }

    bool part(const std::string& name, const pl::HeldChain& c, banz::step_player::FusedStep& step, const pl::Kernels& names, pl::LargestBoxes& largest,
              std::string* err) {
        pl::ChainBench bench(step.port(), {}, names, step.written());
        std::string    why;
        std::printf("[PART] %s: %u times a chain of %zu launches:%s\n", name.c_str(), c.times, c.ops.size(), told(c, names).c_str());
        if (!bench.take(c, largest, &why)) return std::printf("[PART] %s: not played alone: %s\n", name.c_str(), why.c_str()), true;
        std::vector<pl::Variant> all;
        std::ofstream            none;
        if (!list_of(o_, bench.facts(), all, err)) return false;
        for (const pl::Variant& v : all) {
            pl::Row    row;
            const auto t0 = Clock::now();
            row.step      = name;
            if (!pl::play_one(bench.bench(), v, bench.base(), {1u, 0.0}, row, err)) return false;
            say(row, std::chrono::duration<double>(Clock::now() - t0).count(), true, none);
            played_.push_back(std::move(row));
        }
        return true;
    }

    const Options&       o_;
    uint32_t             layers_ = 0u, world_ = 1u;
    std::vector<pl::Row> played_;
};

int dry_verdict(const std::vector<pl::Row>& rows, bool ok) {
    const auto built = static_cast<size_t>(std::count_if(rows.begin(), rows.end(), [](const pl::Row& r) { return r.verdict != pl::Verdict::kIllegal; }));
    std::printf("DRY PLAY %s: %zu variants, %zu built, %zu against a rule, none run\n", ok ? "PASS" : "FAIL", rows.size(), built, rows.size() - built);
    return ok ? 0 : 1;
}

int play_chains(const Options& o, const ge::ModelGraphSpec& spec, const std::vector<Play>& steps) {
    if (!o.dry) return std::printf("[FAIL] this model runs on all its cards at once: one card plays its chains only with --dry\n"), 1;
    ChainSession s(o, spec);
    std::string  err;
    bool         ok = true;
    for (size_t i = 0u; ok && i < steps.size(); ++i) ok = s.run(steps[i], &err);
    if (!ok) std::printf("[FAIL] %s\n", err.c_str());
    return dry_verdict(s.rows(), ok && !s.rows().empty());
}

int play_skeletons(const Options& o) {
    banz::step_player::SkeletonCard                              card;
    std::vector<std::unique_ptr<banz::step_player::SkeletonRun>> all;
    std::string                                                  err;
    bool ok = card.open(o.elfs, o.dry, dcard::NoCard::link, &err);
    for (const std::string& path : split(o.skeleton, ',')) {
        if (!ok) break;
        all.push_back(std::make_unique<banz::step_player::SkeletonRun>());
        all.back()->name = path.substr(path.find_last_of('/') + 1u);
        ok               = all.back()->read(card, read_file(path), &err);
        if (!ok) err = all.back()->name + ": " + err;
    }
    for (size_t i = 0u; ok && i < all.size(); ++i) {
        banz::step_player::SkeletonRun& run = *all[i];
        if (!(ok = run.build(card, &err))) err = run.name + ": " + err;
        else std::printf("[SKELETON] %s: %u launches in %zu groups, %u submits\n", run.name.c_str(), run.list.launches, run.list.groups.size(), run.chains.chains());
    }
    ok = ok && !all.empty() && (o.dry || banz::step_player::time_skeletons(all, o.runs, &err));
    if (!ok) std::printf("[FAIL] %s\n", err.c_str());
    std::printf("%sSKELETON %s: %zu lists, SPEED ONLY\n", o.dry ? "DRY " : "", ok ? "PASS" : "FAIL", all.size());
    return ok ? 0 : 1;
}

int play_foundry(const Options& o, const std::vector<Play>& steps, Rank& r, Session& s) {
    std::string                 err, why;
    std::vector<pl::Variant>    known;
    banz::step_player::ForgeAsk ask{o.foundry, o.key, {}, o.runs, o.tries, 1u, std::stod(o.bar), o.dry};
    if (!o.known.empty() && !pl::parse_list(read_file(o.known), known, &err)) return std::printf("[FAIL] %s\n", err.c_str()), 1;
    for (const pl::Variant& v : known) ask.known.push_back(v.text);
    std::signal(SIGTERM, [](int) { banz::step_player::stop_asked() = 1; });
    banz::step_player::Forge f(ask, *r.bench);
    const bool ok = s.forge(steps, f, &err), held = f.report(&why);
    if (!ok) std::printf("[FAIL] %s\n", err.c_str());
    if (!held) std::printf("[FAIL] controls: %s: no line of the table counts\n", why.c_str());
    std::printf("%sFOUNDRY %s%s\n", o.dry ? "DRY " : "", ok && held ? "PASS" : "FAIL", banz::step_player::stop_asked() != 0 ? ", stopped from outside" : "");
    return !ok ? 1 : held ? 0 : 5;
}

int play(const Options& o) {
    if (!o.skeleton.empty()) return play_skeletons(o);
    const auto           t0 = Clock::now();
    std::string          err;
    ge::ModelGraphSpec   spec;
    dec::PackSource      pack;
    std::vector<Play>    steps;
    std::vector<int32_t> text;
    Rank                 r;
    if (!steps_of(o, steps)) return std::printf("[FAIL] --steps %s\n", o.steps.c_str()), 1;
    if (!ge::ModelGraphSpec::load_file(o.spec, spec, &err)) return std::printf("[FAIL] %s\n", err.c_str()), 1;
    if (!spec.row_decoder()) return play_chains(o, spec, steps);
    const bool open = !o.pack.empty() && !o.tokens.empty() && pack.open(o.pack + "/rank0.bnzw", &err) &&
                      text_of(o, spec.vocab_size, text, &err) && long_enough(o, steps, text.size(), &err) &&
                      (o.dry ? open_dry(o, spec, pack, r, &err) : open_card(o, spec, pack, r, &err));
    if (!open) return std::printf("[FAIL] %s\n", err.c_str()), 1;
    r.bench = std::make_unique<dec::StepBench>(*r.model, *r.port, std::move(r.links[0]), std::move(r.links[1]));
    if (!place_builds(o, r, &err)) return std::printf("[FAIL] %s\n", err.c_str()), 1;
    std::printf("[INFO] open after %.1f s%s\n", std::chrono::duration<double>(Clock::now() - t0).count(), o.dry ? ", no card" : "");
    std::fflush(stdout);
    Session    s(o, r, std::move(text));
    if (!o.foundry.empty()) return play_foundry(o, steps, r, s);
    const bool ok = s.run(steps, &err);
    if (!ok) std::printf("[FAIL] %s\n", err.c_str());
    if (o.dry) return dry_verdict(s.rows(), ok);
    std::string why;
    const bool  held = pl::controls_hold(s.rows(), why);
    std::printf("%s", pl::table(s.rows()).c_str());
    if (!held) std::printf("[FAIL] controls: %s: no line of the table counts\n", why.c_str());
    std::printf("PLAY %s: %zu variants\n", ok && held ? "PASS" : "FAIL", s.rows().size());
    return !ok ? 1 : held ? 0 : 5;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) {
        std::printf("usage: banz_step_player --spec F --pack DIR --elfs DIR --tokens F [--steps 12,96,p4096] [--builds TAG=DIR,..] "
                    "[--list F] [--kinds a,b] [--runs N] [--bar X] [--seconds N] [--out F] [--context N] [--chats N] [--rows N] "
                    "[--depth N] [--dry]\n");
        return 2;
    }
    return play(o);
}
