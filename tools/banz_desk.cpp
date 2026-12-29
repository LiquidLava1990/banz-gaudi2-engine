// SPDX-License-Identifier: Apache-2.0
// The timing desk: opens one test card once, then times the forms that come into its folder (banz_desk_job.hpp), each in
// turns with a control whose time is known, and answers with one JSON line a form. No model, no chats, no engine.
//   kind=reads   rows that read stored keys: a form says how they are ordered, bundled, cut and buffered; every form's result
//                is held against the form `against` (banz_row_reads_play.hpp)
//   kind=list    a launch list (core/player/skeleton.hpp): time only, no result is checked
// A form that breaks a rule (core/player/launch_rules.hpp, a lost key, too much memory) never reaches the card. A form that
// hangs is answered "hung", the card is closed and the desk ends: it never tries to free a card itself.
//   banz_desk --module 4..7 | --dry   --elf DIR --data DIR --jobs DIR [--seconds S]
// Ends when a file CLOSE stands in the jobs folder, or after S seconds. --dry: no card, the time is a rough price.
// Exit: 0 closed as asked, 1 setup, 2 usage or refusal, 3 a form hung.
#include "banz/core/player/launch_rules.hpp"
#include "banz/core/player/skeleton.hpp"
#include "banz/kernel_binders.hpp"
#include "banz_desk_job.hpp"
#include "banz_row_reads_play.hpp"

#include <set>
#include <thread>

namespace {

using namespace banz::row_reads;
namespace pl = banz::core::player;
using banz::desk::Job;
using banz::desk::Result;
using KernelAt = at::BundleKernels::At;

constexpr uint64_t kArena = 6ull << 30u, kCodeBytes = 1ull << 20u;
constexpr uint64_t kDryBase = 0x1001000000000000ull;
constexpr uint32_t kWarmRuns = 2u;
constexpr size_t   kMostLaunches = 4000u;

struct Card {  // the card, or with `dry` only its addresses
    Bench                           b;
    bool                            dry = false;
    std::string                     elf, data, jobs;  // jobs: the desk's folder, launch lists lie in it
    uint64_t                        base = 0u, sram = 0u, sram_bytes = 0u;
    ge::HbmAlloc                    arena;
    std::map<std::string, KernelAt> kernels;

    bool open(uint32_t module) {
        if (dry) return base = kDryBase, sram = ge::kGaudi2SramBaseAddr, sram_bytes = ge::kSramTotalBytes, true;
        auto& c = b.d.card;
        if (!c.open(module, &b.d.err) || !c.init_chain_sync(&b.d.err)) return b.err = "open: " + b.d.err, false;
        if (!c.has_async_chain()) return b.err = "no async chains on this card", false;
        arena = c.alloc_hbm(kArena, &b.d.err);
        if (!arena.valid()) return b.err = "card memory: " + b.d.err, false;
        return base = (arena.dev_va + 65535u) / 65536u * 65536u, sram = c.sram_base_addr(), sram_bytes = c.sram_size_bytes(), true;
    }
    void close() {
        if (dry) return;
        if (arena.valid()) b.d.card.free_hbm(arena);
        b.d.card.close();
    }
    uint64_t room() const { return kArena - 65536u; }
    // Every kernel of a method is loaded before its first chain is made: a later one would void the chains that are there.
    bool load(const std::string& name) {
        if (kernels.contains(name)) return true;
        KernelAt k{kDryBase + kArena + kernels.size() * kCodeBytes, kernels.size() + 1u, false};
        if (dry ? !std::ifstream(elf + "/" + name + ".o").good() : !b.load(elf, name.c_str(), k)) return b.err = "kernel " + name + ": " + b.err, false;
        if (!dry) b.d.card.invalidate_tpc_icache();
        return kernels[name] = k, true;
    }
    bool put(uint64_t va, const void* from, uint64_t n) { return dry || b.put(va, from, n); }
};

// The tensors each kernel writes, from lines "writes.<kernel>=<argument>,..".
bool written(const Job& job, Card& card, std::map<uint64_t, uint32_t>& out) {
    for (const auto& [name, args] : job.part("writes.")) {
        const auto* layout = banz::binders::LayoutRegistry::builtin().find(name);
        if (layout == nullptr) return card.b.err = "no kernel " + name, false;
        if (!card.load(name)) return false;
        const auto names = banz::desk::split(args, ',');
        uint32_t   bits = 0u, i = 0u;
        for (const auto& a : layout->args)
            if (a.type == banz::binders::ArgType::Tensor) bits |= uint32_t(std::count(names.begin(), names.end(), a.name)) << i++;
        if (size_t(std::popcount(bits)) != names.size()) return card.b.err = name + " has not all of " + args, false;
        out[card.kernels.at(name).va] = bits;
    }
    return true;
}

pl::LaunchRules rules_of(const std::map<uint64_t, uint32_t>& writes, const std::vector<Region>& memory) {
    pl::LaunchRules r;
    r.writes = writes;
    for (const Region& m : memory) r.memory.push_back({m.va, m.va + m.bytes});
    return r;
}

// Forms and their control in turns; false: stuck.
bool time_in_turns(Card& c, const std::vector<const ge::PreparedChain*>& form, const std::vector<const ge::PreparedChain*>& control, uint32_t runs, Result& out) {
    std::vector<double> mine, theirs;
    for (uint32_t r = 0u; r < runs + kWarmRuns; ++r)
        for (const bool first : {true, false}) {
            const bool   is_form = first == (r % 2u == 0u);
            const double ms      = run(c.b, is_form ? form : control);
            if (ms < 0.0) return out.why = std::string(is_form ? "the form" : "the control") + " never ended: " + c.b.err, false;
            if (r >= kWarmRuns) (is_form ? mine : theirs).push_back(ms);
        }
    out.runs = mine.size(), out.ms = quantile(mine, 0.5), out.ms10 = quantile(mine, 0.1), out.ms90 = quantile(mine, 0.9);
    return out.control = quantile(theirs, 0.5), true;
}

// A planted fault: the first launch from the middle on that waits for another one waits no more.
void lose_a_wait(std::vector<ge::ChainOpSpec>& ops) {
    auto it = std::find_if(ops.begin() + std::ptrdiff_t(ops.size() / 2u), ops.end(), [](const auto& op) { return op.wait_sob_mask != 0u; });
    if (it == ops.end()) it = std::find_if(ops.begin(), ops.end(), [](const auto& op) { return op.wait_sob_mask != 0u; });
    if (it != ops.end()) it->wait_sob_mask = 0u;
}

// The control's time against its recording `want`, both in us a unit of its work.
void judge_control(const Job& job, double want, double units, Result& out) {
    const double off = 100.0 * (1e3 * out.control / units / want - 1.0);
    out.control = 1e3 * out.control / units;
    out.state   = std::abs(off) <= job.number("control.percent", 5.0) ? "timed" : "no verdict";
    if (out.state != "timed") out.why = "the control is " + std::to_string(off) + " percent away from its recording";
}

// ---- kind=reads ----

bool form_of(const Job& f, Form& out, std::string& why) {
    static const std::set<std::string>        known   = {"block_rows", "blocks", "tile_keys", "window", "level", "softmax", "order", "sort", "sample", "common", "ahead", "gather_cores"};
    static const std::map<std::string, Order> orders  = {{"text", Order::kText}, {"group", Order::kGroup}, {"piece", Order::kPiece}};
    static const std::map<std::string, Sort>  sorts   = {{"shared", Sort::kShared}, {"middle", Sort::kMiddle}};
    for (const auto& [k, v] : f.all)
        if (!known.contains(k)) return why = "no choice is named " + k, false;
    const auto n      = [&](const char* k, double other) { return uint32_t(f.number(k, other)); };
    const std::string window = f.text("window", "first"), level = f.text("level", "card"), softmax = f.text("softmax", "dealt"), order = f.text("order", "text"), sort = f.text("sort", "shared");
    if (!orders.contains(order) || !sorts.contains(sort) || (level != "card" && level != "chip") || (softmax != "dealt" && softmax != "quad") || (window != "first" && window != "last" && window != "inside"))
        return why = "a choice has no such value", false;
    out       = Form{"", {n("block_rows", 128), n("blocks", 1), window != "inside", n("tile_keys", at::kBundleTileKeys), window == "last"}, level == "card", softmax == "dealt", orders.at(order), sorts.at(sort)};
    out.sample = n("sample", kSample), out.common = n("common", 512), out.ahead = n("ahead", 2), out.gather_cores = n("gather_cores", 0);
    const at::BundleShape& s = out.shape;
    if (s.block_rows == 0u || s.block_rows > 256u || s.blocks == 0u || kRows % s.rows() != 0u) return why = "the bundles do not divide the rows", false;
    if (s.rows() > 128u) return why = "more rows a launch than the kernels' boxes are proven for", false;
    if (at::bundle_tier(s.tile_keys) != s.tile_keys) return why = "no such tile size", false;
    if (out.ahead < 1u || out.ahead > 2u || out.gather_cores > 12u || !std::has_single_bit(out.sample)) return why = "ahead is 1 or 2, gather_cores at most 12, sample a power of two", false;
    if (out.once && out.gather_cores != 0u) return why = "only tiles gathered on chip have cores of their own", false;
    if (out.once && !s.own_window) return why = "keys a group shares cannot hold a layer's own window", false;
    return true;
}

class Reads {
public:
    explicit Reads(Card& c) : c_(c) {}
    ~Reads() { drop(c_.b, control_), drop(c_.b, set_); }

    bool open(const Job& job) {
        for (const std::string& one : banz::desk::split(job.text("groups"), ',')) {
            const auto p = banz::desk::split(one, ':');
            Rows       rows;
            if (p.size() != 2u || !read_rows(c_.data + "/" + p[0], rows.here)) return c_.b.err = "no key list " + one, false;
            groups_.push_back({p[0], uint32_t(std::strtoul(p[1].c_str(), nullptr, 10))}), rows_.push_back(std::move(rows.here));
        }
        if (groups_.empty() || !written(job, c_, writes_)) return false;
        for (const auto& [role, at] : {std::pair{"role.gather", &w_.gather}, {"role.merge", &w_.merge}, {"role.quad", &w_.quad}, {"role.dealt", &w_.dealt}}) {
            const auto it = c_.kernels.find(job.text(role));
            if (it == c_.kernels.end()) return c_.b.err = std::string(role) + " names no kernel with a line writes.", false;
            *at = it->second;
        }
        return fill_world() && references(job) && open_control(job);
    }

    void play(const Job& job, Result& out) {
        std::string why;
        Form        f;
        if (!form_of(banz::desk::read_form(job.text("form")), f, why) || !make(f, job, set_, out, why, job.text("plant"))) return drop(c_.b, set_), out.state = "refused", out.why = why, void();
        if (c_.dry) return out.state = "dry", out.ms = priced_, void();
        if (!time_in_turns(c_, set_.piece, control_.piece, uint32_t(job.number("runs", 20)), out)) return out.state = "hung", void();
        judge_control(job, job.number("control.us", 0.0), control_units_, out);
        out.worst = 0.0;
        for (size_t g = 0u; g < groups_.size() && out.state != "hung"; ++g) compare(g, out);
        if (out.state != "hung") drop(c_.b, set_);
    }

private:
    bool fill_world() {
        const World at = make_world(c_.base, c_.sram, c_.sram_bytes);
        const auto  gather = w_.gather, merge = w_.merge, quad = w_.quad, dealt = w_.dealt;
        w_ = at, w_.gather = gather, w_.merge = merge, w_.quad = quad, w_.dealt = dealt;
        lists_ = w_.take(kListBytes);
        if (w_.used > c_.room()) return c_.b.err = "the method does not fit the desk's card memory", false;
        if (c_.dry) return true;
        w_.q_rows        = random_rows(kQBytes / 2u, 3u);
        const auto pages = random_rows(kPagesBytes / 2u, 1u), ring = random_rows(kRingBytes / 2u, 2u);
        const std::vector<uint8_t> zero(4096u, 0u);
        return c_.put(w_.pages, pages.data(), kPagesBytes) && c_.put(w_.ring, ring.data(), kRingBytes) && c_.put(w_.q, w_.q_rows.data(), kQBytes) && c_.put(w_.sink, zero.data(), 4096u) &&
               c_.put(w_.dummy, zero.data(), 4096u);
    }

    // The results every form is held against, by the form `against`; its plan's time is the host's work of today.
    bool references(const Job& job) {
        Form        f;
        Result      r;
        std::string why;
        if (!form_of(banz::desk::read_form(job.text("against")), f, why) || !make(f, job, set_, r, why)) return c_.b.err = "against: " + why, false;
        plan_today_ = r.plan_ms;
        std::printf("against: plan %.1f ms, %zu launches a piece\n", r.plan_ms, r.launches);
        for (size_t g = 0u; g < groups_.size() && !c_.dry; ++g) {
            want_.emplace_back(kQBytes / 2u);
            if (run(c_.b, chains_of(set_, g)) < 0.0 || !c_.b.get(want_.back(), w_.out)) return c_.b.err = "against: " + c_.b.err, false;
        }
        return drop(c_.b, set_), true;
    }

    bool open_control(const Job& job) {
        Form        f;
        Result      r;
        std::string why;
        const auto  it = std::find_if(groups_.begin(), groups_.end(), [&](const Group& g) { return g.list == job.text("control.list"); });
        if (it == groups_.end()) return c_.b.err = "control.list is no list of the groups", false;
        const size_t g = size_t(it - groups_.begin());
        if (!form_of(banz::desk::read_form(job.text("control.form")), f, why) || !make(f, job, control_, r, why, "", g, 1u)) return c_.b.err = "control: " + why, false;
        control_units_ = double(control_.parts[0]->plan.tiles.size());
        lists_end_     = up_at_;  // the control's lists stay where they are
        return true;
    }

    // A form over all key groups, or `layers` layers of group `only`: built, proven and prepared. plant: a fault to find.
    bool make(const Form& f, const Job& job, Set& to, Result& out, std::string& why, const std::string& plant = "", size_t only = SIZE_MAX, uint32_t layers = 0u) {
        to = Set{}, form_ = f, priced_ = 0.0;
        Uploads up{std::max(lists_, lists_end_), lists_ + kListBytes, [&](uint64_t va, const void* s, uint64_t n) { return c_.put(va, s, n); }};
        for (size_t g = 0u; g < groups_.size(); ++g) {
            if (only != SIZE_MAX && g != only) continue;
            Rows rows;
            rows.here = rows_[g];
            if (f.order == Order::kPiece) rows.first = rows_[0];
            auto p = std::make_unique<Played>();
            if (!build(w_, form_, layers != 0u ? layers : groups_[g].layers, g == 0u, rows, up, *p, why)) return false;
            if (!proven(*p, plant, why)) return false;
            out.order_ms += f.order == Order::kPiece && g != 0u ? 0.0 : p->order_ms, out.plan_ms += p->plan_ms;
            out.launches += (p->store.empty() ? 0u : p->store.size()) + p->layers * p->layer.size();
            out.stored_mib = std::max(out.stored_mib, f.once ? double(p->plan.store.size() * kDim * 2u) / 1048576.0 : 0.0);
            if (out.stored_mib > job.number("stored_mib_most", 1e9)) return why = "the stored keys take more card memory than there is", false;
            price(*p);
            if (c_.dry) to.parts.push_back(std::move(p));
            else if (!prepare(c_.b, to, std::move(p))) return why = "the chain is refused: " + c_.b.err, false;
        }
        return up_at_ = up.at, true;
    }

    bool proven(Played& p, const std::string& plant, std::string& why) {
        if (plant == "key") p.plan.mask[0] &= p.plan.mask[0] - 1u;
        if (plant == "wait") lose_a_wait(p.layer);
        if (!at::bundle_plan_exact(p.rows, p.plan)) return why = "a row misses a key or reads one it must not", false;
        pl::LaunchRules rules = rules_of(writes_, w_.regions);
        for (const auto& [va, n] : {std::pair{w_.sram, w_.sram_bytes}, {w_.store, kStoreBytes}, {w_.window, kWindowBytes}, {w_.moved, kQBytes}}) rules.scratch.push_back({va, va + n});
        why = p.store.empty() ? "" : rules.fault(p.store);
        if (why.empty()) why = rules.fault(p.layer);
        if (!why.empty() || !c_.dry) return why.empty();
        ge::CompiledChainImages img;
        return ge::compile_chain_images(p.layer, ge::ChainSyncConfig{}, chain_options(), img, &why);
    }

    // --dry only: about 8 us a tile and 28 for its keys, 2.6 us a thousand rows gathered (E, from the recorded bench me1).
    void price(const Played& p) {
        double us = 0.0;
        for (const at::BundleTile& t : p.plan.tiles) us += 8.0 + 28.0 * t.keys / 1024.0 * p.plan.shape.rows() / 128.0;
        const double gathered = double(p.plan.store.size() + p.buf.moves * p.buf.move_rows) * 2.6e-3;
        priced_ += (us * p.layers + gathered * (p.form->once ? 1.0 : p.layers)) / 1e3;
    }

    static std::vector<const ge::PreparedChain*> chains_of(const Set& s, size_t g) {
        if (s.parts[g]->store.empty()) return {s.layer[g].get()};
        return {s.store[g].get(), s.layer[g].get()};
    }

    void compare(size_t g, Result& out) {
        const std::vector<uint16_t> nothing(kQBytes / 2u, 0x7FFFu);
        std::vector<uint16_t>       got(kQBytes / 2u);
        if (!c_.b.put(w_.out, nothing.data(), kQBytes) || run(c_.b, chains_of(set_, g)) < 0.0 || !c_.b.get(got, w_.out)) return out.state = "hung", out.why = c_.b.err, void();
        out.worst = std::max(out.worst, apart(got, want_[g], set_.parts[g]->order));
        if (out.worst >= kBar) out.state = "refused", out.why = "its result is away from the form it is held against";
    }

    Card&                              c_;
    std::vector<Group>                 groups_;
    std::vector<std::vector<at::RowKeys>> rows_;
    std::map<uint64_t, uint32_t>       writes_;
    World                              w_;
    uint64_t                           lists_ = 0u, lists_end_ = 0u, up_at_ = 0u;
    std::vector<std::vector<uint16_t>> want_;
    Form                               form_;
    Set                                control_, set_;
    double                             control_units_ = 1.0, plan_today_ = 0.0, priced_ = 0.0;
};

// ---- kind=list ----

class HandLists {
public:
    explicit HandLists(Card& c) : c_(c) {}
    ~HandLists() { free(control_), free(form_); }

    bool open(const Job& job) {
        Result r;
        if (!written(job, c_, writes_) || !make(job.text("control.list"), control_, r, c_.b.err, "")) return false;
        after_control_ = used_;
        if (job.text("control.us") != "first" || c_.dry) return true;
        std::vector<double> ms;  // no recording: its first time in this opening is the bar, and guards against drift alone
        for (uint32_t r = 0u; r < 22u; ++r)
            if (ms.push_back(run(c_.b, {control_.get()})); ms.back() < 0.0) return false;
        control_us_ = 1e3 * quantile(ms, 0.5);
        return true;
    }
    void play(const Job& job, Result& out) {
        used_ = after_control_;
        if (!make(job.text("list"), form_, out, out.why, job.text("plant"))) return free(form_), out.state = "refused", void();
        if (c_.dry) return out.state = "dry", out.ms = 0.02 * double(out.launches), void();
        if (!time_in_turns(c_, {form_.get()}, {control_.get()}, uint32_t(job.number("runs", 20)), out)) return out.state = "hung", void();
        judge_control(job, control_us_ > 0.0 ? control_us_ : job.number("control.us", 0.0), 1.0, out), free(form_);
    }

private:
    using Chain = std::unique_ptr<ge::PreparedChain>;

    void free(Chain& c) {
        if (c && c->valid()) c_.b.d.card.free_prepared_chain(*c);
        c.reset();
    }

    bool make(const std::string& file, Chain& to, Result& out, std::string& why, const std::string& plant) {
        std::ifstream     in(c_.jobs + "/" + file);
        std::stringstream text;
        if (file.empty() || !(text << in.rdbuf())) return why = "no list " + file, false;
        pl::Skeleton list;
        memory_.clear(), sram_used_ = 0u, chip_.clear();
        if (!pl::read_skeleton(text.str(), host(), list, &why)) return false;
        std::vector<ge::ChainOpSpec> ops = pl::skeleton_chain(list);
        if (ops.size() > kMostLaunches) return why = "more than " + std::to_string(kMostLaunches) + " launches", false;
        if (plant == "wait") lose_a_wait(ops);
        pl::LaunchRules rules = rules_of(writes_, memory_);
        for (const Region& r : chip_) rules.scratch.push_back({r.va, r.va + r.bytes});
        why          = rules.fault(ops);
        out.launches = ops.size();
        if (!why.empty()) return false;
        ge::CompiledChainImages img;
        if (c_.dry) return ge::compile_chain_images(ops, ge::ChainSyncConfig{}, chain_options(), img, &why);
        to = std::make_unique<ge::PreparedChain>();
        return c_.b.d.card.prepare_chain(ops, *to, chain_options(), &why);
    }

    pl::SkeletonHost host() {
        pl::SkeletonHost h;
        h.place  = [this](bool chip, uint64_t bytes, uint64_t& va, std::string* err) { return place(chip, bytes, va, err); };
        h.kernel = [this](const std::string& name, pl::KernelAt& at) {
            const auto it = c_.kernels.find(name);
            if (it == c_.kernels.end()) return false;
            return at.va = it->second.va, at.hash = it->second.hash, at.small_vlm = it->second.small_vlm, true;
        };
        h.fill = [this](uint64_t va, uint64_t bytes, const std::string& with, std::string* err) { return fill(va, bytes, with, err); };
        return h;
    }

    bool place(bool chip, uint64_t bytes, uint64_t& va, std::string* err) {
        const uint64_t room = (bytes + 4095u) / 4096u * 4096u, bottom = (ge::kSramReservedBottom + 255u) & ~uint64_t(255u);
        uint64_t&      used = chip ? sram_used_ : used_;
        if (used + room > (chip ? c_.sram_bytes - bottom : c_.room())) return *err = chip ? "more than the on chip memory" : "more than the desk's card memory", false;
        va = (chip ? c_.sram + bottom : c_.base) + used, used += room;
        memory_.push_back({va, room});
        if (chip) return chip_.push_back({va, room}), true;
        return repeat(va, room, std::vector<uint16_t>(std::min<uint64_t>(room, 32ull << 20u) / 2u, 0u), err);
    }

    bool repeat(uint64_t va, uint64_t bytes, const std::vector<uint16_t>& with, std::string* err) {
        for (uint64_t at = 0u; at < bytes; at += with.size() * 2u)
            if (!c_.put(va + at, with.data(), std::min<uint64_t>(with.size() * 2u, bytes - at))) return *err = c_.b.err, false;
        return true;
    }

    // "noise": random numbers; else a file of the data folder, at most as long as the buffer.
    bool fill(uint64_t va, uint64_t bytes, const std::string& with, std::string* err) {
        if (noise_.empty()) noise_ = random_rows(2u << 20u, 5u);
        if (with == "noise") return repeat(va, bytes, noise_, err);
        std::ifstream           in(c_.data + "/" + with, std::ios::binary);
        const std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (raw.empty() || raw.size() > bytes) return *err = "no file " + with + " that fits its buffer", false;
        return c_.put(va, raw.data(), raw.size()) || (*err = c_.b.err, false);
    }

    Card&                        c_;
    std::map<uint64_t, uint32_t> writes_;
    std::vector<Region>          memory_, chip_;
    uint64_t                     used_ = 0u, sram_used_ = 0u, after_control_ = 0u;
    std::vector<uint16_t>        noise_;
    Chain                        control_, form_;
    double                       control_us_ = 0.0;
};

// ---- the desk ----

class Desk {
public:
    Desk(Card& c, const std::string& folder) : c_(c), folder_(folder) {}

    int stand(double seconds) {
        const double start = banz::bench::now_us();
        for (Job job; !folder_.asked_to_close() && (banz::bench::now_us() - start) / 1e6 < seconds;) {
            if (!folder_.next(job)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                continue;
            }
            const double t0 = banz::bench::now_us();
            Result       r;
            r.id = job.text("id");
            play(job, r);
            r.seconds = (banz::bench::now_us() - t0) / 1e6;
            folder_.answer(r);
            if (r.state == "hung") return 3;
        }
        return 0;
    }

private:
    void play(const Job& job, Result& r) {
        if (job.method() != method_) {
            reads_.reset(), lists_.reset();
            method_ = job.method();
            opened_ = open(job);
            why_    = c_.b.err;
        }
        if (!opened_) return r.state = "no method", r.why = why_, void();
        reads_ ? reads_->play(job, r) : lists_->play(job, r);
    }
    bool open(const Job& job) {
        const std::string kind = job.text("kind");
        if (kind == "reads") return reads_ = std::make_unique<Reads>(c_), reads_->open(job);
        if (kind == "list") return lists_ = std::make_unique<HandLists>(c_), lists_->open(job);
        return c_.b.err = "no kind " + kind, false;
    }

    Card&                   c_;
    banz::desk::Folder      folder_;
    std::string             method_, why_;
    bool                    opened_ = false;
    std::unique_ptr<Reads>  reads_;
    std::unique_ptr<HandLists> lists_;
};

}  // namespace

int main(int argc, char** argv) {
    Card        c;
    uint32_t    module = 0u;
    double      seconds = 1e9;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--dry") { c.dry = true; continue; }
        if (++i >= argc) return 2;
        if (k == "--module") module = uint32_t(std::strtoul(argv[i], nullptr, 10));
        else if (k == "--seconds") seconds = std::strtod(argv[i], nullptr);
        else if (k == "--elf") c.elf = argv[i];
        else if (k == "--data") c.data = argv[i];
        else if (k == "--jobs") c.jobs = argv[i];
        else return std::fprintf(stderr, "no option %s\n", k.c_str()), 2;
    }
    if (c.elf.empty() || c.data.empty() || c.jobs.empty()) return std::fprintf(stderr, "usage: --module 4..7 | --dry, --elf DIR --data DIR --jobs DIR [--seconds S]\n"), 2;
    if (!c.dry && (module < 4u || module > 7u)) return std::fprintf(stderr, "refuse: module %u: test modules 4 to 7 only (0 to 3 are live)\n", module), 2;
    if (!c.open(module)) return std::fprintf(stderr, "%s\n", c.b.err.c_str()), c.close(), 1;
    std::printf("desk open%s\n", c.dry ? ", no card" : ""), std::fflush(stdout);
    int rc = 0;
    { rc = Desk(c, c.jobs).stand(seconds); }
    c.close();
    std::printf("desk closed, %s\n", rc == 3 ? "a form hung" : "as asked");
    return rc;
}
