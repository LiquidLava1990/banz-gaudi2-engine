// SPDX-License-Identifier: Apache-2.0
// Serves chats on a row decoder (engine/include/banz/core/decoder) from its spec and pack: request lines of the core
// stdio protocol 2 on stdin, frames on stdout, prints on stderr. tools/banz_decoder_chat.py puts a model folder's
// chat template and tokenizer in front of it.
//
//   banz_decoder_serve --spec SPEC.json --pack DIR --elfs DIR [--tp N] [--context N] [--chats N] [--rows N]
//                      [--prompt-rows N] [--keep-rows N] [--draft-pack DIR] [--strict-spec] [--serve-stdio] [--stand-in FILE] [--no-card]
//                      [--vision-dir DIR]
//
// --rows is the largest step, --prompt-rows how many prompt rows run beside writing chats (default: half the step).
// --keep-rows: an ended chat stays in its rings, and its next turn reads only what is new, when the turn parts from it at
// most N tokens before its end (a client that leaves the thinking out). 0, the default: every turn reads its whole prompt.
// --draft-pack: the weights of the spec's block drafter; its chats check drafts by the rows of BANZ_CORE_DRAFT_ROWS (needed
// then), or with BANZ_CORE_DRAFT_PRICE=1 by measured price from that start (core/serve/draft_prices.hpp), and none in steps of
// more chats than BANZ_CORE_DRAFT_CHATS (core/serve/draft_chats.hpp). BANZ_CORE_DRAFT_DRAWN=1: chats that draw their words check
// drafts too (core/serve/draft_drawn.hpp). Switches of the sums and the chains: banz_decoder_card.hpp. --stand-in: no card, written replies (banz_decoder_standin.hpp).
// --no-card: every step planned and compiled into chains as on a card, nothing launched, replies without meaning (banz_decoder_nocard.hpp).
// --vision-dir: the pack's picture sidecar, read only with BANZ_CORE_MG_VISION=1 (off by default; off, a request with a
// picture is refused by name and text requests run as before). Pictures reach a step through the core's carriers only
// (banz_mg_vision_hook.hpp); a core without them refuses every picture.
#include "banz/core/async_host_pipe.hpp"
#include "banz/core/decoder/decoder_drafts.hpp"
#include "banz/core/decoder/decoder_matrix_attn.hpp"
#include "banz/core/decoder/decoder_serve.hpp"
#include "banz/core/decoder/oncard_sample.hpp"
#include "banz/core/serve/beside_writers.hpp"
#include "banz/core/serve/draft_drawn.hpp"
#include "banz/core/stdio/line_io.hpp"
#include "banz_decoder_card.hpp"
#include "banz_decoder_nocard.hpp"
#include "banz_decoder_standin.hpp"
#include "banz_mg_vision_hook.hpp"

#include "banz/core/decoder/decoder_rank.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <concepts>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>

namespace {

namespace dec   = banz::core::decoder;
namespace dcard = banz::decoder_card;
namespace io    = banz::core::stdio;
namespace mgv   = banz::mg_vision_hook;
namespace pipe  = banz::core::pipe;
namespace serve = banz::core::serve;

struct Options {
    std::string spec, pack, elfs, draft_pack, stand_in, vision_dir;
    std::optional<serve::draft_rows::Table> draft_rows;  // with a drafter only
    uint32_t    world = 1u, context = 4096u, chats = 16u, rows = 128u, prompt_rows = 0u, keep_rows = 0u, warm_tokens = 0u;  // BANZ_CORE_DECODER_WARM
    bool        strict = false, no_card = false;
    serve::draft_drawn::Mode draft_drawn = serve::draft_drawn::Mode::kOff;
};

bool read_draft_rows(Options& o, std::string& err) {
    (void)serve::draft_chats::from_env(err);  // the core's accept applies it
    if (!err.empty()) return false;
    o.draft_drawn = serve::draft_drawn::from_env(err);
    if (!err.empty()) return false;
    o.draft_rows = serve::draft_rows::from_env(err);
    if (!err.empty()) return false;
    if (!o.draft_rows) return err = "--draft-pack needs the rows of a check a chat count (BANZ_CORE_DRAFT_ROWS)", false;
    return true;
}

bool parse(int argc, char** argv, Options& o, std::string& err) {
    const std::map<std::string, std::string Options::*> texts{
        {"--spec", &Options::spec}, {"--pack", &Options::pack}, {"--elfs", &Options::elfs},
        {"--draft-pack", &Options::draft_pack}, {"--stand-in", &Options::stand_in}, {"--vision-dir", &Options::vision_dir}};
    const std::map<std::string, uint32_t Options::*> numbers{{"--tp", &Options::world}, {"--context", &Options::context},
        {"--chats", &Options::chats}, {"--rows", &Options::rows}, {"--prompt-rows", &Options::prompt_rows},
        {"--keep-rows", &Options::keep_rows}};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--strict-spec") o.strict = true;
        else if (a == "--no-card") o.no_card = true;
        else if (a == "--serve-stdio") continue;  // the HTTP server's own flag for every runner: this one always serves
        else if (i + 1 < argc && texts.count(a) != 0u) o.*texts.at(a) = argv[++i];
        else if (i + 1 < argc && numbers.count(a) != 0u) o.*numbers.at(a) = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else return err = "argument " + a, false;
    }
    if (o.spec.empty() || o.pack.empty() || o.elfs.empty()) return err = "--spec, --pack and --elfs are needed", false;
    if (o.world == 0u || o.world > 8u || o.context == 0u) return err = "--tp is 1 to 8, --context above 0", false;
    if (o.chats == 0u || serve::sched::clamp_slots(o.chats) != o.chats) return err = "--chats outside the scheduler's places", false;
    if (o.rows <= o.chats) return err = "--rows must be above --chats: a step holds a row a chat and prompt rows", false;
    if (o.prompt_rows == 0u) o.prompt_rows = o.rows / 2u;
    const char* warm = std::getenv("BANZ_CORE_DECODER_WARM");
    if (!dec::warm_tokens_from(warm != nullptr ? warm : "", o.warm_tokens, &err)) return false;
    return o.draft_pack.empty() || read_draft_rows(o, err);
}

dec::RankOptions rank_options(const Options& o, uint32_t rank) {
    dec::RankOptions r;
    r.world       = o.world;
    r.rank        = rank;
    r.context     = o.context;
    r.slots       = o.chats;
    r.max_rows    = o.rows;
    r.keep_rows   = o.keep_rows;
    r.strict_spec = o.strict;
    r.row_buckets  = true;
    r.block_drafts = o.draft_rows.has_value();
    return r;
}

// The time of the steps by their size, to stderr every 2,000 steps and at the end: median and mean of each size. Safe from
// any thread: a signal's watcher prints it while the loop may still add.
class StepClock {
public:
    explicit StepClock(const char* tag = "STEPS", const char* what = "rows", const char* with = "with logits")
        : tag_(tag), what_(what), with_(with) {}

    void add(size_t rows, uint32_t logit_rows, double ms) {
        const std::lock_guard<std::mutex> hold(mu_);
        times_[{rows, logit_rows}].push_back(static_cast<float>(ms));
        if (++steps_ % 2000u != 0u) return;
        if (!pipe::on()) return print_held();
        // Sorting 2,000 times and the lines are no part of a step: behind it, on times of their own.
        auto old = std::make_shared<StepClock>(tag_, what_, with_);
        old->times_.swap(times_);
        pipe::log().add([old] { return old->print(), std::string(); });
    }
    void print() {
        const std::lock_guard<std::mutex> hold(mu_);
        print_held();
    }

private:
    void print_held() {
        for (auto& [size, ms] : times_) {
            const auto mid = ms.begin() + static_cast<std::ptrdiff_t>(ms.size() / 2u);
            std::nth_element(ms.begin(), mid, ms.end());
            std::fprintf(stderr, "[%s] %zu %s, %u %s: %zu steps, median %.2f ms, mean %.2f ms\n", tag_, size.first,
                         what_, size.second, with_, ms.size(), double(*mid), std::accumulate(ms.begin(), ms.end(), 0.0) / double(ms.size()));
        }
        times_.clear();
    }

    std::mutex                                                mu_;
    std::map<std::pair<size_t, uint32_t>, std::vector<float>> times_;
    uint64_t                                                  steps_ = 0u;
    const char *                                              tag_, *what_, *with_;
};

// What runs a step, and the memory left on the fullest card.
struct Cards {
    dec::DecoderStepper::Step      step;
    dec::DecoderStepper::FreeBytes free_bytes;
    dec::DecoderDrafts::Draft      draft;
    std::function<uint32_t(uint32_t)> run_rows, run_seats;  // the sizes steps and draft calls run at
    std::function<uint32_t(std::span<const uint32_t>)> laid_rows{};  // set where the rows of a chat share readers
    dec::DecoderStepper::PickedStep picked{};  // set where the cards find the greedy tokens
    dec::DecoderStepper::CardVerify verify_tree{};  // set when BANZ_CORE_SPEC_TREE_ONCARD ELF is placed
    bool pictures = false;  // step runs a picture step with a watch a rank (carry_steps)
};

// The drafter on the loop when the options name one, and the time of its calls.
class DraftClock {
public:
    DraftClock(const Options& o, const Cards& cards, dec::DecoderStepper& stepper) {
        if (!o.draft_rows) return;
        std::fprintf(stderr, "%s\n", serve::draft_rows::start_line(*o.draft_rows).c_str());
        drafts_.emplace(*o.draft_rows, o.rows, [this, draft = cards.draft](std::span<const dec::DraftSeat> seats, uint32_t depth,
                                                                                std::vector<std::vector<int32_t>>& out, std::string* e) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!draft(seats, depth, out, e)) return false;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            clock_.add(seats.size(), depth, ms);
            drafts_->draft_took(static_cast<uint32_t>(seats.size()), ms);
            return true;
        });
        if (serve::draft_prices::asked()) {
            std::fprintf(stderr, "[DRAFT_PRICE] on: the rows above are the start, then measured times and kept drafts decide\n");
            drafts_->follow_prices(cards.run_rows, cards.run_seats, cards.laid_rows);
        }
        if (o.draft_drawn != serve::draft_drawn::Mode::kOff) {
            std::fprintf(stderr, "[DRAFT_DRAWN] on%s: chats that draw their words check drafts too\n", o.draft_drawn == serve::draft_drawn::Mode::kTurns ? " in turns" : "");
        }
        drafts_->draft_drawn(o.draft_drawn);
        drafts_->draft_beside(serve::beside_writers::drafts_asked());
        if (drafts_->fits_beside()) std::fprintf(stderr, "[DRAFT_BESIDE] on: chats check drafts beside prompt pieces too\n");
        if (serve::owed_rate::asked()) {
            drafts_->prompt_owed(drafts_->fits_beside());
            if (drafts_->fits_beside()) std::fprintf(stderr, "[PROMPT_OWED] on: the oldest prompt gets its plain rate over %.2f by the clock, the writers the rest\n", serve::owed_rate::kMostWait);
            else std::fprintf(stderr, "[PROMPT_OWED] off: it needs BANZ_CORE_DRAFT_BESIDE=1\n");
        }
        spec_.emplace(stepper, *drafts_, drafts_->policy(), dec::DecoderDrafts::switches());
    }
    bool                on() const noexcept { return spec_.has_value(); }
    serve::SpecDecoder* spec() noexcept { return &*spec_; }
    // A step whose rows all got logits: the steps drafts are weighed against, no prompt pieces in it. One with pieces tells what they add.
    void step_took(std::span<const dec::StepRow> rows, uint32_t logit_rows, double ms) {
        if (on() && rows.size() == logit_rows) drafts_->step_took(rows, ms);
        else if (on()) drafts_->beside_took(rows, logit_rows, ms);
    }
    // `core_stats`: the core decoder's counts too, only where the loop has stopped (they are not safe from another thread).
    void print(bool core_stats = true) {
        if (!on()) return;
        clock_.print();
        const std::string core = core_stats ? serve::format_mtp_stats(spec_->stats()) : std::string();
        std::fprintf(stderr, "%s%s%s\n", drafts_->kept_lines().c_str(), drafts_->trace_lines().c_str(), core.c_str());
    }

private:
    StepClock                         clock_{"DRAFTS", "chats", "drafts each"};
    std::optional<dec::DecoderDrafts> drafts_;
    std::optional<serve::SpecDecoder> spec_;
};

// The lines a run ends with: the steps by size, [DRAFTS], [KEPT], [KEPT_AT], [STEP_HOST_BREAKDOWN] with the switch, and with
// `core_stats` (only once the loop has stopped) the core decoder's counts.
void print_summaries(StepClock& clock, std::optional<DraftClock>& drafter, bool core_stats) {
    pipe::drain_log();
    clock.print();
    if (drafter) drafter->print(core_stats);
    const std::string host = dec::step_host_lines();
    if (!host.empty()) std::fputs(host.c_str(), stderr);
}

// SIGTERM and SIGINT only note the signal in a lock free atomic (async-signal-safe); the watcher below does the rest. A
// second signal while the first is handled ends the process at once (_Exit is async-signal-safe).
std::atomic<int> g_signal{0};
static_assert(std::atomic<int>::is_always_lock_free, "a signal handler may touch only a lock free atomic");

void note_signal(int signo) {
    if (g_signal.exchange(signo) != 0) std::_Exit(128 + signo);
}

// While the loop runs: on a noted signal the summaries go to stderr and the process ends with 128 + the signal, where it
// used to die with none of them. The handlers stand only while it lives: before (loading) and after, a signal ends the
// process as ever. std::signal keeps SA_RESTART on glibc, so a call the signal lands in goes on.
class SignalWatch {
public:
    explicit SignalWatch(std::function<void()> flush) : flush_(std::move(flush)) {
        g_signal.store(0);
        std::signal(SIGTERM, note_signal);
        std::signal(SIGINT, note_signal);
        thread_ = std::thread([this] { watch(); });
    }
    ~SignalWatch() {
        done_.store(true);
        thread_.join();
        std::signal(SIGTERM, SIG_DFL);
        std::signal(SIGINT, SIG_DFL);
    }
    SignalWatch(const SignalWatch&)            = delete;
    SignalWatch& operator=(const SignalWatch&) = delete;

private:
    static constexpr auto kLook = std::chrono::milliseconds(20);
    void watch() {
        while (!done_.load()) {
            if (const int signo = g_signal.load(); signo != 0) {
                std::fprintf(stderr, "[INFO] signal %d: the summaries so far, then the end\n", signo);
                flush_();
                std::fflush(stderr);
                std::_Exit(128 + signo);
            }
            std::this_thread::sleep_for(kLook);
        }
    }

    std::function<void()> flush_;
    std::atomic<bool>     done_{false};
    std::thread           thread_;  // last: it starts once the rest is made
};

int refuse(serve::Wire& wire, const std::string& why) {
    std::fprintf(stderr, "[FAIL] %s\n", why.c_str());
    wire.put(io::format_cmd_error_jsonl(why, 0u, false, /*fatal=*/true));
    return 1;
}

// The core Inbox with the picture stage reader: off, a request that names a picture is refused by name; on, its picture
// is encoded on the reader thread. A text request line reads as before.
class PictureInbox : public serve::Inbox {
public:
    explicit PictureInbox(serve::Wire& wire) : serve::Inbox(wire, true) { set_stage_reader(&mgv::read_request_stage); }
};

// Picture rows reach a step only through two carriers of the core: the crew runs one step with a watch a rank
// (step_watched) and the loop names the picture of the chat a request takes (set_seat_hook). Steps without a picture
// row take the plain step. Without both carriers every picture is refused.
template <class Crew>
bool carry_steps(Cards& cards, Crew& crew) {
    using Logits = std::vector<std::vector<float>>;
    if constexpr (requires(std::span<const dec::StepRow> rows, std::span<const uint8_t> full, Logits& logits,
                           std::vector<int32_t>& picks, const mgv::MakeWatch<dec::StepWatch>& make, std::string* e) {
                      { crew.step_watched(rows, 0u, logits, make, e) } -> std::same_as<bool>;
                      { crew.step_picked_watched(rows, 0u, full, logits, picks, make, e) } -> std::same_as<bool>;
                  }) {
        cards.step = [&crew, plain = cards.step](std::span<const dec::StepRow> rows, uint32_t want, Logits& logits, std::string* e) {
            if (!mgv::process_hook().has_picture_rows(rows)) return plain(rows, want, logits, e);
            const mgv::MakeWatch<dec::StepWatch> watch = [](const mgv::PutFn& put) {
                dec::StepWatch w;
                w.stream_rows = [put](int32_t layer, uint64_t va, uint64_t bytes,
                                      std::span<const dec::StepRow> laid_rows, std::string* err) {
                    return mgv::process_hook().splice_step_rows(layer, va, bytes, laid_rows, put, err);
                };
                return w;
            };
            return crew.step_watched(rows, want, logits, watch, e);
        };
        if (cards.picked) {
            cards.picked = [&crew, plain = std::move(cards.picked)](
                               std::span<const dec::StepRow> rows, uint32_t want, std::span<const uint8_t> full,
                               Logits& logits, std::vector<int32_t>& picks, std::string* e) {
                if (!mgv::process_hook().has_picture_rows(rows)) return plain(rows, want, full, logits, picks, e);
                const mgv::MakeWatch<dec::StepWatch> watch = [](const mgv::PutFn& put) {
                    dec::StepWatch w;
                    w.stream_rows = [put](int32_t layer, uint64_t va, uint64_t bytes,
                                          std::span<const dec::StepRow> laid_rows, std::string* err) {
                        return mgv::process_hook().splice_step_rows(layer, va, bytes, laid_rows, put, err);
                    };
                    return w;
                };
                return crew.step_picked_watched(rows, want, full, logits, picks, watch, e);
            };
        }
        return true;
    } else {
        return false;
    }
}

template <class Loop>
bool carry_seats(Loop& loop) {
    if constexpr (requires(const mgv::SeatFn& seat) { loop.set_seat_hook(seat); }) {
        loop.set_seat_hook(mgv::SeatFn([](int32_t slot, const std::string& path, std::string* e) {
            return mgv::process_hook().seat(slot, path, e);
        }));
        return true;
    } else {
        return false;
    }
}

bool serve_chats(const Options& o, const ge::ModelGraphSpec& spec, const Cards& cards, serve::Wire& wire) {
    StepClock                 clock;
    std::optional<DraftClock> drafter;
    const uint32_t      verify = o.draft_rows ? o.draft_rows->most() - 1u : 0u;
    const uint32_t      solo = dec::solo_prompt_rows(o.rows);
    if (dec::whole_steps_asked()) std::fprintf(stderr, "[INFO] prompt steps while nobody writes: whole pieces, %u rows, no row reads alone\n", solo);
    dec::DecoderStepper stepper({o.chats, o.context, o.rows, spec.vocab_size, verify, o.keep_rows, solo},
                                [&cards, &clock, &drafter](std::span<const dec::StepRow> rows, uint32_t logit_rows,
                                        std::vector<std::vector<float>>& logits, std::string* e) {
                                    const auto t0 = std::chrono::steady_clock::now();
                                    if (!cards.step(rows, logit_rows, logits, e)) return false;
                                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                    clock.add(rows.size(), logit_rows, ms);
                                    drafter->step_took(rows, logit_rows, ms);
                                    return true;
                                },
                                cards.free_bytes);
    if (cards.picked) {
        stepper.pick_on_cards([&cards, &clock, &drafter](std::span<const dec::StepRow> rows, uint32_t logit_rows, std::span<const uint8_t> full,
                                                         std::vector<std::vector<float>>& logits, std::vector<int32_t>& picks, std::string* e) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!cards.picked(rows, logit_rows, full, logits, picks, e)) return false;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            clock.add(rows.size(), logit_rows, ms);
            drafter->step_took(rows, logit_rows, ms);
            return true;
        });
    }
    if (stepper.spec_tree_oncard() && cards.verify_tree) stepper.verify_on_card(cards.verify_tree);
    PictureInbox inbox(wire);
    const auto   loop = dec::make_serve_loop(spec, stepper, wire, inbox, o.prompt_rows);
    if (mgv::process_hook().on()) mgv::process_hook().carry(cards.pictures && carry_seats(*loop));
    if (serve::beside_writers::short_first_asked()) std::fprintf(stderr, "[SHORT_BESIDE] on: while chats write the shortest prompt is read first\n");
    drafter.emplace(o, cards, stepper);
    if (drafter->on()) loop->set_speculation(drafter->spec());
    wire.put(io::format_loop_ready_jsonl(spec.model_id, o.world, o.chats, true, false, ""));
    std::fprintf(stderr, "[INFO] ready: %u cards, %u chats of %u tokens, steps of up to %u rows, %.2f GiB of card memory free\n",
                 o.world, o.chats, o.context, o.rows, double(cards.free_bytes()) / double(1u << 30u));
    if (o.keep_rows > 0u) std::fprintf(stderr, "[INFO] ended chats keep their rows, a next turn goes back up to %u\n", o.keep_rows);
    const auto reader = serve::read_stdin(inbox);
    bool       ok     = false;
    {
        const SignalWatch watch([&clock, &drafter] { print_summaries(clock, drafter, false); });
        ok = loop->run();
    }
    print_summaries(clock, drafter, true);
    return ok;
}

int on_cards(const Options& o, const ge::ModelGraphSpec& spec, const dec::PackSource& pack,
             const dec::PackSource& draft_pack, serve::Wire& wire) {
    const dcard::Model model{spec, pack, o.elfs, o.draft_rows ? &draft_pack : nullptr};
    dcard::Sums        sums(o.world);
    dec::DecoderCrew   crew;
    std::string        err;
    const auto         open = [&](uint32_t rank, dec::CrewRank& out, std::string* e) {
        return o.no_card ? dcard::open_no_card(model, rank_options(o, rank), out, e) : dcard::open_rank(model, rank_options(o, rank), sums, out, e);
    };
    if (o.no_card) std::fprintf(stderr, "[WARN] no card: steps are planned, nothing runs\n");
    else if (!ge::open_rank_cards_first(o.world, err)) return refuse(wire, "setup: " + err);
    if (!crew.start(o.world, open, [&sums] { sums.abort(); }, &err)) return refuse(wire, "setup: " + err);
    const uint32_t checked = dec::shared_checks_asked() && o.draft_rows ? o.draft_rows->most() : 0u;
    if (!crew.warm(dec::warm_steps({o.chats, o.rows, o.prompt_rows, o.context, o.warm_tokens, checked, dec::solo_prompt_rows(o.rows)}), &err)) return refuse(wire, "setup: " + err);
    Cards cards{[&crew](auto rows, uint32_t want, auto& logits, std::string* e) { return crew.step(rows, want, logits, e); },
                      [&crew] { return crew.free_bytes(); },
                      [&crew](auto seats, uint32_t depth, auto& out, std::string* e) { return crew.draft(seats, depth, out, e); },
                      [&crew](uint32_t rows) { return crew.run_rows(rows); }, [&crew](uint32_t seats) { return crew.run_seats(seats); }};
    if (dec::shared_checks_asked()) cards.laid_rows = [&crew](std::span<const uint32_t> rows) { return crew.laid_rows(rows); };
    if (dec::card_pick_asked() || dec::oncard::oncard_sample_from_env()) {
        cards.picked = [&crew](auto rows, uint32_t want, auto full, auto& logits, auto& picks, std::string* e) {
            return crew.step_picked(rows, want, full, logits, picks, e);
        };
    }
    if (dec::spec_tree::spec_tree_oncard_from_env() && crew.spec_tree_card()) {
        cards.verify_tree = [&crew](const dec::spec_tree::wire::Packet& p, dec::spec_tree::wire::Result& r, std::string* e) {
            std::vector<dec::spec_tree::wire::Result> out;
            if (!crew.verify_trees_card({&p, 1u}, out, e) || out.empty()) return false;
            r = out.front();
            return true;
        };
    }
    if (mgv::process_hook().on()) cards.pictures = carry_steps(cards, crew);
    const bool  ok = serve_chats(o, spec, cards, wire);
    crew.stop();
    return ok ? 0 : 1;
}

int on_stand_in(const Options& o, const ge::ModelGraphSpec& spec, serve::Wire& wire) {
    dcard::StandIn  cards;
    std::error_code none;
    std::string     err;
    if (!cards.load(o.stand_in, spec.vocab_size, err)) return refuse(wire, "setup: " + err);
    std::fprintf(stderr, "[WARN] stand-in: no card, the replies are written in a file\n");
    const uintmax_t pack = std::filesystem::file_size(o.pack + "/rank0.bnzw", none);
    if (!none) cards.hold(pack / o.world);
    const Cards made_up{[&cards](auto rows, uint32_t want, auto& logits, std::string* e) { return cards.step(rows, want, logits, e); },
                        [&cards] { return cards.free_bytes(); },
                        [&cards](auto seats, uint32_t depth, auto& out, std::string*) { return cards.draft(seats, depth, out); },
                        [](uint32_t rows) { return std::bit_ceil(rows); }, [](uint32_t seats) { return std::bit_ceil(seats); }};
    return serve_chats(o, spec, made_up, wire) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::FILE* frames = io::take_stdout(true);
    if (frames == nullptr) return 2;
    serve::Wire        wire([frames](const std::string& line) { io::write_line(frames, line); });
    if (pipe::on()) wire.tokens_behind();
    Options            o;
    std::string        err;
    ge::ModelGraphSpec spec;
    dec::PackSource    pack;
    if (!parse(argc, argv, o, err) || !ge::ModelGraphSpec::load_file(o.spec, spec, &err)) return refuse(wire, err);
    if (!spec.row_decoder()) return refuse(wire, "the spec's architecture.step_lowering is not row_decoder");
    if (!mgv::process_hook().start(o.vision_dir, mgv::spec_hidden(spec), &err)) return refuse(wire, err);
    if (!pack.open(o.pack + "/rank0.bnzw", &err)) return refuse(wire, err);
    wire.put(io::format_loading_jsonl());
    dec::PackSource draft_pack;
    if (o.draft_rows) err = dec::draft_rows_refusal(*o.draft_rows, spec.decode_loop.speculation.block_drafter.block_size);
    if (!err.empty()) return refuse(wire, err);
    if (o.draft_rows && !draft_pack.open(o.draft_pack + "/rank0.bnzw", &err)) return refuse(wire, err);
    const int code = o.stand_in.empty() ? on_cards(o, spec, pack, draft_pack, wire) : on_stand_in(o, spec, wire);
    wire.settle();
    pipe::drain_log();
    std::fflush(frames);
    std::_Exit(code);
}
