// SPDX-License-Identifier: Apache-2.0
// Runs a row decoder (engine/include/banz/core/decoder) from its spec and pack, for the first right tokens of a model.
//
//   banz_decoder_runner --spec SPEC.json --dry-start [--pack DIR] [--draft-pack DIR] [--elfs DIR] [options]       no card is opened
//   banz_decoder_runner --spec SPEC.json --pack DIR --elfs DIR --tokens FILE [options]
//
// A dry start compiles the graph of every rank, plans a prompt pass and a decode step of every chat, and with a pack
// checks each weight's name, shape and stored type, with the built kernels that each one a step names is there. With
// --draft-pack the spec's block drafter too: every launch of it after a step and in a draft of every chat is made. A run
// feeds the text of FILE (int32 tokens): the first --prompt-rows as prompt pieces of --rows, the rest one row a step,
// then --decode greedy tokens. Weights lie on the card as the pack stores them, chat memory in 4 bits. --dump DIR writes
// what tools/banz_decoder_compare.py holds against the reference: stream.<layer + 1>.bf16 {token, hidden} and
// logits.<rank>.f32 {token, this rank's part}, both in text order. --parts N then times N steps of one row a chat at
// 1, 2, 4 and up to --chats chats near the end of the context, each launch alone, and prints a step's parts. Switches of the sums and the chains:
// banz_decoder_card.hpp (a dump of the stream runs launch by launch).
#include "banz/core/decoder/decoder_rank.hpp"
#include "banz_decoder_card.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <thread>

namespace {

namespace dec   = banz::core::decoder;
namespace dcard = banz::decoder_card;
using Clock     = std::chrono::steady_clock;

constexpr uint64_t kCardBytes = 96ull << 30u;

struct Options {
    std::string spec, pack, elfs, tokens, dump, draft_pack;
    uint32_t    world = 1u, context = 4096u, slots = 1u, rows = 128u, prompt_rows = 0u, keep_rows = 0u, decode = 0u, layers = 0u, parts = 0u;
    bool        dry = false, strict = false;
};

bool parse(int argc, char** argv, Options& o) {
    const std::map<std::string, std::string Options::*> texts{{"--spec", &Options::spec}, {"--pack", &Options::pack},
        {"--elfs", &Options::elfs}, {"--tokens", &Options::tokens}, {"--dump", &Options::dump},
        {"--draft-pack", &Options::draft_pack}};
    const std::map<std::string, uint32_t Options::*> numbers{{"--tp", &Options::world}, {"--context", &Options::context},
        {"--chats", &Options::slots}, {"--rows", &Options::rows}, {"--prompt-rows", &Options::prompt_rows},
        {"--decode", &Options::decode}, {"--keep-rows", &Options::keep_rows}, {"--layers", &Options::layers}, {"--parts", &Options::parts}};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dry-start") o.dry = true;
        else if (a == "--strict-spec") o.strict = true;
        else if (i + 1 < argc && texts.count(a) != 0u) o.*texts.at(a) = argv[++i];
        else if (i + 1 < argc && numbers.count(a) != 0u) o.*numbers.at(a) = static_cast<uint32_t>(std::stoul(argv[++i]));
        else return std::printf("[FAIL] argument %s\n", a.c_str()), false;
    }
    const bool run = !o.pack.empty() && !o.elfs.empty() && !o.tokens.empty();
    return !o.spec.empty() && o.world > 0u && o.world <= 8u && o.rows > 0u && o.slots > 0u && (o.dry || run) &&
           o.parts + 2u < o.context;
}

dec::RankOptions rank_options(const Options& o, uint32_t rank) {
    dec::RankOptions r;
    r.world       = o.world;
    r.rank        = rank;
    r.context     = o.context;
    r.slots       = o.slots;
    r.max_rows    = std::max(o.rows, o.slots);
    r.sram_base   = ge::kSyntheticCpuSramBaseAddr;
    r.sram_bytes  = ge::kSramTotalBytes;
    r.strict_spec = o.strict;
    r.keep_rows   = o.keep_rows;
    r.time_launches = o.parts > 0u;
    r.block_drafts  = !o.draft_pack.empty();
    for (uint32_t l = 0u; l < o.layers; ++l) r.layers.push_back(l);
    return r;
}

std::string rank_file(const Options& o) { return o.pack + "/rank0.bnzw"; }

// ---------------------------------------------------------------------------------------- without a card

bool check_weights(const dec::DecoderRank& r, uint32_t rank, const dec::PackSource& pack, uint64_t& bytes,
                   std::string* err) {
    std::string                   prefix;
    std::vector<dec::BuiltWeight> weights;
    if (!dec::find_prefix(pack, prefix, err) || !dec::decoder_weights(r.graph(), rank, prefix, weights, err)) return false;
    for (const dec::BuiltWeight& w : weights) {
        bytes += w.bytes();
        if (!dec::check_parts(w, pack, err)) return false;
    }
    return true;
}

bool built_kernels(ge::TpcKernelRegistry& reg, const std::string& elfs, bool drafts, std::string* err) {
    size_t loaded = 0u;
    return dec::load_decoder_kernels(reg, elfs, err) && (!drafts || dec::load_block_drafter_kernels(reg, elfs, err)) && reg.reload_from_dir(elfs, {}, 0x1000ull, &loaded, err, nullptr);
}

// Card memory that is only counted: every address is given out, nothing is kept.
struct CountedMemory {
    uint64_t             next = 1ull << 36u, bytes = 0u;
    std::vector<uint8_t> staging = std::vector<uint8_t>(64u << 20u);

    banz::weights::DmaOps ops() {
        banz::weights::DmaOps d;
        d.slots       = 1u;
        d.chunk_bytes = staging.size();
        d.alloc       = [this](uint64_t n, uint64_t& va, std::string*) { va = next; next += (n + 4095u) / 4096u * 4096u; bytes += n; return true; };
        d.release     = [](uint64_t) {};
        d.staging     = [this](uint32_t) { return staging.data(); };
        d.submit_h2d  = [](uint32_t, uint64_t, uint64_t, uint64_t&, std::string*) { return true; };
        d.wait        = [](uint64_t, std::string*) { return true; };
        return d;
    }
};

bool dry_drafter(const Options& o, dec::DecoderRank& r, uint64_t& bytes, std::string* err) {
    dec::PackSource pack;
    if (!pack.open(o.draft_pack + "/rank0.bnzw", err)) return false;
    const banz::DirectScalLaunchPort none;
    for (const uint32_t seats : {1u, o.slots}) {
        dec::StepRecorder made(none);
        CountedMemory     memory;
        if (!r.plan_drafter(o.rows, seats, 15u, pack, memory.ops(), made, err)) return false;
        std::vector<banz::core::chain::StepListPiece> pieces;
        std::vector<uint64_t>                         points;
        if (!made.take(pieces, points, err)) return false;
        size_t launches = 0u;
        for (const auto& group : pieces.at(0).groups) launches += group.size();
        bytes = memory.bytes;
        std::printf("[DRY] block drafter: %u rows followed and a draft for %u chats: %zu launches, %.2f GiB in all\n", o.rows,
                    seats, launches, double(bytes) / (1u << 30u));
    }
    return true;
}

bool dry_rank(const Options& o, const ge::ModelGraphSpec& spec, uint32_t rank, const dec::PackSource* pack,
              std::string* err) {
    dec::DecoderRank r;
    if (!r.compile(spec, rank_options(o, rank), err)) return false;
    const bool kernels = o.elfs.empty() ? dec::placeholder_kernels(r.kernels(), 0x1000ull, err)
                                        : built_kernels(r.kernels(), o.elfs, !o.draft_pack.empty(), err);
    if (!kernels) return false;
    for (const auto& [rows, logit_rows] : {std::pair{o.rows, 1u}, {o.slots, o.slots}}) {
        banz::act::ActivationPlan plan;
        if (!r.plan_only(rows, logit_rows, plan, err)) return false;
        std::printf("[DRY] rank %u/%u: step of %u rows, %u with logits: %zu records, %.1f MiB buffers\n", rank, o.world, rows,
                    logit_rows, plan.records.size(), double(plan.arena_bytes) / (1u << 20u));
    }
    uint64_t bytes = 0u;
    if (pack != nullptr && !check_weights(r, rank, *pack, bytes, err)) return false;
    const uint64_t rings = r.kv().bytes;
    std::printf("[DRY] rank %u/%u: rings %.2f GiB (window layers %u rows, full layers %u rows, %u chats), weights %.2f GiB%s\n",
                rank, o.world, double(rings) / (1u << 30u), r.kv().window_rows, r.kv().full_rows, o.slots,
                double(bytes) / (1u << 30u), pack == nullptr ? " (no pack given)" : "");
    uint64_t drafter = 0u;
    if (!o.draft_pack.empty() && !dry_drafter(o, r, drafter, err)) return false;
    if (bytes + rings + drafter > kCardBytes) return *err = "weights and rings are larger than a card's memory", false;
    return true;
}

int dry_start(const Options& o, const ge::ModelGraphSpec& spec) {
    std::string     err;
    dec::PackSource pack;
    if (!o.pack.empty() && !pack.open(rank_file(o), &err)) return std::printf("[FAIL] %s\n", err.c_str()), 1;
    for (uint32_t rank = 0u; rank < o.world; ++rank) {
        if (!dry_rank(o, spec, rank, o.pack.empty() ? nullptr : &pack, &err)) {
            return std::printf("[FAIL] rank %u: %s\n", rank, err.c_str()), 1;
        }
    }
    std::printf("DRY START PASS: %u cards, %u chats, strict spec %s\n", o.world, o.slots, o.strict ? "on" : "off");
    return 0;
}

// ---------------------------------------------------------------------------------------- on cards

struct Shared {
    const Options&            o;
    const ge::ModelGraphSpec& spec;
    const dec::PackSource&    pack;
    std::vector<int32_t>      text;
    dcard::Sums               sums;
    std::mutex                mu;
    std::string               err;                       // the first rank that failed
    std::vector<std::vector<float>> parts;               // the last logit row a rank
    int32_t                   next = 0;                  // the greedy token the ranks agreed on

    bool fail(uint32_t rank, const std::string& why) {
        const std::lock_guard<std::mutex> hold(mu);
        if (err.empty()) err = "rank " + std::to_string(rank) + ": " + why;
        sums.abort();
        return false;
    }
};

bool append(const std::string& file, const void* data, size_t bytes) {
    std::ofstream f(file, std::ios::binary | std::ios::app);
    return bool(f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes)));
}

// One rank on its card, from the thread that opened it.
class RankRun {
public:
    RankRun(Shared& s, uint32_t rank) : s_(s), rank_(rank) {}

    bool run() {
        std::string err;
        if (!start(err)) return s_.fail(rank_, err);
        const uint32_t n = static_cast<uint32_t>(s_.text.size());
        const uint32_t prompt = s_.o.prompt_rows == 0u ? n : std::min(s_.o.prompt_rows, n);
        for (uint32_t at = 0u; at < n;) {
            const uint32_t rows = at < prompt ? std::min(s_.o.rows, prompt - at) : 1u;
            if (!feed(std::span(s_.text).subspan(at, rows), at, err)) return s_.fail(rank_, err);
            at += rows;
        }
        for (uint32_t i = 0u; i < s_.o.decode; ++i) {
            int32_t token = 0;
            if (!pick(token, err)) return s_.fail(rank_, err);
            if (rank_ == 0u) std::printf("[TOKEN] position %u: %d\n", n + i, token);
            if (i + 1u < s_.o.decode && !feed({&token, 1u}, n + i, err)) return s_.fail(rank_, err);
        }
        for (uint32_t chats = 1u; s_.o.parts > 0u && chats <= s_.o.slots; chats *= 2u) {
            if (!time_parts(chats, err)) return s_.fail(rank_, err);
        }
        return true;
    }

private:
    bool start(std::string& err) {
        const dcard::Model m{s_.spec, s_.pack, s_.o.elfs};
        if (!dcard::open_rank(m, rank_options(s_.o, rank_), s_.sums, open_, &err)) return false;
        r_ = static_cast<dcard::RankCard*>(open_.owned.get());
        return true;
    }

    // One step of `tokens` from position `at`. A dump keeps the logits of every row, else only the last row has some,
    // and it leads the step.
    bool feed(std::span<const int32_t> tokens, uint32_t at, std::string& err) {
        const bool                dump = !s_.o.dump.empty() && at < s_.text.size();
        std::vector<dec::StepRow> rows;
        for (uint32_t i = 0u; i < tokens.size(); ++i) rows.push_back({tokens[i], static_cast<int32_t>(at + i), 0});
        if (!dump) std::rotate(rows.begin(), rows.end() - 1, rows.end());
        const uint32_t logit_rows = dump ? static_cast<uint32_t>(rows.size()) : 1u;
        const auto     t0         = Clock::now();
        dec::StepWatch          watch;
        if (dump && rank_ == 0u) {
            watch.stream = [this](int32_t l, uint64_t va, uint64_t n, std::string* e) { return keep_stream(l, va, n, e); };
        }
        if (!r_->model().step(rows, logit_rows, r_->port(), open_.sum, watch, &err)) return false;
        if (rank_ == 0u) {
            std::printf("[STEP] position %u, %zu rows: %.2f ms%s\n", at, rows.size(),
                        std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), dump ? " with dumps" : "");
            std::fflush(stdout);
        }
        for (uint32_t r = 0u; r < logit_rows; ++r) {
            if (!r_->model().logits(r, last_, &err)) return false;
            if (dump && !append(s_.o.dump + "/logits." + std::to_string(rank_) + ".f32", last_.data(), last_.size() * 4u)) {
                return err = "the dump of the logits", false;
            }
        }
        return true;
    }

    // The time of a step's parts, launch by launch: the first step of a size plans it and is left out.
    bool time_parts(uint32_t chats, std::string& err) {
        std::map<std::string, std::pair<double, uint32_t>> parts;  // microseconds and launches of all timed steps
        bool           counted = false;
        dec::StepWatch watch;
        watch.trace = [&](const banz::StepExecTrace& done) {
            if (!counted) return;
            for (const banz::OpDispatchRecord& op : done.ops) {
                auto& [us, launches] = parts[op.op_name.substr(0u, op.op_name.find('/')) + " " +
                                             (op.tpc_kernel_name.empty() ? "matrix or sum" : op.tpc_kernel_name)];
                us += op.elapsed_us;
                ++launches;
            }
        };
        const uint32_t at = s_.o.context - s_.o.parts - 1u;
        for (uint32_t i = 0u; i <= s_.o.parts; ++i) {
            std::vector<dec::StepRow> rows;
            for (uint32_t c = 0u; c < chats; ++c) rows.push_back({s_.text.front(), int32_t(at + i), int32_t(c)});
            counted = i > 0u;
            if (!r_->model().step(rows, chats, r_->port(), open_.sum, watch, &err)) return false;
        }
        if (rank_ == 0u) print_parts(chats, parts);
        return true;
    }

    void print_parts(uint32_t chats, const std::map<std::string, std::pair<double, uint32_t>>& parts) const {
        double all = 0.0;
        for (const auto& [name, part] : parts) {
            all += part.first;
            std::printf("[PART] %u rows: %9.1f us in %3u launches a step, %s\n", chats, part.first / s_.o.parts,
                        part.second / s_.o.parts, name.c_str());
        }
        std::printf("[PART] %u rows: %9.1f us a step, launches one by one\n", chats, all / s_.o.parts);
        std::fflush(stdout);
    }

    bool keep_stream(int32_t layer, uint64_t va, uint64_t bytes, std::string* err) {
        host_.resize(bytes);
        if (!r_->card().get(va, host_.data(), bytes, *err)) return false;
        return append(s_.o.dump + "/stream." + std::to_string(layer + 1) + ".bf16", host_.data(), bytes) ||
               (*err = "the dump of a stream", false);
    }

    // The best token over every rank's part of the vocabulary; a barrier before and after keeps the ranks together.
    bool pick(int32_t& token, std::string& err) {
        s_.parts[rank_] = last_;
        if (!barrier(err)) return false;
        if (rank_ == 0u) {
            float   best = -std::numeric_limits<float>::infinity();
            int32_t id = 0, at = 0;
            for (const auto& part : s_.parts) {
                for (const float v : part) {
                    if (v > best) best = v, id = at;
                    ++at;
                }
            }
            s_.next = id;
        }
        if (!barrier(err)) return false;
        token = s_.next;
        return true;
    }
    bool barrier(std::string& err) {
        float one = 1.0f;
        return s_.sums.meet().all_reduce(rank_, &one, sizeof(one), banz::ReduceDtype::Fp32, &err);
    }

    Shared&                                 s_;
    uint32_t                                rank_;
    dec::CrewRank                           open_;
    dcard::RankCard*                        r_ = nullptr;
    std::vector<float>                      last_;
    std::vector<uint8_t>                    host_;
};

bool read_tokens(const std::string& file, uint32_t vocab, std::vector<int32_t>& out) {
    std::ifstream f(file, std::ios::binary);
    int32_t       v = 0;
    while (f.read(reinterpret_cast<char*>(&v), sizeof(v))) out.push_back(v);
    return !out.empty() && std::all_of(out.begin(), out.end(), [&](int32_t t) { return t >= 0 && uint32_t(t) < vocab; });
}

int run_cards(const Options& o, const ge::ModelGraphSpec& spec) {
    std::string     err;
    dec::PackSource pack;
    if (!pack.open(rank_file(o), &err)) return std::printf("[FAIL] %s\n", err.c_str()), 1;
    Shared s{o, spec, pack, {}, dcard::Sums(o.world), {}, {}, {}, 0};
    s.parts.resize(o.world);
    if (!read_tokens(o.tokens, spec.vocab_size, s.text)) return std::printf("[FAIL] tokens %s\n", o.tokens.c_str()), 1;
    if (!o.dump.empty() && std::ifstream(o.dump + "/stream.0.bf16").good()) {
        return std::printf("[FAIL] %s holds a dump already\n", o.dump.c_str()), 1;
    }
    if (!ge::open_rank_cards_first(o.world, err)) return std::printf("[FAIL] %s\n", err.c_str()), 1;
    std::vector<std::thread> ranks;
    for (uint32_t r = 0u; r < o.world; ++r) ranks.emplace_back([&s, r] { RankRun(s, r).run(); });
    for (std::thread& t : ranks) t.join();
    if (!s.err.empty()) return std::printf("[FAIL] %s\n", s.err.c_str()), 1;
    std::printf("RUN PASS: %zu text tokens, %u decoded, %u cards\n", s.text.size(), o.decode, o.world);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) {
        std::printf("usage: banz_decoder_runner --spec F [--strict-spec] (--dry-start [--pack DIR] [--elfs DIR] | --pack DIR --elfs DIR "
                    "--tokens F [--prompt-rows N] [--decode N] [--dump DIR]) [--tp N] [--context N] [--chats N] [--rows N] "
                    "[--layers N] [--parts N]\n");
        return 2;
    }
    std::string        err;
    ge::ModelGraphSpec spec;
    if (!ge::ModelGraphSpec::load_file(o.spec, spec, &err)) return std::printf("[FAIL] spec: %s\n", err.c_str()), 1;
    if (!spec.row_decoder()) return std::printf("[FAIL] the spec's architecture.step_lowering is not row_decoder\n"), 1;
    return o.dry ? dry_start(o, spec) : run_cards(o, spec);
}
