// SPDX-License-Identifier: Apache-2.0
// Chats on the core serve loop over the row decoder for the host tests: ranks on simulated card memory (every launch
// computed from its descriptors), the stepper over them, and a session of request lines in and frames out.
// The made up model and its rig are test_core_decoder.cpp's own, taken in whole so every test follows one model.
#pragma once

#define main test_core_decoder_main
#include "test_core_decoder.cpp"
#undef main

#include "banz/core/decoder/decoder_crew.hpp"
#include "banz/core/decoder/decoder_serve.hpp"

#include <set>

namespace {

namespace serve = banz::core::serve;

constexpr uint32_t kContext = 256u, kSlots = 16u, kStepRows = 48u, kReply = 10u;
constexpr uint64_t kDrafterHbm = 2ull << 30u;

// The rows of the largest step, and those of prompt pieces beside writing chats.
struct StepSizes {
    uint32_t rows = kStepRows, prompt = 24u;
};

// `world` ranks over simulated memory, each on its own thread, and the stepper over them.
struct Engine {
    StepSizes                          sizes;
    ge::ModelGraphSpec                 spec;
    std::vector<std::unique_ptr<Rig>>  rigs;
    std::unique_ptr<banz::RankOrderReduce> reduce;
    dec::DecoderCrew                   crew;
    std::unique_ptr<dec::DecoderStepper> stepper;
    uint32_t                           mixed = 0u, widest = 0u;  // steps with logit rows and prompt rows; rows of one

    // `text`: the spec to run instead of the model's own; `drafter`: the weights of the block drafter it names; `keep`:
    // rows an ended chat may go back.
    Engine(const Shape& m, uint32_t world, std::string text = "", const dec::TensorSource* drafter = nullptr, uint32_t keep = 0u, StepSizes steps = {}) : sizes(steps) {
        const MemorySource w(m);
        std::string        err;
        if (text.empty()) text = spec_text(m);
        check(ge::ModelGraphSpec::parse_json(text, spec, &err), "spec: " + err);
        reduce = std::make_unique<banz::RankOrderReduce>(world);
        rigs.resize(world);
        const auto open = [&](uint32_t r, dec::CrewRank& out, std::string* e) {
            dec::RankOptions o;
            o.world = world, o.rank = r, o.context = kContext, o.slots = kSlots, o.max_rows = sizes.rows;
            o.row_buckets  = true;
            o.keep_rows    = keep;
            o.block_drafts = drafter != nullptr;
            rigs[r]        = drafter != nullptr ? std::make_unique<Rig>(kDrafterHbm) : std::make_unique<Rig>();
            if (!rigs[r]->start(text, w, o, *e)) return false;
            if (drafter != nullptr && !rigs[r]->rank.load_drafter(*drafter, 2u, e)) return false;
            out.model = &rigs[r]->rank;
            out.port  = &rigs[r]->port;
            out.free_bytes = [this, r] { return rigs[r]->room.free_bytes(); };
            if (world == 1u) return true;
            out.sum = [this, r](uint64_t va, uint64_t values, std::string* why) {
                return reduce->all_reduce(r, const_cast<uint8_t*>(rigs[r]->hbm.at(va, values * 2u)), values * 2u,
                                          banz::ReduceDtype::Bf16, why);
            };
            return true;
        };
        check(crew.start(world, open, [this] { reduce->abort(); }, &err), "crew: " + err);
        stepper = std::make_unique<dec::DecoderStepper>(
            dec::StepperShape{kSlots, kContext, sizes.rows, m.vocab, 0u, keep},
            [this](std::span<const dec::StepRow> rows, uint32_t logit_rows, std::vector<std::vector<float>>& logits,
                   std::string* e) {
                std::set<int32_t> slots;
                for (const auto& r : rows) slots.insert(r.slot);
                mixed += rows.size() > logit_rows && slots.size() > 1u ? 1u : 0u;
                widest = std::max(widest, static_cast<uint32_t>(rows.size()));
                return crew.step(rows, logit_rows, logits, e);
            },
            [this] { return crew.free_bytes(); });
    }
};

struct Reply {
    std::vector<int32_t> tokens;
    uint32_t             kept = 0u;  // tokens its first frames say were not read again
    std::string          end;  // "stop", "length", "cancelled" or the error text
    uint64_t             free_bytes = 0u;  // as its last frame says
};

std::string field(const std::string& line, const std::string& key) {
    const auto at = line.find("\"" + key + "\":");
    if (at == std::string::npos) return "";
    const size_t from = at + key.size() + 3u;
    if (line[from] == '"') return line.substr(from + 1u, line.find('"', from + 1u) - from - 1u);
    return line.substr(from, line.find_first_of(",}", from) - from);
}

// A serve session: lines in, frames kept by chat.
struct Session {
    std::map<uint64_t, Reply>         replies;
    std::vector<std::string>          other;  // lines of no chat
    serve::Wire                       wire{[this](const std::string& text) {  // one line, or several token lines behind the loop
        for (size_t at = 0u; at <= text.size();) {
            const size_t end = std::min(text.find('\n', at), text.size());
            take(text.substr(at, end - at)), at = end + 1u;
        }
    }};
    serve::Inbox                      inbox{wire, true};
    std::unique_ptr<serve::BatchLoop> loop;

    Session(Engine& e, std::vector<int32_t> ends, double cap = 0.0) : Session(e, *e.stepper, std::move(ends), cap) {}
    Session(Engine& e, dec::DecoderStepper& stepper, std::vector<int32_t> ends, double cap = 0.0)
        : Session(e.spec, stepper, std::move(ends), cap, e.sizes.prompt) {}
    Session(ge::ModelGraphSpec spec, dec::DecoderStepper& stepper, std::vector<int32_t> ends, double cap = 0.0, uint32_t prompt_rows = StepSizes{}.prompt) {
        spec.eos_token_ids      = std::move(ends);
        spec.final_logit_softcap = cap;
        loop = dec::make_serve_loop(spec, stepper, wire, inbox, prompt_rows);
    }
    void take(const std::string& l) {
        const std::string id = field(l, "id"), event = field(l, "event");
        if (id.empty()) return other.push_back(l);
        Reply& r = replies[std::stoull(id)];
        if (!field(l, "tok").empty()) r.tokens.push_back(std::stoi(field(l, "tok")));
        if (event == "done") r.end = field(l, "finish_reason");
        if (!field(l, "cached_tokens").empty()) r.kept = static_cast<uint32_t>(std::stoul(field(l, "cached_tokens")));
        if (!field(l, "free_hbm_bytes").empty()) r.free_bytes = std::stoull(field(l, "free_hbm_bytes"));
        if (event == "cancelled") r.end = event;
        if (event == "error") r.end = field(l, "error");
    }
    void ask(uint64_t id, const std::vector<int32_t>& prompt, const std::string& extra = "",
             uint32_t reply = kReply) {
        std::string ids;
        for (const int32_t t : prompt) ids += (ids.empty() ? "" : ",") + std::to_string(t);
        inbox.line("{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids +
                   "],\"max_tokens\":" + std::to_string(reply) + extra + "}");
    }
    bool tick() { return loop->tick(); }
    bool finish() {
        for (int i = 0; i < 2000; ++i) {
            if (!tick()) return false;
            if (loop->scheduler().empty() && loop->pending_count() == 0u) return true;
        }
        return false;
    }
};

std::vector<int32_t> prompt_of(uint32_t chat, uint32_t vocab) { return text_of(9u + 5u * chat % 47u, 100u + chat, vocab); }

}  // namespace
