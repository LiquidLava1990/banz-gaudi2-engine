// Qwen4 decode part (engine/parts/qwen4/decode_part.hpp) against the core part contract (parts_registry.hpp):
// the layout is data (TP1 runs, every other required layout is refused with a reason), a step must be bound and
// agree with the shape, rows must be a decode width (up to max_rows, a whole number of chats, at most max_batch
// chats; a drafting step takes its exact width, as the runner builds chats x 4 tokens, a plain step a bucket of the
// prewarm list), and a refused build leaves the output untouched.
// The chain bytes themselves are proven by test_qwen4_parts_chain_hash.cpp against hashes recorded before the move.
#include "banz_qwen4_direct_decode.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace q4 = banz::qwen4;
namespace pq = banz::parts::qwen4;
namespace core = banz::core;

int g_bad = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_bad;
    std::printf("FAIL %s\n", what.c_str());
}

struct Model {
    q4::Qwen4DirectDims dims{};
    q4::Qwen4DirectConfig cfg{};
    q4::Qwen4DirectSramLayout sram{};
    q4::Qwen4WorkspaceVas ws{};
    q4::Qwen4KernelBank kernels{};
    q4::Qwen4MmeBank mme{};
    std::vector<q4::Qwen4LayerWeights> layers;

    pq::Qwen4DecodePart part() { return pq::Qwen4DecodePart({&dims, &cfg, &sram, &ws}, {&kernels, &mme, &layers}); }
};

q4::Qwen4StepRequest plain_step(uint32_t bucket, uint32_t active) {
    q4::Qwen4StepRequest r{};
    r.bucket_rows = bucket;
    r.active_rows = active;
    r.tokens_per_sequence = 1u;
    return r;
}

core::StepShape shape_of(uint32_t rows, uint32_t chats, uint32_t draft_k) {
    core::StepShape s{};
    s.rows = rows;
    s.chats = chats;
    s.draft_k = draft_k;
    return s;  // layout left at its default: one card, rank 0
}

void test_shape_from_step() {
    const core::StepShape a = pq::decode_shape(plain_step(4u, 3u), core::CardLayout{});
    check(a.rows == 4u && a.chats == 3u && a.draft_k == 0u, "3 chats in bucket 4: rows 4, chats 3, draft 0");
    q4::Qwen4StepRequest v = plain_step(16u, 0u);
    v.tokens_per_sequence = 4u;
    v.is_spec_verify = true;
    const core::StepShape b = pq::decode_shape(v, core::CardLayout{});
    check(b.rows == 16u && b.chats == 4u && b.draft_k == 3u, "4 chats x 4 tokens: rows 16, chats 4, draft 3");
    check(b.prefill_tokens == 0u, "a decode step has no prompt tokens");
}

void test_bounds(Model& m) {
    const auto part = m.part();
    const core::PartBounds b = part.bounds();
    check(!part.name().empty(), "the part has a name");
    check(b.max_rows == m.cfg.max_rows, "max rows follow the engine config");
    check(b.layouts.size() == 1u && b.layouts[0] == core::LayoutKey{core::LayoutKind::kTensor, 1u},
          "bounds name TP1 as the only layout");
    check(b.exact_vs_reference, "the part claims the reference bytes");
}

void test_layouts(Model& m) {
    const q4::Qwen4StepRequest step = plain_step(2u, 0u);
    for (const core::LayoutKey key : core::required_layouts()) {
        for (uint32_t rank = 0u; rank < key.world; ++rank) {
            core::CardLayout layout{};
            std::string err;
            check(core::make_layout(key, rank, layout, &err), "make_layout " + core::layout_name(key));
            core::StepShape s = shape_of(2u, 2u, 0u);
            s.layout = layout;
            auto part = m.part();
            part.bind_step({&step, nullptr, nullptr});
            const bool one_card = key.kind == core::LayoutKind::kTensor && key.world == 1u;
            const core::Refusal r = part.refuse(s);
            check(r.empty() == one_card, core::layout_name(key) + " rank " + std::to_string(rank) +
                                             (one_card ? " runs" : " is refused") + " (" + r.reason + ")");
            if (one_card) continue;
            std::vector<::ge::ChainOpSpec> out(3u);
            std::string berr;
            check(!part.build(s, out, &berr) && !berr.empty() && out.size() == 3u,
                  core::layout_name(key) + ": build refuses with a reason and leaves the output");
        }
    }
}

void test_refusals(Model& m) {
    auto unbound = m.part();
    check(!unbound.refuse(shape_of(2u, 2u, 0u)).empty(), "no bound step is refused");
    std::vector<::ge::ChainOpSpec> out;
    std::string err;
    check(!unbound.build(shape_of(2u, 2u, 0u), out, &err) && !err.empty() && out.empty(), "no bound step: no build");

    const q4::Qwen4StepRequest step = plain_step(2u, 0u);
    auto part = m.part();
    part.bind_step({&step, nullptr, nullptr});
    check(part.refuse(shape_of(2u, 2u, 0u)).empty(), "the bound step's own shape runs");
    check(!part.refuse(shape_of(2u, 1u, 0u)).empty(), "chats that disagree with the step are refused");
    check(!part.refuse(shape_of(2u, 2u, 1u)).empty(), "a draft depth that disagrees with the step is refused");
    check(!part.refuse(shape_of(4u, 2u, 0u)).empty(), "rows that disagree with the step are refused");

    const q4::Qwen4StepRequest zero = plain_step(0u, 0u);
    part.bind_step({&zero, nullptr, nullptr});
    check(!part.refuse(shape_of(0u, 0u, 0u)).empty(), "0 rows is refused");
    const uint32_t over = m.cfg.max_rows + 1u;
    const q4::Qwen4StepRequest big = plain_step(over, 0u);
    part.bind_step({&big, nullptr, nullptr});
    check(!part.refuse(shape_of(over, over, 0u)).empty(), "rows above max_rows are refused");

    q4::Qwen4StepRequest no_tokens = plain_step(2u, 0u);
    no_tokens.tokens_per_sequence = 0u;
    part.bind_step({&no_tokens, nullptr, nullptr});
    check(!part.refuse(shape_of(2u, 0u, 0u)).empty(), "0 tokens a chat is refused");

    pq::Qwen4DecodePart no_model({nullptr, nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr});
    no_model.bind_step({&step, nullptr, nullptr});
    check(!no_model.refuse(shape_of(2u, 2u, 0u)).empty(), "a part without model state is refused");
}

// A drafted step of `chats` chats checking `tokens` rows each, in a bucket of exactly that many rows.
q4::Qwen4StepRequest verify_step(uint32_t chats, uint32_t tokens) {
    q4::Qwen4StepRequest r = plain_step(chats * tokens, chats * tokens);
    r.tokens_per_sequence = tokens;
    r.is_spec_verify = true;
    return r;
}

// Refusal reason of `step` as the engine asks it: the shape the step itself describes.
std::string refusal_of(Model& m, const q4::Qwen4StepRequest& step) {
    auto part = m.part();
    part.bind_step({&step, nullptr, nullptr});
    return part.refuse(pq::decode_shape(step, core::CardLayout{})).reason;
}

void test_step_widths(Model& m) {
    // The runner's exact step widths (3, 5, 6 and 7 chats x 4 tokens): 20 and 28 are in no prewarm list.
    for (const uint32_t chats : {3u, 5u, 6u, 7u}) {
        const std::string why = refusal_of(m, verify_step(chats, 4u));
        check(why.empty(),
              std::to_string(chats * 4u) + " rows (" + std::to_string(chats) + " chats x 4 tokens) runs: " + why);
    }
    // A width that is no whole number of chats is refused, naming the tokens a chat.
    q4::Qwen4StepRequest uneven_step = verify_step(2u, 4u);
    uneven_step.bucket_rows = uneven_step.active_rows = 10u;
    const std::string uneven = refusal_of(m, uneven_step);
    check(!uneven.empty() && uneven.find("tokens") != std::string::npos,
          "10 rows of 4 tokens a chat is refused naming the tokens (" + uneven + ")");
    // The bound is max_rows: its own value runs, the next width does not.
    Model capped = m;
    capped.cfg.max_rows = 28u;
    check(refusal_of(capped, verify_step(7u, 4u)).empty(), "28 rows run under max_rows 28");
    check(!refusal_of(capped, verify_step(8u, 4u)).empty(), "32 rows are refused under max_rows 28");
    check(!refusal_of(capped, plain_step(29u, 29u)).empty(), "29 rows are refused under max_rows 28");
}

// The rule the engine's request gate always had: a step of one token a chat takes a bucket of the prewarm list (the
// padded width the runner picks), only a drafting step takes its exact width, and the chats are at most max_batch.
void test_plain_steps_and_chat_count(Model& m) {
    for (const uint32_t rows : {1u, 2u, 4u, 5u, 6u, 8u, 12u, 16u, 24u, 32u}) {
        const std::string why = refusal_of(m, plain_step(rows, rows));
        check(why.empty(), "plain " + std::to_string(rows) + " rows is a bucket and runs: " + why);
    }
    for (const uint32_t rows : {3u, 7u, 9u, 10u, 20u, 28u}) {
        check(!refusal_of(m, plain_step(rows, rows)).empty(),
              "plain " + std::to_string(rows) + " rows is no bucket: it is padded by the runner, so refused here");
    }
    Model few = m;
    few.dims.max_batch = 4u;
    check(refusal_of(few, verify_step(4u, 4u)).empty(), "4 chats x 4 tokens run with max_batch 4");
    check(!refusal_of(few, verify_step(5u, 4u)).empty(), "5 chats x 4 tokens (20 rows) are refused with max_batch 4");
    check(refusal_of(few, plain_step(4u, 4u)).empty(), "plain 4 rows (4 chats) run with max_batch 4");
    check(!refusal_of(few, plain_step(8u, 8u)).empty(), "plain 8 rows (8 chats) are refused with max_batch 4");
}

// The chat limit counts the real chats of a step (its live rows over the tokens a chat), not the rows of the bucket:
// the engine builds every bucket of the prewarm list at init (no live rows yet) and pads fewer chats into a bucket.
void test_prepared_buckets_and_real_chats(Model& m) {
    Model few = m;
    few.dims.max_batch = 4u;
    for (const uint32_t rows : {1u, 2u, 4u, 5u, 6u, 8u, 12u, 16u, 24u, 32u}) {
        const std::string why = refusal_of(few, plain_step(rows, 0u));
        check(why.empty(), "bucket " + std::to_string(rows) + " built ahead (no live rows) runs, max_batch 4: " + why);
    }
    check(refusal_of(few, plain_step(8u, 3u)).empty(), "3 chats padded into bucket 8 run with max_batch 4");
    check(refusal_of(few, plain_step(16u, 4u)).empty(), "4 chats padded into bucket 16 run with max_batch 4");
    check(!refusal_of(few, plain_step(8u, 5u)).empty(), "5 chats in bucket 8 are refused with max_batch 4");
    check(!refusal_of(few, plain_step(16u, 16u)).empty(), "16 chats in bucket 16 are refused with max_batch 4");
    check(!refusal_of(few, verify_step(5u, 4u)).empty(), "5 chats x 4 tokens are refused with max_batch 4");
}

}  // namespace

int main() {
    Model m;
    test_shape_from_step();
    test_bounds(m);
    test_layouts(m);
    test_refusals(m);
    test_step_widths(m);
    test_plain_steps_and_chat_count(m);
    test_prepared_buckets_and_real_chats(m);
    std::printf("qwen4 decode part: %d failed\n", g_bad);
    return g_bad ? 1 : 0;
}
