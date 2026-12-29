// SPDX-License-Identifier: Apache-2.0
// The card side of a drafter that fills a block of tokens in one pass (ge::BlockDrafterSpec), beside a row decoder on one
// card: its weights as they are stored (FP8 matrices, one scale a 128 rows), its rings in 4 bit pages, and two lists of
// launches. Formulas: tools/banz_ref_block_drafter.py. Model free.
//
// follow: a target step's last launches. The step's rows after some target layers become keys and values of the drafter's
//   rings, every row of every step, as the target's own rings take them. So a row the verify refused needs no taking
//   back: the chat feeds its position again and writes over it, and a block's own keys and values go the same way.
// draft: a block a chat (its last real token, then masks) through the layers, the target's head, the best tokens of each
//   row and the walk over the pair scores.
#pragma once

#include "banz/core/drafts/direct_chain_tree.hpp"
#include "banz/core/drafts/dspine2_verify_adapter.hpp"
#include "banz/core/decoder/decoder_kv.hpp"
#include "banz/core/decoder/decoder_weights.hpp"
#include "banz/core/decoder/spec_tree_oncard.hpp"
#include "banz/core/decoder/spec_tree_packet.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/launch_port.hpp"
#include "banz/layer_graph.hpp"
#include "banz/load/weight_upload.hpp"
#include "banz/mme_cache.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace banz::core::decoder {

// What the drafter borrows from its target.
struct DrafterHost {
    const ge::ModelGraphSpec* spec    = nullptr;
    ge::TpcKernelRegistry*    kernels = nullptr;
    ge::MmeDescriptorCache*   mme     = nullptr;
    uint64_t embed_va = 0u, head_va = 0u, head_scales_va = 0u;  // the raw token rows (BF16), the FP8 head and its scales
    uint32_t head_words = 0u;                                   // rows of the head, whole blocks of 128
    uint32_t context = 0u, slots = 0u, max_rows = 0u;           // of the target's steps
    uint32_t keep_rows = 0u;                                    // rows a chat may go back (RankOptions::keep_rows)
};

// A chat whose next tokens are asked: `token` is its last real one, not fed yet, `position` where it will be fed.
struct DraftSeat {
    int32_t slot = 0, position = 0, token = 0;
};

// The on-card tree verify (BANZ_CORE_SPEC_TREE_ONCARD): one W19 Packet in, one Result out, a chat each.
inline constexpr char kSpecTreeVerifyKernel[] = "core_spec_tree_verify_oncard";

// Runs something else in place of a bound vector launch and says so in `done`; false: it failed.
using ReplaceLaunch = std::function<bool(const ge::TpcLaunchParams& launch, bool& done, std::string* err)>;

// The launches of one shape, bound to their addresses.
struct LaunchList {
    struct One {
        bool                 mme = false;
        ge::MmeShapeKey      shape{};
        uint64_t             a = 0u, b = 0u, c = 0u;
        ge::TpcLaunchParams  tpc{};
        std::string          what;
    };
    std::vector<One> all;

    bool run(ge::MmeDescriptorCache& mme, LaunchPort& port, std::string* err, const ReplaceLaunch& replace = {}) const;
};

class BlockDrafterRank {
public:
    // Plans the rings. Touches no memory of a card.
    bool compile(const DrafterHost& host, std::string* err);
    // Uploads the weights and allocates rings, tables and buffers.
    bool load(const TensorSource& source, weights::DmaOps ops, uint32_t threads, std::string* err);

    // Whether the step's rows after target layer `layer` are read, and the launch that takes them from `stream_va`.
    bool reads(int32_t layer) const noexcept;
    bool tap(int32_t layer, uint64_t stream_va, uint32_t rows, LaunchPort& port, std::string* err);
    // Puts the places of a step's rows on the card; before the step.
    bool follow_inputs(std::span<const StepRow> rows, std::string* err);
    // The launches that write the tapped rows into the rings; after the step's.
    bool follow(uint32_t rows, LaunchPort& port, std::string* err);

    // Call before target follow_inputs/tap/follow. The port binds all of
    // those producers to its private view. No packet verifier on this path.
    template<class Port>
    static drafts::direct_chain::Result verify_direct_chain(
            const spec_tree::TreeLayout& layout, drafts::direct_chain::Options opts, Port& port) {
        namespace dc = ::banz::core::drafts::direct_chain;
        if (!opts.allow_branches) return {dc::Status::disabled};
        if (!layout.valid() || layout.count > dc::capacity) return {dc::Status::invalid};
        std::array<dc::Node, dc::capacity> rows{};
        for (unsigned i = 0; i < layout.count; ++i)
            rows[i] = {layout.tokens[i], layout.parents[i]};
        auto tree = dc::Tree::build({rows.data(), layout.count},
                                    {layout.ancestor_masks.data(), layout.count});
        if (!tree) return {dc::Status::invalid};
        for (unsigned i = 0; i < layout.count; ++i)
            if (layout.depths[i] != tree->depth(i)) return {dc::Status::invalid};
        return dc::run(*tree, opts, port.live(),
            [&](const auto& parent) { return port.fork(parent); },
            [&](auto& view, dc::Row row, int32_t& next) {
                return port.append_direct(view, row, next);
            },
            [&](const auto& view, const dc::Result& path) { return port.ready(view, path); });
    }

    // Planner ceiling for speculative draft-tree verify rows across all active chats (never routes 256 rows).
    static constexpr uint32_t kMaxSpecTreeBatchRows = 144u;
    static_assert(drafts::sidecar::kMaxVerifyRows == kMaxSpecTreeBatchRows, "the sidecar plans verify rows to this ceiling");

    // BANZ_CORE_DSPINE2=1: a block draft sidecar's chain [anchor, y0 .. y(gamma - 1)] through the same port and private
    // views as verify_direct_chain; a linear chain reads no branch switch. Off: disabled, the port is never called.
    template<class Port>
    static drafts::spine_verify::Outcome verify_sidecar_chain(const drafts::sidecar::DSpine2Config& spine,
                                                              const drafts::spine_verify::ChainAsk& ask,
                                                              drafts::direct_chain::Options opts, Port& port) {
        return drafts::spine_verify::verify_sidecar_chain(spine, ask, opts, port.live(), port);
    }

    // One block a seat. put_seats and read_drafts are the host's part, launch the card's: `depth` drafts a seat.
    bool put_seats(std::span<const DraftSeat> seats, uint32_t depth, std::string* err);
    bool launch(uint32_t seats, uint32_t depth, LaunchPort& port, std::string* err, const ReplaceLaunch& replace = {});
    bool read_drafts(uint32_t seats, uint32_t depth, std::vector<std::vector<int32_t>>& out, std::string* err);

    // Speculative draft-tree planning & verification gated by BANZ_CORE_SPEC_TREE_ONCARD (off by default).
    spec_tree::TreeBudget plan_tree_budget(uint32_t active_chats, float accept_rate, bool switch_on,
                                           const spec_tree::TreeBudgetConfig& cfg = {}) const noexcept;
    spec_tree::TreeBudget plan_tree_budget(uint32_t active_chats, float accept_rate,
                                           const spec_tree::TreeBudgetConfig& cfg = {}) const noexcept;
    bool build_draft_tree(int32_t anchor_token, std::span<const int32_t> draft_tokens, uint32_t max_nodes,
                          spec_tree::TreeLayout& out, std::string* err = nullptr) const;
    bool verify_draft_tree(bool switch_on, const spec_tree::TreeLayout& tree,
                           std::span<const spec_tree::CandidateRow> target_rows,
                           std::span<const spec_tree::ProbRow> draft_q_rows,
                           const spec_tree::VerifyConfig& cfg, spec_tree::PathResult& out,
                           uint32_t active_chats = 1u, std::string* err = nullptr) const;
    bool pack_draft_tree_packet(const spec_tree::TreeLayout& tree,
                                std::span<const spec_tree::CandidateRow> target_rows,
                                std::span<const spec_tree::ProbRow> draft_q_rows,
                                const spec_tree::VerifyConfig& cfg, spec_tree::wire::Packet& pkt,
                                uint32_t active_chats = 1u, std::string* err = nullptr) const;

    // BANZ_CORE_SPEC_TREE_ONCARD: core_spec_tree_verify_oncard over packed trees, one chat a TPC. Card 4 gate 2: with
    // box_size[0] = 1 the synced chain stays at 21.9 to 28.2 us for 1 to 16 chats, one box of all chats took 197.6 us.
    // Whether the kernel's image and the room for its trees are placed (the switch at compile, the file at boot).
    bool spec_tree_card() const;
    // One Result a packet, in the packets' order (spec_tree::wire::unpack reads it). False: nothing ran or nothing was read.
    bool verify_trees_card(std::span<const spec_tree::wire::Packet> packets, LaunchPort& port,
                           std::vector<spec_tree::wire::Result>& out, std::string* err);
    // Shared batch guard and launch descriptor builders (used by verify_trees_card and host tests).
    static std::string spec_tree_refusal(std::span<const spec_tree::wire::Packet> packets, uint32_t slots);
    static ge::TpcLaunchParams spec_tree_launch(const ge::TpcKernelSlot& kernel, uint64_t packets_va,
                                                uint64_t results_va, uint32_t chats);

    const KvPlan& kv() const noexcept { return kv_; }
    uint64_t      weight_bytes() const noexcept { return weights_.bytes; }
    uint64_t      buffer_bytes() const noexcept { return buffer_bytes_; }
    uint32_t      block() const noexcept { return d_.block_size; }
    // The address of a named buffer, for a test's look inside; 0 when there is none.
    uint64_t buffer(const std::string& name) const;

private:
    friend class BlockLauncher;
    struct Places {  // the tables a step reads, one after another from `inputs_va_`
        uint64_t positions = 0u, pages = 0u, tables = 0u, meta = 0u, tokens = 0u, anchors = 0u, end = 0u;
    };
    Places places(uint32_t rows, uint32_t seats) const noexcept;
    bool   put(uint64_t va, const std::vector<uint8_t>& bytes, std::string* err);
    bool   weight_list(std::vector<BuiltWeight>& out) const;
    bool   place_buffers(std::string* err);
    bool   place_tables(std::string* err);
    std::string tree_refusal(std::span<const spec_tree::wire::Packet> packets) const;

    DrafterHost                     host_{};
    ge::BlockDrafterSpec            d_{};
    uint32_t                        hidden_ = 0u;
    bool                            tree_card_ = false;  // BANZ_CORE_SPEC_TREE_ONCARD at compile: room for the card's trees
    KvPlan                          kv_;
    PlacedWeights                   weights_;
    weights::DmaOps                 ops_;
    uint64_t                        kv_va_ = 0u, rope_va_ = 0u, inputs_va_ = 0u, buffer_bytes_ = 0u;
    std::map<std::string, uint64_t> buffers_;
    std::map<uint32_t, LaunchList>  follow_;                         // by rows
    std::map<std::pair<uint32_t, uint32_t>, LaunchList> draft_;      // by seats, depth
};

}  // namespace banz::core::decoder
