// SPDX-License-Identifier: Apache-2.0
#pragma once
// One launch through the direct decode engine, any model: which launches it takes, a bucket's first use, the step's hooks
// (banz/core/session/session_direct_hooks.hpp) and what is checked behind it. Fails closed: false with an empty error sends
// the launch to the step executor, false with an error stops the step. `Facts`, besides the hooks' own:
//   kWorld, kTag, kPagedKernel, kIndexWeight, kScratchColumns
//   whole_chain_hooks(r)                    the hooks the whole step's chain is built for
//   note_rows(r, in, launch, row_slots)     the step's rows, for the model's own score counters
//   lists_fit(r, bucket, state, row_slots)  every row's key list fits the bucket's matrix attention
//   skips_short_lists(), cuts_index(), step_times()   switches
//   experts_ran(r, rows, stats, launch, async, err)   behind a step whose experts ran as a ping pong; false: no step
// Header only, no switch of its own.
#ifndef BANZ_DD_MME_ATTN_HOST_FIXTURE
#include "banz/core/drafts/direct_chain_tree.hpp"
#include "banz/core/drafts/dspine2_verify_adapter.hpp"
#include "banz/core/async_host_pipe.hpp"
#include "banz/core/session/session_direct_hooks.hpp"
#include "banz/core/session/session_steer.hpp"
#include "banz/core/attention/dd_mme_attn.hpp"
#include "banz/core/mme_template_find.hpp"
#include "banz/core/session/host_key_lists.hpp"
#endif

#include <bit>
#include <optional>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

// Scope is one synchronous direct step on one rank. The page snapshot
// precedes producers. The list ticket is read by HostKeyLists after resolution.
struct DdShortMlaDispatch {
    // short_mla_card4_gate2.txt: PASS card=4 cases=16 bit_diff=0
    static constexpr bool kCard4ParityVerified = true;

    const std::vector<int32_t>& positions;
    const int32_t* slots;
    uint32_t active;
    uint64_t page_generation, kernel_epoch;
    const void* slab_data;
    uint64_t source_generation;
    uint64_t selected = 0, submitted = 0;

    // Some owners publish a separate pair of producer generations. Never
    // accept half a pair, or a matched pair that changed during this step.
    template<class B>
    static uint64_t source_epoch(const B& bp, uint64_t ticket) {
        if constexpr (requires { bp.list_generation; bp.page_generation; })
            return bp.list_generation == bp.page_generation ? bp.page_generation : 0;
        else if constexpr (requires { bp.list_generation; } || requires { bp.page_generation; })
            return 0;
        else
            return ticket; // synchronous resolution from this owner and slab
    }

    static bool verified(const direct::DdMmeAttnPlan& p) noexcept {
        const auto& s = p.shape;
        const auto& k = p.kernels;
        return kCard4ParityVerified && s.rows == 6u && s.keys_per_row == 640u &&
               s.heads == 16u && s.head_dim == 512u && !p.any_rows && p.keylist_source.empty() &&
               k.gather_vectors == 1u && k.gather.code_hash == 11935070312008879122ULL &&
               k.softmax.code_hash == 5658381912969134238ULL && k.merge.code_hash == 10671917397443134244ULL;
    }

    static const direct::DdShortMlaTemplates& templates() {
        static thread_local const auto built = [] {
            direct::DdShortMlaTemplates t{};
            const auto shape = direct::dd_short_mla_shape(16u, 512u);
            constexpr auto mem = ::ge::MmeMemorySpace::SRAM;
            std::string why;
            t.qk_ready = mme::build_into(t.qk, shape.qk_key(), mem, mem, mem, &why);
            t.pv_ready = mme::build_into(t.pv, shape.pv_key(), mem, mem, mem, &why);
            return t;
        }();
        return built;
    }

    template<class R, class B, class State>
    bool stage(R& r, const B& bp, const State& bs, uint32_t li, const int32_t* row_slots,
               KeyListShape shape, std::string* err) {
        const auto& ws = r.direct_decode.workspace();
        const KeyListAddrs to{ws.dd_mme_attn_pb_va, ws.dd_mme_attn_sl_va, ws.dd_mme_attn_mask_va};
        const auto resolve = [&](direct::DdMmeAttnKeyLists& lists, const auto& kv, const int32_t* meta,
                                 bool pool, uint64_t generation, std::string* why) -> std::optional<bool> {
            using namespace ::banz::core::direct;
            const auto& p = bs.mme_attn_plan;
            if (li >= 64u || li >= bs.paged_attn_layers.size() || !(bs.mme_attn_layer_mask & (1ULL << li)) ||
                row_slots != slots || !page_generation || generation != page_generation ||
                r.card.dev().kernel_epoch() != kernel_epoch || !verified(p) ||
                p.gather_pb_va != to.blocks || p.gather_sl_va != to.rows || p.mask_va != to.mask ||
                to.blocks == to.rows || to.rows == to.mask || to.mask == to.blocks) return std::nullopt;
            if (!source_generation || bp.slab->data() != slab_data ||
                source_epoch(bp, generation) != source_generation) return std::nullopt;
            if (selected & (1ULL << li)) return fail(why, "short MLA duplicate staging");

            // 640 is classified as sparse by capacity. Check the actual signed
            // physical pairs, lane occupancy and mask, never that capacity label.
            const auto& mla = bs.paged_attn_layers[li].mla_attn;
            direct::DdMmeAttnBindings bind{};
            if (!direct::DdMmeAttnBindings::from_paged_attn(mla, p.shape, bs.attn_sram.q_all, bs.attn_sram.mla_pv, bind) ||
                (mla.tensors[0].tensor_config & 15u) != uint32_t(::ge::kTpcDtBf16) ||
                (bind.k_cache.tensor_config & 15u) != uint32_t(::ge::kTpcDtBf16) ||
                (bind.win_cache.tensor_config & 15u) != uint32_t(::ge::kTpcDtBf16) ||
                (bind.out.tensor_config & 15u) != uint32_t(::ge::kTpcDtBf16) ||
                (bind.attn_sink.tensor_config & 15u) != uint32_t(::ge::kTpcDtFp32) ||
                bind.attn_sink.dim_0_size != p.shape.heads || !tpc_tensor_va(bind.attn_sink) ||
                mla.srfs[2] != kv.window || bind.win_cache.dim_1_size != kv.ring ||
                bind.win_cache.dim_3_size != kv.slots ||
                (pool && (tpc_tensor_va(mla.tensors[3]) != kv.block_va ||
                          (r.cfg && r.cfg->indexer && tpc_tensor_va(mla.tensors[5]) != kv.mask_va) ||
                          uint32_t(read_block_rows(kv)) != bind.k_cache.dim_1_size))) return std::nullopt;
            direct::DdShortMlaStep live{lists};
            for (uint32_t q = 0; q < 6u; ++q) {
                const RowKeys row(meta, q, kv.list_width);
                if (row.q_pos < 0) continue;
                if (slots[q] < 0 || uint32_t(slots[q]) >= kv.slots || row.q_pos != positions[q]) return std::nullopt;
                live.live_mask |= 1u << q;
            }
            if (uint32_t(std::popcount(live.live_mask)) != active ||
                !direct::detail_ddattn::short_mla_lists_fit(live, bind)) return std::nullopt;

            const auto& t = templates();
            if (!t.ready(16u, 512u)) return std::nullopt;
            live.plain_dense_sink = true; // fully materialized BF16 host rows, no index selection left
            live.producers_ready = true;  // called after the synchronous source hook and any list D2H
            live.exact_image_verified = verified(p);
            live.list_generation = generation;
            live.page_generation = page_generation;
            live.k_cache_va = tpc_tensor_va(bind.k_cache);
            live.win_cache_va = tpc_tensor_va(bind.win_cache);
            live.sink_va = tpc_tensor_va(bind.attn_sink);
            live.scale_log2e_bits = bind.scale_log2e_bits;
            live.qk128 = t.qk_ptr();
            live.pv128 = t.pv_ptr();
            const auto prepared = r.direct_decode.prepare_short_mla(bs, li, live, why);
            if (!prepared) return std::nullopt;
            if (!*prepared) {
                if (why && why->empty()) *why = "short MLA preparation failed";
                return false;
            }
            if (lists.keys_per_row != 128u) return fail(why, "short MLA chain and list pitch disagree");
            const size_t n = size_t(lists.rows) * lists.keys_per_row;
            const std::vector<Card::PutSlice> slices = {
                {to.blocks, lists.pb, n * sizeof(*lists.pb), 0ULL},
                {to.rows, lists.sl, n * sizeof(*lists.sl), 0ULL},
                {to.mask, lists.mask, n / 32u * sizeof(*lists.mask), 0ULL}};
            std::string error;
            if (!r.card.put_batch(slices, error)) return fail(why, "short MLA H2D failed: " + error);
            selected |= 1ULL << li;
            return true;
        };
        return r.direct_decode_live.host_key_lists.template stage<direct::DdMmeAttnKeyLists>(
            r, bp, shape, to, li, row_slots, err, resolve);
    }

    static bool fail(std::string* why, const std::string& message) {
        if (why) *why = message;
        return false;
    }

    static void report(uint32_t rank, uint32_t hits, uint32_t total, bool profile) {
        if (rank != 0u || !total) return;
        static std::atomic_flag active_once{}, fallback_once{};
        if (hits && !active_once.test_and_set())
            std::fprintf(stderr, "[INFO] short_mla_6x128: active (rank=0 short=%u fallback640=%u)\n", hits, total - hits);
        if (profile || (hits < total && !fallback_once.test_and_set()))
            std::fprintf(stderr, "[INFO] short_mla_6x128: rank=0 short=%u fallback640=%u\n", hits, total - hits);
    }
};

template<class Facts, class R, class B, class State, class Request, class Stats>
bool run_direct_request(R& r, const B& bp, const State& bs, const Request& req,
                        const std::vector<int32_t>& positions, const int32_t* slots, Stats& stats, std::string& why) {
    if constexpr (requires { typename Facts::ShortMla; }) {
        using Dispatch = typename Facts::ShortMla;
        if (bs.rows == 6u && bs.mme_attn_active && bs.mme_attn_keys_per_row == 640u) {
            const bool eligible = !bs.mme_attn_ondev_keylist && !bs.single_chain_ready &&
                !req.steered && !req.has_tree_meta && !req.hooks.async_ordered_hooks &&
                !req.has_custom_rope_pos && !bp.host_stale && bp.slab != nullptr &&
                slots && positions.size() >= 6u &&
                req.active_rows && req.active_rows <= 6u && Dispatch::verified(bs.mme_attn_plan) &&
                req.layer_win_kv_va.empty() && req.layer_comp_kv_va.empty() &&
                req.layer_dd_attn_pb_va.empty() && req.layer_dd_attn_sl_va.empty() && req.layer_dd_attn_mask_va.empty();
            if (eligible) {
                const uint64_t ticket = r.direct_decode_live.host_key_lists.begin_resolution();
                Dispatch step{positions, slots, req.active_rows, ticket, r.card.dev().kernel_epoch(),
                              bp.slab->data(), Dispatch::source_epoch(bp, ticket)};
                struct Reset {
                    Dispatch*& ptr;
                    ~Reset() { ptr = nullptr; }
                } reset{r.short_mla};
                r.short_mla = &step;
                if (!r.direct_decode.try_short_mla_step(req, &stats, &why, step.selected, step.submitted)) {
                    if (why.empty() && step.selected) why = "short MLA submission failed";
                    return false;
                }
                if (step.submitted != step.selected || std::popcount(step.submitted) > int(stats.mme_attn_layers))
                    return Dispatch::fail(&why, "short MLA submission mismatch");
                Dispatch::report(r.rank, std::popcount(step.submitted), stats.mme_attn_layers, Facts::step_times());
                return true;
            }
            if (!r.direct_decode.try_step(req, &stats, &why)) return false;
            Dispatch::report(r.rank, 0u, stats.mme_attn_layers, Facts::step_times());
            return true;
        }
    }
    return r.direct_decode.try_step(req, &stats, &why);
}


#ifndef BANZ_DD_MME_ATTN_HOST_FIXTURE
// The planned paged attention of every layer; an index source's projection must have its FP8 weight.
template <class Facts, class R, class D, class Layer>
bool paged_attention_layers(R& r, D& d, uint64_t arena, std::vector<Layer>& layers, std::string* err) {
    const direct::LayerKinds& kinds = r.direct_decode.dims().layers;
    if (!direct::hooks::paged_layers(d, arena, kinds, r.cfg->indexer, Facts::kPagedKernel, layers, err)) return false;
    for (uint32_t li = 0u; r.cfg->indexer && li < layers.size(); ++li) {
        if (!kinds.has(kinds.index_source, li) || r.dense_fp8.find(static_cast<int32_t>(li), Facts::kIndexWeight) != nullptr) continue;
        return chain::refusal(err)(std::string("direct_decode: missing dense_fp8 ") + Facts::kIndexWeight + " on L" + std::to_string(li));
    }
    return true;
}

// Attaches a bucket to its plan at its first step and compiles its sums again when the kernels moved.
template <class Facts, class R, class D>
bool ensure_paged_bucket(R& r, uint32_t rows, D& d, uint64_t arena, std::string* err = nullptr) {
    if (!r.direct_decode_live.ready || !r.direct_decode.supports_bucket(rows) || !r.card.dev().is_open() || r.cfg == nullptr ||
        arena == 0ULL) {
        return chain::refusal(err)("direct_decode runtime or bucket unavailable");
    }
    const uint64_t cur_epoch = r.card.dev().kernel_epoch();
    r.direct_decode.sync_kernel_epoch(cur_epoch);
    const auto* bs       = r.direct_decode.bucket_state(rows);
    const bool  attached = bs != nullptr && bs->paged_attn_attached;
    if (attached && r.direct_decode_live.paged_bucket_epoch[rows] == cur_epoch) return true;
    if (!attached) {
        std::vector<direct::DirectDecodePagedAttnLayer> layers(r.direct_decode.dims().num_layers);
        if (!paged_attention_layers<Facts>(r, d, arena, layers, err) || !r.direct_decode.attach_paged_bucket(rows, layers, err)) {
            return false;
        }
        direct::hooks::attach_whole_chain(r.direct_decode, r.roce_ksob, r.card.dev(), rows, Facts::whole_chain_hooks(r), r.rank == 0u);
        bs = r.direct_decode.bucket_state(rows);
        if (bs != nullptr && bs->mme_attn_active && r.rank == 0u) direct::hooks::say_mme_attention(*bs, Facts::kTag);
    }
    direct::hooks::precompile_sums(r.direct_decode, r.roce_ksob, rows, r.rank);
    r.direct_decode_live.paged_bucket_epoch[rows] = cur_epoch;
    return true;
}

// A kernel reload may bring a route kernel of another generation: the published tag is dropped (nothing is in flight here),
// so the first two tier launch of this epoch has to prove its kernel again.
template <class R>
bool drop_route_tag(R& r, std::string& err) {
    const uint64_t epoch = r.card.dev().kernel_epoch();
    if (r.direct_decode_live.route_abi_epoch == epoch) return true;
    const uint32_t no_tag = 0u;
    std::string    why;
    if (!r.card.put(r.direct_decode.workspace().dev_route_meta_va + 2u * sizeof(uint32_t), &no_tag, sizeof(no_tag), why)) {
        return (err = "direct_decode: route ABI tag reset failed: " + why, false);
    }
    r.direct_decode_live.route_abi_epoch = epoch;
    return true;
}

// Every rank prints its own line: the routed tile counts differ a rank, and the slowest rank's count is what separates the
// fixed cost of a layer's experts from the cost an expert.
template <class R>
void say_step_times(const R& r, uint32_t rows, size_t active, const direct::DirectDecodeStepStats& s) {
    pipe::log_line(
                 "[PROF_DD] rank=%u b=%u rows=%zu tot_ms=%.3f attn_ms=%.3f moe_ms=%.3f ar_ms=%.3f hooks_ms=%.3f "
                 "ar=roce_ksob ksob_ring128=%d ksob_wrap_waits=%llu attn_patch_us=%.1f moe_patch_us=%.1f n_used_min=%u n_used_max=%u n_used_sum=%u "
                 "route_reads=%u ep4_pp_layers=%u vmoe_layers=%u mme_attn_layers=%u rmw_chains=%u host_drains=%u mid_drains=%u warm_entries=%u "
                 "hook_chains_reused=%llu hook_chains_staged=%llu\n",
                 r.rank, rows, active, s.step_us / 1000.0, s.attn_us / 1000.0, s.moe_us / 1000.0, s.ar_us / 1000.0, s.hooks_us / 1000.0,
                 r.roce_ksob.small_ring128_active() ? 1 : 0, static_cast<unsigned long long>(r.roce_ksob.ring_telemetry().ring_wrap_waits),
                 s.attn_patch_us, s.moe_patch_us, s.n_used_min, s.n_used_max, s.n_used_sum, s.route_reads, s.ep4_pp_layers, s.vmoe_layers,
                 s.mme_attn_layers, s.rmw_moe_chains_run, s.host_drains, s.rmw_mid_drains, s.warm_entry_chains,
                 static_cast<unsigned long long>(r.direct_decode_live.hook_chains.hits),
                 static_cast<unsigned long long>(r.direct_decode_live.hook_chains.misses));
}

// Each view owns a private slot, page tables, taps and host history.
// The port must bind them before building inputs, fence before returning
// and treat a direct decline as an abort, never a shared-slot retry.
template<class Port, class View>
bool append_private_direct(Port& port, View& view, const drafts::direct_chain::Row& row,
                           int32_t& next) {
    BatchRow w{};
    w.slot_id = port.private_slot(view);
    w.token = row.token;
    w.position = w.rope_position = row.position;
    w.tree_meta = 0u;  // ancestry is materialized in this view
    w.want_greedy = !row.terminal;
    w.want_tap = true;
    return port.append_direct(view, w, next);
}

// BANZ_CORE_DSPINE2=1: one row of a block draft sidecar's chain [anchor, y0 .. y(gamma - 1)], appended like any private
// direct row once it is checked to be a linear chain row (dspine2_verify_adapter.hpp); any other row aborts the chain.
template<class Port, class View>
bool append_sidecar_direct(Port& port, View& view, const drafts::direct_chain::Row& row, int32_t& next) {
    return drafts::spine_verify::row_in_chain(row) && append_private_direct(port, view, row, next);
}

// The step's positions and the largest of them, -1 without any.
inline int32_t read_positions(const Inputs& in, std::vector<int32_t>& out) {
    const StepInts p = step_ints(in, "step.positions");
    if (!p.there) return -1;
    out.assign(p.at, p.at + p.n);
    return out.empty() ? -1 : std::max(-1, *std::max_element(out.begin(), out.end()));
}

// The state of a launch's bucket, nullptr when the engine leaves the launch to the step executor.
template <class Facts, class R, class B>
auto* direct_bucket_of(R& r, B& bp, const BatchRow* rows, const Launch& l) {
    using State = std::remove_reference_t<decltype(*r.direct_decode.bucket_state(l.bucket))>;
    State* const no = nullptr;
    if (!r.direct_decode_live.ready || !r.direct_decode.supports_bucket(l.bucket) || r.cfg == nullptr) return no;
    if (bp.driver.traces_batch_diff() || r.cfg->world != Facts::kWorld) return no;
    // It covers decode rows and checked draft trees (at most 16 rows a chat); longer prompt pieces have their own path.
    if (rows != nullptr && slot_has_more(rows, l.at, 16u)) return no;
    std::string why;
    if (!ensure_paged_bucket<Facts>(r, l.bucket, bp.driver, bp.arena, &why)) {
        static std::atomic<uint64_t> logged_declined{0ULL};
        if (r.rank == 0u && logged_declined.exchange(1ULL) == 0ULL) {
            std::fprintf(stderr, "[WARN] rank 0 direct_decode declined b=%u (fallback to StepExecutor): %s\n", l.bucket, why.c_str());
        }
        return no;
    }
    State* const bs = r.direct_decode.bucket_state(l.bucket);
    return bs != nullptr && bs->paged_attn_attached ? bs : no;
}

template <class Facts, class R, class B>
bool try_direct_step(R& r, B& bp, const Inputs& in, const BatchRow* rows, const Launch& l, const LmHeadHint* lm_hint,
                     bool has_tree_meta, bool has_custom_rope_pos, const std::vector<int32_t>* rope_positions, std::string& err) {
    const auto* bs = direct_bucket_of<Facts>(r, bp, rows, l);
    if (bs == nullptr) return false;
    const uint32_t R_   = l.bucket;
    const StepInts slot = step_ints(in, "step.row_slots");
    const int32_t* const row_slots = slot.there && slot.n >= R_ ? slot.at : nullptr;
    Facts::note_rows(r, in, l, row_slots);
    const bool mme_attn = bs->mme_attn_active;
    if (has_tree_meta && mme_attn) return false;  // a draft tree's masks need the paged kernel
    const bool host_lists = mme_attn && !bs->mme_attn_ondev_keylist;
    if (mme_attn && !Facts::lists_fit(r, bp, *bs, row_slots)) return false;
    std::string ignored;
    if (!r.dense_fp8.ensure_scratch(r.card.dev(), R_, Facts::kScratchColumns, &ignored)) return false;

    const auto&               ws   = r.direct_decode.workspace();
    banz::LiveStepBuffers&    bufs = bp.driver.step_buffers(bp.arena);
    const DirectHookIndex&    bidx = hook_index_for<Facts>(r, R_, bp, bufs);
    std::vector<int32_t>      positions;
    const int32_t             max_pos = read_positions(in, positions);
    ChainIndexFacts           index{};
    // Layers whose every key fits their list search nothing (banz/core/key_search/short_lists.hpp); the first hook writes
    // their lists.
    if (Facts::skips_short_lists() && r.cfg->indexer && positions.size() >= R_) {
        index.short_layers = key_search::short_list_layers(bp.driver.graph().spec(), bp.views.indexer,
                                                           r.direct_decode.dims().num_layers, max_pos);
    }
    index.cut     = (r.cfg->indexer && Facts::cuts_index()) ? &r.active_idx.index_for(bp.driver, bp.arena) : nullptr;
    index.max_pos = max_pos;
    index.rows    = R_;
    const bool async = !host_lists && r.card.dev().has_async_chain() && r.direct_decode.backend_collective_orders_after_chains() &&
                       r.direct_decode.config().async_ordered_hooks && !r.direct_decode.config().drain_before_roce_ar;
    index.async = async;

    // Steering of this step's rows, draft rows under check included: its gates go up here when they changed.
    bool steered = false;
    if (r.steer_card.on()) {
        std::vector<int32_t> row_chats;
        if (!steer_rows(in, R_, row_chats, err) || !r.steer_card.send_rows(row_chats, *r.cfg->steer_chats, steered, &err)) return false;
    }

    direct::DirectDecodeStepRequest req{};
    req.steered                   = steered;
    req.bucket_rows               = R_;
    req.active_rows               = static_cast<uint32_t>(l.at.size());
    req.world_size                = r.cfg->world;
    req.rank                      = r.rank;
    req.has_tree_meta             = has_tree_meta;
    req.has_custom_rope_pos       = has_custom_rope_pos;
    req.is_mtp_graph              = false;
    req.require_full_step_hooks   = true;
    req.has_engram                = true;
    req.has_kv_sources            = true;
    req.has_index_sources         = r.cfg->indexer;
    req.has_target_taps           = static_cast<bool>(r.tap_sink) || static_cast<bool>(r.behind_sink);
    req.profile_timing            = Facts::step_times() && r.rank == 0u;
    req.hooks.async_ordered_hooks = async;
    DirectStepHooks<Facts, R, B> hooks{r, bp, in, rows, l, lm_hint, has_custom_rope_pos ? rope_positions : nullptr, has_custom_rope_pos,
                                       bufs, bidx, ws, *bs, positions, index, row_slots, R_, async, steered, host_lists};
    req.hooks.before_layers_fn   = [&hooks](std::string* e) { return hooks.before_layers(e); };
    req.hooks.engram_layer_fn    = [&hooks](uint32_t li, std::string* e) { return hooks.engram(li, e); };
    req.hooks.kv_source_layer_fn = [&hooks](uint32_t li, std::string* e) { return hooks.key_source(li, e); };
    if (req.has_target_taps) req.hooks.target_tap_fn = [&hooks](uint32_t li, std::string* e) { return hooks.target_tap(li, e); };
    req.hooks.after_layers_fn = [&hooks](std::string* e) { return hooks.after_layers(e); };

    if (!r.direct_decode.can_handle_request(req)) return false;
    if (!drop_route_tag(r, err)) return false;
    r.direct_decode.sync_kernel_epoch(r.card.dev().kernel_epoch());
    direct::DirectDecodeStepStats stats{};
    std::string                   why;
    const bool ran = run_direct_request<Facts>(r, bp, *bs, req, positions, row_slots, stats, why);
    r.feed.drain(r.card.dev());
    r.feed.hook[0] = nullptr;
    r.feed.hook[1] = nullptr;
    if (!ran) {
        if (!why.empty()) err = std::move(why);
        return false;
    }
    if (!Facts::experts_ran(r, R_, stats, l, async, err)) return false;
    if (stats.vmoe_layers > 0u && !r.direct_decode_live.vmoe_logged) {
        r.direct_decode_live.vmoe_logged = true;
        if (r.rank == 0u) {
            std::fprintf(stderr, "[DIRECT] vmoe=on layout=%s rows=%u layers=%u route_reads=%u\n", r.direct_decode.vmoe_layout_name(),
                         R_, stats.vmoe_layers, stats.route_reads);
        }
    }
    if (Facts::step_times()) say_step_times(r, R_, l.at.size(), stats);
    return true;
}

#endif

}  // namespace banz::core::session
