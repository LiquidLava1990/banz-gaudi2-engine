// Host plans of a window of the DeepSeek 1214 graph for step part tests: the records of the named ops in layers
// [0, layer_end), planned on one rank with fake weight addresses and stand-in TPC kernels (no card, CPU only).
#pragma once

#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_tile_records.hpp"
#include "banz/dsv41_views.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace banz::testing {

// One fake address a weight slot, 256 MiB apart; `experts`: also every local expert's stored tensors and the owner
// table, as a graph of compact routed experts reads them.
inline ::banz::dsv41::WeightAddrs fake_weight_addrs(const ::ge::LayerGraph& graph, bool experts = false) {
    ::banz::dsv41::WeightAddrs a;
    uint64_t                   va = 0x0000005000000000ull;
    for (const ::banz::dsv41::WeightSlot& s : ::banz::dsv41::weight_slots(graph)) {
        auto& map = s.use == ::banz::dsv41::SlotUse::GemmB ? a.op_weight_vas
                  : s.use == ::banz::dsv41::SlotUse::Param ? a.params
                                                           : a.sources;
        if (map.emplace(s.key, va).second) va += 0x10000000ull;
    }
    if (!experts) return a;
    for (const ::banz::dsv41::WeightSlot& s : ::banz::dsv41::expert_window_slots(graph)) {
        a.sources[s.key] = va;  // one expert's tensors in one block, each on 256 B, as the pack spaces them
        va += (uint64_t(s.shape[0] * s.shape[1]) + 255u) / 256u * 256u;
    }
    ::banz::dsv41::add_owner_vas(graph, va, a.params);
    return a;
}

// A 256 byte stand-in image for every TPC kernel of the trace not loaded yet.
inline bool register_stand_in_kernels(const StepExecTrace& t, ::ge::TpcKernelRegistry& reg) {
    uint64_t va = 0x0000001800000000ull;
    for (const auto& op : t.ops) {
        const ::ge::TpcKernelSlot* slot = reg.find(op.tpc_kernel_name);
        if (op.op_kind != StepOpKind::TPC || (slot != nullptr && slot->loaded)) continue;
        ::ge::TpcKernelImage img{};
        img.name     = op.tpc_kernel_name;
        img.raw_size = 256u;
        img.text_bytes.assign(256u, 0x90u);
        if (!reg.register_image(img, va)) return false;
        va += 512ull;
    }
    return true;
}

// Fake device addresses: the rope tables, every sink layer's KV in one pool (`rows` launch rows), then the indexer's key
// pools (4096 compressed rows a kv source), lists and candidate blocks, as the session lays them out.
inline ::banz::dsv41::StepViews fake_step_views(const ::ge::LayerGraph& graph, uint32_t rows = 1u) {
    ::banz::dsv41::StepViews v;
    uint64_t      va = 0x0000006000000000ull;
    for (const ::ge::RopeTableKey& k : ::banz::dsv41::rope_keys(graph)) v.rope.push_back({k, 128u, 4096u, va += 0x1000000ull});
    std::vector<::banz::dsv41::DenseKvVa> kv = ::banz::dsv41::sink_layers(graph);
    ::banz::dsv41::KvPoolLayout           pool;
    std::string                err;
    if (!::banz::dsv41::kv_pool_layout(kv, 4096u, false, pool, &err)) std::fprintf(stderr, "fake views: %s\n", err.c_str());
    for (size_t i = 0; i < kv.size() && i < pool.read.size(); ++i) {
        ::banz::dsv41::DenseKvVa& k = kv[i];
        std::tie(k.ring, k.pool_rows, k.pool_va, k.cache_va) = std::tuple(128u, pool.rows, va, va);
        std::tie(k.read_blocks, k.write_blocks, k.table_rows) =
            std::tuple(uint32_t(pool.read[i].size()), uint32_t(pool.write[i].size()), rows);
        std::tie(k.block_va, k.meta_va, k.mask_va, k.table_va) = std::tuple(va + 1, va + 2, va + 3, va + 4);
        v.kv.push_back(k);
        va += 0x1000000ull;
    }
    for (::banz::dsv41::CompressorTailsVa t : ::banz::dsv41::compressor_layers(graph)) {
        std::tie(t.ring, t.slots, t.kv_state_va, t.score_state_va) = std::tuple(18u, 1u, va, va + 0x800000ull);
        v.tails.push_back(t);
        va += 0x1000000ull;
    }
    for (::banz::dsv41::IndexerVa x : ::banz::dsv41::indexer_layers(graph)) {
        x.blocks = ::banz::dsv41::compressed_blocks(4096u, x.ratio);
        std::tie(x.table_rows, x.list_width, x.keys_va, x.table_va) = std::tuple(rows, 640u, va, va + 0x800000ull);
        std::tie(x.list_va, x.cand_va) = std::tuple(va + 0x900000ull, uint64_t(0x0000007000000000ull));
        v.indexer.push_back(x);
        va += 0x1000000ull;
    }
    return v;
}

struct StepWindow {
    std::vector<std::string> op_names;     // records kept: op name up to its first '/' in this list
    int32_t                  layer_end   = 2;
    uint32_t                 rows        = 4u;
    uint32_t                 rank        = 0u;
    bool                     prepared    = true;
    bool                     indexer     = false;  // the key index's ops on the card
    std::vector<uint32_t>    layers;               // compiled layers; empty: 0 and 1
    std::vector<std::string> step_inputs;  // the window's StepIn buffers
    ::banz::binders::TensorProvider external;  // views another module owns (a RoPE table); unset: none
};

// `d` compiled, planned and cached for window `w` of the 1214 graph; false with `err`.
inline bool plan_step_window(const std::string& repo, const StepWindow& w, ::banz::dsv41::RankDriver& d,
                             std::string& err) {
    ::banz::dsv41::DriverOptions o;
    o.spec_path         = repo + "/models/deepseek_v4_1_flash_1214.json";
    o.rows              = w.rows;
    o.rank              = w.rank;
    o.prepared_launches = w.prepared;
    o.indexer_on_card   = w.indexer;
    o.layers            = w.layers;
    o.step_inputs       = w.step_inputs;
    o.window            = [names = w.op_names, end = w.layer_end](StepExecTrace& trace, std::string* why) {
        std::vector<OpDispatchRecord> kept;
        for (auto& rec : trace.ops) {
            const std::string base = rec.op_name.substr(0u, rec.op_name.find('/'));
            if (rec.layer_idx >= 0 && rec.layer_idx < end &&
                std::find(names.begin(), names.end(), base) != names.end()) {
                kept.push_back(std::move(rec));
            }
        }
        if (kept.empty()) {
            if (why != nullptr) *why = "no records of the window's ops in its layers";
            return false;
        }
        trace.ops = std::move(kept);
        return true;
    };
    return d.compile(o, &err) && d.plan(fake_weight_addrs(d.graph()), w.external, &err) && d.cache_mme(&err) &&
           register_stand_in_kernels(d.trace(), d.registry());
}

}  // namespace banz::testing
