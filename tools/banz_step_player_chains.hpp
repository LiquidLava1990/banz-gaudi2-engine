// SPDX-License-Identifier: Apache-2.0
// The step player's second engine (tools/banz_step_player.cpp): a spec that is no row decoder runs by the fused lowering,
// whose driver sends whole chains through a port. Here one rank's step of a real spec is planned with no card, every
// weight, table and chat page at a made up address, and its chains are held one by one (core/player/ports.hpp). What a
// session adds to a step by itself (parts that launch past the executor's port) is not in it.
#pragma once

#include "banz/core/player/ports.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_views.hpp"

#include <algorithm>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace banz::step_player {

namespace pl = core::player;
namespace dw = dsv41;

struct FusedAsk {
    std::string spec_path, elfs;
    uint32_t    layers = 0u, world = 1u, rows = 1u, context = 4096u;
};

class FusedStep {
public:
    // Plans the step and runs it into the idle port. False with the reason.
    bool open(const FusedAsk& ask, std::string* err) {
        dw::DriverOptions o;
        o.spec_path = ask.spec_path, o.world = ask.world, o.rows = ask.rows, o.context_len = ask.context;
        o.indexer_on_card = true;
        o.budget.buffer_bytes = 0u;  // the tiles of a card's window
        for (uint32_t l = 0u; l < ask.layers; ++l) o.layers.push_back(l);
        if (!driver_.compile(o, err) || !kernels(ask.elfs, err)) return false;
        views_ = views(ask.rows, ask.context);
        if (!driver_.plan(addresses(), dw::external_views(views_), err) || !driver_.cache_mme(err) || !missing(err)) return false;
        const dw::FastPath fast{false, true, {}};
        if (!driver_.enable_fast_path(fast, err)) return false;
        driver_.executor().set_launch_port(&holding_);
        LiveStepBuffers b = driver_.buffers(kArena);
        b.collective_cb   = [](const OpDispatchRecord&, uint64_t, std::string*) { return true; };
        b.edma_cb         = [](const OpDispatchRecord&, std::string*) { return true; };
        const StepExecTrace t = driver_.executor().execute_live_step(driver_.request(), b);
        if (!t.ok && err != nullptr) *err = t.errors.empty() ? "the step does not run" : t.errors.front();
        return t.ok;
    }
    const pl::HoldingPort& held() const noexcept { return holding_; }
    pl::IdlePort&          port() noexcept { return idle_; }

    // The kernels of the step by address, for the variants' names.
    pl::Kernels names() const {
        pl::Kernels k;
        for (const auto& op : driver_.trace().ops) {
            const ge::TpcKernelSlot* slot = op.tpc_kernel_name.empty() ? nullptr : driver_.registry().find(op.tpc_kernel_name);
            if (slot != nullptr && slot->loaded) k.names[slot->hbm_va] = op.tpc_kernel_name;
        }
        return k;
    }

    // Which tensors every kernel of the step writes, by the roles its records are bound with. A view from outside the step
    // counts as written unless its name says it is only read.
    pl::Written written() const {
        pl::Written out;
        const auto& records = driver_.activation_plan().records;
        const auto& ops     = driver_.trace().ops;
        for (size_t i = 0u; i < ops.size() && i < records.size(); ++i) {
            const ge::TpcKernelSlot*        slot   = driver_.registry().find(ops[i].tpc_kernel_name);
            const binders::KernelArgLayout* layout = binders::LayoutRegistry::builtin().find(ops[i].tpc_kernel_name);
            if (ops[i].op_kind != StepOpKind::TPC || slot == nullptr || layout == nullptr) continue;
            const std::vector<bool> writes = written_by(*layout, records[i]);
            std::vector<bool>&      kept   = out[slot->hbm_va];
            if (kept.empty()) kept = writes;
            kept.resize(std::min(kept.size(), writes.size()));  // what one record does not name stays unknown
            for (size_t k = 0u; k < kept.size(); ++k) kept[k] = kept[k] || writes[k];
        }
        return out;
    }

private:
    static bool only_read(const std::string& name) {
        static const std::set<std::string> names{"w", "scale", "table", "block_tables", "keys", "k_cache", "v_cache", "win_cache", "seq_meta", "mask_or_indices"};
        return name.rfind("in_", 0u) == 0u || names.count(name) != 0u;
    }
    // Ends before the first tensor the record does not name.
    static std::vector<bool> written_by(const binders::KernelArgLayout& layout, const act::RecordBinding& record) {
        std::vector<bool> writes;
        for (const binders::KernelArg& arg : layout.args) {
            if (arg.type != binders::ArgType::Tensor) continue;
            const auto p = std::find_if(record.params.begin(), record.params.end(), [&](const act::ParamBinding& b) { return b.param == arg.name; });
            if (p == record.params.end()) break;
            const bool outside = p->role == act::Role::External && !only_read(p->param);
            writes.push_back(p->role == act::Role::Out || p->role == act::Role::InOut || outside);
        }
        return writes;
    }

    static constexpr uint64_t kArena = 1ull << 38u, kText = 0x0000001800000000ull;

    bool kernels(const std::string& dir, std::string* err) {
        size_t loaded = 0u;
        return driver_.registry().reload_from_dir(dir, {}, kText, &loaded, err, nullptr);
    }
    // A kernel of the plan that the folder has not is named: a play without it would say nothing.
    bool missing(std::string* err) const {
        for (const auto& op : driver_.trace().ops) {
            const ge::TpcKernelSlot* slot = driver_.registry().find(op.tpc_kernel_name);
            if (op.op_kind != StepOpKind::TPC || (slot != nullptr && slot->loaded)) continue;
            if (err != nullptr) *err = "the kernel folder has no " + op.tpc_kernel_name;
            return false;
        }
        return true;
    }
    dw::WeightAddrs addresses() const {
        dw::WeightAddrs a;
        uint64_t        va = 0x0000005000000000ull;
        for (const dw::WeightSlot& s : dw::weight_slots(driver_.graph())) {
            auto& map = s.use == dw::SlotUse::GemmB ? a.op_weight_vas : s.use == dw::SlotUse::Param ? a.params : a.sources;
            if (map.emplace(s.key, va).second) va += 0x10000000ull;
        }
        va = 0x0000010000000000ull;
        for (const dw::WeightSlot& s : dw::expert_window_slots(driver_.graph())) {
            a.sources[s.key] = va;
            va += (uint64_t(s.shape[0] * s.shape[1]) + 255u) / 256u * 256u;
        }
        dw::add_owner_vas(driver_.graph(), 0x000000F000000000ull, a.params);
        return a;
    }
    dw::StepViews views(uint32_t rows, uint32_t context) const {
        const ge::LayerGraph& g = driver_.graph();
        dw::StepViews         v;
        uint64_t              va = 0x0000E00000000000ull;
        const auto            next = [&va] { return va += 0x10000000ull; };
        for (const ge::RopeTableKey& k : dw::rope_keys(g)) v.rope.push_back({k, 128u, context, next()});
        std::vector<dw::DenseKvVa> kv = dw::sink_layers(g);
        dw::KvPoolLayout           pool;
        if (!dw::kv_pool_layout(kv, context, false, pool, nullptr)) return v;  // the plan then names what it lacks
        const uint64_t pages = next();
        va += 0x1000000000ull;
        for (size_t i = 0u; i < kv.size() && i < pool.read.size(); ++i) {
            dw::DenseKvVa& k = kv[i];
            k.ring = 128u, k.pool_rows = pool.rows, k.table_rows = rows;
            k.read_blocks = uint32_t(pool.read[i].size()), k.write_blocks = uint32_t(pool.write[i].size());
            k.pool_va = pages, k.cache_va = pages + uint64_t(pool.ring_row[i]) * k.kv_row * 2u;
            k.block_va = next(), k.meta_va = next(), k.mask_va = next(), k.table_va = next();
            v.kv.push_back(k);
        }
        for (dw::CompressorTailsVa t : dw::compressor_layers(g)) {
            t.ring = 18u, t.slots = rows, t.kv_state_va = next(), t.score_state_va = next();
            v.tails.push_back(t);
        }
        for (dw::IndexerVa x : dw::indexer_layers(g)) {
            x.blocks = dw::compressed_blocks(context, x.ratio);
            x.table_rows = rows, x.list_width = 640u;
            x.keys_va = next(), x.table_va = next(), x.list_va = next(), x.cand_va = 0x0000F00000000000ull;
            v.indexer.push_back(x);
        }
        return v;
    }

    pl::IdlePort    idle_;
    pl::HoldingPort holding_{idle_};
    dw::RankDriver  driver_;  // after the ports: it gives its chains back first
    dw::StepViews   views_;
};

}  // namespace banz::step_player
