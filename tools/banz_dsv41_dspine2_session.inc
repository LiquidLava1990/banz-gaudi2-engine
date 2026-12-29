// SPDX-License-Identifier: Apache-2.0
// Inside banz::dsv41::session, after Rank and read_hidden_tap_card.
namespace prod = ::banz::dsv41::dspine2::producer;
inline bool dspine2_committed_inputs(const Rank& r, std::span<const dspine2::sp::Chat> chats,
                                     dspine2::CommittedInputs& out, std::shared_ptr<void>& lease,
                                     std::string& err) {
    if (!r.committed || !r.cfg || r.cfg->world != 4 || r.rank >= 4 ||
        !r.dspine2_owner || r.dspine2_target.group != r.dspine2_owner.get())
        return prod::reject(err, "missing TP4 committed storage");
    return r.committed->pin(r, chats, out, lease, err);
}

// The three SWA stages adjust the last decoded row in windows 37..39.
// Gather has just one phase field, so all three must use one table.
inline const dw::RopeTableVa* dspine2_phase_table(const Rank& r) {
    const dw::RopeTableVa* table = nullptr;
    unsigned seen = 0;
    for (const auto& layer : r.driver.graph().layers()) {
        const unsigned l = layer.logical_layer_id;
        if (l < 37 || l > 39) continue;
        for (const auto& op : layer.ops) {
            const auto* a = std::get_if<ge::OpAttentionPayload>(&op.payload);
            if (!a || !a->has_attn_sink) continue;
            const auto& key = a->rope_table;
            if (!a->has_rope || key.rotary_dim != 64 || (seen & (1u<<(l-37)))) return nullptr;
            const dw::RopeTableVa* found = nullptr;
            for (const auto& t : r.views.rope) {
                if (t.key.theta != key.theta || t.key.rotary_dim != key.rotary_dim ||
                    t.key.yarn.original_seq_len != key.yarn.original_seq_len ||
                    t.key.yarn.factor != key.yarn.factor || t.key.yarn.beta_fast != key.yarn.beta_fast ||
                    t.key.yarn.beta_slow != key.yarn.beta_slow) continue;
                if (found || !t.va || t.width != 128 || t.positions < r.cfg->positions) return nullptr;
                found = &t;
            }
            if (!found || (table && table != found)) return nullptr;
            table = found;
            seen |= 1u<<(l-37);
        }
    }
    return seen == 7 ? table : nullptr;
}

inline bool dspine2_prepare_store(Rank& r, size_t vocab, std::string& err) {
    if (!prod::bf16_only(dw::kv_quant_on(),err)) return false;
    auto* group = r.dspine2_target.group;
    const auto& graph = r.driver.graph();
    if (!group || !r.cfg || r.cfg->world != 4 || r.rank >= 4 || graph.world_size() != 4 ||
        graph.options().rank != r.rank || graph.spec().hidden_size != 5120 ||
        graph.spec().residual.hc_mult != 4 || !r.cfg->indexer || group->cfg.vocab != int32_t(vocab))
        return prod::reject(err,"incompatible TP4 graph or missing card indexer");
    prod::Weights w;
    if (!prod::weights(dw::weight_slots(graph),r.addrs,::ge::BnzwDType::BF16,
                       dw::SlotUse::Param,dw::SlotUse::GemmB,vocab,w,err)) return false;
    if (!prod::final_base(r.driver.activation_plan(),r.arena,r.driver.rows(),err)) return false;
    const auto* rope = dspine2_phase_table(r);
    if (!rope) return prod::reject(err,"no unique shared 128-word SWA RoPE table");
    r.committed = std::make_unique<dspine2::CommittedStore<CommittedDevice>>(
        r.committed_device, slots_of(r), w.embed, w.head, unsigned(vocab));
    r.tap_sink = [&r,phase=*rope](const dw::RankDriver& d, uint64_t arena,
                                  const std::vector<TapRow>& fed, std::string& why) {
        if (d.tap_buffers().size() != 4 || d.graph().spec().hidden_size != 5120)
            return prod::reject(why,"bad four-tap plan");
        const dw::StepViews* views = &d == &r.driver ? &r.views : nullptr;
        for (const auto& entry : r.buckets)
            if (entry.second && &entry.second->driver == &d) views = &entry.second->views;
        if (!views) return prod::reject(why,"unrecognized launch plan");
        unsigned final_rows = 0;
        const auto final = prod::final_base(d.activation_plan(),arena,d.rows(),why,&final_rows);
        if (!final) return false;
        for (const auto& t : fed) {
            prod::Capture row;
            if (!prod::capture(r.committed_device,*views,t.row,t.position,final_rows,final,
                               phase.va,phase.positions,row,why) ||
                !read_hidden_tap_card(r.card,d,arena,t.row,1,row.taps,why,&r.tap_wb) ||
                !r.committed->stage(t.slot,t.position,std::move(row),why)) return false;
        }
        return true;
    };
    return true;
}

inline bool dspine2_commit_rows(Rank& r, uint32_t slot, uint64_t generation, uint32_t first,
                                std::span<const int32_t> ids, std::string& err) {
    const auto* k = prod::layer20(r.views);
    if (!r.committed || !k || !k->table_va || !r.dspine2_owner || r.dspine2_target.group != r.dspine2_owner.get() ||
        ids.empty() || ids.size() > r.cfg->positions || slot >= slots_of(r) || dw::kv_quant_on())
        return prod::reject(err,"invalid kept BF16 target slot");
    std::vector<dw::TableWrite> tables;
    if (!chat_tables(r,r.views,slot,tables,err)) return false;
    std::span<const int32_t> blocks, pages;
    for (const auto& table : tables) if (table.va == k->table_va) {
        if (!blocks.empty()) return prod::reject(err,"duplicate layer 20 write table");
        blocks = table.values;
    }
    const auto* kp = r.cfg->kv_pages;
    prod::Directory directory;
    // Keep any returned map storage alive until the directory owns its copy.
    if (kp) {
        const auto& map = kp->map(slot);
        if (!prod::directory(*k,r.pool_va,r.pool_bytes,slot,unsigned(ids.size()),blocks,
                             map,true,directory,err)) return false;
    } else if (!prod::directory(*k,r.pool_va,r.pool_bytes,slot,unsigned(ids.size()),blocks,
                                pages,false,directory,err)) return false;
    return r.committed->commit(slot,generation,first,ids,directory,err);
}
