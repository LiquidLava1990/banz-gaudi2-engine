// SPDX-License-Identifier: Apache-2.0
// The kept hook chains of banz/core/session/staged_chains.hpp on a made up card: an op list is compiled once and
// launched again while it stays the same, a new kernel epoch drops every image, a card that cannot keep one goes on
// with chains built for one launch.
#include "banz/core/session/staged_chains.hpp"
#include "core_session_toy.hpp"

namespace cs = banz::core::session;
using toy::check;

namespace {

struct ChainCard : toy::Dev {
    uint64_t epoch = 1u;
    uint32_t prepared = 0u, freed = 0u, sync = 0u, async = 0u, temp = 0u;
    bool     can_keep = true, can_async = true;

    uint64_t kernel_epoch() const { return epoch; }
    bool     has_async_chain() const { return can_async; }
    bool     wait_chain(std::string*, double) { return true; }
    void     free_prepared_chain(ge::PreparedChain&) { ++freed; }
    bool     prepare_chain(const std::vector<ge::ChainOpSpec>&, ge::PreparedChain&, const ge::ChainBuildOptions&,
                           std::string* err) {
        if (!can_keep) return (*err = "toy pool full", false);
        return ++prepared > 0u;
    }
    bool launch_chain_async(ge::PreparedChain&, std::string*) { return ++async > 0u; }
    bool launch_chain_sync(ge::PreparedChain&, std::nullptr_t, std::string*, double) { return ++sync > 0u; }
    bool launch_temp_chain_sync(const std::vector<ge::ChainOpSpec>&, const ge::ChainBuildOptions&, std::string*, double) {
        return ++temp > 0u;
    }
};

std::vector<ge::ChainOpSpec> ops(uint64_t va) {
    std::vector<ge::ChainOpSpec> out;
    uint8_t                      last = 0xFFu;
    for (uint32_t i = 0; i < 2u; ++i) {
        ge::TpcLaunchParams tp;
        tp.kernel_text_hbm_va = 0x100u + i;
        tp.tensors.resize(1u);
        cs::set_tensor_va(tp.tensors[0], va + i);
        cs::append_tpc_op(out, last, std::move(tp));
    }
    return out;
}

void kept_and_dropped() {
    ChainCard      card;
    cs::HookChains kept;
    std::string    err;
    const auto     a = ops(0x5000u), b = ops(0x6000u);
    check(a[0].wait_before == ge::ChainBarrierMode::kNone && a[1].wait_before == ge::ChainBarrierMode::kWaitTpc, "waits");
    check(cs::chain_hash(a) != cs::chain_hash(b) && cs::same_chain_op(a[0], a[0]) && !cs::same_chain_op(a[0], b[0]), "compare");
    cs::HookKey key;
    key.bind_key = 7u;
    for (int i = 0; i < 3; ++i) check(cs::launch_hook_chain(card, kept, true, 0u, a, true, &err, &key), "launch " + err);
    check(card.prepared == 1u && card.async == 3u && kept.hits == 2u, "one image, three launches");
    bool ok = false;
    check(cs::try_launch_kept(card, kept, true, key, false, ok, &err) && ok && card.sync == 1u, "by its key");
    check(cs::launch_hook_chain(card, kept, true, 0u, b, false, &err) && card.prepared == 2u, "another list, another image");
    card.epoch = 2u;
    check(!cs::try_launch_kept(card, kept, true, key, false, ok, &err) && card.freed == 2u, "a new epoch drops both");
}

void no_room() {
    ChainCard      card;
    cs::HookChains kept;
    std::string    err;
    card.can_keep = false;
    check(cs::launch_hook_chain(card, kept, true, 1u, ops(1u), true, &err) && card.temp == 1u && kept.pool_closed, "goes on");
    check(cs::launch_hook_chain(card, kept, true, 1u, ops(1u), true, &err) && card.temp == 2u, "and stays on built chains");
    ChainCard      full;
    cs::HookChains many;
    for (uint64_t i = 0; i < cs::HookChains::kMaxChains + 3u; ++i) {
        (void)cs::launch_hook_chain(full, many, true, 1u, ops(0x10000u + 64u * i), true, &err);
    }
    check(many.chains.size() == cs::HookChains::kMaxChains && full.freed == 3u, "the least used image makes room");
    check(cs::launch_hook_chain(full, many, false, 1u, ops(9u), true, &err) && full.temp == 1u, "keeping switched off");
}

struct Wide {
    uint64_t dev_va = 0u, bytes = 0u;
    bool     ensure(ChainCard&) { return bytes > 0u; }
};

void copies() {
    ChainCard   card;
    Wide        none, wide{toy::Dev::kScratchVa, 200u};
    std::string err;
    for (uint32_t i = 0; i < 600u; ++i) card.mem[i] = uint8_t(i * 7u);
    check(cs::copy_through_host(card, none, toy::Dev::kBase + 4096u, toy::Dev::kBase, 600u, &err), "in pieces");
    check(std::memcmp(card.mem.data(), card.mem.data() + 4096u, 600u) == 0 && card.h2d == 3u, "three pieces of 256 B");
    check(cs::copy_through_host(card, wide, toy::Dev::kBase + 8192u, toy::Dev::kBase, 200u, &err) && card.h2d == 4u, "one piece");
}

}  // namespace

int main() {
    kept_and_dropped();
    no_room();
    copies();
    return toy::done("core session chains");
}
