// Kept op chains (core/chain/op_chains.hpp) on a stand-in card: kept, rebuilt for newly loaded kernels, freed once.
#include "banz/core/chain/op_chains.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>

namespace {

namespace ch = banz::core::chain;
int g_bad = 0;

void check(bool ok, const char* what) {
    if (!ok) ++g_bad, std::printf("FAIL %s\n", what);
}

struct FakeCard {
    uint64_t epoch = 1u;
    bool     open = true, full = false, refuse = false;
    int      built = 0, freed = 0;
    bool     is_open() const noexcept { return open; }
    uint64_t kernel_epoch() const noexcept { return epoch; }
    void     free_prepared_chain(ge::PreparedChain& c) noexcept { ++freed, c = {}; }
    bool     prepare_chain_or_temp(const std::vector<ge::ChainOpSpec>&, ge::PreparedChain& c, const ge::ChainBuildOptions&,
                                   bool, bool& ran_temp, std::string*) {
        if (refuse) return false;
        ran_temp = full;
        if (full) return true;
        ++built;
        c.op_count        = 1u;
        c.tpc_exec_dev_va = 0x1000u;
        c.tpc_image_bytes = 64u;
        c.kernel_epoch = epoch;
        return true;
    }
};

}  // namespace

int main() {
    FakeCard                         card;
    std::map<int, ge::PreparedChain> chains;
    const auto                       opts = ch::op_chain_options(false);
    bool                             temp = false;
    const auto keep = [&](int key) { return ch::keep_chain(chains, key, card, {}, opts, true, temp, nullptr); };

    check(ch::kept_chain(chains, 1, card) == nullptr, "none yet");
    const ge::PreparedChain* one = keep(1);
    check(one != nullptr && one->valid() && !temp && ch::kept_chain(chains, 1, card) == one, "kept");
    check(ch::kept_chain(chains, 2, card) == nullptr && card.freed == 0, "another key: none, nothing freed");
    ++card.epoch;
    check(ch::kept_chain(chains, 1, card) == nullptr && card.freed == 1 && chains.empty(), "new kernels: freed and gone");
    check(keep(1) != nullptr && ch::kept_chain(chains, 1, card) != nullptr && card.built == 2, "built again");
    card.full = true;
    check(keep(2) == nullptr && temp && chains.size() == 1u, "no room: ran once, not kept");
    card.full = false, temp = false, card.refuse = true;
    check(keep(2) == nullptr && !temp && chains.size() == 1u, "refused: not kept");
    ch::free_chains(chains, card);
    check(card.freed == 2 && chains.empty(), "all freed");
    card.refuse = false;
    (void)keep(3);
    card.open = false;
    ch::free_chains(chains, card);
    check(card.freed == 2 && chains.empty(), "closed card: dropped without a free");

    ge::ChainBuildOptions want{};
    want.in_chain_sob_reset           = true;
    want.enable_qman_delta_compaction = false;
    want.enable_qman_compaction       = true;
    const auto same = [](const ge::ChainBuildOptions& a, const ge::ChainBuildOptions& b) {
        return a.in_chain_sob_reset == b.in_chain_sob_reset && a.enable_mme_b2b_no_eb == b.enable_mme_b2b_no_eb &&
               a.enable_qman_delta_compaction == b.enable_qman_delta_compaction &&
               a.enable_qman_compaction == b.enable_qman_compaction;
    };
    ::unsetenv("BANZ_CHAIN_MME_B2B");
    check(same(ch::op_chain_options(true), want), "options: unset");
    ::setenv("BANZ_CHAIN_MME_B2B", "1", 1);
    check(same(ch::op_chain_options(false), want), "options: a vector op does not ask");
    want.enable_mme_b2b_no_eb = true;
    check(same(ch::op_chain_options(true), want), "options: on");
    std::printf("core_op_chains: %d failures\n", g_bad);
    return g_bad == 0 ? 0 : 1;
}
