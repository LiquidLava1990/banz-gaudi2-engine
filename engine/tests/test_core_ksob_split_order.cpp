// CTest test_core_ksob_split_order: the split form of a one hop sum whose reader does the reduce (kick after the
// producer, wait before the reader) against the one piece form, from the same build spec: the same doorbells to the
// same places in the same order behind the same producer fence, the same receive wait and counter reset, and no wait
// in the kick (that is what other work runs beside). Checked for 1 and 3 links a peer on 2, 4 and 8 cards. Then the
// count line that shows a step took the split. Host only.
#include "banz/core/exchange_ksob.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace ir = banz::inchain_roce;
namespace ks = banz::dsv41;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint8_t kGroups[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};

ir::KsobCcbBuildSpec spec_of(const std::vector<ir::KsobDoorbellTarget>& bells) {
    ir::KsobCcbBuildSpec s{};
    s.bar_target            = 26u;
    s.bar_grps              = kGroups;
    s.bar_ngrps             = 2u;
    s.mon_arm_lbu32         = 0xFC001000u;
    s.bank_sob_id           = 300u;
    s.bank_sob_lbu32        = 0xFC002000u;
    s.wait_target           = static_cast<uint16_t>(bells.size());
    s.doorbells             = bells.data();
    s.num_doorbells         = static_cast<uint32_t>(bells.size());
    s.pre_sig.enabled       = true;
    s.pre_sig.exec_dev_va   = 0x1001000000000000ull;
    s.pre_sig.dyn_core_addr = 0x10000100u;
    s.pre_sig.pre_sob_id    = 301u;
    s.pre_sig.pre_sob_lbu32 = 0xFC002004u;
    return s;
}

// Every scheduler register write and fence of a command buffer, in order; a fence is {0, its id}.
std::vector<std::pair<uint32_t, uint32_t>> orders_of(const std::vector<uint8_t>& bytes) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    for (size_t pos = 0u; pos + 4u <= bytes.size();) {
        uint32_t w = 0u;
        std::memcpy(&w, bytes.data() + pos, sizeof(w));
        const uint32_t op = w & 0x1Fu;
        if (op == ge::kOpNop) {
            ge::SchedCmdNop c{};
            std::memcpy(&c, bytes.data() + pos, sizeof(c));
            pos += static_cast<size_t>(c.padding_count + 1u) * 4u;
        } else if (op == ge::kOpAllocBarrierV2) {
            pos += sizeof(ge::SchedCmdAllocBarrierV2);
        } else if (op == ge::kOpDispatchBarrier) {
            pos += sizeof(ge::SchedCmdDispatchBarrier);
        } else if (op == ge::kOpUpdateRecipeBaseV2) {
            ge::SchedCmdUpdateRecipeBaseV2Hdr c{};
            std::memcpy(&c, bytes.data() + pos, sizeof(c));
            pos += sizeof(c) + static_cast<size_t>(c.num_recipe_addrs) * sizeof(uint64_t);
        } else if (op == ge::kOpDispatchComputeEcbListV3) {
            pos += sizeof(ge::SchedCmdDispatchComputeEcbV3);
        } else if (op == ge::kOpFenceWait) {
            ge::SchedCmdFenceWait c{};
            std::memcpy(&c, bytes.data() + pos, sizeof(c));
            out.emplace_back(0u, static_cast<uint32_t>(c.fence_id));
            pos += sizeof(c);
        } else if (op == ge::kOpLbwWrite) {
            ge::SchedCmdLbwWrite c{};
            std::memcpy(&c, bytes.data() + pos, sizeof(c));
            out.emplace_back(c.dst_addr, c.src_data);
            pos += sizeof(c);
        } else {
            check(false, "unknown scheduler command " + std::to_string(op));
            return out;
        }
    }
    return out;
}

void check_form(uint32_t cards, uint32_t links) {
    const std::string                    tag = std::to_string(cards) + " cards, " + std::to_string(links) + " links";
    std::vector<ir::KsobDoorbellTarget>  bells;
    for (uint32_t i = 0u; i < (cards - 1u) * links; ++i) bells.push_back({0xF0100000u + i * 0x1000u, 0x500u + i});
    const ir::KsobCcbBuildSpec spec = spec_of(bells);
    ir::KsobCcbBuildResult     whole{}, kick{}, wait{};
    std::string                err;
    check(ir::build_ksob_ag_ccb(spec, whole, &err), tag + " one piece builds: " + err);
    check(ir::build_ksob_split_kick_ccb(spec, kick, &err), tag + " kick builds: " + err);
    check(ks::ksob_detail::build_ksob_split_wait_only_ccb(spec, wait, &err), tag + " wait builds: " + err);
    const auto one = orders_of(whole.ccb_bytes), first = orders_of(kick.ccb_bytes), last = orders_of(wait.ccb_bytes);
    auto       both = first;
    both.insert(both.end(), last.begin(), last.end());
    check(one == both, tag + ": kick then wait gives the one piece form's orders");
    check(first.size() == 3u + 2u * bells.size(), tag + ": the kick holds the producer fence and the doorbells only");
    check(last.size() == 3u, tag + ": the wait arms, waits and resets");
}

void check_line() {
    ks::KsobFusedReduceStats s{};
    check(ks::ksob_split_line(16u, s).empty(), "no split, no line");
    s.split_ffn = 40u;
    check(ks::ksob_split_line(16u, s) == "[INFO] ksob split sums: rows=16 ffn=40 other=0", "a split step's line");
    s.split_ffn   = 0u;
    s.split_other = 8u;
    check(ks::ksob_split_line(16u, s) == "[INFO] ksob split sums: rows=16 ffn=0 other=8", "only the score sums split");
}

}  // namespace

int main() {
    for (const uint32_t cards : {2u, 4u, 8u}) {
        for (const uint32_t links : {1u, 3u}) check_form(cards, links);
    }
    check_line();
    std::printf("test_core_ksob_split_order: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
