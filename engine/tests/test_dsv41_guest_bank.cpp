// CTest test_dsv41_guest_bank: the second expert copies in the many row expert loop (core/experts/holder_bank.hpp) are
// launched from where the weight loader put them, with the codes and scales of their rows in the one scale table, and
// the table without copies is laid out as before. No card.
#include "banz_dsv41_experts.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ex = banz::core::experts;
using Table  = banz::dsv41::MoeChanScaleTable;

int  g_checks = 0, g_fails = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fails, std::printf("FAIL %s\n", what.c_str());
}

constexpr uint32_t kOwn = 96u, kHidden = 5120u, kInter = 2304u, kLayers = 40u;
constexpr uint64_t kStride = 18800640ull;  // one stored record

void place(Table& t, uint32_t guests) {
    t.set_geometry(kOwn, kHidden, kInter, kLayers, guests);
    t.code_base_va  = 0x100000000000ull;
    t.scale_base_va = t.code_base_va + t.total_code_bytes;
    t.unpack_va     = 0x1000ull;
    for (uint32_t l = 0u; l < kLayers; ++l) t.layer_slot[l] = static_cast<int32_t>(l);
    t.ready = true;
}

// Every row of every kind lies alone, inside the table's own bytes.
void test_table_rows(uint32_t guests) {
    Table t{banz::dsv41::ChanScaleReader::kCompactMoe};
    place(t, guests);
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (int32_t l : {0, 1, 39}) {
        for (uint32_t e = 0u; e < t.rows(); ++e) {
            spans.insert(spans.end(), {{t.w1_code_va(l, e), 2u * kInter}, {t.w2_code_va(l, e), kHidden},
                                       {t.up_scale_va(l, e), 8u * kInter}, {t.w2_scale_va(l, e), 4u * kHidden}});
        }
    }
    std::sort(spans.begin(), spans.end());
    bool apart = true;
    for (size_t i = 1u; i < spans.size(); ++i) apart = apart && spans[i - 1u].first + spans[i - 1u].second <= spans[i].first;
    const std::string at = std::to_string(guests) + " guest rows: ";
    check(apart && t.rows() == kOwn + guests, at + "no two rows overlap");
    check(spans.back().first + spans.back().second <= t.scale_base_va + t.total_scale_bytes, at + "inside the table");
    if (guests == 0u) {
        check(t.layer_code_bytes == 96u * (2u * 2304u + 5120u) && t.layer_scale_bytes == 96u * (18432u + 20480u) &&
                  t.w2_code_va(1, 0u) == t.code_base_va + t.layer_code_bytes + 96u * 4608u, at + "today's layout");
    }
}

uint64_t va(const ::ge::TpcLaunchParams& p, size_t i) { return ex::tpc_tensor_va(p.tensors[i]); }

struct Fixture {
    ex::EplbGeometry                 g{};
    std::shared_ptr<ex::HolderTable> list = std::make_shared<ex::HolderTable>();
    ex::CompactMoePlanIndex          pi{};
    explicit Fixture(uint32_t cards) {
        g.num_layers = kLayers, g.num_experts = kOwn * cards, g.world = cards, g.n_local = kOwn, g.hidden = kHidden, g.inter = kInter;
        const std::string text = "holders 40 " + std::to_string(kOwn * cards) + " " + std::to_string(cards) + "\n7 0 1\n7 " +
                                 std::to_string(cards) + " 1\n9 0 1\n";
        std::string why;
        check(ex::holder_table_from_text(text, banz::core::sha256_hex(text), kLayers, kOwn * cards, cards, *list, why) == ex::HolderState::kOn, why);
        pi.use_fp8 = true;
        ex::CompactMoeLayerPlan lp{};
        lp.n_local = kOwn, lp.hidden = kHidden, lp.inter = kInter;
        lp.up_bank_vas = {0x500000ull, 0x600000ull}, lp.down_bank_vas = {0x700000ull};
        pi.layers.emplace(7, std::move(lp));
    }
};

// Card 1 holds two copies in layer 7: they run from records 96 and 97 of the layer, codes and scales from those rows.
void test_bank(uint32_t cards) {
    Fixture     f(cards);
    std::string why;
    const auto  record = [](uint32_t l, uint32_t slot) {
        const uint64_t b = 0x2000000000ull + (uint64_t(l) << 32u) + slot * kStride;
        return ex::ExpertRecordVas{b + 368640u, b, b + 12533760u + 368640u, b + 12533760u, b + 6266880u + 368640u, b + 6266880u};
    };
    const auto find = [&](uint32_t l, uint32_t e) { return record(l, ex::holder_slot(*f.list, l, e, 1u)); };
    const auto guests = ex::find_guest_records(f.list, 1u, {7u, 9u}, find, why);
    Table      t{banz::dsv41::ChanScaleReader::kCompactMoe};
    place(t, guests->most);
    ex::EplbReplicaBank bank;
    ex::EplbRouter      router;
    bank.install(f.g, 1u, guests, true, &t, router);
    const std::string at = std::to_string(cards) + " cards: ";
    check(bank.is_registered() && router.holders_on() && router.holders() == f.list.get(), at + "on from the start, routed by the list");
    const auto* slots = bank.layer_slots_for(f.pi, 7, 1u, t, *router.plan());
    check(slots != nullptr && slots->size() == 2u, at + "two copies in layer 7");
    bool placed = slots != nullptr;
    for (uint32_t k = 0u; placed && k < 2u; ++k) {
        const auto& s = (*slots)[k];
        const auto  r = record(7u, kOwn + k);
        placed = s.expert_id == k * cards && s.dst_local_slot == kOwn + k && va(s.w1_expands[0], 0) == r.w1_weight_va &&
                 va(s.w1_expands[0], 1) == r.w1_scale_va && va(s.w3_expands[0], 0) == r.w3_weight_va &&
                 va(s.w2_expands[0], 0) == r.w2_weight_va && s.up_c_scale_va == t.up_scale_va(7, kOwn + k) &&
                 s.w2_c_scale_va == t.w2_scale_va(7, kOwn + k) && s.has_w13_dual;
    }
    check(placed, at + "each from its own record and rows");
    const auto* ms = bank.merged_scales_for(7, router.plan()->generation);
    check(ms != nullptr && ms->total_slots == kOwn + 2u && ms->up_scale_va == t.up_scale_va(7, 0u) &&
              ms->w2_scale_va == t.w2_scale_va(7, 0u), at + "own rows and copies in one rescale launch");
    check(bank.merged_scales_for(8, 1u) == nullptr, at + "a layer without copies has none");
    ex::EplbRouter bare;
    ex::EplbReplicaBank off;
    off.install(f.g, 1u, nullptr, true, &t, bare);
    check(!off.is_registered() && !bare.holders_on(), at + "no copies: nothing on");
}

}  // namespace

int main() {
    for (uint32_t guests : {0u, 3u, 5u}) test_table_rows(guests);
    for (uint32_t cards : {2u, 4u, 8u}) test_bank(cards);
    std::printf("test_dsv41_guest_bank: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
