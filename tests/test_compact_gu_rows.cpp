// The live compact MoE gate and up templates keep their rows. The card only patches base addresses into descriptors
// built on the host, so the host compile of every live up template is what the card runs. For DeepSeek V4.1 Flash
// (hidden 5120, routed expert inter 2304, EP4: whole experts), each M the live path compiles (the tight M buckets 4 to
// 256, which hold every auto bucket and overflow template), FP8 (BANZ_DSV41_FP8_MME=1), on one engine pair and split
// over two (BANZ_DSV41_DUAL_MME=1): gate writes C, up writes C + inter, rows 2 x inter apart. Every write span must
// carry pitch and row; the ops go to argv[1] as chain lines for tests/test_compact_gu_rows.py, which asks the checker
// whether gate and up meet.
#include "banz/core/chain/chain_record.hpp"
#include "banz/core/chain/mme_footprint.hpp"
#include "banz_dsv41_experts.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

constexpr uint32_t kHidden = 5120u, kInter = 2304u;
constexpr uint64_t kA = 0x100000000ull, kB = 0x200000000ull, kC = 0x300000000ull;
constexpr uint64_t kRow = uint64_t(kInter) * 2u, kPitch = 2u * kRow;  // BF16 out

struct Built {
    std::string               what;
    ge::MmeDescriptorTemplate tmpl;
};

std::vector<Built> templates(uint32_t m) {
    ge::MmeShapeKey sample;
    sample.batch   = 1u;
    sample.trans_b = 1u;
    const ge::MmeShapeKey key = banz::dsv41::compact_moe_up_key(sample, m, kHidden, kInter);
    std::vector<Built>    out;
    std::string           err;
    if (auto one = banz::dsv41::compile_fp8_mme_template(key, false, ge::MmeMemorySpace::SRAM, &err)) {
        out.push_back({"one pair", *one});
    } else {
        check(false, "M=" + std::to_string(m) + " single template: " + err);
    }
    ge::MmeDescriptorTemplate e0, e1;
    auto comb = banz::dsv41::compile_compact_mme_template(key, true, true, &err);
    if (banz::dsv41::dual_mme_shape_eligible(key) && comb && banz::dsv41::split_dual_mme_template(*comb, e0, e1)) {
        out.push_back({"two pairs e0", e0});
        out.push_back({"two pairs e1", e1});
    } else {
        check(false, "M=" + std::to_string(m) + " dual templates: " + err);
    }
    return out;
}

ge::ChainOpSpec op_at(const ge::MmeDescriptorTemplate& t, uint64_t c) {
    ge::ChainOpSpec op;
    op.engine_group = ge::kScalGroupMme;
    op.mme_tmpl     = &t;
    op.mme_addr_a   = kA;
    op.mme_addr_b   = kB;
    op.mme_addr_c   = c;
    return op;
}

// One chain line: gate at C, up at C + inter, gate shifted by half a row; named for the Python side.
std::string chain_line(const Built& b, uint32_t m) {
    const std::vector<ge::ChainOpSpec> ops = {op_at(b.tmpl, kC), op_at(b.tmpl, kC + kRow), op_at(b.tmpl, kC + kRow / 2u)};
    std::string line = ge::chain_record::chain_json(ops, 0u, true);
    line.insert(line.size() - 1u, ",\"name\":\"M=" + std::to_string(m) + " " + b.what + "\"");
    return line;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return (std::printf("usage: test_compact_gu_rows <out.jsonl>\n"), 2);
    std::ofstream out(argv[1], std::ios::trunc);
    for (const uint32_t m : banz::dsv41::kTightMBuckets) {
        for (const Built& b : templates(m)) {
            const auto fp = ge::mme_footprint::footprint(b.tmpl, kA, kB, kC);
            const bool rows = fp.unknown.empty() && !fp.writes.empty() && fp.writes[0].exact &&
                              fp.writes[0].pitch == kPitch && fp.writes[0].row == kRow;
            check(rows, "M=" + std::to_string(m) + " " + b.what + ": C write span carries pitch " +
                            std::to_string(kPitch) + " and row " + std::to_string(kRow) + " (got exact " +
                            std::to_string(!fp.writes.empty() && fp.writes[0].exact) + " pitch " +
                            std::to_string(fp.writes.empty() ? 0u : fp.writes[0].pitch) + " row " +
                            std::to_string(fp.writes.empty() ? 0u : fp.writes[0].row) + " " + fp.unknown + ")");
            out << chain_line(b, m) << "\n";
        }
    }
    out.close();
    check(out.good(), std::string("chain lines written to ") + argv[1]);
    std::printf("test_compact_gu_rows: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
