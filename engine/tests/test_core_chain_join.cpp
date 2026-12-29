// Host test of the three core parts a block needs to join a one-submission chain (banz/core/chain/signal_slots.hpp,
// banz/core/chain/single_chain_admit.hpp, banz/core/attention/row_meta.hpp) and of their use: the model files call
// them with their own numbers and hold no copy of the rules. The row meta rule is checked against the decode
// attention kernel's own lines. Argument: the source root.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "banz/core/attention/row_meta.hpp"
#include "banz/core/chain/signal_slots.hpp"
#include "banz/core/chain/single_chain_admit.hpp"

namespace {
namespace cc = banz::core::chain;
int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

std::vector<uint8_t> range(uint32_t first, uint32_t end) {
    std::vector<uint8_t> out;
    for (uint32_t s = first; s < end; ++s) out.push_back(static_cast<uint8_t>(s));
    return out;
}

void signal_slot_cases() {
    const cc::SignalWindow own{10u, 16u, 16u};  // a block alone in its chain: slots 10 to 15 of 16
    check(cc::block_slots(own, 0u) == range(10u, 16u), "block alone: slots 10 to 15");
    check(cc::block_slots(own, 1u) == range(10u, 15u), "block alone with one producer: slots 10 to 14");
    check(cc::producer_slot(own) == 15, "block alone: the producer signals 15");
    const cc::SignalWindow under = cc::ending_at(own, 13u);  // the chain keeps 13 to 15 for its sums
    check(under.first == 10u && under.end == 13u && under.limit == 16u, "ending_at keeps first and limit");
    check(cc::block_slots(under, 1u) == range(10u, 12u), "under the chain's sums: block slots 10 and 11");
    check(cc::producer_slot(under) == 12 && cc::producer_slot(under, 1u) == 11, "under the sums: producers 12, 11");
    check(cc::block_slots(under, 0u) == range(10u, 13u), "under the sums, no producer: 10 to 12");
    check(cc::block_slots(cc::ending_at(own, 11u), 1u).empty(), "no slot left below the producer: refused");
    check(cc::producer_slot(cc::ending_at(own, 11u)) == -1, "no producer slot when the block has none left");
    check(cc::block_slots(cc::ending_at(own, 17u), 0u).empty(), "a window past the slot count: refused");
    check(cc::block_slots(cc::ending_at(own, 10u), 0u).empty(), "an empty window: refused");
    check(!cc::window_holds(own, 6u) && cc::window_holds(own, 5u), "window of 6 holds 5 producers and a slot");
}

void admit_cases() {
    check(cc::join_refusal("lists", false, "x").empty(), "a block with no host write joins");
    const std::string why = cc::join_refusal("matrix attention", true, "build its lists on the card");
    check(why.find("matrix attention needs a host write between layers") == 0u, "refusal names the block: " + why);
    check(why.find("(build its lists on the card)") != std::string::npos, "refusal names the fix: " + why);
    check(cc::joined_as_planned(false, false, false), "absent from both: as planned");
    check(cc::joined_as_planned(true, true, true), "in both, made on the card: as planned");
    check(!cc::joined_as_planned(true, true, false), "in both but host written: refused");
    check(!cc::joined_as_planned(true, false, true), "per-layer only: refused");
    check(!cc::joined_as_planned(false, true, true), "chain only: refused");
    const std::vector<uint64_t> vas{0x100ULL, 0ULL, 0x300ULL};
    check(cc::keeps_baked(vas, 0u, 0x100ULL), "the baked address kept");
    check(cc::keeps_baked(vas, 1u, 0x200ULL), "no address named (0) keeps the baked one");
    check(cc::keeps_baked(vas, 7u, 0x200ULL), "a layer past the list keeps the baked one");
    check(!cc::keeps_baked(vas, 2u, 0x200ULL), "another address breaks it");
    check(cc::keeps_baked(std::vector<uint64_t>{}, 0u, 1ULL), "an empty list keeps every baked address");
    check(!cc::keeps_baked_all(vas, 0b101ULL, 0x100ULL), "layers 0 and 2 against one address: layer 2 breaks it");
    check(cc::keeps_baked_all(vas, 0b011ULL, 0x100ULL), "layers 0 and 1 keep it");
    check(cc::keeps_baked_all(vas, 1ULL << 63u, 0x100ULL), "layer 63 past the list keeps it");
}

// The decode attention kernel's rule, as its source writes it (kernels/src/mla_dsa_attn_decode_bf16.c, checked below).
bool kernel_sees(int32_t raw_tm, int32_t q_pos, int32_t key_pos) {
    const int32_t tm    = raw_tm & 0xFFFF;
    const int32_t tbase = q_pos - ((raw_tm >> 16) & 15);
    if (tm != 0) {
        const int32_t tj = key_pos - tbase;
        if (static_cast<uint32_t>(tj) < 16u && ((static_cast<uint32_t>(tm) >> static_cast<uint32_t>(tj)) & 1u) == 0u) {
            return false;
        }
    }
    return true;
}

void row_meta_cases() {
    using namespace banz::core;
    check(pack_tree_word(5u, 0x21u) == ((5u << 16u) | 0x21u), "tree word: node 5, mask 0x21");
    check(tree_node(pack_tree_word(17u, 1u)) == 1u, "the node index keeps 4 bits");
    check(tree_ancestors(pack_tree_word(3u, 0xBEEFu)) == 0xBEEFu && tree_node(pack_tree_word(3u, 0xBEEFu)) == 3u,
          "tree word round trip");
    const uint32_t row3 = pack_tree_word(3u, 0b1011u);  // node 3 at q_pos 103: tree base 100, ancestors 0, 1, 3
    check(tree_sees(row3, 103, 99) && tree_sees(row3, 103, 100) && tree_sees(row3, 103, 101), "keys before and on the "
          "ancestors are seen");
    check(!tree_sees(row3, 103, 102), "node 2, not an ancestor of node 3, is hidden");
    check(tree_sees(row3, 103, 103), "a row sees itself");
    check(tree_sees(0u, 103, 102) && tree_sees(pack_tree_word(3u, 0u), 103, 102), "mask 0 is a linear row");
    uint32_t differ = 0u;
    for (uint32_t node = 0u; node < 16u; ++node) {
        for (uint32_t mask : {0x0u, 0x1u, 0x3u, 0x5u, 0x8001u, 0xFFFFu, 0x7F00u, 0xAAAAu}) {
            for (int32_t key = 60; key <= 100; ++key) {
                const uint32_t word = pack_tree_word(node, static_cast<uint16_t>(mask));
                differ += tree_sees(word, 100, key) != kernel_sees(static_cast<int32_t>(word), 100, key) ? 1u : 0u;
            }
        }
    }
    check(differ == 0u, "tree_sees equals the kernel's rule on every node, mask and key (" + std::to_string(differ) +
                            " differ)");
    int32_t rows[8] = {};
    write_row_meta(rows + 4, RowMeta{130, 41, row3, 66});
    const RowMeta back = read_row_meta(rows, 1u);
    check(back.keys == 130 && back.q_pos == 41 && back.tree == row3 && back.listed == 66, "row meta round trip");
    write_row_meta(rows, empty_row_meta());
    check(rows[0] == 0 && rows[1] == -1 && rows[2] == 0 && rows[3] == 0, "an empty row is 0, -1, 0, 0");
}

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void holds(const std::string& text, const std::string& file, const std::string& what, bool want = true) {
    check((text.find(what) != std::string::npos) == want, file + (want ? " holds " : " no longer holds ") + what);
}

void use_cases(const std::string& root) {
    const std::string attn = read_file(root + "/engine/include/banz/core/attention/dd_mme_attn.hpp");
    holds(attn, "dd_mme_attn", "::banz::core::chain::block_slots(");
    holds(attn, "dd_mme_attn", "::banz::core::chain::producer_slot(");
    holds(attn, "dd_mme_attn", "static std::vector<uint8_t> pool(", false);
    const std::string dd = read_file(root + "/engine/include/banz/core/direct/step_engine.hpp");
    holds(dd, "step_engine", "::banz::core::chain::join_refusal(");
    holds(dd, "step_engine", "::banz::core::chain::joined_as_planned(");
    holds(dd, "step_engine", "keeps_baked_all(req.layer_dd_attn_pb_va");
    holds(dd, "step_engine", "keeps_baked(run.req.layer_win_kv_va");
    holds(dd, "step_engine", "auto at_ws = []", false);
    const std::string session = read_file(root + "/tools/banz_dsv41_session.hpp");
    holds(read_file(root + "/engine/include/banz/core/session/step_tables.hpp"), "step_tables",
          "write_row_meta(sj, empty_row_meta());");
    holds(session, "session", "sj[0] = 0; sj[1] = -1;", false);
    holds(read_file(root + "/engine/include/banz/core/drafts/draft_tree.hpp"), "draft_tree",
          "return ::banz::core::pack_tree_word(node_idx, mask16);");
    const std::string kernel = read_file(root + "/kernels/src/mla_dsa_attn_decode_bf16.c");
    holds(kernel, "decode kernel", "rw[ti].tree_mask = raw_tm & 0xFFFF;");
    holds(kernel, "decode kernel", "rw[ti].tree_base = q_pos - ((raw_tm >> 16) & 15);");
    holds(kernel, "decode kernel", "if ((unsigned int)tj < 16u && (((unsigned int)tm >> (unsigned int)tj) & 1u) == 0u)");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_core_chain_join <source root>\n");
        return 2;
    }
    signal_slot_cases();
    admit_cases();
    row_meta_cases();
    use_cases(argv[1]);
    std::printf("%s core_chain_join: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
