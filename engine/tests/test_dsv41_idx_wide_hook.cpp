// Hook test of the wide key search (banz/core/key_search/wide_hook.hpp) in the step path's index score launch.
// Run twice by CTest: switch unset (off: nothing kept, nothing noted, today's TPC score) and BANZ_DECODE_IDX_MME_WIDE=1
// (on: the rows are kept, launches without an executor refused with their reason, today's TPC score). Hook points in
// core/key_search/slot_launch.hpp and core/session/key_index_hooks.hpp: one include, the step's rows and host tables noted once, the score hook once, only
// for kind 0, after the launch cache so it reads idx_score's bound tensors on a cache hit too.
#include "banz/core/key_search/wide_rank.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

size_t count(const std::string& text, const std::string& needle) {
    size_t n = 0u;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1u)) ++n;
    return n;
}

void test_hook_points() {
    auto read = [](const char* file) {
        std::ifstream     f(std::string(BANZ_SRC_DIR) + file);
        std::stringstream ss;
        ss << f.rdbuf();
        check(!ss.str().empty(), file);
        return ss.str();
    };
    const std::string session = read("/tools/banz_dsv41_session.hpp");
    const std::string hooks   = read("/engine/include/banz/core/session/key_index_hooks.hpp");
    const std::string s       = read("/engine/include/banz/core/key_search/slot_launch.hpp");
    check(count(s, "#include \"banz/core/key_search/wide_rank.hpp\"") == 1u, "one include");
    check(count(hooks, "idx_wide::note_step_rows(") == 1u, "rows noted at one place");
    check(count(s, "idx_wide::try_score(") == 1u, "score hook at one place");
    check(count(s, "if (!idx_wide::on()) return true;") == 1u && count(s, "if (ask.kind == 0u && (!Wide::read_lists(") == 1u, "hook only for the score kind, behind the switch");
    check(count(session, "idx_wide::note_tables(") == 1u, "the step's host tables noted at one place");
    check(count(s, "&ent.params") == 1u, "the hook reads the bound launch kept beside the prepared one");
    const size_t hook = s.find("if (ask.kind == 0u && (!Wide::read_lists(");
    const size_t miss = s.find("it        = c.launches.find(key);");
    check(hook != std::string::npos && miss != std::string::npos && miss < s.find("return run_kept(", miss) && s.find("return run_kept(", miss) < hook,
          "the hook runs after the launch cache, so a cache hit has its bound tensors");
    check(count(s, "idx_wide::Took::kTaken") == 1u && count(s, "idx_wide::Took::kError") == 1u,
          "taken returns true, a card error fails the step, a refusal falls through to the TPC score");
    check(count(s, "idx_wide::rank_exec(r, d, MmeIdxCache::mme_idx_chain_opts(), ask.async)") == 1u, "the executor call built at the hook");
    check(count(session, "wide_idx.clear(card.dev());") == 1u, "the rank frees its chains and ring with the other caches");
    check(count(s, "idx_wide::check_on()") == 1u && count(s, "idx_wide::check_taken(r, ent, err)") == 1u,
          "check mode: after a taken launch, today's TPC score on the same tensor, compared on the card");
    check(count(s, "return !idx_wide::lists_on() || idx_wide::read_lists(r, ent, layer, err);") ==
              1u,
          "list read: candidate lists read back before a candidate layer's score");
    check(count(s, "if (idx_wide::rows_on()) ent.params = params;") == 1u &&
              count(hooks, "if (idx_wide::rows_on()) {") == 1u,
          "list read alone keeps the bound launch and the step rows");
}

// idx_score's bound launch: q, w, positions, block tables, keys, cand, scores; SRFs ratio, use_cand, w_scale.
::ge::TpcLaunchParams bound48() {
    auto t = [](uint64_t va, uint32_t d0, uint32_t d1) {
        ::ge::BlockTpcTensor x{};
        x.base_addr_low  = static_cast<uint32_t>(va);
        x.base_addr_high = static_cast<uint32_t>(va >> 32u);
        x.tensor_config  = static_cast<uint32_t>(::ge::kTpcDtBf16);
        x.dim_0_size     = d0;
        x.dim_1_size     = d1;
        return x;
    };
    ::ge::TpcLaunchParams p{};
    p.tensors = {t(0x2000000ULL, 128u, 384u), t(0x3000000ULL, 8u, 48u), t(0x4000000ULL, 48u, 1u),
                 t(0x1000000ULL, 64u, 48u),   t(0x5000000ULL, 128u, 64u), t(0x6000000ULL, 2048u, 48u),
                 t(0x7000000ULL, 16384u, 48u)};
    p.srfs = {4u, 1u, 0x3e000000u};
    return p;
}

void test_off_or_on(bool on) {
    using namespace banz::core::idx_wide;
    std::vector<int32_t> slots, pos;
    for (int32_t c = 0; c < 8; ++c) {
        for (int32_t r = 0; r < 6; ++r) {
            slots.push_back(c);
            pos.push_back(40000 + 1000 * c + r);
        }
    }
    const uint64_t step0 = step_id();
    note_step_rows(slots.data(), slots.size(), pos.data(), pos.size());
    check(step_rows().size() == (rows_on() ? 48u : 0u), rows_on() ? "on: 48 rows kept" : "off: no row kept");
    check(step_id() == step0 + (rows_on() ? 1u : 0u), rows_on() ? "on: a step counted" : "off: no step counted");
    ScoreLaunch l{2u, 4u, 16384u, 32u, 4u, 128u, nullptr};
    std::string err;
    check(try_score(l, nullptr, err) == Took::kRefused && err.empty(), "no bound launch: no launch taken");
    check(refusals().count("bound launch is not idx_score's") == (on ? 1u : 0u),
          on ? "on: refused without the bound launch" : "off: nothing noted");
    ::ge::TpcLaunchParams p = bound48();
    p.srfs[1]               = 0u;  // a dense index layer (no candidates): the first working version
    l.bound                 = &p;
    note_tables([&slots](uint64_t va, uint32_t width, std::vector<int32_t>& out) {
        if (va != 0x1000000ULL) return false;
        out.assign(size_t(width) * slots.size(), 0);
        return true;
    });
    check(try_score(l, nullptr, err) == Took::kRefused, "launch built, no executor: no launch taken");
    check(refusals().count("no host block table") == 0u, "the noted host tables are read");
    check(refusals().count("no executor") == (on ? 1u : 0u), on ? "on: refused for no executor" : "off: nothing noted");
    RankState st;
    st.tried = true;
    st.why   = "no SRAM room";
    Exec x;
    x.st = &st;
    check(try_score(l, &x, err) == Took::kRefused && err.empty(), "executor not ready: no launch taken");
    check(refusals().count("no SRAM room") == (on ? 1u : 0u), on ? "on: refused with the executor's reason" : "off");
    // A candidate layer: only with its own switch (shared gathers of a chat), else today's TPC score.
    const ::ge::TpcLaunchParams pc = bound48();
    l.bound                        = &pc;
    const bool cand_sw             = cand_on();
    check(try_score(l, nullptr, err) == Took::kRefused, "candidate layer: no launch taken without an executor");
    check(refusals().count("candidate layer") == (on && !cand_sw ? 1u : 0u),
          "candidate layer refused unless BANZ_DECODE_IDX_MME_WIDE_CAND=1");
    check(refusals().count("no executor") == (on ? (cand_sw ? 2u : 1u) : 0u), "with its switch it goes on");
    check(refusals().total() == (on ? 4u : 0u), "no other refusal");
}

// The card check's compare: scores BF16 [S, R] (slot fastest), each scored row up to its tile end, nothing past it,
// padding rows not at all.
void test_check_compare() {
    using namespace banz::core::idx_wide;
    banz::IdxMmeLaunch l;
    l.ratio     = 4u;
    l.slots     = 1024u;
    l.positions = {400, 1999, -1};  // C 100 (tile end 128), C 500 (tile end 512), padding
    const uint32_t        S = l.slots;
    std::vector<uint16_t> a(size_t(S) * 3u, 0x3f80u), b = a;
    check(compare_scores(a.data(), b.data(), S, l) == 0u, "equal scores: no difference");
    b[0 * S + 127u] = 0x3f81u;  // row 0, last slot of its tile
    b[1 * S + 300u] = 0x3f81u;  // row 1, inside
    check(compare_scores(a.data(), b.data(), S, l) == 2u, "differences inside the tile ends counted");
    b = a;
    b[0 * S + 128u] = 0x1234u;  // row 0 past its tile end: the TPC kernel leaves it untouched too
    b[2 * S + 5u]   = 0x1234u;  // padding row
    check(compare_scores(a.data(), b.data(), S, l) == 0u, "past the tile end and padding rows not compared");
    check(score_bytes(S, 3u) == size_t(S) * 3u * 2u, "scores bytes [S, R] BF16");
}

// The list read's line: union size a chat over the row cap, worst first, and when a launch is read.
void test_lists() {
    using namespace banz::core::idx_wide;
    std::vector<banz::core::CandUnionStat> st = {{3, 6u, 2600u, 2048u}, {5, 6u, 2048u, 2048u}, {7, 6u, 4100u, 2048u}};
    check(lists_line(1u, 20u, st, 2048u) ==
              "[IDX_LISTS] step 1 layer 20 chats 3 mc 2048 union_over_cap max 2.00 min 1.00 each 1.27 1.00 2.00 "
              "rows 18 own_max 2048",
          "list line");
    ::ge::TpcLaunchParams p;
    p.tensors.resize(kIdxScoreTensors);
    p.srfs.assign(kIdxScoreSrfs, 0u);
    p.tensors[kCand].dim_1_size = 48u;
    check(!lists_due(p, 0u, 48u, 16u), "dense launch not read");
    p.srfs[kSrfUseCand] = 1u;
    check(lists_due(p, 0u, 48u, 16u) && lists_due(p, 0u, 24u, 32u),
          "candidate launch at 24 or more rows, every 16th step");
    check(!lists_due(p, 1u, 48u, 16u) && !lists_due(p, 0u, 12u, 16u) && !lists_due(p, 0u, 48u, 17u),
          "rank 0 only, 24 rows or more, every 16th step");
}

// Proof lines of taken launches: the first take of each layer and launch row count prints one [IDX_WIDE] line with
// its chat groups and form, later ones are counted; the hook notes every take.
void test_taken_lines() {
    using namespace banz::core::idx_wide;
    std::vector<banz::core::IdxWideRow> r48, r96;
    for (int32_t i = 0; i < 48; ++i) r48.push_back({i / 6, 4000 + i});
    for (int32_t i = 0; i < 96; ++i) r96.push_back({i / 6, 14000 + i});
    const uint64_t n0 = taken_count();
    check(note_taken(2u, r48, 4u, Form::kBatches), "first take of a layer and row count prints its line");
    check(!note_taken(2u, r48, 4u, Form::kBatches), "the same layer and row count again: counted only");
    check(note_taken(2u, r96, 4u, Form::kBatches) && note_taken(8u, r48, 4u, Form::kPlain),
          "another row count or another layer prints");
    check(taken_count() == n0 + 4u, "every take counted");
    check(taken_line(2u, r96, 4u, Form::kBatches) == "[IDX_WIDE] L2 takes idx_score: rows=96 groups=16 form=batches",
          "the line names layer, rows, chat groups and form");
    check(std::string(form_label(Form::kSets)) == "sets" && std::string(form_label(Form::kPlain)) == "plain",
          "form names");
    std::ifstream f(std::string(BANZ_SRC_DIR) + "/engine/include/banz/core/key_search/wide_hook.hpp");
    std::stringstream ss;
    ss << f.rdbuf();
    check(count(ss.str(), "if (took == Took::kTaken) note_taken(l.layer, step_rows(), l.ratio, x->form);") == 1u,
          "the hook notes every taken launch");
}

// The rank side (wide_rank.hpp) on a made up rank whose card is closed: lists of 4 blocks a row, all of them 0, 1, 2, 3.
struct ToyRank {
    struct Config {
        std::string elfs;
    };
    struct Card {
        ::ge::DirectScalCard   d;
        uint32_t               reads = 0u, puts = 0u;
        ::ge::DirectScalCard&  dev() { return d; }
        bool get(uint64_t, void* host, uint64_t bytes, std::string&) {
            for (uint64_t i = 0; i < bytes / 4u; ++i) static_cast<int32_t*>(host)[i] = int32_t(i % 4u);
            return ++reads > 0u;
        }
        bool put_batch(const std::vector<banz::core::session::Card::PutSlice>&, std::string&) { return ++puts > 0u; }
    };
    struct Indexer {
        uint64_t kg_va = 0u, kg_hash = 0u, red_va = 0u, red_hash = 0u;
        bool     kg_sv = false, red_sv = false;
        template <class... A>
        bool ensure_resources(A&&...) { return false; }
    };
    Config                          config;
    const Config*                   cfg = &config;
    uint32_t                        rank = 0u;
    Card                            card;
    Indexer                         mme_indexer;
    banz::core::idx_wide::RankState wide_idx;
};
struct ToyDriver {
    std::vector<uint64_t> slots() const { return {0x1000u}; }
};
struct ToyEntry {
    ::ge::TpcLaunchParams params;
    ::ge::PreparedLaunch  pl{};
};
struct ToyBucket {
    std::vector<int32_t>  table_slots = {1, 0, 7};  // the third row is padding
    std::vector<uint64_t> table_vas = {0x10u, 0x20u};
    std::vector<uint32_t> table_per_row = {2u, 3u};
    std::vector<size_t>   table_offsets;
    bool                  host_stale = false;
    struct Table {
        std::vector<int32_t> values;
    };
    std::vector<Table> table_bufs = {{{1, 2, 3, 4, 5, 6}}, {{0, 0, 0, 0, 0, 0, 0, 0, 0}}};
    struct Host {
        void* host = nullptr;
        bool  ready() const { return false; }
    } table_host;
};

void test_rank_side() {
    using namespace banz::core::idx_wide;
    ToyRank   r;
    ToyDriver d;
    const Exec x = rank_exec(r, d, {}, true);
    check(x.st == &r.wide_idx && x.async && x.form == form() && x.st->tried && !x.st->ready && x.st->why == "no card",
          "the rank's executor call: a closed card is the reason it is not ready");
    std::string err;
    check(x.upload(0u, &r, 4u, err) && r.card.puts == 1u, "the bounds go up through the rank's card");
    ToyEntry ent{bound48()};
    check(!check_taken(r, ent, &err) && err.find("wide key search check: ") == 0u, "a check that cannot run fails");
    ToyBucket         b;
    const TableReader read = bucket_tables(b);
    const int32_t     slots[] = {1, 0, 0}, pos[] = {5, 6, -1};
    note_step_rows(slots, 3u, pos, 3u);
    std::vector<int32_t> out;
    check(read(0x10u, 2u, out) == rows_on() && (!rows_on() || out == b.table_bufs[0].values),
          "a table of the step's rows is read from the host copy");
    check(!read(0x10u, 3u, out) && !read(0x30u, 2u, out), "no table of that width or place");
    b.host_stale = true;
    check(!read(0x10u, 2u, out), "rows the card filled are not in the host copy: not read from it");
    b.host_stale = false;
    std::vector<int32_t> many(48u, 0), at(48u, 9);
    while (step_id() % 16u != 15u && rows_on()) note_step_rows(many.data(), 48u, at.data(), 48u);
    note_step_rows(many.data(), 48u, at.data(), 48u);
    r.card.reads = 0u;
    check(read_lists(r, ent, 3, &err) && r.card.reads == (rows_on() ? 1u : 0u), "a due step reads the lists once");
}

}  // namespace

int main() {
    test_rank_side();
    test_taken_lines();
    test_check_compare();
    test_lists();
    const char* vl = std::getenv("BANZ_DECODE_IDX_LIST_READ");
    check(banz::core::idx_wide::lists_on() == (vl != nullptr && std::string(vl) == "1"), "list read switch exactly 1");
    check(banz::core::idx_wide::rows_on() == (banz::core::idx_wide::on() || banz::core::idx_wide::lists_on()),
          "rows kept when either switch is on");
    const char* vk = std::getenv("BANZ_DECODE_IDX_MME_WIDE_CHECK");
    check(banz::core::idx_wide::check_on() ==
              (banz::core::idx_wide::on() && vk != nullptr && std::string(vk) == "1"),
          "check switch exactly 1 and only under the main switch");
    const char* v  = std::getenv("BANZ_DECODE_IDX_MME_WIDE");
    const bool  on = v != nullptr && std::string(v) == "1";
    check(banz::core::idx_wide::on() == on, "switch read as exactly 1");
    const char* vc = std::getenv("BANZ_DECODE_IDX_MME_WIDE_CAND");
    check(banz::core::idx_wide::cand_on() == (on && vc != nullptr && std::string(vc) == "1"),
          "candidate switch exactly 1 and only under the main switch");
    test_hook_points();
    test_off_or_on(on);
    std::printf("dsv41_idx_wide_hook (%s): %d passed, %d failed\n", on ? "on" : "off", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
