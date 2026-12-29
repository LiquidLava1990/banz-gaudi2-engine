// CTest test_core_exchange_ksob_settings: the kSob exchange takes its numbers from one parameter block
// (banz/core/exchange_ksob_settings.hpp) instead of reading switches inside init. Checks: the block's defaults are the
// values the switch readers give with no switch set; the reader of the four card DeepSeek switches fills every field
// from its switch; a block that is off is refused by init before any card work, with a reason; a block with no room
// (min above max) is refused the same way. Host only, no card.
#include "banz/core/exchange_ksob_settings.hpp"
#include "banz/core/exchange_ksob.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

namespace ks = banz::dsv41;
using banz::core::KsobSettings;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

const char* const kSwitches[] = {
    "BANZ_DSV41_ROCE_KSOB", "BANZ_DSV41_ROCE_KSOB_TX_SYNC", "BANZ_DSV41_ROCE_KSOB_ASYNC",
    "BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT", "BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT_MAX_BYTES", "BANZ_DSV41_ROCE_KSOB_RS_AG",
    "BANZ_DSV41_ROCE_KSOB_RS_AG_MIN_BYTES", "BANZ_DSV41_ROCE_KSOB_RS_AG_DST_CACHE", "BANZ_DSV41_ROCE_KSOB_TX_STAGE",
    "BANZ_DSV41_ROCE_KSOB_TX_STAGE_MAX_BYTES", "BANZ_DSV41_ROCE_FUSED_REDUCE", "BANZ_DSV41_ROCE_FUSED_REDUCE_MAX_BYTES",
    "BANZ_DSV41_KSOB_FFN_AR_BF16", "BANZ_DSV41_ROCE_KSOB_WARM_ICACHE", "BANZ_DSV41_ROCE_KSOB_SMALL_RING128",
    "BANZ_DSV41_ROCE_KSOB_MIN_BYTES", "BANZ_DSV41_ROCE_KSOB_SINGLE_LINK_BYTES", "BANZ_DSV41_ROCE_SINGLE_LINK_BYTES",
    "BANZ_DSV41_ROCE_KSOB_SLOT_MIB", "BANZ_DSV41_ROCE_KSOB_MAX_BYTES",
    "BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES", "BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_MIN_ROWS",
    "BANZ_DSV41_ROCE_KSOB_SPLIT_FFN"};

void clear_switches() {
    for (const char* name : kSwitches) ::unsetenv(name);
}

// The block's defaults against the readers with only the master switch on.
void check_defaults_match_readers() {
    clear_switches();
    ::setenv("BANZ_DSV41_ROCE_KSOB", "1", 1);
    const KsobSettings d{};
    check(!d.on, "a default block is off");
    check(d.tx_sync == ks::roce_ksob_tx_sync_on(), "tx_sync default");
    check(d.async_submit == ks::roce_ksob_async_on(), "async default");
    check(!d.two_cards && !ks::roce_ksob_settings_from_env().two_cards, "two_cards is off, and no switch sets it");
    check(d.no_host_wait == ks::roce_ksob_no_host_wait_on(), "no_host_wait default");
    check(d.no_host_wait_max_bytes == ks::roce_ksob_no_host_wait_max_bytes(), "no_host_wait_max_bytes default");
    check(d.rs_ag == ks::roce_ksob_rs_ag_on(), "rs_ag default");
    check(d.rs_ag_min_bytes == ks::roce_ksob_rs_ag_min_bytes(), "rs_ag_min_bytes default");
    check(d.rs_ag_dst_cache == ks::roce_ksob_rs_ag_dst_cache_on(), "rs_ag_dst_cache default");
    check(d.tx_stage == ks::roce_ksob_tx_stage_on(), "tx_stage default");
    check(d.tx_stage_max_bytes == ks::roce_ksob_tx_stage_max_bytes(), "tx_stage_max_bytes default");
    check(d.fused_reduce == ks::roce_ksob_fused_reduce_on(), "fused_reduce default");
    check(d.fused_reduce_max_bytes == ks::roce_ksob_fused_reduce_max_bytes(), "fused_reduce_max_bytes default");
    check(d.bf16_wire == ks::roce_ksob_ffn_ar_bf16_on(), "bf16_wire default");
    check(d.warm_icache == ks::roce_ksob_warm_icache_on(), "warm_icache default");
    check(d.small_ring128 == ks::roce_ksob_small_ring128_on(), "small_ring128 default");
    check(d.min_bytes == ks::roce_ksob_min_bytes(), "min_bytes default");
    check(d.single_link_bytes == ks::roce_ksob_single_link_bytes(), "single_link_bytes default");
    check(d.slot_bytes == ks::roce_ksob_slot_bytes(), "slot_bytes default");
    check(d.max_bytes == ks::roce_ksob_max_bytes(), "max_bytes default");
}

// Every field follows its switch through the reader.
void check_reader_follows_switches() {
    clear_switches();
    check(!ks::roce_ksob_settings_from_env().on, "reader: master switch unset is off");
    ::setenv("BANZ_DSV41_ROCE_KSOB", "1", 1);
    check(ks::roce_ksob_settings_from_env().on, "reader: master switch 1 is on");
    ::setenv("BANZ_DSV41_ROCE_KSOB_TX_SYNC", "0", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_ASYNC", "1", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT", "0", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT_MAX_BYTES", "12345", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_RS_AG", "0", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_RS_AG_MIN_BYTES", "1048576", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_RS_AG_DST_CACHE", "0", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_TX_STAGE", "0", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_TX_STAGE_MAX_BYTES", "4096", 1);
    ::setenv("BANZ_DSV41_ROCE_FUSED_REDUCE", "0", 1);
    ::setenv("BANZ_DSV41_ROCE_FUSED_REDUCE_MAX_BYTES", "8192", 1);
    ::setenv("BANZ_DSV41_KSOB_FFN_AR_BF16", "0", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_WARM_ICACHE", "0", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SMALL_RING128", "1", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_MIN_BYTES", "8192", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SINGLE_LINK_BYTES", "32768", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SLOT_MIB", "5", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_MAX_BYTES", "999999", 1);
    check(ks::ksob_slot_line(ks::kKsobDefaultSlotBytes).empty(), "today's slot says nothing");
    check(ks::ksob_slot_line(ks::roce_ksob_slot_bytes()) == "[INFO] ksob slot: 5 MiB a peer, a sum of up to 20 MiB goes as one piece",
          "a slot of its own says how much one piece carries");
    const KsobSettings s = ks::roce_ksob_settings_from_env();
    check(s.on && !s.tx_sync && s.async_submit && !s.no_host_wait, "reader: on, tx_sync, async, no_host_wait");
    check(s.no_host_wait_max_bytes == 12345u, "reader: no_host_wait_max_bytes");
    check(!s.rs_ag && s.rs_ag_min_bytes == 1048576u && !s.rs_ag_dst_cache, "reader: rs_ag fields");
    check(!s.tx_stage && s.tx_stage_max_bytes == 4096u, "reader: tx_stage fields");
    check(!s.fused_reduce && s.fused_reduce_max_bytes == 8192u, "reader: fused_reduce fields");
    check(!s.bf16_wire && !s.warm_icache && s.small_ring128, "reader: bf16_wire, warm_icache, small_ring128");
    check(s.min_bytes == 8192u && s.single_link_bytes == 32768u, "reader: min_bytes, single_link_bytes");
    check(s.slot_bytes == 5u * 1024u * 1024u && s.max_bytes == 999999u, "reader: slot_bytes, max_bytes");
    clear_switches();
}

// Two slot sizes taking turns in one start (BANZ_CORE_AB): the start makes room for the larger, a side's own size says
// how a sum is cut.
void check_slot_turns() {
    clear_switches();
    const size_t mib = 1024u * 1024u, slot = 5u * mib;
    check(ks::sum_slot_bytes(slot) == slot && ks::sum_slot_bytes(0u) == 0u, "no turns: the slot as it is");
    std::string why;
    check(!ks::g_slot_mib.open("3", "65", why) && !ks::g_slot_mib.open("0", "5", why), "1 to 64 MiB only");
    check(ks::g_slot_mib.open("3", "5", why), "the slot size may take turns");
    check(ks::roce_ksob_slot_bytes() == slot, "room for the larger of the two");
    check(ks::sum_slot_bytes(slot) == 3u * mib, "side a cuts for 3 MiB");
    ks::g_slot_mib.turn(1u);
    check(ks::sum_slot_bytes(slot) == slot, "side b for 5 MiB");
    check(ks::sum_slot_bytes(mib) == mib, "never more than there is room for");
    banz::core::ExchangeRequest req{};
    req.numel = size_t(2048u) * 5120u, req.elem_bytes = 2u;
    req.wire.links_per_peer = 3u, req.wire.scatter_gather_min_bytes = 262144u;
    for (const auto& [side, pieces] : {std::pair{0u, 2u}, std::pair{1u, 1u}}) {
        ks::g_slot_mib.turn(side);
        req.wire.slot_bytes = ks::sum_slot_bytes(slot);
        banz::core::ExchangeChunking how{};
        check(banz::core::exchange_call_chunking(4u, req, req.wire.slot_bytes, how) &&
                  (req.numel + how.chunk_elems - 1u) / how.chunk_elems == pieces,
              "a 2,048 row sum on side " + std::to_string(side) + ": " + std::to_string(pieces) + " pieces");
    }
    ks::g_slot_mib.close();
    check(ks::roce_ksob_slot_bytes() == ks::kKsobDefaultSlotBytes, "closed: the switch's own value");
}

// init refuses a block that is off or has no room, before it touches the card, and says why.
void check_init_refusals() {
    clear_switches();
    ::ge::DirectScalCard card;
    banz::RoceOrShmCollective roce;
    ks::Dsv41KsobAllReduce ar;
    std::string err;
    KsobSettings off{};
    check(!ar.init(card, roce, "", 0u, 4u, off, &err), "init refuses an off block");
    check(err.find("off") != std::string::npos, "off refusal names the reason: " + err);
    check(!ar.ready(), "not ready after an off refusal");
    KsobSettings tight{};
    tight.on        = true;
    tight.min_bytes = 1u << 20;
    tight.max_bytes = 4096u;
    tight.slot_bytes = 4096u;
    err.clear();
    check(!ar.init(card, roce, "", 0u, 4u, tight, &err), "init refuses min above max");
    check(err.find("min_bytes") != std::string::npos, "room refusal names min_bytes: " + err);
    KsobSettings on{};
    on.on = true;
    err.clear();
    check(!ar.init(card, roce, "", 0u, 2u, on, &err), "init refuses two cards");
    check(err.find("world") != std::string::npos, "world refusal names the world: " + err);
    on.two_cards = true;
    err.clear();
    check(!ar.init(card, roce, "", 0u, 3u, on, &err), "init refuses three cards");
    check(err.find("world") != std::string::npos, "three cards refusal names the world: " + err);
}

// The core switch of the second model's sums: off unless exactly "1".
void check_sums_switch() {
    ::unsetenv("BANZ_CORE_KSOB_SUMS");
    check(!banz::core::ksob_sums_on(), "sums switch off when unset");
    for (const char* v : {"0", "", "2", "on", "true"}) {
        ::setenv("BANZ_CORE_KSOB_SUMS", v, 1);
        check(!banz::core::ksob_sums_on(), std::string("sums switch off for '") + v + "'");
    }
    ::setenv("BANZ_CORE_KSOB_SUMS", "1", 1);
    check(banz::core::ksob_sums_on(), "sums switch on for 1");
    ::unsetenv("BANZ_CORE_KSOB_SUMS");
}

// A BF16 sum over four cards goes in pieces of four receive slots; one that fills them exactly is still one piece.
uint64_t pieces_of(uint64_t numel, uint64_t slot_mib) {
    banz::core::ExchangeRequest req{};
    req.numel                         = numel;
    req.wire.slot_bytes               = slot_mib << 20u;
    req.wire.links_per_peer           = 3u;
    req.wire.scatter_gather_min_bytes = 262144u;
    banz::core::ExchangeChunking how{};
    if (!banz::core::exchange_call_chunking(4u, req, req.wire.slot_bytes, how) || !how.scatter_gather) return 0u;
    return (numel + how.chunk_elems - 1u) / how.chunk_elems;
}

void check_pieces_of_a_slot() {
    constexpr uint64_t kPromptSum = 2048u * 5120u;  // 20 MiB
    check(pieces_of(kPromptSum, 3u) == 2u, "a 3 MiB slot splits a 20 MiB sum");
    check(pieces_of(kPromptSum, 5u) == 1u, "a 5 MiB slot carries it whole");
    check(pieces_of(kPromptSum + 5120u, 5u) == 2u, "one row more splits again");
}

void check_tp4_settings() {
    clear_switches();
    ::setenv("BANZ_DSV41_ROCE_KSOB", "1", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SLOT_MIB", "5", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SMALL_RING128", "1", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_RS_AG", "1", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_RS_AG_MIN_BYTES", "262144", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN", "2", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_MIN_ROWS", "24", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_SINGLE_LINK_BYTES", "32768", 1);
    ::setenv("BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES", "65536", 1);
    ::setenv("BANZ_DSV41_ROCE_FUSED_REDUCE", "1", 1);
    ::setenv("BANZ_DSV41_ROCE_FUSED_REDUCE_MAX_BYTES", "262144", 1);
    ::setenv("BANZ_DSV41_ROCE_KSOB_TX_STAGE", "0", 1);
    const auto a = ks::roce_ksob_settings_from_env();
    check(!a.tx_stage && a.tx_stage_max_bytes == 524288u, "explicit off overrides ON default");
    check(a.tx_sync && a.bf16_wire && a.small_ring128 && a.slot_bytes == (5u << 20), "TP4 transport defaults");
    check(a.single_link_bytes == 65536u, "core three-link threshold wins over legacy setting");
    check(a.rs_ag && a.rs_ag_min_bytes == 262144u && a.fused_reduce && a.fused_reduce_max_bytes == 262144u,
          "first shell default for fused reduce matches RS+AG threshold");
    const auto mode = ks::roce_ksob_split_ffn_mode();
    const auto rows = ks::roce_ksob_split_ffn_min_rows();
    check(!ks::roce_ksob_split_ffn_for(mode, rows, 16, false, 4) &&
              ks::roce_ksob_split_ffn_for(mode, rows, 24, false, 4), "split starts at 24 without VMoE");
    ::setenv("BANZ_DSV41_ROCE_KSOB_TX_STAGE", "1", 1);
    ::setenv("BANZ_DSV41_ROCE_FUSED_REDUCE_MAX_BYTES", "524288", 1);
    const auto b = ks::roce_ksob_settings_from_env();
    check(b.tx_stage && b.tx_stage_max_bytes == 524288u && b.fused_reduce_max_bytes == 524288u,
          "explicit 512 KiB fused cap with staging");
    ::setenv("BANZ_DSV41_ROCE_KSOB_TX_STAGE_MAX_BYTES", "0", 1);
    check(ks::roce_ksob_settings_from_env().tx_stage_max_bytes == 0u, "zero stage cap survives parsing");
    clear_switches();
}

void check_split_replay() {
    namespace kd = banz::dsv41::ksob_detail;
    static_assert(kd::kCcbFlagTxStage == (1u << 5));
    kd::KsobCcbKey direct{};
    direct.flags = kd::kCcbFlagTxSync | kd::kCcbFlagSplit;
    auto staged = direct;
    staged.flags |= kd::kCcbFlagTxStage;
    check(!(staged == direct), "cache separates staged and direct waits");
    auto other = staged;
    other.ring_class = 1;
    check(!(staged == other), "same bank index in another ring has another address");
    other = staged;
    ++other.kernel_epoch;
    check(!(staged == other), "epoch invalidates a staged ECB");
    ks::KsobInflightToken kick{};
    kick.active = kick.is_tx_staged = true;
    kick.numel = kick.total_numel = 32768;
    kick.bytes = 65536;
    kick.active_links = 3;
    check(kick.matches_kick(kick), "unchanged staged kick");
    auto changed = kick;
    changed.effective_tx_sync = false;
    check(!changed.matches_kick(kick), "reject changed wait mode");
    changed = kick;
    changed.is_tx_staged = false;
    check(!changed.matches_kick(kick), "reject changed staging after kick");
    changed = kick;
    ++changed.numel;
    check(!changed.matches_kick(kick), "reject changed reduction extent with unchanged byte count");
    changed = kick;
    ++changed.bank_cycle;
    check(!changed.matches_kick(kick), "reject stale bank generation");
    changed = kick;
    ++changed.max_chunk_elems;
    check(!changed.matches_kick(kick), "reject changed tail stride");
    changed = kick;
    ++changed.total_numel;
    check(!changed.matches_kick(kick), "reject changed tail length");
    changed = kick;
    ++changed.peer_dst_vas[3];
    check(!changed.matches_kick(kick), "reject changed peer destination");
}

}  // namespace

int main() {
    check_sums_switch();
    check_defaults_match_readers();
    check_slot_turns();
    check_reader_follows_switches();
    check_tp4_settings();
    check_split_replay();
    check_init_refusals();
    check_pieces_of_a_slot();
    std::printf("test_core_exchange_ksob_settings: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
