// Host test for the device timeline slot accounting and the trace sample list (trace builds only use them).
#include "banz/decode_trace.hpp"
#include "banz/device_timeline_slots.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
}
#define CHECK(cond) check((cond), #cond, __LINE__)

using banz::trace::SlotRange;
using banz::trace::TimelineSlots;

void test_slot_count_parse() {
    CHECK(TimelineSlots::slots_from_text(nullptr) == TimelineSlots::kDefaultSlots);
    CHECK(TimelineSlots::slots_from_text("") == TimelineSlots::kDefaultSlots);
    CHECK(TimelineSlots::slots_from_text("12k") == TimelineSlots::kDefaultSlots);
    CHECK(TimelineSlots::slots_from_text("100") == TimelineSlots::kMinSlots);
    CHECK(TimelineSlots::slots_from_text("262144") == 262144u);
    CHECK(TimelineSlots::slots_from_text("99999999999") == TimelineSlots::kMaxSlots);
}

// Persistent chains fill from slot 0 up, temp chains from the top down, and only inside a capture window.
void test_regions() {
    TimelineSlots s;
    s.configure(10000u);
    const SlotRange a = s.reserve(3000u, false);
    CHECK(a.valid() && a.first == 0u && !a.temp);
    CHECK(!s.reserve(100u, true).valid());  // no capture open: temp chains stay untraced
    CHECK(s.skipped_chains() == 0u);
    CHECK(s.capture_begin() == 3000u);      // the persistent slots to clear
    const SlotRange t = s.reserve(500u, true);
    CHECK(t.valid() && t.temp && t.first == 9500u);
    const SlotRange b = s.reserve(1000u, false);
    CHECK(b.valid() && b.first == 3000u);
    CHECK(s.temp_count() == 500u && s.persistent() == 4000u);
    s.capture_end();
    CHECK(s.temp_count() == 0u && s.temp_begin() == 10000u && !s.capturing());
}

// A chain that does not fit is skipped and counted; later chains that fit are still traced (the old timeline
// switched itself off for good at the first overflow).
void test_overflow_is_not_fatal() {
    TimelineSlots s;
    s.configure(8192u);
    CHECK(s.reserve(6000u, false).valid());
    CHECK(!s.reserve(4000u, false).valid());
    CHECK(s.skipped_chains() == 1u && s.skipped_ops() == 4000u);
    CHECK(s.reserve(2000u, false).valid());
    s.capture_begin();
    CHECK(!s.reserve(500u, true).valid());  // 192 slots left
    CHECK(s.skipped_in_capture() == 1u);
    CHECK(s.reserve(192u, true).valid());
    s.note_skipped(64u);
    CHECK(s.skipped_chains() == 3u && s.skipped_ops() == 4564u);
}

// Per-step temp chains never accumulate: every capture window starts with the whole temp region again.
void test_temp_chains_do_not_accumulate() {
    TimelineSlots s;
    s.configure(TimelineSlots::kDefaultSlots);
    CHECK(s.reserve(40000u, false).valid());
    for (int step = 0; step < 1000; ++step) {
        s.capture_begin();
        for (int chain = 0; chain < 40; ++chain) CHECK(s.reserve(500u, true).valid());
        s.capture_end();
    }
    CHECK(s.skipped_chains() == 0u);
}

// A failed compile gives its range back, newest first only.
void test_release() {
    TimelineSlots s;
    s.configure(8192u);
    const SlotRange a = s.reserve(100u, false);
    const SlotRange b = s.reserve(200u, false);
    CHECK(!s.release(a));
    CHECK(s.release(b) && s.persistent() == 100u);
    s.capture_begin();
    const SlotRange t1 = s.reserve(10u, true);
    const SlotRange t2 = s.reserve(20u, true);
    CHECK(!s.release(t1));
    CHECK(s.release(t2) && s.temp_count() == 10u);
    CHECK(!s.release(SlotRange{}));
}

void test_sample_calls() {
    const auto def = banz_trace::SampleCalls::parse(nullptr);
    CHECK(def.count == 2u && def.contains(5u) && def.contains(8u) && !def.contains(40u));
    CHECK(banz_trace::SampleCalls::parse("").count == 2u);
    const auto three = banz_trace::SampleCalls::parse("5,8,40");
    CHECK(three.count == 3u && three.contains(40u) && !three.contains(6u));
    const auto bad = banz_trace::SampleCalls::parse("x,0");
    CHECK(bad.count == 2u && bad.contains(5u));
    const auto many = banz_trace::SampleCalls::parse("1,2,3,4,5,6,7,8,9,10");
    CHECK(many.count == 8u && many.contains(8u) && !many.contains(9u));
}

// Every queue an op runs on goes into its row: a matrix job on both engines carries mask 0x3, not engine 0 alone.
void test_queue_mask_row() {
    using banz::trace::note_queue;
    using banz::trace::queue_bit;
    using banz::trace::tick_row_tail;
    CHECK(queue_bit(0u) == 1u && queue_bit(1u) == 2u && queue_bit(23u) == (1u << 23) && queue_bit(32u) == 0u);
    uint32_t mme = 0u;
    note_queue(mme, 0u);
    note_queue(mme, 1u);
    note_queue(mme, 1u);
    CHECK(mme == 0x3u);
    uint32_t tpc = 0u;
    for (unsigned t = 4u; t < 24u; ++t) note_queue(tpc, t);
    CHECK(tpc == 0x00FFFFF0u);
    CHECK(tick_row_tail("MME_6x5120x24", 0u, 100u, 300u, mme) == "MME_6x5120x24,0,100,300,0x3");
    CHECK(tick_row_tail("TPC_1000400000", 4u, 4294967200u, 96u, tpc) == "TPC_1000400000,4,4294967200,96,0xfffff0");
    CHECK(tick_row_tail(nullptr, 0u, 0u, 0u, 0u) == ",0,0,0,0x0");
}
} // namespace

int main() {
    test_slot_count_parse();
    test_regions();
    test_overflow_is_not_fatal();
    test_temp_chains_do_not_accumulate();
    test_release();
    test_sample_calls();
    test_queue_mask_row();
    if (failures == 0) std::printf("test_device_timeline_slots: all passed\n");
    return failures == 0 ? 0 : 1;
}
