// The product build of the core KV slot pool (no BANZ_KV_POOL_TEST_FAULTS): the switches that plant the fuzz test's
// faults do not exist, the owner's floor cannot be lifted, and the rules hold. Linked against the product library.
#include "banz/core/kv_slot_pool.hpp"

#include <cstdio>
#include <string>

#if defined(BANZ_KV_POOL_TEST_FAULTS)
#error "the product test must build without BANZ_KV_POOL_TEST_FAULTS"
#endif

namespace {

template <class T>
concept HasSlotFault = requires(T t) { t.fault; };
template <class T>
concept HasFloorLift = requires(T t) { t.test_lift_floor; };
template <class T>
concept HasPoolFault = requires(T t) { t.planted_fault; };

static_assert(!HasSlotFault<banz::core::KvSlotPoolConfig>, "no planted fault in a product slot pool");
static_assert(!HasFloorLift<banz::core::KvSlotPoolConfig>, "no way around the owner's floor in a product build");
static_assert(!HasPoolFault<banz::kvpool::UnifiedKvPoolConfig>, "no planted fault in a product page pool");

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what);
    }
}

struct PlainCopier final : banz::core::FrameCopier {
    bool copy(int32_t, int32_t) override { return true; }
};

}  // namespace

int main() {
    using namespace banz::core;
    KvSlotPoolConfig c{};
    c.shape.page_tokens = 16u;
    c.shape.page_bytes  = 4096u;
    c.slots             = 2u;
    c.max_tokens        = 1024u;
    c.guaranteed_tokens = 2048u;
    c.ring_room         = 48u;
    KvSlotPool  p;
    PlainCopier copier;
    AdmitTicket t0u = p.ticket(0u);
    std::string err;
    check(p.init(c, &err), "init");
    check(p.admit(t0u, 400u, copier).ok() && p.prepare_feed(0u, 300u).ok() && p.note_fed(0u, 300u, 300u), "feed 300");
    check(p.cut(0u, 280u).ok && p.admit(t0u, 400u, copier).ok(), "cut 280 and admit the next turn");
    check(p.prepare_feed(0u, 10u).ok() && p.note_fed(0u, 290u, 290u), "reply to 290");
    check(!p.cut(0u, 245u).ok, "deeper cut past the high mark refused");
    check(p.audit(&err), "audit");
    KvSlotPoolConfig four = c;
    four.layout           = {LayoutKind::kExpert, 4u};
    KvSlotPool small;
    check(!small.init(four, &err), "EP4 below the owner's floor refused");
    std::printf("test_core_kv_slot_product: %d failures\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
