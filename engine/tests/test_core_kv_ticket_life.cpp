// Review of 4034afe, REQUIRED: an AdmitTicket dropped after its KvSlotPool must not touch the freed pool. Built with
// the pool's source under the address sanitizer (cmake/core_kv_page_pool.cmake), which stops on any such access.
#include "banz/core/kv_slot_pool.hpp"

#include <cstdio>
#include <memory>
#include <string>

namespace {

using namespace banz::core;

struct PlainCopier final : FrameCopier {
    bool copy(int32_t, int32_t) override { return true; }
};

KvSlotPoolConfig small() {
    KvSlotPoolConfig c{};
    c.shape.page_tokens = 16u;
    c.shape.page_bytes  = 4096u;
    c.slots             = 4u;
    c.max_tokens        = 512u;
    c.guaranteed_tokens = 512u;
    c.ring_room         = 48u;
    return c;
}

}  // namespace

int main() {
    PlainCopier copier;
    std::string err;
    AdmitTicket waiting, admitted, fresh;
    {
        auto pool = std::make_unique<KvSlotPool>();
        if (!pool->init(small(), &err)) return 1;
        admitted          = pool->ticket(0u);
        fresh             = pool->ticket(2u);
        waiting           = pool->ticket(1u);
        const bool first  = pool->admit(admitted, 384u, copier).ok();
        const bool second = pool->admit(waiting, 256u, copier).status == FeedStatus::kWait;
        if (!first || !second) return 1;
    }
    waiting  = AdmitTicket{};  // the pool is gone: dropping its tickets must not reach it
    admitted = AdmitTicket{};
    AdmitTicket moved = std::move(fresh);
    std::printf("test_core_kv_ticket_life: 0 failures\n");
    return 0;
}
