#pragma once
// The core KV pool copy beside a model's core switch (BANZ_CORE_SCHED, any model): a PoolRoom
// (banz/core/sched_pool_room.hpp) the switch's core scheduler asks for admit, keep and give back beside its own
// count. It counts differences, it never decides. Each switch holds one, declared before its Replayer so it outlives
// the asks, and forwards attach_pool, pool_stats and the report tail, so every model's switch has the same calls.
#include "banz/core/sched_pool_room.hpp"
#include "banz/core/sched_trace.hpp"

#include <cstdio>
#include <memory>
#include <string>

namespace banz::core::sched {

class PoolCopy {
public:
    // False with `err` when the pool refuses `spec` (below the owner's floor of its layout, a page size the scheduler
    // does not use): the switch runs on without a copy.
    bool attach(trace::Replayer& replay, const PoolRoomSpec& spec, std::string& err) {
        auto room = std::make_unique<PoolRoom>();
        if (!room->init(replay.scheduler().config(), spec, err)) return false;
        room_ = std::move(room);
        replay.set_page_room(room_.get());
        return true;
    }

    const RoomStats* stats() const noexcept { return room_ ? &room_->stats() : nullptr; }
    // "; pool: <counts>" for a switch report, empty without a copy.
    std::string report_tail() const { return room_ ? "; pool: " + report(room_->stats()) : std::string(); }

private:
    std::unique_ptr<PoolRoom> room_;
};

// A model's start: the copy for switch `k` (any switch with attach_pool) and its one start line, the tokens asked or
// off with the reason. False with `err` when the pool refuses `spec`; the switch runs on either way.
template <class Switch>
bool attach_and_say(Switch& k, const PoolRoomSpec& spec, std::string& err) {
    err.clear();
    const bool        ok   = k.attach_pool(spec, err);
    const std::string line = ok ? "asked beside the core scheduler, " + std::to_string(spec.pool_tokens) + " tokens"
                                : "off, " + err;
    std::fprintf(stderr, "[CORE_SCHED] pool copy: %s\n", line.c_str());
    return ok;
}

}  // namespace banz::core::sched
