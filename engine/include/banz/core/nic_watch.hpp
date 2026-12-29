// Core network watch: when a card job never reports its end ("CG timeout"), whether the network part of the sum between
// the cards stands behind. For every NIC endpoint of that sum the engine registers, once at setup, two places in server
// memory: the doorbell producer index the host or card rang (the port state's fifo_pi) and the hardware's consumer
// mirror (the driver's user FIFO ci, written by the NIC). text() reads both after a timeout, prints per card only the
// endpoints where they differ and ends with one reading from these numbers only: "network behind on card X port Y",
// "network done on this card", "network unread on card X port Y" or "no network endpoint watched on this card" (no
// endpoint was registered for it: one card, or a sum that does not use these doorbells). It states no cause.
//
// What "behind" can mean: the producer index is advanced when a sum chain is prepared, before the chain runs, so a stuck
// chain with prepared chains behind it shows doorbells not yet taken. The number says where the NIC stands, not why.
//
// Zero cost on a step: registration happens at setup and teardown, reading only after a timeout (the engine calls text()
// from its hang report, BANZ_HANG_REPORT=1; no switch of its own). No store, lock or allocation on the normal path. The
// reads touch server memory only (no card register, no card job), so they cannot stall the driver; each word is copied
// through a pipe, so a mirror that is no longer mapped reads as "unread" instead of a signal. Model free.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::nic_watch {

inline constexpr uint32_t kSlots = 128u;  // endpoints watched in one process (four cards of three peers: 36 with three links)

// One doorbell FIFO of the sum between cards. Both indices count modulo `entries` (a power of two).
struct Endpoint {
    uint32_t                 module   = 0u;  // card the port belongs to
    uint32_t                 port     = 0u;  // hardware NIC port
    uint32_t                 peer     = 0u;  // peer rank the endpoint sends to
    uint32_t                 link     = 0u;
    uint32_t                 entries  = 0u;
    const volatile uint32_t* produced = nullptr;  // the producer index (host memory)
    const volatile uint32_t* consumed = nullptr;  // the hardware consumer mirror (host memory)
};

// Setup: keeps `endpoints` for `owner` (any unique address) until remove(owner). Returns how many fit (kSlots in all).
uint32_t add(const void* owner, const std::vector<Endpoint>& endpoints);

// Teardown: forgets every endpoint of `owner`. Does nothing for an owner that was never added.
void remove(const void* owner) noexcept;

// After a timeout on `module`: "mod0 even; mod1 port5 peer2 link0 pi=100 ci=88 behind=12; ...; reading: network ...".
// Never throws on a bad read: an endpoint that cannot be read prints "unread".
std::string text(uint32_t module);

// Forgets every endpoint (tests only).
void reset_for_test() noexcept;

}  // namespace banz::core::nic_watch
