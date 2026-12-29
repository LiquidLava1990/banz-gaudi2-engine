// SPDX-License-Identifier: Apache-2.0
#pragma once
// What the expert loop reports about each layer's router picks, as an interface: an observer the model side may
// register (for example a count of routes per expert); with none registered the report costs one null test.

#include <cstddef>
#include <cstdint>

namespace banz::core::experts {

// rank, the plan's layer count, the layer, whether it is the step's first layer, the picks [rows][top_k].
using RouteObserverFn = void (*)(uint32_t rank, size_t plan_layers, int32_t layer, bool step_start,
                                 const int32_t* ids, uint32_t rows, uint32_t top_k);

inline RouteObserverFn& route_observer() noexcept {
    static RouteObserverFn fn = nullptr;
    return fn;
}

// Whether the registered observer reads the picks in this run; one that does not say so is taken to read them. While it
// does, the picks have to come to the host.
using RouteReadsFn = bool (*)();
inline RouteReadsFn& route_observer_reads() noexcept {
    static RouteReadsFn fn = nullptr;
    return fn;
}
inline bool routes_observed() {
    return route_observer() != nullptr && (route_observer_reads() == nullptr || route_observer_reads()());
}

// Registers `fn` (nullptr clears); returns true so a model header can do it in a namespace scope initializer.
inline bool register_route_observer(RouteObserverFn fn) noexcept {
    route_observer() = fn;
    return true;
}

inline void observe_routes(uint32_t rank, size_t plan_layers, int32_t layer, bool step_start, const int32_t* ids,
                           uint32_t rows, uint32_t top_k) {
    if (RouteObserverFn fn = route_observer()) fn(rank, plan_layers, layer, step_start, ids, rows, top_k);
}

}  // namespace banz::core::experts
