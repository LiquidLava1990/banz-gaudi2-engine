// Names of the switches the core logits read takes (fast_logits.hpp, topk_team.hpp). The names belong to the runner
// that sets them and stay as they are: the runner defines logits_read_switches() once, inline, in a header it includes
// beside fast_logits.hpp. A file that reads logits without that definition fails to build (inline used, not defined).
#pragma once

namespace banz::core {

struct LogitsReadSwitches {
    const char* pipe;          // 1 (default) double-buffered async PDMA; 0 off
    const char* chunk_rows;    // 0 (default auto); 1..128 rows a pipelined chunk
    const char* team_threads;  // 1 (default) one thread; 2..8 threads scan the drafter's rows
};

inline const LogitsReadSwitches& logits_read_switches() noexcept;

}  // namespace banz::core
