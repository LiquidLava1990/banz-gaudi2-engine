// Core last words: on a fatal signal (SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT) the dying thread prints what it was
// doing to stderr: the signal, the address and the code position, the thread, its last card launch and last op, and
// its stack with each frame's file and offset. Then the process dies by the same signal. The handler only uses
// write(2) and other plain system calls: no malloc, no stdio, no locks. Its stack walk runs the unwinder warmed at
// install, which finds frames through glibc's lock free _dl_find_object (glibc 2.35 or later, GCC 12 or later).
//
// Off unless BANZ_LAST_WORDS=1: libbanz_f1 arms it when it loads. Armed, the core limit drops to 0 (no core of many
// GB on the system disk, which apport honors) unless BANZ_KEEP_CORE=1. A signal that already has a handler keeps it.
// A thread that faults while another prints waits 5 s, then dies by its own signal. A stack overflow has no stack to
// run the handler on and dies silently, as before.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace banz::core::last_words {

struct Options {
    bool keep_core = false;  // leave the core limit as it is
};

// Arms the handlers and drops the core limit. Once per process; later calls return whether the first armed.
bool install(const Options& opts = {}) noexcept;

// install() when BANZ_LAST_WORDS=1 (BANZ_KEEP_CORE=1 sets keep_core); else nothing.
bool install_from_env() noexcept;

bool armed() noexcept;

// The calling thread's last card launch: its kind (static text), the chain or kernel address, its op count (chains
// for a batch) and the card module. One relaxed load when not armed.
void note_launch(const char* kind, uint64_t id, uint32_t ops, uint32_t module) noexcept;

// The calling thread's current op (copied, cut to 48 bytes) and its step. One relaxed load when not armed.
void note_op(std::string_view name, uint64_t step) noexcept;

}  // namespace banz::core::last_words
