// A recording card for host tests: ge::DirectScalCard opens on it as on a real one, every launch completes at once, and
// every submit is hashed: the command bytes of the stream and each page of host memory the card can read that changed
// since the submit before it (chain and matrix images, launch arguments, table payloads). No device is touched.
//
// The driver libraries are loaded by name with dlopen; the test program's own dlopen (below) answers with the program
// itself, which holds the entry points. Needs ENABLE_EXPORTS on the test target. Include it in one file only.
// Addresses are handed out in order from fixed bases, so two builds that ask for the same memory get the same bytes.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace recording_card {

constexpr uint64_t kFnvOffset = 0xCBF29CE484222325ULL;

// A hash of whole 8 byte words (pages and command packets are).
inline uint64_t mix(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (; bytes >= 8u; bytes -= 8u, p += 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p, 8u);
        h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29u;
    }
    for (; bytes > 0u; --bytes, ++p) h = (h ^ *p) * 0x100000001B3ULL;
    return h;
}
inline uint64_t mix(uint64_t h, std::string_view text) { return mix(h, text.data(), text.size()); }

struct Event {
    std::string what; // "submit <stream>", "wait <group>" or a note of the test
    uint64_t    hash = kFnvOffset;
};

struct Pool {
    std::string name;
    uint64_t    device = 0ULL;
    uint32_t    core   = 0u;
    bool        host   = false;
    uint64_t    used   = 0ULL;
    bool        full   = false;  // no buffer is given any more (Card::fill)
};

struct Buffer {
    Pool*    pool   = nullptr;
    uint64_t offset = 0ULL, bytes = 0ULL;
};

// A stream or completion group handle. The library also reads raw words of a group handle; they are zero here.
struct Named {
    alignas(8) uint8_t zero[256]{};
    std::string        name;
    Buffer*            ring = nullptr;
    uint32_t           pi   = 0u;
};

class Card {
public:
    static constexpr uint64_t kHostBytes = 1ULL << 30;
    static constexpr size_t   kPage      = 4096u;

    static Card& get() {
        static Card c;
        return c;
    }
    // A fresh card: the next open sees the same addresses again.
    void reset() {
        for (uint8_t** m : {&live_, &seen_}) {
            if (*m != nullptr) munmap(*m, kHostBytes);
            void* const got = mmap(nullptr, kHostBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (got == MAP_FAILED) throw std::runtime_error("recording card: no address range for host memory");
            *m = static_cast<uint8_t*>(got);
        }
        pools_ = {{"host_shared", 0x1001800000000000ULL, 0x40000000u, true, 0ULL, false},
                  {"hbm_shared", 0x1001000040000000ULL, 0x80000000u, false, 0ULL, false},
                  {"global_hbm", 0x1001000100000000ULL, 0u, false, 0ULL, false}};
        buffers_.clear();
        names_.clear();
        events_.clear();
        submits_ = 0u;
    }
    void note(std::string what, uint64_t hash = kFnvOffset) { events_.push_back({std::move(what), hash}); }
    std::vector<Event>& events() { return events_; }

    // From now on pool `name` has no room.
    void fill(std::string_view name) {
        for (Pool& p : pools_) p.full = p.full || p.name == name;
    }
    // Pool `name` has room again (a test's stand in for a holder that gave its buffers back).
    void make_room(std::string_view name) {
        for (Pool& p : pools_) p.full = p.full && p.name != name;
    }

    // What the entry points below call.
    int pool(const char* name, void** out) {
        for (Pool& p : pools_)
            if (p.name == name) *out = &p;
        return *out == nullptr ? 1 : 0;
    }
    int allocate(void* pool, uint64_t bytes, void** out) {
        auto* const p = static_cast<Pool*>(pool);
        if (p->full) return 1;
        if (p->host && p->used + bytes > kHostBytes) return 1;
        buffers_.push_back({p, p->used, bytes});
        p->used += (bytes + kPage - 1u) & ~uint64_t(kPage - 1u);
        *out = &buffers_.back();
        return 0;
    }
    uint8_t* host(const Buffer& b) const { return b.pool->host ? live_ + b.offset : nullptr; }
    Named*   named(const char* name) {
        Named& n = names_[name];
        n.name   = name;
        return &n;
    }
    uint64_t completed() const { return submits_ == 0u ? 0ULL : 1ULL << 40; }
    void     submit(Named& s, uint32_t pi) {
        uint64_t h = kFnvOffset;
        for (uint32_t at = s.pi; at != pi; at += 8u) h = mix(h, host(*s.ring) + at % s.ring->bytes, 8u);
        s.pi = pi;
        note("submit " + s.name, changed_pages(h));
        ++submits_;
    }

private:
    uint64_t changed_pages(uint64_t h) {
        for (uint64_t at = 0ULL; at < pools_[0].used; at += kPage) {
            if (std::memcmp(live_ + at, seen_ + at, kPage) == 0) continue;
            std::memcpy(seen_ + at, live_ + at, kPage);
            h = mix(mix(h, &at, 8u), live_ + at, kPage);
        }
        return h;
    }

    uint8_t *                    live_ = nullptr, *seen_ = nullptr;
    std::vector<Pool>            pools_;
    std::deque<Buffer>           buffers_;
    std::map<std::string, Named> names_;
    std::vector<Event>           events_;
    uint64_t                     submits_ = 0ULL;
};

// The library's structs as it declares them privately (engine/src/hw_direct_scal.cpp), up to the last field set here.
struct BufferInfo { void* pool; uint32_t core_address; void* host_address; uint64_t device_address; };
struct StreamInfo {
    const char* name; void* scheduler; unsigned index, type, current_pi; void* core_buffer;
    unsigned submission_alignment, command_alignment, priority; bool direct; uint64_t fence;
};
struct GroupInfo {
    void* scheduler; unsigned index_in_scheduler, sm; uint64_t sm_base; unsigned sos_base, sos_num, long_so_sm;
    uint64_t long_so_sm_base; unsigned long_so_index; uint64_t current_value;
};
struct ClusterInfo { const char* name; void* engines[69]; unsigned engines_count, completions; };
struct SoPoolInfo { void* scal; unsigned sm_index; uint64_t sm_base; const char* name; unsigned size, base_index, dcore; };
struct PoolInfo {
    void* scal; const char* name; uint32_t index, pad0; uint64_t device_base; void* host_base; uint32_t core_base, pad1;
    uint64_t total, free;
};
struct HwInfo { uint64_t sram_base, dram_base, dram_bytes; uint32_t sram_bytes; };

inline bool is_driver(const char* path) {
    return path != nullptr && (std::strstr(path, "libscal") != nullptr || std::strstr(path, "libhl-thunk") != nullptr ||
                               std::strstr(path, "libhlml") != nullptr);
}

} // namespace recording_card

extern "C" {

void* dlopen(const char* path, int flags) noexcept {
    using Open              = void* (*)(const char*, int);
    static const auto  next = reinterpret_cast<Open>(dlsym(RTLD_NEXT, "dlopen"));
    return next(recording_card::is_driver(path) ? nullptr : path, flags);
}

int hlthunk_open(int, const char*) { return ::open("/dev/null", O_RDWR | O_CLOEXEC); }
int hlthunk_open_by_module_id(uint32_t) { return ::open("/dev/null", O_RDWR | O_CLOEXEC); }
int hlthunk_close(int fd) { return ::close(fd); }
int hlthunk_get_hw_ip_info(int, recording_card::HwInfo* i) {
    i->sram_base  = 0x1000300000000000ULL;
    i->sram_bytes = 48u << 20;
    return 0;
}
uint64_t hlthunk_device_memory_alloc(int, uint64_t, uint64_t, bool, bool) { return 0ULL; } // the pools hand memory out
int      hlthunk_device_memory_free(int, uint64_t) { return 0; }
uint64_t hlthunk_device_memory_map(int, uint64_t, uint64_t) { return 0ULL; }
uint64_t hlthunk_host_memory_map(int, void*, uint64_t, uint64_t) { return 0ULL; }
uint64_t hlthunk_host_memory_map_flags(int, void*, uint64_t, uint64_t, uint32_t) { return 0ULL; }
int      hlthunk_memory_unmap(int, uint64_t) { return 0; }
// The engine idle query at card open (struct hlthunk_engines_idle_info, 40 bytes): the recording card is always idle.
int hlthunk_get_busy_engines_mask(int, void* out) {
    if (out == nullptr) return -EINVAL;
    std::memset(out, 0, 40u);
    *static_cast<uint32_t*>(out) = 1u;
    return 0;
}

int scal_init(int, const char*, void** out, void*) {
    *out = &recording_card::Card::get();
    return 0;
}
void     scal_destroy(void*) {}
uint32_t scal_get_sram_size(void*) { return 48u << 20; }
int      scal_get_pool_handle_by_name(void*, const char* name, void** out) { return recording_card::Card::get().pool(name, out); }
int      scal_pool_get_info(void* pool, recording_card::PoolInfo* i) {
    const auto* const p = static_cast<recording_card::Pool*>(pool);
    *i                  = {};
    i->total            = recording_card::Card::kHostBytes;
    i->free             = p->full ? 0ULL : i->total - std::min(i->total, p->used);
    return 0;
}
int scal_allocate_buffer(void* pool, uint64_t bytes, void** out) { return recording_card::Card::get().allocate(pool, bytes, out); }
int scal_free_buffer(void*) { return 0; }
int scal_buffer_get_info(void* buffer, recording_card::BufferInfo* i) {
    const auto& b = *static_cast<recording_card::Buffer*>(buffer);
    *i = {b.pool, b.pool->core + uint32_t(b.offset), recording_card::Card::get().host(b), b.pool->device + b.offset};
    return 0;
}
int scal_get_stream_handle_by_name(void*, const char* name, void** out) {
    *out = recording_card::Card::get().named(name);
    return 0;
}
int scal_stream_set_commands_buffer(void* stream, void* buffer) {
    static_cast<recording_card::Named*>(stream)->ring = static_cast<recording_card::Buffer*>(buffer);
    return 0;
}
int scal_stream_set_priority(void*, unsigned) { return 0; }
int scal_stream_get_info(void*, recording_card::StreamInfo* i) {
    *i                      = {};
    i->submission_alignment = i->command_alignment = 256u;
    return 0;
}
int scal_stream_submit(void* stream, unsigned pi, unsigned) {
    recording_card::Card::get().submit(*static_cast<recording_card::Named*>(stream), pi);
    return 0;
}
int scal_get_completion_group_handle_by_name(void*, const char* name, void** out) {
    *out = recording_card::Card::get().named(name);
    return 0;
}
int scal_completion_group_get_infoV3(void* group, recording_card::GroupInfo* i) {
    auto& card       = recording_card::Card::get();
    i->long_so_sm    = 1u; // unlike the handle's zero words: the library then reads the count here, not in the handle
    i->current_value = card.completed();
    if (i->current_value != 0ULL) card.note("wait " + static_cast<recording_card::Named*>(group)->name);
    return 0;
}
int scal_completion_group_wait(void*, uint64_t, uint64_t) { return 0; }
int scal_get_host_fence_counter_handle_by_name(void*, const char*, void**) { return 1; }
int scal_host_fence_counter_get_info(void*, void*) { return 1; }
int scal_get_sm_info(void*, unsigned, void*) { return 1; }
int scal_get_so_pool_handle_by_name(void*, const char* name, void** out) {
    *out = recording_card::Card::get().named(name);
    return 0;
}
int scal_so_pool_get_info(void*, recording_card::SoPoolInfo* i) {
    *i = {nullptr, 0u, 0x1000007FFC100000ULL, "", 512u, 1024u, 0u};
    return 0;
}
int scal_get_so_monitor_handle_by_name(void*, const char* name, void** out) {
    *out = recording_card::Card::get().named(name);
    return 0;
}
int scal_get_cluster_handle_by_name(void*, const char* name, void** out) {
    *out = recording_card::Card::get().named(name);
    return 0;
}
int scal_cluster_get_info(void* cluster, recording_card::ClusterInfo* i) {
    *i                = {};
    const auto& name  = static_cast<recording_card::Named*>(cluster)->name;
    i->completions    = name == "compute_tpc" ? 24u : name == "mme" ? 2u : name == "compute_edma" ? 5u : 2u;
    i->engines_count  = i->completions;
    return 0;
}
int scal_bg_workV2(void*, void*, char*, int) { return 0; }

} // extern "C"

namespace recording_card {

// Opens `card` on a fresh recording card; refuses when the driver libraries of this machine would answer instead.
inline void open(ge::DirectScalCard& card) {
    Card::get().reset();
    void* const own = dlopen("libscal.so", RTLD_LAZY);
    ge::ScalApiTable api;
    std::string      err;
    const bool       mine = ge::load_scal_api(api, &err) && api.scal_init == reinterpret_cast<void*>(&scal_init);
    ge::unload_scal_api(api);
    if (own == nullptr || !mine) throw std::runtime_error("recording card: the real driver library answered, not opened " + err);
    setenv("BANZ_ALLOWED_MODULES", "5", 1);
    if (!card.open(5u, &err)) throw std::runtime_error("recording card: " + err);
    Card::get().events().clear();
}

} // namespace recording_card
