// Core: the C records and call types of the card library (scal.h 1.24.2) that the streams, the exchange and the step
// chains read, once for every model, and the completion group probe that finds a group's host counter. The records are
// the library's memory layout: never add, drop or reorder a field. Header only, nothing is linked.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace banz::core::scal_abi {

struct ScalMemPoolInfoAbi {
    void*       scal;
    const char* name;
    unsigned    idx;
    uint64_t    device_base_address;
    void*       host_base_address;
    uint32_t    core_base_address;
    uint64_t    totalSize;
    uint64_t    freeSize;
};

struct ScalStreamInfoAbi {
    const char* name;
    void*       scheduler_handle;
    unsigned    index;
    unsigned    type;
    unsigned    current_pi;
    void*       control_core_buffer;
    unsigned    submission_alignment;
    unsigned    command_alignment;
    unsigned    priority;
    bool        isDirectMode;
    uint64_t    fenceCounterAddress;
};

struct ScalSoPoolInfoAbi {
    void*       scal;
    unsigned    smIndex;
    uint64_t    smBaseAddr;
    const char* name;
    unsigned    size;
    unsigned    baseIdx;
    unsigned    dcoreIndex;
};

struct ScalControlCoreInfoV2Abi {
    void*       scal;
    const char* name;
    unsigned    idx;
    uint64_t    dccm_message_queue_address;
    unsigned    hdCore;
};

struct ScalBufferInfoAbi {
    void*    pool;
    uint32_t core_address;
    void*    host_address;
    uint64_t device_address;
};

struct ScalCgInfoV3Abi {
    void*    scheduler_handle;
    unsigned index_in_scheduler;
    unsigned sm;
    uint64_t sm_base_addr;
    unsigned sos_base;
    unsigned sos_num;
    unsigned long_so_sm;
    uint64_t long_so_sm_base_addr;
    unsigned long_so_index;
    uint64_t current_value;
    uint64_t tdr_value;
    bool     tdr_enabled;
    unsigned tdr_sos;
    uint64_t timeoutUs;
    bool     timeoutDisabled;
    bool     force_order;
    unsigned force_order_inc_value;
    unsigned num_slave_schedulers;
    void*    slave_schedulers[5];
    unsigned index_in_slave_schedulers[5];
    bool     isDirectMode;
};
static_assert(sizeof(ScalCgInfoV3Abi) == 0xA8, "ScalCgInfoV3Abi size mismatch with libscal.so 1.24.2");

struct ScalHostFenceCounterInfoAbi {
    const char*              name;
    unsigned                 sm;
    unsigned                 cq_index;
    unsigned                 so_index;
    unsigned                 master_monitor_index;
    const volatile uint64_t* ctr;
    const uint64_t*          request_counter;
    bool                     isr_enabled;
    uint64_t                 abi_tail_guard[8];
};

using ScalBufInfoAbi  = ScalBufferInfoAbi;
using ScalStrmInfoAbi = ScalStreamInfoAbi;

using FnScalGetByName = int (*)(void*, const char*, void**);
using FnScalPoolInfo  = int (*)(void*, ScalMemPoolInfoAbi*);
using FnScalAllocBuf  = int (*)(void*, uint64_t, void**);
using FnScalFreeBuf   = int (*)(void*);
using FnScalBufInfo   = int (*)(void*, ScalBufInfoAbi*);
using FnScalSetCcb    = int (*)(void*, void*);
using FnScalSetPrio   = int (*)(void*, unsigned);
using FnScalStrmInfo  = int (*)(void*, ScalStrmInfoAbi*);
using FnScalSubmit    = int (*)(void*, unsigned, unsigned);
using FnScalCgInfoV3  = int (*)(void*, ScalCgInfoV3Abi*);
using FnScalCgWait    = int (*)(const void*, uint64_t, uint64_t);

// The host counter of a completion group, read from the library's own object: taken only when seven fields of the object
// agree with the group's info and the counter holds the group's current value; else nullptr (the caller asks the library).
inline const volatile uint64_t* probe_scal_cg_counter_ptr(void* cg_handle,
                                                          const ScalCgInfoV3Abi& cg_info) noexcept {
    if (!cg_handle || cg_info.isDirectMode) return nullptr;
    const auto* base = reinterpret_cast<const uint8_t*>(cg_handle);
    auto rd_u32 = [&](size_t off) noexcept -> uint32_t {
        uint32_t v = 0u;
        std::memcpy(&v, base + off, sizeof(v));
        return v;
    };
    auto rd_u8 = [&](size_t off) noexcept -> uint8_t {
        return base[off];
    };
    auto rd_u64 = [&](size_t off) noexcept -> uint64_t {
        uint64_t v = 0ULL;
        std::memcpy(&v, base + off, sizeof(v));
        return v;
    };
    if (rd_u32(0x3cu) != cg_info.long_so_sm) return nullptr;
    if (rd_u32(0x40u) != cg_info.long_so_index) return nullptr;
    if ((rd_u8(0x50u) != 0u) != cg_info.tdr_enabled) return nullptr;
    if (cg_info.tdr_enabled && rd_u32(0x54u) != cg_info.tdr_sos) return nullptr;
    if (rd_u32(0xe0u) != cg_info.index_in_scheduler) return nullptr;
    if ((rd_u8(0xf0u) != 0u) != cg_info.force_order) return nullptr;
    if (rd_u32(0xf4u) != cg_info.force_order_inc_value) return nullptr;

    const uint64_t ptr_raw = rd_u64(0x48u);
    if (ptr_raw < 0x10000ULL || ptr_raw >= 0x0000800000000000ULL || (ptr_raw & 7ULL) != 0ULL) {
        return nullptr;
    }
    const auto* cand = reinterpret_cast<const volatile uint64_t*>(static_cast<uintptr_t>(ptr_raw));
    const uint64_t observed = __atomic_load_n(cand, __ATOMIC_ACQUIRE);
    if (observed == 0xFFFFFFFFFFFFFFFFULL || observed != cg_info.current_value) {
        return nullptr;
    }
    return cand;
}

}  // namespace banz::core::scal_abi
