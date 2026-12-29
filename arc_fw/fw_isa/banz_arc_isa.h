/* SPDX-License-Identifier: Apache-2.0
 * Unified 6-opcode on-card ARC dispatch bytecode ABI (model-free).
 * Replaces per-version hand-coded handlers with one small, bounded,
 * fail-closed program executed on-card across dense and MoE steps.
 */
#ifndef BANZ_ARC_ISA_H
#define BANZ_ARC_ISA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BANZ_ARC_ISA_MAGIC 0x41524331u /* "ARC1" */
#define BANZ_ARC_ISA_ABI   1u

enum {
    BANZ_ARC_OP_EXEC_BLOCK     = 1u, /* push static QMAN command block */
    BANZ_ARC_OP_SKIP_IF_ZERO   = 2u, /* skip N insns if *(u32*)arg0 == 0 */
    BANZ_ARC_OP_WAVE_LOOP_2MME = 3u, /* even/odd 2-MME ping-pong wave loop */
    BANZ_ARC_OP_PATCH_DEV_ADDR = 4u, /* patch word from device table[idx] */
    BANZ_ARC_OP_SOB_SYNC       = 5u, /* wait (flags&1==0) or signal (flags&1==1) */
    BANZ_ARC_OP_ROCE_INCHAIN   = 6u  /* peer doorbells + recv SOB wait + reduce */
};

enum {
    BANZ_ARC_OK              = 0,
    BANZ_ARC_ERR_BAD_HEADER  = 1,
    BANZ_ARC_ERR_BAD_OPCODE  = 2,
    BANZ_ARC_ERR_BAD_TARGET  = 3,
    BANZ_ARC_ERR_TIMEOUT     = 4,
    BANZ_ARC_ERR_INSN_BUDGET = 5,
    BANZ_ARC_ERR_NULL        = 6
};

typedef struct BanzArcHeader {
    uint32_t magic;
    uint32_t abi;
    uint32_t insn_count;
    uint32_t max_steps;
} BanzArcHeader;

typedef struct BanzArcInsn {
    uint16_t op;
    uint16_t flags;
    uint32_t count;
    uint64_t addr;
    uint64_t aux;
    uint32_t param0;
    uint32_t param1;
} BanzArcInsn; /* 32 bytes fixed */

typedef struct BanzArcStats {
    uint32_t insns_executed;
    uint32_t qman_blocks_pushed;
    uint32_t empty_skipped;
    uint32_t mme_waves_dispatched;
    uint32_t dev_addrs_patched;
    uint32_t sob_waits;
    uint32_t sob_signals;
    uint32_t roce_collectives;
    uint32_t roce_doorbells;
    uint32_t host_chain_breaks;
    uint32_t est_dispatch_cycles;
} BanzArcStats;

typedef struct BanzArcOps {
    void     *ctx;
    int      (*push_qman)(void *ctx, uint64_t addr, uint32_t len, uint32_t engine_mask, uint32_t bank);
    uint32_t (*read_u32)(void *ctx, uint64_t addr);
    void     (*write_u32)(void *ctx, uint64_t addr, uint32_t val);
    int      (*sob_wait)(void *ctx, uint32_t sob_id, uint32_t target, uint32_t timeout_ticks);
    void     (*sob_signal)(void *ctx, uint32_t sob_id, uint32_t inc);
    int      (*roce_doorbell)(void *ctx, uint32_t peer_rank, uint64_t bytes);
} BanzArcOps;

int banz_arc_vm_run(
    const BanzArcHeader *hdr,
    const BanzArcInsn   *prog,
    const BanzArcOps    *ops,
    BanzArcStats        *stats
);

#ifdef __cplusplus
}
#endif

#endif /* BANZ_ARC_ISA_H */
