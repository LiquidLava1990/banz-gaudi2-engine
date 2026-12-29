/* SPDX-License-Identifier: Apache-2.0
 * Bounded, fail-closed C VM for the unified 6-opcode ARC dispatch bytecode.
 * Zero dynamic allocation, zero model assumptions, host-simulatable callbacks.
 */
#include "banz_arc_isa.h"

#include <stddef.h>

static int exec_wave_loop(const BanzArcInsn *in, const BanzArcOps *ops, BanzArcStats *st) {
    uint32_t active = in->count;
    if (in->aux != 0u && ops->read_u32 != NULL) {
        active = ops->read_u32(ops->ctx, in->aux);
        if (active > in->count) {
            return BANZ_ARC_ERR_BAD_TARGET;
        }
    }
    if (active == 0u) {
        st->empty_skipped += 1u;
        return BANZ_ARC_OK;
    }
    uint64_t blk = in->addr; /* a running sum: the firmware build takes no mpy */
    for (uint32_t i = 0u; i < active; ++i, blk += in->param0) {
        const uint32_t bank = i & 1u;
        const int rc = ops->push_qman(ops->ctx, blk, in->param0, in->param1, bank);
        if (rc != 0) {
            return rc;
        }
        st->qman_blocks_pushed += 1u;
        st->mme_waves_dispatched += 1u;
        st->est_dispatch_cycles += 12u;
    }
    return BANZ_ARC_OK;
}

static int exec_roce_inchain(const BanzArcInsn *in, const BanzArcOps *ops, BanzArcStats *st) {
    const uint32_t ways = in->count;
    if (ways < 2u || ways > 16u || ops->roce_doorbell == NULL || ops->sob_wait == NULL) {
        return BANZ_ARC_ERR_BAD_TARGET;
    }
    for (uint32_t p = 1u; p < ways; ++p) {
        if (ops->roce_doorbell(ops->ctx, p, in->aux) != 0) {
            return BANZ_ARC_ERR_TIMEOUT;
        }
        st->roce_doorbells += 1u;
    }
    if (ops->sob_wait(ops->ctx, in->param0, in->param1, in->flags ? in->flags : 1000u) != 0) {
        return BANZ_ARC_ERR_TIMEOUT;
    }
    st->sob_waits += 1u;
    if (in->addr != 0u) {
        const int rc = ops->push_qman(ops->ctx, in->addr, 64u, 0x1u, 0u);
        if (rc != 0) {
            return rc;
        }
        st->qman_blocks_pushed += 1u;
    }
    st->roce_collectives += 1u;
    st->est_dispatch_cycles += 28u + (ways - 1u) * 4u;
    return BANZ_ARC_OK;
}

static int exec_one_insn(
    const BanzArcHeader *hdr,
    const BanzArcInsn   *in,
    const BanzArcOps    *ops,
    BanzArcStats        *st,
    uint32_t            *pc
) {
    switch (in->op) {
        case BANZ_ARC_OP_EXEC_BLOCK: {
            const int rc = ops->push_qman(ops->ctx, in->addr, in->count, in->param0, in->flags);
            if (rc != 0) return rc;
            st->qman_blocks_pushed += 1u;
            st->est_dispatch_cycles += 10u;
            return BANZ_ARC_OK;
        }
        case BANZ_ARC_OP_SKIP_IF_ZERO: {
            const uint32_t target = *pc + 1u + in->count;
            if (target > hdr->insn_count) return BANZ_ARC_ERR_BAD_TARGET;
            if (ops->read_u32(ops->ctx, in->addr) == 0u) {
                *pc += in->count;
                st->empty_skipped += in->count;
            }
            st->est_dispatch_cycles += 4u;
            return BANZ_ARC_OK;
        }
        case BANZ_ARC_OP_WAVE_LOOP_2MME:
            return exec_wave_loop(in, ops, st);
        case BANZ_ARC_OP_PATCH_DEV_ADDR: {
            const uint32_t val = ops->read_u32(ops->ctx, in->aux + (uint64_t)in->param0 * 4u);
            ops->write_u32(ops->ctx, in->addr, val);
            st->dev_addrs_patched += 1u;
            st->est_dispatch_cycles += 6u;
            return BANZ_ARC_OK;
        }
        case BANZ_ARC_OP_SOB_SYNC: {
            if ((in->flags & 1u) != 0u) {
                ops->sob_signal(ops->ctx, in->param0, in->param1);
                st->sob_signals += 1u;
            } else {
                const uint32_t tmo = in->count ? in->count : 1000u;
                if (ops->sob_wait(ops->ctx, in->param0, in->param1, tmo) != 0) {
                    return BANZ_ARC_ERR_TIMEOUT;
                }
                st->sob_waits += 1u;
            }
            st->est_dispatch_cycles += 5u;
            return BANZ_ARC_OK;
        }
        case BANZ_ARC_OP_ROCE_INCHAIN:
            return exec_roce_inchain(in, ops, st);
        default:
            return BANZ_ARC_ERR_BAD_OPCODE;
    }
}

int banz_arc_vm_run(
    const BanzArcHeader *hdr,
    const BanzArcInsn   *prog,
    const BanzArcOps    *ops,
    BanzArcStats        *stats
) {
    if (hdr == NULL || prog == NULL || ops == NULL || stats == NULL || ops->push_qman == NULL ||
        ops->read_u32 == NULL || ops->write_u32 == NULL || ops->sob_wait == NULL || ops->sob_signal == NULL) {
        return BANZ_ARC_ERR_NULL;
    }
    *stats = (BanzArcStats){0}; /* the firmware links no libc: no memset */
    if (hdr->magic != BANZ_ARC_ISA_MAGIC || hdr->abi != BANZ_ARC_ISA_ABI || hdr->insn_count == 0u) {
        return BANZ_ARC_ERR_BAD_HEADER;
    }
    const uint32_t budget = hdr->max_steps ? hdr->max_steps : (hdr->insn_count * 2u);
    for (uint32_t pc = 0u; pc < hdr->insn_count; ++pc) {
        if (stats->insns_executed >= budget) {
            return BANZ_ARC_ERR_INSN_BUDGET;
        }
        stats->insns_executed += 1u;
        const int rc = exec_one_insn(hdr, &prog[pc], ops, stats, &pc);
        if (rc != BANZ_ARC_OK) {
            return rc;
        }
    }
    return BANZ_ARC_OK;
}
