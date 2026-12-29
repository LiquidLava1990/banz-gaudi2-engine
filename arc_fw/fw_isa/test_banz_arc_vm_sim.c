/* SPDX-License-Identifier: Apache-2.0
 * Host simulator proof for the unified 6-opcode ARC dispatch bytecode VM.
 * Tests all 6 opcodes, 40-layer TP4 MoE decode, TP8 collective, and 5 planted faults.
 */
#include "banz_arc_isa.h"

#include <stdio.h>
#include <string.h>

typedef struct SimState {
    uint32_t mem[512];
    uint32_t sob[64];
    uint32_t last_bank;
    uint32_t bank_flips;
    uint32_t force_sob_timeout;
} SimState;

static int sim_push(void *ctx, uint64_t addr, uint32_t len, uint32_t mask, uint32_t bank) {
    SimState *s = (SimState *)ctx;
    (void)addr;
    (void)len;
    (void)mask;
    if (s->last_bank != 0xFFFFFFFFu && bank != s->last_bank) {
        s->bank_flips += 1u;
    }
    s->last_bank = bank;
    return 0;
}

static uint32_t sim_rd(void *ctx, uint64_t addr) {
    SimState *s = (SimState *)ctx;
    return s->mem[(addr / 4u) & 511u];
}

static void sim_wr(void *ctx, uint64_t addr, uint32_t val) {
    SimState *s = (SimState *)ctx;
    s->mem[(addr / 4u) & 511u] = val;
}

static int sim_sob_wait(void *ctx, uint32_t sob_id, uint32_t target, uint32_t tmo) {
    SimState *s = (SimState *)ctx;
    (void)tmo;
    if (s->force_sob_timeout) return -1;
    return (s->sob[sob_id & 63u] >= target) ? 0 : -1;
}

static void sim_sob_sig(void *ctx, uint32_t sob_id, uint32_t inc) {
    SimState *s = (SimState *)ctx;
    s->sob[sob_id & 63u] += inc;
}

static int sim_roce(void *ctx, uint32_t peer, uint64_t bytes) {
    (void)ctx;
    (void)peer;
    (void)bytes;
    return 0;
}

static int check(int cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    return 0;
}

static int test_40layer_program(uint32_t ways, const char *label) {
    SimState sim;
    memset(&sim, 0, sizeof(sim));
    sim.last_bank = 0xFFFFFFFFu;
    sim.mem[10] = 0x12345678u; /* table[0] device addr */
    sim.mem[20] = 0u;          /* empty expert count -> skipped on-card */
    sim.mem[21] = 6u;          /* active waves per layer */
    sim.sob[1]  = 100u;        /* peer receive SOB ready */

    BanzArcInsn prog[40 * 7];
    uint32_t n = 0u;
    for (uint32_t l = 0u; l < 40u; ++l) {
        prog[n++] = (BanzArcInsn){BANZ_ARC_OP_PATCH_DEV_ADDR, 0u, 0u, 4u * 12u, 4u * 10u, 0u, 0u};
        prog[n++] = (BanzArcInsn){BANZ_ARC_OP_EXEC_BLOCK,     0u, 128u, 0x1000u, 0u, 0x3u, 0u};
        prog[n++] = (BanzArcInsn){BANZ_ARC_OP_ROCE_INCHAIN,   100u, ways, 0x2000u, 491520u, 1u, 1u};
        prog[n++] = (BanzArcInsn){BANZ_ARC_OP_SKIP_IF_ZERO,   0u, 1u, 4u * 20u, 0u, 0u, 0u};
        prog[n++] = (BanzArcInsn){BANZ_ARC_OP_EXEC_BLOCK,     0u, 64u, 0x3000u, 0u, 0x1u, 0u};
        prog[n++] = (BanzArcInsn){BANZ_ARC_OP_WAVE_LOOP_2MME, 0u, 16u, 0x4000u, 4u * 21u, 64u, 0x2u};
        prog[n++] = (BanzArcInsn){BANZ_ARC_OP_ROCE_INCHAIN,   100u, ways, 0x5000u, 491520u, 1u, 1u};
    }
    BanzArcHeader hdr = {BANZ_ARC_ISA_MAGIC, BANZ_ARC_ISA_ABI, n, 0u};
    BanzArcOps ops = {&sim, sim_push, sim_rd, sim_wr, sim_sob_wait, sim_sob_sig, sim_roce};
    BanzArcStats st;
    int rc = banz_arc_vm_run(&hdr, prog, &ops, &st);
    int bad = 0;
    bad += check(rc == BANZ_ARC_OK, "vm returned OK");
    bad += check(sim.mem[12] == 0x12345678u, "device addr patched");
    bad += check(st.empty_skipped == 40u, "40 empty blocks skipped on-card");
    bad += check(st.mme_waves_dispatched == 240u, "240 active 2-MME waves dispatched");
    bad += check(st.roce_collectives == 80u, "80 in-chain collectives");
    bad += check(st.roce_doorbells == 80u * (ways - 1u), "exact peer doorbells");
    bad += check(st.host_chain_breaks == 0u, "zero host chain breaks");
    bad += check(sim.bank_flips >= 200u, "even/odd 2-MME bank alternation active");
    printf("PASS %s ways=%u insns=%u qman=%u waves=%u skipped=%u roce=%u db=%u breaks=%u cycles=%u\n",
           label, ways, st.insns_executed, st.qman_blocks_pushed, st.mme_waves_dispatched,
           st.empty_skipped, st.roce_collectives, st.roce_doorbells, st.host_chain_breaks, st.est_dispatch_cycles);
    return bad;
}

static int test_planted_faults(void) {
    SimState sim;
    memset(&sim, 0, sizeof(sim));
    BanzArcOps ops = {&sim, sim_push, sim_rd, sim_wr, sim_sob_wait, sim_sob_sig, sim_roce};
    BanzArcStats st;
    int bad = 0;

    BanzArcInsn ok_insn = {BANZ_ARC_OP_EXEC_BLOCK, 0u, 16u, 0x100u, 0u, 1u, 0u};
    BanzArcHeader bad_magic = {0xDEADBEEFu, BANZ_ARC_ISA_ABI, 1u, 0u};
    bad += check(banz_arc_vm_run(&bad_magic, &ok_insn, &ops, &st) == BANZ_ARC_ERR_BAD_HEADER, "fault bad_magic");

    BanzArcInsn bad_op = {99u, 0u, 0u, 0u, 0u, 0u, 0u};
    BanzArcHeader h1 = {BANZ_ARC_ISA_MAGIC, BANZ_ARC_ISA_ABI, 1u, 0u};
    bad += check(banz_arc_vm_run(&h1, &bad_op, &ops, &st) == BANZ_ARC_ERR_BAD_OPCODE, "fault bad_opcode");

    BanzArcInsn bad_skip = {BANZ_ARC_OP_SKIP_IF_ZERO, 0u, 5u, 0u, 0u, 0u, 0u};
    bad += check(banz_arc_vm_run(&h1, &bad_skip, &ops, &st) == BANZ_ARC_ERR_BAD_TARGET, "fault bad_skip");

    BanzArcInsn wait_op = {BANZ_ARC_OP_SOB_SYNC, 0u, 10u, 0u, 0u, 2u, 99u};
    sim.force_sob_timeout = 1u;
    bad += check(banz_arc_vm_run(&h1, &wait_op, &ops, &st) == BANZ_ARC_ERR_TIMEOUT, "fault sob_timeout");
    sim.force_sob_timeout = 0u;

    BanzArcInsn two[2] = {ok_insn, ok_insn};
    BanzArcHeader h_bgt = {BANZ_ARC_ISA_MAGIC, BANZ_ARC_ISA_ABI, 2u, 1u};
    bad += check(banz_arc_vm_run(&h_bgt, two, &ops, &st) == BANZ_ARC_ERR_INSN_BUDGET, "fault insn_budget");

    printf("PASS planted_faults caught=5/5\n");
    return bad;
}

int main(void) {
    int bad = 0;
    bad += test_40layer_program(4u, "moe_40L_tp4");
    bad += test_40layer_program(8u, "moe_40L_tp8");
    bad += test_planted_faults();
    if (bad == 0) {
        printf("ARC_VM_GATE1 PASS\n");
    }
    return bad ? 1 : 0;
}
