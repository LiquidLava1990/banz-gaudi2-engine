/* Job list ABI shared by the engine ARC firmware (TPC queues and matrix engines) and the host core.
 * One list per engine queue per section: the host writes the header, the job entries, the position prologues and
 * the tail table when it builds the chain; a kernel on the card writes the active count and the ordered job indices.
 * The firmware starts only the listed jobs and pushes one tail block that signals what the skipped jobs owe, so
 * every wait downstream sees the same totals as the full list. Plain C, freestanding, little endian, word layout. */
#ifndef BANZ_LIST_ABI_H
#define BANZ_LIST_ABI_H

#include <stdint.h>

#define BANZ_ECB_OP_LIST_EXEC 0xAu  /* static ECB cmd type (low 4 bits of word 0; stock: 1 NOP, 5 STATIC_DESC_V2, 8; op9 = 9); word 1 = header core address */
#define BANZ_LIST_MAGIC 0x4C53u     /* "SL" */
#define BANZ_LIST_ABI 1u
#define BANZ_LIST_MAX_JOBS 4096u
#define BANZ_LIST_HDR_WORDS 16u
#define BANZ_LIST_DESC_BYTES 8u
#define BANZ_LIST_JOB_BYTES 16u
#define BANZ_SOB_MASK 0x7FFFu       /* 15-bit sync object value, half-ring compare */
#define BANZ_SOB_HALF 0x4000u
#define BANZ_DESC_LEN_MASK 0x1FFFu  /* same 13-bit length as STATIC_DESC_V2 */
#define BANZ_LIST_DEFAULT_TIMEOUT 2000000u /* timer ticks; host sets the real bound from the step budget */

/* Header word index (64 B). */
enum {
    BANZ_LH_MAGIC_ABI = 0,  /* magic | abi << 16 */
    BANZ_LH_NJOBS = 1,      /* n_jobs | engine_stride << 16 (engines sharing the list take every stride-th position) */
    BANZ_LH_COUNT = 2,      /* core address of the active count (u32, written on the card) */
    BANZ_LH_ORDER = 3,      /* core address of the ascending u16 job indices (written on the card) */
    BANZ_LH_JOBS = 4,       /* core address of n_jobs job entries (16 B each) */
    BANZ_LH_PROLOGUE = 5,   /* core address of position prologues (8 B each, n_jobs of them; len 0 = none) */
    BANZ_LH_TAIL = 6,       /* core address of tail blocks (8 B each, index = owed job count, n_jobs + 1) */
    BANZ_LH_WAIT_SOB = 7,   /* sob id (bits 0..12) | dcore << 13 | 1 << 31 when the list waits for it */
    BANZ_LH_WAIT_VALUE = 8, /* route ready when the sob reaches this value */
    BANZ_LH_STATUS = 9,     /* core address for status | count << 16, 0 = none */
    BANZ_LH_ENGINE = 10,    /* this engine's slot among engine_stride engines */
    BANZ_LH_EPILOGUE = 11,  /* core address of position epilogues (8 B each, n_jobs; 0 = none), e.g. the done signal */
    BANZ_LH_WAIT_TIMEOUT = 12 /* route wait bound in timer ticks; 0 = BANZ_LIST_DEFAULT_TIMEOUT */
};

/* Status codes (low 16 bits of the status word). */
enum {
    BANZ_LIST_OK = 0,
    BANZ_LIST_ERR_HEADER = 1, /* magic, abi or size wrong: nothing pushed */
    BANZ_LIST_ERR_COUNT = 2,  /* count above n_jobs: no job pushed, the tail signals all */
    BANZ_LIST_ERR_ORDER = 3,  /* index out of range or not ascending: stopped there, the tail signals the rest */
    BANZ_LIST_ERR_TIMEOUT = 4 /* route signal not reached in time: count and order unread, the full tail is pushed */
};

/* Job formats (job word 3 bits 0..7). The firmware does not read them; the core and the tests do. */
enum {
    BANZ_FMT_QMAN = 0,       /* plain queue block */
    BANZ_FMT_FP4_E2M1 = 1,   /* unpack source */
    BANZ_FMT_FP8_E4M3 = 2,   /* matrix operand, HBM or SRAM slot */
    BANZ_FMT_BF16 = 3
};

/* Descriptor (8 B): word 0 = block address as in STATIC_DESC_V2 word 1; word 1 = len | addr_index << 29.
 * Job (16 B): descriptor, operand address, fmt | tile << 8 | tag << 16. */

#endif
