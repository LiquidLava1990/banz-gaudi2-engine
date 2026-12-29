#pragma once
/* List route ABI: what a route kernel on the card writes each step for our engine firmware's job list
 * (arc_fw/fw_list/banz_list_abi.h) and for the kernels that gather rows into and combine rows out of the job regions.
 * One route block per expert section (one layer's routed experts); every engine list of that section (each TPC queue,
 * both matrix engines, every job class) reads the same count and order. No model names: sizes come from the layout and
 * the spec through the parameter block. Plain C macros and enums first (a TPC kernel may include this file), C++
 * helpers after them.
 *
 * Jobs: job index j = local expert e * n_variants + variant v. A variant is a row height (rows of the expert region the
 * job's matrix work covers); heights ascend with v. An active expert with c picks takes the smallest v whose height is at
 * least c. The host sets the largest height to at least the rows of the step (one row picks an expert at most once), so
 * an expert never has more picks than its largest variant; more is a route error, never dropped picks.
 *
 * Route block (card memory, 64 B aligned, written by the route kernel, read by the firmware lists):
 *   +0   u32 count   active jobs; BANZ_LROUTE_BAD_COUNT on any error (above every list's n_jobs, so each list refuses
 *                    with its count error, pushes its full tail, and the host status check stops the step)
 *   +4   u32 error   BANZ_LROUTE_OK or an error code below
 *   +8   u32 picks   local picks seen this step (diagnostic)
 *   +64  u16 order[n_jobs] ascending job indices, the first `count` are valid
 * The route kernel writes the block and every row table before its completion signal; that signal is the section's
 * route signal the lists wait for (header words 7 and 8 of banz_list_abi.h).
 *
 * Row tables (card memory; rows of local expert e start at e * m_max, m_max = the largest height):
 *   row_token   i32 [n_local * m_max]  token row of each row of an active job, -1 for padding up to the job's height
 *   row_weight  f32 [n_local * m_max]  routing weight of each such row, 0 for padding
 *   pick_row    i32 [top_k * rows]     row of pick t * top_k + k, -1 when another card runs the expert or the pick is
 *                                      empty (every entry written)
 *   expert_rows i32 [n_local]          picks of each local expert this step, 0 when idle (every entry written)
 * Rows of an expert follow ascending pick index t * top_k + k. Rows past an active job's height and rows of idle
 * experts are not written and must not be read.
 *
 * Parameter block (BANZ_LROUTE_PARAM_WORDS u32 words, host written once a chain): word indices BANZ_LRP_*. */

#define BANZ_LROUTE_ABI 1u
#define BANZ_LROUTE_COUNT_OFF 0u
#define BANZ_LROUTE_ERROR_OFF 4u
#define BANZ_LROUTE_PICKS_OFF 8u
#define BANZ_LROUTE_ORDER_OFF 64u
#define BANZ_LROUTE_BAD_COUNT 0xFFFFFFFFu
#define BANZ_LROUTE_MAX_JOBS 4096u /* = BANZ_LIST_MAX_JOBS; order entries are u16 */
#define BANZ_LROUTE_MAX_VARIANTS 8u
#define BANZ_LROUTE_PARAM_WORDS 16u

/* Route error codes (route block +4). */
enum {
    BANZ_LROUTE_OK = 0,
    BANZ_LROUTE_ERR_PARAM = 1,  /* parameter block wrong: abi word, zero sizes, heights, too many jobs */
    BANZ_LROUTE_ERR_EXPERT = 2, /* a pick names an expert at or above n_global (negative ids are empty picks) */
    BANZ_LROUTE_ERR_ROWS = 3    /* an expert has more picks than the largest height */
};

/* Parameter block word indices. */
enum {
    BANZ_LRP_ABI = 0,        /* BANZ_LROUTE_ABI */
    BANZ_LRP_N_GLOBAL = 1,   /* routed experts of the layer */
    BANZ_LRP_TOP_K = 2,      /* picks a row */
    BANZ_LRP_ROWS = 3,       /* rows of the step */
    BANZ_LRP_FIRST = 4,      /* first global expert this card runs */
    BANZ_LRP_STRIDE = 5,     /* global id step between this card's experts */
    BANZ_LRP_N_LOCAL = 6,    /* experts this card runs */
    BANZ_LRP_N_VARIANTS = 7, /* row heights, 1 to BANZ_LROUTE_MAX_VARIANTS */
    BANZ_LRP_HEIGHT0 = 8     /* height of variant v at word 8 + v, ascending */
};

#ifdef __cplusplus
#include <cstdint>

namespace banz::list_route {

inline constexpr uint32_t kAbi = BANZ_LROUTE_ABI;
inline constexpr uint32_t kCountOff = BANZ_LROUTE_COUNT_OFF;
inline constexpr uint32_t kErrorOff = BANZ_LROUTE_ERROR_OFF;
inline constexpr uint32_t kPicksOff = BANZ_LROUTE_PICKS_OFF;
inline constexpr uint32_t kOrderOff = BANZ_LROUTE_ORDER_OFF;
inline constexpr uint32_t kBadCount = BANZ_LROUTE_BAD_COUNT;
inline constexpr uint32_t kMaxJobs = BANZ_LROUTE_MAX_JOBS;
inline constexpr uint32_t kMaxVariants = BANZ_LROUTE_MAX_VARIANTS;
inline constexpr uint32_t kParamWords = BANZ_LROUTE_PARAM_WORDS;

// Which experts this card runs: global id g is local when g >= first, (g - first) % stride == 0 and the quotient is
// under n_local. EP strided: first = rank, stride = world. EP blocked: first = rank * n_local, stride = 1. TP (every
// card runs a slice of every expert): first = 0, stride = 1, n_local = n_global.
struct Placement {
    uint32_t first = 0u;
    uint32_t stride = 1u;
    uint32_t n_local = 0u;
};

// The parameter block in host form.
struct Params {
    uint32_t n_global = 0u;
    uint32_t top_k = 0u;
    uint32_t rows = 0u;
    Placement place{};
    uint32_t n_variants = 0u;
    uint32_t heights[kMaxVariants] = {};
};

// Local index of global expert `g`, -1 when another card runs it or the id is empty (negative).
constexpr int32_t local_expert(const Placement& p, int32_t g) noexcept {
    if (g < 0 || p.stride == 0u) return -1;
    const uint32_t ug = static_cast<uint32_t>(g);
    if (ug < p.first || (ug - p.first) % p.stride != 0u) return -1;
    const uint32_t l = (ug - p.first) / p.stride;
    return l < p.n_local ? static_cast<int32_t>(l) : -1;
}

// Smallest variant whose height holds `picks`; -1 when picks is 0 (idle) or no height holds them (route error).
constexpr int32_t variant_for(const Params& p, uint32_t picks) noexcept {
    if (picks == 0u) return -1;
    for (uint32_t v = 0u; v < p.n_variants && v < kMaxVariants; ++v) {
        if (picks <= p.heights[v]) return static_cast<int32_t>(v);
    }
    return -1;
}

// Job index of local expert `e` at variant `v`; ascends with e for any variant choice.
constexpr uint32_t job_index(uint32_t e, uint32_t v, uint32_t n_variants) noexcept { return e * n_variants + v; }

// Entries of every list of the section.
constexpr uint32_t n_jobs(const Params& p) noexcept { return p.place.n_local * p.n_variants; }

// Rows of each expert region (the largest height), 0 when there is no variant.
constexpr uint32_t m_max(const Params& p) noexcept {
    return (p.n_variants == 0u || p.n_variants > kMaxVariants) ? 0u : p.heights[p.n_variants - 1u];
}

// nullptr when the parameters are usable, else the reason.
constexpr const char* params_error(const Params& p) noexcept {
    if (p.n_global == 0u || p.top_k == 0u || p.rows == 0u) return "n_global, top_k and rows must be above 0";
    if (p.place.n_local == 0u || p.place.stride == 0u) return "n_local and stride must be above 0";
    if (uint64_t(p.place.first) + uint64_t(p.place.stride) * (p.place.n_local - 1u) >= p.n_global)
        return "the last local expert lies at or above n_global";
    if (p.n_variants == 0u || p.n_variants > kMaxVariants) return "n_variants must be 1 to 8";
    if (p.heights[0] == 0u) return "heights must be above 0";
    for (uint32_t v = 1u; v < p.n_variants; ++v) {
        if (p.heights[v] <= p.heights[v - 1u]) return "heights must ascend";
    }
    if (m_max(p) < p.rows) return "the largest height must hold every row of the step";
    if (uint64_t(p.place.n_local) * p.n_variants > kMaxJobs) return "more jobs than a list holds";
    return nullptr;
}

// Word form of the parameter block (kParamWords words); from_words refuses a wrong abi word or variant count.
inline void to_words(const Params& p, uint32_t* words) noexcept {
    if (words == nullptr) return;
    for (uint32_t i = 0u; i < kParamWords; ++i) words[i] = 0u;
    words[BANZ_LRP_ABI] = kAbi;
    words[BANZ_LRP_N_GLOBAL] = p.n_global;
    words[BANZ_LRP_TOP_K] = p.top_k;
    words[BANZ_LRP_ROWS] = p.rows;
    words[BANZ_LRP_FIRST] = p.place.first;
    words[BANZ_LRP_STRIDE] = p.place.stride;
    words[BANZ_LRP_N_LOCAL] = p.place.n_local;
    words[BANZ_LRP_N_VARIANTS] = p.n_variants;
    for (uint32_t v = 0u; v < p.n_variants && v < kMaxVariants; ++v) words[BANZ_LRP_HEIGHT0 + v] = p.heights[v];
}

inline bool from_words(const uint32_t* words, Params& p) noexcept {
    if (words == nullptr || words[BANZ_LRP_ABI] != kAbi || words[BANZ_LRP_N_VARIANTS] > kMaxVariants) return false;
    p = Params{};
    p.n_global = words[BANZ_LRP_N_GLOBAL];
    p.top_k = words[BANZ_LRP_TOP_K];
    p.rows = words[BANZ_LRP_ROWS];
    p.place = Placement{words[BANZ_LRP_FIRST], words[BANZ_LRP_STRIDE], words[BANZ_LRP_N_LOCAL]};
    p.n_variants = words[BANZ_LRP_N_VARIANTS];
    for (uint32_t v = 0u; v < p.n_variants; ++v) p.heights[v] = words[BANZ_LRP_HEIGHT0 + v];
    return true;
}

// Host check of a route block read back after a step: nullptr when count is within n_jobs and the first `count`
// order entries ascend strictly and stay below n_jobs, else the reason.
constexpr const char* block_error(uint32_t count, const uint16_t* order, uint32_t n_jobs) noexcept {
    if (count == kBadCount) return "the route kernel reported an error";
    if (count > n_jobs) return "count above the list's jobs";
    if (count > 0u && order == nullptr) return "no order";
    for (uint32_t i = 0u; i < count; ++i) {
        if (order[i] >= n_jobs) return "order entry out of range";
        if (i > 0u && order[i] <= order[i - 1u]) return "order not strictly ascending";
    }
    return nullptr;
}

}  // namespace banz::list_route
#endif
