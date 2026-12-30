// SPDX-License-Identifier: Apache-2.0
#pragma once
// The chains of the many row expert loop launched from compiled templates (BANZ_CORE_CM_ECB_PATCH=1, off by default).
//
// The loop builds one or two operator lists a layer and compiles each into command images for every launch. With the
// fast temp compile an image's layout depends on the list's structure only: which engine runs each operator, its sync
// slots and waits, how many tensors, scalars and boxes it has. Everything else is a word copied to a fixed place:
// tensor addresses, dims and strides, kernel scalars, box coordinates, whole matrix descriptors. So one image serves
// every list of its structure, whatever experts, tile heights and row counts the router picked:
//
//   template    the compiled image of one structure plus its relocations: for every operator, where its words lie
//   shape       the words of an operator that are no address (a kernel's launch at one size, one matrix template)
//   instance    a copy of the image in card visible memory; it remembers the shape each operator holds
//   launch      operators whose shape is the held one get their addresses written, the others all their words
//
// Relocations are found by compiling, not by knowing packets: the list is compiled twice more with every such word
// replaced by a number that names it. A changed word that names nothing, a word with no place, or a patched image that
// is not the compiled one byte for byte refuses the template. The one decision the compiler takes from addresses, which
// engine barriers between matrix jobs may go, is taken here by its own rule (inflight_ranges.hpp) and is part of the
// structure. The first hits of a start, of a template and of a shape are compiled as well and compared.
//
// Anything unknown is left to the caller, who compiles as before: other operator kinds or options, delta compaction (its
// layout follows the content), a structure not asked for often enough to pay for a template (AskCounts), an image the
// card may still read, no memory left. An image is written again only when its last launch is proven done.
//
// Matrix templates are recognized by pointer within a step and by content once a step: whoever builds a plan or starts a
// step says so with renew_plans(). Owner thread only.

#include "banz/core/chain/chain_math.hpp"
#include "banz/core/chain/chain_record.hpp"
#include "banz/core/chain/host_ecb_arena.hpp"
#include "banz/core/chain/inflight_ranges.hpp"
#include "banz/core/chain/stage_image.hpp"
#include "banz/core/experts/stage1_images.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/tpc_code_load.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::core::experts {

inline constexpr const char* kCmEcbPatchEnv = "BANZ_CORE_CM_ECB_PATCH";

// Only the text "1" turns it on; never in builds or runs that must see every chain compiled.
inline bool cm_ecb_patch_on() {
#ifdef BANZ_DEVICE_TIMELINE
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv(kCmEcbPatchEnv);
        return v != nullptr && std::strcmp(v, "1") == 0 && __builtin_cpu_supports("avx2") != 0;
    }();
    return on && !::ge::chain_record::on();
#endif
}

// What the caller knows of a chain's structure; the layout hash of the list completes the key, and an exact compare of
// the structure decides.
struct CmEcbSignature {
    uint32_t rows_bucket  = 0u;  // row counts that give the row kernels the same core split
    uint32_t active_slots = 0u;  // experts of the chain
    uint8_t  phase        = 0u;
    uint8_t  mode         = 0u;  // fp8 and read-modify-write bits
};

// Rows at or over 8 a core run one box a core; below, a box holds whole rows and its count follows them.
inline uint32_t cm_rows_bucket(uint32_t rows, uint32_t cores) noexcept {
    if (rows == 0u || cores == 0u) return 0u;
    if (rows >= 8u * cores) return cores;
    const uint32_t box = (rows + cores - 1u) / cores;
    return (rows + box - 1u) / box;
}

namespace ecb_patch {

using Ops = std::vector<::ge::ChainOpSpec>;

inline constexpr uint32_t kTensorWords = sizeof(::ge::BlockTpcTensor) / sizeof(uint32_t);
inline constexpr uint32_t kDescWords   = static_cast<uint32_t>(::ge::kGaudi2MmeDescDwords);
inline constexpr uint32_t kMostEngines = 2u;
inline constexpr uint32_t kMostBoxes   = 192u;
inline constexpr uint32_t kMostOps     = 2048u;
inline constexpr uint32_t kNone        = ~uint32_t(0);

inline uint64_t mix(uint64_t h, uint64_t v) noexcept {
    h = (h ^ v) * 0x9E3779B97F4A7C15ULL;
    return h ^ (h >> 29u);
}

inline void put(uint8_t* at, uint32_t v) noexcept { std::memcpy(at, &v, sizeof(v)); }

// ---------------------------------------------------------------------------------------------------------- shapes

using Box = std::array<uint32_t, 10u>;  // first and count of each of the five dimensions

inline uint32_t box_steps(uint32_t grid, uint32_t box) noexcept {
    const uint32_t g = std::max(1u, grid), b = std::max(1u, box);
    return (g - 1u) / b + 1u;
}

// Boxes of a TPC launch, saturated past kMostBoxes.
inline uint32_t box_count(const ::ge::TpcLaunchParams& p) noexcept {
    uint64_t n = 1u;
    for (int d = 0; d < 5; ++d) {
        n *= box_steps(p.grid_size[d], p.box_size[d]);
        if (n > kMostBoxes) return kMostBoxes + 1u;
    }
    return static_cast<uint32_t>(n);
}

// The boxes of a launch in launch order (dimension 0 fastest), one after the other.
class BoxWalk {
public:
    explicit BoxWalk(const ::ge::TpcLaunchParams& p) noexcept {
        for (uint32_t d = 0u; d < 5u; ++d) {
            base_[d] = p.base_cord[d], grid_[d] = std::max(1u, p.grid_size[d]), box_[d] = std::max(1u, p.box_size[d]);
            now_[2u * d] = base_[d], now_[2u * d + 1u] = std::min(box_[d], grid_[d]);
        }
    }
    const Box& now() const noexcept { return now_; }
    void       next() noexcept {
        for (uint32_t d = 0u; d < 5u; ++d) {
            first_[d] = first_[d] + box_[d] < grid_[d] ? first_[d] + box_[d] : 0u;
            now_[2u * d]      = base_[d] + first_[d];
            now_[2u * d + 1u] = std::min(box_[d], grid_[d] - first_[d]);
            if (first_[d] != 0u) return;
        }
    }

private:
    std::array<uint32_t, 5u> base_, grid_, box_, first_{};
    Box                      now_;
};

// Box number `k` in launch order, as the compiler cuts the grid.
inline Box box_at(const ::ge::TpcLaunchParams& p, uint32_t k) noexcept {
    Box out{};
    for (uint32_t d = 0u; d < 5u; ++d) {
        const uint32_t g = std::max(1u, p.grid_size[d]), b = std::max(1u, p.box_size[d]);
        const uint32_t n = box_steps(g, b), first = (k % n) * b;
        out[2u * d]      = p.base_cord[d] + first;
        out[2u * d + 1u] = std::min(b, g - first);
        k /= n;
    }
    return out;
}

// The two loops over a list are built for AVX2 whatever the compiler setting, with all they call inside them;
// cm_ecb_patch_on() keeps templates off on a CPU without it.
#define BANZ_ECB_PATCH_HOT __attribute__((target("avx2"), flatten))

// 32 bytes at once.
struct Wide {
    using V = uint64_t __attribute__((vector_size(32)));
    V sum{};

    // Notes where the 32 bytes at `x` and `y` differ.
    void compare(const uint8_t* x, const uint8_t* y) noexcept {
        V a, b;
        std::memcpy(&a, x, sizeof(V));
        std::memcpy(&b, y, sizeof(V));
        sum |= a ^ b;
    }
    bool differs() const noexcept { return (sum[0] | sum[1] | sum[2] | sum[3]) != 0u; }
};

// Whether two launches differ in tensor addresses only. The hot compare of a patch: no calls.
inline bool same_shape(const ::ge::TpcLaunchParams& a, const ::ge::TpcLaunchParams& b) noexcept {
    using P = ::ge::TpcLaunchParams;
    constexpr size_t kTensor = sizeof(::ge::BlockTpcTensor), kFrom = chain::stage_detail::kAddrBytes;
    constexpr size_t kGrid = offsetof(P, base_cord), kGridBytes = 60u;  // base, grid and box, five words each
    static_assert(kTensor - kFrom == 72u && offsetof(P, grid_size) == kGrid + 20u && offsetof(P, box_size) == kGrid + 40u &&
                  sizeof(a.box_size) == 20u);
    if (a.kernel_text_hbm_va != b.kernel_text_hbm_va || a.code_hash != b.code_hash || a.small_vlm != b.small_vlm ||
        a.wr_rate_limit_rst_token != b.wr_rate_limit_rst_token || a.rd_rate_limit_rst_token != b.rd_rate_limit_rst_token ||
        a.tensors.size() != b.tensors.size() || a.srfs.size() != b.srfs.size()) {
        return false;
    }
    uint32_t differs = 0u;
    for (size_t i = 0u; i < a.srfs.size(); ++i) differs |= a.srfs[i] ^ b.srfs[i];
    if (differs != 0u) return false;
    Wide        sum;
    const auto* x = reinterpret_cast<const uint8_t*>(&a) + kGrid;
    const auto* y = reinterpret_cast<const uint8_t*>(&b) + kGrid;
    sum.compare(x, y);
    sum.compare(x + kGridBytes - 32u, y + kGridBytes - 32u);
    x = reinterpret_cast<const uint8_t*>(a.tensors.data());
    y = reinterpret_cast<const uint8_t*>(b.tensors.data());
    for (const uint8_t* const end = x + kTensor * a.tensors.size(); x != end; x += kTensor, y += kTensor) {
        sum.compare(x + kFrom, y + kFrom);
        sum.compare(x + kFrom + 32u, y + kFrom + 32u);
        sum.compare(x + kTensor - 32u, y + kTensor - 32u);
    }
    return !sum.differs();
}

// What of a TPC launch shapes the image. Two launches of one form differ only in words that are copied.
struct TpcForm {
    uint64_t kernel_va = 0u, code_hash = 0u;
    uint32_t boxes = 0u, tensors = 0u, srfs = 0u;
    uint8_t  small_vlm = 0u, wr_token = 0u, rd_token = 0u;
    bool     operator==(const TpcForm&) const = default;
};

// The same of a matrix template: its engines, where the addresses go, and the descriptor words the compiler reads or
// makes itself (dual output, sync object).
struct MmeForm {
    uint32_t                                                 engines = 0u;
    std::array<uint16_t, kMostEngines>                       engine_id{};
    std::array<uint16_t, 3u>                                 addr_at{};  // low words of A, B and C
    uint16_t                                                 sob_at = 0u;
    std::array<std::array<uint32_t, 5u>, kMostEngines>       fixed{};
    bool operator==(const MmeForm&) const = default;
};

// Whether two templates with descriptors are the same to the compiler, which reads the words of the descriptors and not
// the template's own (hw_direct_scal takes those only when there are no descriptors, and such a template is refused).
inline bool same_jobs(const ::ge::MmeDescriptorTemplate& a, const ::ge::MmeDescriptorTemplate& b) noexcept {
    return a.a_addr_lo_idx == b.a_addr_lo_idx && a.b_addr_lo_idx == b.b_addr_lo_idx && a.c_addr_lo_idx == b.c_addr_lo_idx &&
           a.sob_addr_idx == b.sob_addr_idx && a.cout1_addr_lo_idx == b.cout1_addr_lo_idx && a.delta_a == b.delta_a &&
           a.delta_b == b.delta_b && a.delta_c == b.delta_c && a.delta_cout1 == b.delta_cout1 && a.descs == b.descs;
}

inline std::array<uint32_t, 5u> fixed_words(uint16_t sob_at) noexcept {
    return {::ge::kGaudi2MmeHeaderLowDwordIdx, 80u, 81u, 82u, sob_at};
}
inline bool is_fixed_word(uint32_t w, uint16_t sob_at) noexcept {
    const auto f = fixed_words(sob_at);
    return std::find(f.begin(), f.end(), w) != f.end();
}

struct TpcShape {
    ::ge::TpcLaunchParams params;  // its addresses mean nothing
    uint32_t              form   = 0u;
    bool                  proven = false;  // a patched image holding it was compared with a compile
};

struct MmeShape {
    ::ge::MmeDescriptorTemplate                                tmpl;
    uint32_t                                                   form   = 0u;
    bool                                                       proven = false;
    uint32_t                                                   engines = 0u;
    std::array<uint32_t, kMostEngines>                         desc{};   // index in tmpl.descs, engine 0 first
    std::array<std::array<uint64_t, 3u>, kMostEngines>         delta{};  // added to A, B and C
};

// Every shape seen, each once. Numbers stay valid for the book's life; a full book gives no new ones.
class ShapeBook {
public:
    static constexpr uint32_t kMostTpc = 4096u, kMostMme = 256u, kMostPointers = 512u;
    static constexpr uint32_t kLastBits = 8u;

    ShapeBook() : tpc_index_(2u * kMostTpc, kNone), last_tpc_(size_t(1u) << kLastBits, 0u), pointers_(kMostPointers) {
        tpc_.reserve(kMostTpc);
        mme_.reserve(kMostMme);
    }

    // To be called before the first list of a step and when a plan is built. A plan stands still in between, so the
    // content behind a template pointer is compared once a call; after that the pointer and its descriptors' tell it.
    void renew_plans() noexcept { ++step_; }

    uint32_t tpc(const ::ge::TpcLaunchParams& p) {
        // Most launches repeat the last one of their kernel and size: one compare, no hash.
        uint32_t& last = last_tpc_[(uint32_t(p.kernel_text_hbm_va >> 8u) ^ p.grid_size[1]) * 0x9E3779B1u >> (32u - kLastBits)];
        if (last < tpc_.size() && same_shape(tpc_[last].params, p)) return last;
        const uint32_t id = find_tpc(p);
        if (id != kNone) last = id;
        return id;
    }

    uint32_t find_tpc(const ::ge::TpcLaunchParams& p) {
        const uint32_t mask = static_cast<uint32_t>(tpc_index_.size()) - 1u;
        for (uint32_t at = static_cast<uint32_t>(tpc_hash(p)) & mask;; at = (at + 1u) & mask) {
            const uint32_t id = tpc_index_[at];
            if (id == kNone) return add_tpc(p, at);
            if (same_shape(tpc_[id].params, p)) return id;
        }
    }

    uint32_t mme(const ::ge::MmeDescriptorTemplate* t) {
        PointerSlot& s = pointers_[(reinterpret_cast<uintptr_t>(t) / 64u * 0x9E3779B1u >> 7u) % kMostPointers];
        if (s.tmpl == t && s.descs == t->descs.data() && s.step == step_) return s.shape;
        if (s.tmpl != t || s.shape == kNone || !same_jobs(mme_[s.shape].tmpl, *t)) s.shape = mme_by_content(*t);
        s.tmpl  = t;
        s.descs = t->descs.data();
        s.step  = step_;
        return s.shape;
    }

    TpcShape&       tpc_shape(uint32_t id) noexcept { return tpc_[id]; }
    MmeShape&       mme_shape(uint32_t id) noexcept { return mme_[id]; }
    const TpcShape& tpc_shape(uint32_t id) const noexcept { return tpc_[id]; }
    const MmeShape& mme_shape(uint32_t id) const noexcept { return mme_[id]; }
    const TpcForm&  tpc_form(uint32_t shape) const noexcept { return tpc_forms_[tpc_[shape].form]; }
    const MmeForm&  mme_form(uint32_t shape) const noexcept { return mme_forms_[mme_[shape].form]; }
    size_t          size() const noexcept { return tpc_.size() + mme_.size(); }

private:
    struct PointerSlot {
        const ::ge::MmeDescriptorTemplate* tmpl  = nullptr;
        const ::ge::MmeEngineDesc*         descs = nullptr;
        uint64_t                           step  = 0u;
        uint32_t                           shape = kNone;
    };

    static uint64_t tpc_hash(const ::ge::TpcLaunchParams& p) noexcept {
        uint64_t h = mix(p.kernel_text_hbm_va, p.tensors.size() << 32u | p.srfs.size());
        h          = mix(h, uint64_t(p.grid_size[0]) << 32u | p.grid_size[1]);
        h          = mix(h, uint64_t(p.box_size[0]) << 32u | p.box_size[1]);
        for (uint32_t s : p.srfs) h = mix(h, s);
        return h;
    }

    template <class Form>
    static uint32_t form_number(std::vector<Form>& forms, const Form& f) {
        const auto it = std::find(forms.begin(), forms.end(), f);
        if (it != forms.end()) return static_cast<uint32_t>(it - forms.begin());
        forms.push_back(f);
        return static_cast<uint32_t>(forms.size() - 1u);
    }

    uint32_t add_tpc(const ::ge::TpcLaunchParams& p, uint32_t at) {
        const uint32_t boxes = box_count(p);
        if (tpc_.size() >= kMostTpc || p.tensors.empty() || p.tensors.size() > 16u || p.srfs.size() > 32u ||
            boxes > kMostBoxes) {
            return kNone;
        }
        TpcForm f{p.kernel_text_hbm_va, p.code_hash, boxes, static_cast<uint32_t>(p.tensors.size()),
                  static_cast<uint32_t>(p.srfs.size()), p.small_vlm, p.wr_rate_limit_rst_token,
                  p.rd_rate_limit_rst_token};
        tpc_.push_back(TpcShape{p, form_number(tpc_forms_, f), false});
        return tpc_index_[at] = static_cast<uint32_t>(tpc_.size() - 1u);
    }

    uint32_t mme_by_content(const ::ge::MmeDescriptorTemplate& t) {
        for (uint32_t i = 0u; i < mme_.size(); ++i) {
            if (same_jobs(mme_[i].tmpl, t)) return i;
        }
        MmeShape s;
        MmeForm  f;
        if (mme_.size() >= kMostMme || !describe(t, s, f)) return kNone;
        s.form = form_number(mme_forms_, f);
        mme_.push_back(std::move(s));
        return static_cast<uint32_t>(mme_.size() - 1u);
    }

    // One or two engines, one job each, one output, addresses at three places of their own.
    static bool describe(const ::ge::MmeDescriptorTemplate& t, MmeShape& s, MmeForm& f) {
        const auto n = static_cast<uint32_t>(t.descs.size());
        if (n == 0u || n > kMostEngines || (n == 2u && t.descs[0].engine_id == t.descs[1].engine_id)) return false;
        f.engines = s.engines = n;
        f.addr_at             = {t.a_addr_lo_idx, t.b_addr_lo_idx, t.c_addr_lo_idx};
        f.sob_at              = t.sob_addr_idx;
        if (!addresses_apart(f)) return false;
        const bool swapped = n == 2u && t.descs[1].engine_id < t.descs[0].engine_id;
        for (uint32_t e = 0u; e < n; ++e) {
            s.desc[e]     = swapped ? 1u - e : e;
            const auto& d = t.descs[s.desc[e]];
            if (d.engine_id >= kMostEngines || ::ge::MmeDescriptorTemplate::has_store_en1(d.dwords)) return false;
            f.engine_id[e] = d.engine_id;
            s.delta[e]     = {uint64_t(t.delta_a) + uint64_t(d.delta_a), uint64_t(t.delta_b) + uint64_t(d.delta_b),
                              uint64_t(t.delta_c) + uint64_t(d.delta_c)};
            const auto fw = fixed_words(f.sob_at);
            for (size_t i = 0u; i < fw.size(); ++i) f.fixed[e][i] = fw[i] < kDescWords ? d.dwords[fw[i]] : 0u;
        }
        s.tmpl = t;
        return true;
    }

    static bool addresses_apart(const MmeForm& f) noexcept {
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t at = f.addr_at[i];
            if (at + 1u >= kDescWords || is_fixed_word(at, f.sob_at) || is_fixed_word(at + 1u, f.sob_at)) return false;
            for (uint32_t j = 0u; j < i; ++j) {
                if (at + 1u >= f.addr_at[j] && f.addr_at[j] + 1u >= at) return false;
            }
        }
        return true;
    }

    std::vector<uint32_t>    tpc_index_;  // open addressing, half full at most
    std::vector<uint32_t>    last_tpc_;   // the shape a kernel and size last had
    std::vector<TpcShape>    tpc_;        // reserved whole: shapes never move
    std::vector<TpcForm>     tpc_forms_;
    std::vector<MmeShape>    mme_;
    std::vector<MmeForm>     mme_forms_;
    std::vector<PointerSlot> pointers_;
    uint64_t                 step_ = 1u;
};

// ------------------------------------------------------------------------------------------------ a list's structure

// One operator: its form and waits in `a`; its control bytes as they lie in it (group, wait mode, signal, first core,
// flags, kind, sync slot) in `b`, with the matrix engines (bits) whose barrier before this job goes in the last byte.
struct OpRow {
    uint64_t a = 0u, b = 0u;

    static OpRow of(const ::ge::ChainOpSpec& op, uint32_t form, uint8_t eb_free) noexcept {
        using Op = ::ge::ChainOpSpec;
        static_assert(offsetof(Op, engine_group) == 0u && offsetof(Op, wait_before) == 1u && sizeof(op.wait_before) == 1u &&
                      offsetof(Op, signal_after) == 2u && offsetof(Op, tpc_start_engine) == 3u && offsetof(Op, flags) == 4u &&
                      offsetof(Op, kind) == 5u && sizeof(op.kind) == 1u && offsetof(Op, signal_sob_slot) == 6u);
        OpRow r{uint64_t(op.wait_sob_mask) | uint64_t(form) << 32u, 0u};
        std::memcpy(&r.b, reinterpret_cast<const uint8_t*>(&op), sizeof(r.b));
        r.b = (r.b & 0x00FFFFFFFFFFFFFFULL) | uint64_t(eb_free) << 56u;
        return r;
    }
};
static_assert(sizeof(OpRow) == 16u && std::has_unique_object_representations_v<OpRow>);

// Which engine barriers the compiler drops: hw_direct_scal's rule for jobs that all signal by their own hardware
// (chain::InflightRanges), asked in the order that answers soonest: a job that meets another mostly writes where the last
// one writes, and one that meets none mostly stays clear of the spans of all running ones.
class BarrierRule {
public:
    void begin() noexcept {
        for (auto& e : engines_) e.runs = false, e.jobs = 0u;
    }
    uint8_t next(const ::ge::ChainOpSpec& op, const MmeForm& f, bool may_drop) noexcept {
        const bool tells   = told(op);
        uint8_t    dropped = 0u;
        for (uint32_t i = 0u; i < f.engines; ++i) {
            Engine& e = engines_[f.engine_id[i]];
            if (e.runs && may_drop && tells && e.free_of(op)) {
                dropped = static_cast<uint8_t>(dropped | 1u << f.engine_id[i]);
            } else {
                e.jobs = 0u;
            }
            e.add(op, tells);
            e.runs = true;
        }
        return dropped;
    }

private:
    using Op    = ::ge::ChainOpSpec;
    using Range = Op::MmeVaRange;
    static constexpr uint32_t kMost   = chain::InflightRanges::kMost;
    static constexpr uint32_t kRanges = chain::InflightRanges::kRanges;

    static bool told(const Op& op) noexcept {
        return op.mme_b2b_footprint_valid && op.mme_b2b_write_count - 1u < kRanges && op.mme_b2b_read_count <= kRanges;
    }
    // Top bit set when two ranges meet: each starts below the other's end (card addresses are far under 2^63).
    static uint64_t meet(const Range& a, const Range& b) noexcept { return (a.lo - b.hi) & (b.lo - a.hi); }

    static bool met(const Range* a, uint32_t n, const Range* b, uint32_t m) noexcept {
        uint64_t any = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            for (uint32_t k = 0u; k < m; ++k) any |= meet(a[i], b[k]);
        }
        return any >> 63u != 0u;
    }
    static bool met(const Op& a, const Op& b) noexcept {
        const auto *ar = a.mme_b2b_reads.data(), *aw = a.mme_b2b_writes.data();
        const auto *br = b.mme_b2b_reads.data(), *bw = b.mme_b2b_writes.data();
        return met(aw, a.mme_b2b_write_count, bw, b.mme_b2b_write_count) ||
               met(aw, a.mme_b2b_write_count, br, b.mme_b2b_read_count) ||
               met(ar, a.mme_b2b_read_count, bw, b.mme_b2b_write_count);
    }

    static constexpr Range kNowhere{~uint64_t(0) >> 1u, 0u};  // meets nothing

    static void widen(Range& span, const Range& r) noexcept {
        span.lo = std::min(span.lo, r.lo);
        span.hi = std::max(span.hi, r.hi);
    }

    struct Engine {
        std::array<const Op*, kMost + 1u> running{};  // since the last barrier
        Range                             written;    // span over all of them
        std::array<Range, 2u>             read;       // spans in card memory and in SRAM, far apart
        uint32_t                          jobs = 0u;
        bool                              all_told = false, runs = false;

        void add(const Op& op, bool tells) noexcept {
            if (jobs == 0u) written = read[0] = read[1] = kNowhere, all_told = true;
            if (jobs < running.size()) running[jobs] = &op;
            ++jobs;
            all_told = all_told && jobs <= kMost && tells;
            if (!all_told) return;
            for (uint32_t k = 0u; k < op.mme_b2b_read_count; ++k) {
                widen(read[op.mme_b2b_reads[k].lo >> 44u & 1u], op.mme_b2b_reads[k]);
            }
            for (uint32_t k = 0u; k < op.mme_b2b_write_count; ++k) widen(written, op.mme_b2b_writes[k]);
        }
        // Whether `op`, which tells its ranges, may start while every job added since the last barrier still runs.
        bool free_of(const Op& op) const noexcept {
            if (jobs == 0u || !all_told) return false;
            if (meet(running[jobs - 1u]->mme_b2b_writes[0], op.mme_b2b_writes[0]) >> 63u != 0u) return false;
            if (clear_of_spans(op)) return true;
            for (uint32_t k = jobs; k-- > 0u;) {
                if (met(*running[k], op)) return false;
            }
            return true;
        }
        bool clear_of_spans(const Op& op) const noexcept {
            uint64_t any = 0u;
            for (uint32_t k = 0u; k < op.mme_b2b_read_count; ++k) any |= meet(written, op.mme_b2b_reads[k]);
            for (uint32_t k = 0u; k < op.mme_b2b_write_count; ++k) {
                const Range& w = op.mme_b2b_writes[k];
                any |= meet(written, w) | meet(read[0], w) | meet(read[1], w);
            }
            return any >> 63u == 0u;
        }
    };
    std::array<Engine, kMostEngines> engines_;
};

// The options whose fast images this file knows.
inline bool plain_options(const ::ge::ChainBuildOptions& o) noexcept {
    return !o.enable_qman_delta_compaction && o.enable_qman_compaction && o.enable_shadow_preload &&
           o.enable_mme_hw_autosignal && o.use_tpc_auto_signal && !o.rotate_single_box_tpc &&
           o.mme_rw_qman_hbm_va == 0u && o.tpc_rw_qman_hbm_va == 0u;
}

inline bool same_options(const ::ge::ChainBuildOptions& a, const ::ge::ChainBuildOptions& b) noexcept {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

struct ListShape {
    std::vector<OpRow>    rows;
    std::vector<uint32_t> shapes;  // of each operator, in the book
    uint64_t              hash    = 0u;
    uint32_t              dropped = 0u;  // engine barriers
    bool                  proven  = false;  // every shape is

    bool same_structure(const std::vector<OpRow>& other) const noexcept {
        return rows.size() == other.size() && std::memcmp(rows.data(), other.data(), rows.size() * sizeof(OpRow)) == 0;
    }
};

// Reads a list's structure and shapes. False: a list no template can stand in for.
class ListReader {
public:
    BANZ_ECB_PATCH_HOT bool read(const Ops& ops, const ::ge::ChainBuildOptions& opts, ShapeBook& book, ListShape& out) {
        out.rows.resize(ops.size());
        out.shapes.resize(ops.size());
        out.hash    = ops.size();
        out.dropped = 0u;
        out.proven  = true;
        if (ops.empty() || ops.size() > kMostOps || !plain_options(opts)) return false;
        barriers_.begin();
        for (size_t i = 0u; i < ops.size(); ++i) {
            if (!read_op(ops[i], opts, book, out, i)) return false;
            out.hash = mix(mix(out.hash, out.rows[i].a), out.rows[i].b);
        }
        return true;
    }

private:
    bool read_op(const ::ge::ChainOpSpec& op, const ::ge::ChainBuildOptions& opts, ShapeBook& book, ListShape& out,
                 size_t i) {
        if (!chain::stage_detail::plain_op(op) || op.row_balance.active()) return false;
        const bool     tpc = op.engine_group == ::ge::kScalGroupTpc;
        const uint32_t id  = tpc ? book.tpc(op.tpc) : book.mme(op.mme_tmpl);
        if (id == kNone) return false;
        uint32_t form    = 0u;
        uint8_t  dropped = 0u;
        if (tpc) {
            form = book.tpc_shape(id).form;
            out.proven &= book.tpc_shape(id).proven;
        } else {
            if (!op.signal_after || op.mme_addr_cout1 != 0u) return false;
            form    = book.mme_shape(id).form;
            dropped = barriers_.next(op, book.mme_form(id), opts.enable_mme_b2b_no_eb);
            out.dropped += (dropped & 1u) + (dropped >> 1u);
            out.proven &= book.mme_shape(id).proven;
        }
        out.rows[i]   = OpRow::of(op, form, dropped);
        out.shapes[i] = id;
        return true;
    }

    BarrierRule barriers_;
};

// ----------------------------------------------------------------------------------------------------- image memory

// A compiled chain as it lies in card memory: the TPC image, then the matrix image at the next 256 byte step.
inline size_t mme_offset(const ::ge::CompiledChainImages& c) noexcept {
    return static_cast<size_t>(chain_align_up(c.tpc_img.size(), ::ge::kEcbChunkBytes));
}
inline size_t image_bytes(const ::ge::CompiledChainImages& c) noexcept { return mme_offset(c) + c.mme_img.size(); }

inline void place_image(const ::ge::CompiledChainImages& c, uint8_t* at) noexcept {
    const size_t mme = mme_offset(c);
    if (!c.tpc_img.empty()) std::memcpy(at, c.tpc_img.data(), c.tpc_img.size());
    std::memset(at + c.tpc_img.size(), 0, mme - c.tpc_img.size());
    if (!c.mme_img.empty()) std::memcpy(at + mme, c.mme_img.data(), c.mme_img.size());
}

inline bool image_equals(const ::ge::CompiledChainImages& c, const uint8_t* at) noexcept {
    return (c.tpc_img.empty() || std::memcmp(at, c.tpc_img.data(), c.tpc_img.size()) == 0) &&
           (c.mme_img.empty() || std::memcmp(at + mme_offset(c), c.mme_img.data(), c.mme_img.size()) == 0);
}

// Everything a launch reads of a compiled chain but its bytes.
inline bool same_frame(const ::ge::CompiledChainImages& a, const ::ge::CompiledChainImages& b) noexcept {
    return a.tpc_img.size() == b.tpc_img.size() && a.mme_img.size() == b.mme_img.size() &&
           a.tpc_stat_chunks == b.tpc_stat_chunks && a.tpc_eng_off_chunks == b.tpc_eng_off_chunks &&
           a.tpc_single_static == b.tpc_single_static && a.mme_stat_chunks == b.mme_stat_chunks &&
           a.mme_eng_off_chunks == b.mme_eng_off_chunks && a.mme_single_static == b.mme_single_static &&
           a.op_count == b.op_count && a.tpc_op_count == b.tpc_op_count && a.mme_op_count == b.mme_op_count &&
           a.wave_op9_count == b.wave_op9_count && a.dyn_hbm_qman_count == b.dyn_hbm_qman_count &&
           a.dyn_hbm_tpc_count == b.dyn_hbm_tpc_count && a.barrier_count == b.barrier_count &&
           a.tpc_sob_rollovers == b.tpc_sob_rollovers && a.in_chain_sob_reset == b.in_chain_sob_reset &&
           a.used_sobs == b.used_sobs && a.mme_eb_emitted == b.mme_eb_emitted && a.mme_eb_elided == b.mme_eb_elided &&
           a.mme_eb_deferred == b.mme_eb_deferred && a.roce_inchain_ar_count == b.roce_inchain_ar_count;
}

inline ::ge::PreparedChain chain_at(const ::ge::PreparedChain& owner, const ::ge::CompiledChainImages& c,
                                    const HostEcbSlice& at) {
    const size_t        mme = mme_offset(c);
    ::ge::PreparedChain p;
    p.owner_scal         = owner.owner_scal;
    p.owner_instance_id  = owner.owner_instance_id;
    p.kernel_epoch       = owner.kernel_epoch;
    p.op_count           = c.op_count;
    p.tpc_op_count       = c.tpc_op_count;
    p.mme_op_count       = c.mme_op_count;
    p.barrier_count      = c.barrier_count;
    p.in_chain_sob_reset = c.in_chain_sob_reset;
    p.used_sobs          = c.used_sobs;
    p.tpc_exec_dev_va    = c.tpc_img.empty() ? 0ULL : at.dev_va;
    p.tpc_dyn_core_addr  = at.core_addr;
    p.tpc_stat_chunks    = c.tpc_stat_chunks;
    p.tpc_eng_off_chunks = c.tpc_eng_off_chunks;
    p.tpc_single_static  = c.tpc_single_static;
    p.tpc_image_bytes    = static_cast<uint32_t>(c.tpc_img.size());
    p.mme_exec_dev_va    = c.mme_img.empty() ? 0ULL : at.dev_va + mme;
    p.mme_dyn_core_addr  = at.core_addr + static_cast<uint32_t>(mme);
    p.mme_stat_chunks    = c.mme_stat_chunks;
    p.mme_eng_off_chunks = c.mme_eng_off_chunks;
    p.mme_single_static  = c.mme_single_static;
    p.mme_image_bytes    = static_cast<uint32_t>(c.mme_img.size());
    p.mme_eb_emitted     = c.mme_eb_emitted;
    p.mme_eb_elided      = c.mme_eb_elided;
    p.mme_eb_deferred    = c.mme_eb_deferred;
    return p;
}

// ------------------------------------------------------------------------------------------------------ relocations

// A copy of a list whose copied words are numbers that name them: word g of the list is kWordTag + g, the first
// coordinate of dimension d of operator i starts at kBoxTag + (5 i + d) * kBoxStep. Two sets, no number in both.
class ProbeList {
public:
    static constexpr std::array<uint32_t, 2u> kWordTag{0xA5000000u, 0xC7000000u}, kBoxTag{0x53000000u, 0x6B000000u};
    static constexpr uint32_t                 kBoxStep = 1u << 14u;

    ProbeList(const Ops& ops, const ListShape& list, const ShapeBook& book, const std::vector<uint32_t>& first,
              uint32_t set)
        : ops_(ops), set_(set) {
        for (uint32_t i = 0u; i < ops_.size(); ++i) {
            if (ops_[i].engine_group == ::ge::kScalGroupTpc) {
                name_tpc(ops_[i].tpc, i, first[i]);
            } else {
                name_mme(ops_[i], book, list.shapes[i], first[i]);
            }
        }
    }
    const Ops& ops() const noexcept { return ops_; }

private:
    uint32_t word(uint32_t g) const noexcept { return kWordTag[set_] + g; }
    uint64_t address(uint32_t g) const noexcept { return uint64_t(word(g + 1u)) << 32u | word(g); }

    void name_tpc(::ge::TpcLaunchParams& p, uint32_t i, uint32_t g) const {
        for (auto& t : p.tensors) {
            std::array<uint32_t, kTensorWords> w;
            for (uint32_t& v : w) v = word(g++);
            std::memcpy(&t, w.data(), sizeof(t));
        }
        for (uint32_t& s : p.srfs) s = word(g++);
        for (uint32_t d = 0u; d < 5u; ++d) p.base_cord[d] = kBoxTag[set_] + (5u * i + d) * kBoxStep;
    }

    // An address is named in the job of engine 0; the delta of engine 1 gives that job's name there.
    void name_mme(::ge::ChainOpSpec& op, const ShapeBook& book, uint32_t shape, uint32_t g) {
        const MmeShape& s = book.mme_shape(shape);
        const MmeForm&  f = book.mme_form(shape);
        tmpls_.push_back(s.tmpl);
        ::ge::MmeDescriptorTemplate& t = tmpls_.back();
        t.delta_a = t.delta_b = t.delta_c = 0;
        op.mme_tmpl   = &t;
        op.mme_addr_a = address(g + f.addr_at[0]);
        op.mme_addr_b = address(g + f.addr_at[1]);
        op.mme_addr_c = address(g + f.addr_at[2]);
        for (uint32_t e = 0u; e < s.engines; ++e) {
            const uint32_t at = g + e * kDescWords;
            auto&          d  = t.descs[s.desc[e]];
            for (uint32_t w = 0u; w < kDescWords; ++w) {
                if (!is_fixed_word(w, f.sob_at)) d.dwords[w] = word(at + w);
            }
            d.delta_a = static_cast<int64_t>(address(at + f.addr_at[0]) - op.mme_addr_a);
            d.delta_b = static_cast<int64_t>(address(at + f.addr_at[1]) - op.mme_addr_b);
            d.delta_c = static_cast<int64_t>(address(at + f.addr_at[2]) - op.mme_addr_c);
        }
    }

    Ops                                     ops_;
    std::deque<::ge::MmeDescriptorTemplate> tmpls_;
    uint32_t                                set_;
};

// Where every operator's words lie in the image of one structure.
class Relocations {
public:
    // Writes `ops` into the image at `img`, whose operators hold the shapes `held` (kNone: anything).
    BANZ_ECB_PATCH_HOT void write(const Ops& ops, const ListShape& list, const ShapeBook& book,
                                  std::vector<uint32_t>& held, uint8_t* img) const {
        for (uint32_t i = 0u; i < sites_.size(); ++i) {
            const uint32_t           shape = list.shapes[i];
            const ::ge::ChainOpSpec& op    = ops[i];
            const bool               tpc   = op.engine_group == ::ge::kScalGroupTpc;
            if (held[i] != shape) {
                if (tpc) {
                    write_tpc_words(sites_[i], op.tpc, img);
                } else {
                    write_mme_words(sites_[i], book.mme_shape(shape), img);
                }
                held[i] = shape;
            }
            if (tpc) {
                write_tpc_addresses(sites_[i], op.tpc, img);
            } else {
                write_mme_addresses(sites_[i], op, book.mme_shape(shape), img);
            }
        }
    }

    size_t bytes() const noexcept {
        return addresses_.size() * sizeof(AddressSite) + runs_.size() * sizeof(Run) + boxes_.size() * sizeof(BoxSite) +
               sites_.size() * sizeof(OpSites);
    }
    size_t address_sites() const noexcept { return addresses_.size(); }
    // Test hook: names another address at one place, so that a check of patched images can prove it catches that.
    void plant_wrong_address(size_t i) { std::swap(addresses_.at(i).low, addresses_.at(i).high); }

private:
    friend class RelocationFinder;
    struct AddressSite {
        uint32_t low, high;    // where the halves go
        uint16_t from;         // byte of the tensor in the launch's tensors, or 0, 1, 2 for A, B, C
        uint16_t engine = 0u;  // of a matrix job, in template order
    };
    struct Run {
        uint32_t off;
        uint16_t word, words;
    };
    struct BoxSite {
        uint32_t off, op, box;
    };
    struct OpSites {
        uint32_t address_beg = 0u, address_end = 0u, run_beg = 0u, run_end = 0u, box_beg = 0u, box_end = 0u;
    };

    // A box is written as one register, a burst of eight and one register: where the ten coordinates lie from the first.
    static constexpr uint32_t kBoxBurst = 16u, kBoxLast = 48u, kBoxBytes = 52u;

    static void write_box(const Box& v, uint8_t* at) noexcept {
        put(at, v[0]);
        std::memcpy(at + kBoxBurst, &v[1], 8u * sizeof(uint32_t));
        put(at + kBoxLast, v[9]);
    }

    void write_tpc_words(const OpSites& o, const ::ge::TpcLaunchParams& p, uint8_t* img) const {
        const auto*    tensors = reinterpret_cast<const uint8_t*>(p.tensors.data());
        const uint32_t split   = static_cast<uint32_t>(p.tensors.size()) * kTensorWords;
        for (uint32_t r = o.run_beg; r < o.run_end; ++r) {
            const Run&  run = runs_[r];
            const void* src = run.word < split ? static_cast<const void*>(tensors + 4u * run.word)
                                               : static_cast<const void*>(p.srfs.data() + (run.word - split));
            std::memcpy(img + run.off, src, 4u * run.words);
        }
        BoxWalk box(p);  // boxes_ has every box of the operator, in order
        for (uint32_t b = o.box_beg; b < o.box_end; ++b, box.next()) write_box(box.now(), img + boxes_[b].off);
    }

    void write_mme_words(const OpSites& o, const MmeShape& s, uint8_t* img) const {
        for (uint32_t r = o.run_beg; r < o.run_end; ++r) {
            const Run&  run = runs_[r];
            const auto& d   = s.tmpl.descs[s.desc[run.word / kDescWords]];
            std::memcpy(img + run.off, d.dwords.data() + run.word % kDescWords, 4u * run.words);
        }
    }

    void write_tpc_addresses(const OpSites& o, const ::ge::TpcLaunchParams& p, uint8_t* img) const {
        const auto* tensors = reinterpret_cast<const uint8_t*>(p.tensors.data());
        for (const AddressSite *a = addresses_.data() + o.address_beg, *end = addresses_.data() + o.address_end; a != end; ++a) {
            std::memcpy(img + a->low, tensors + a->from, 4u);
            std::memcpy(img + a->high, tensors + a->from + 4u, 4u);
        }
    }

    void write_mme_addresses(const OpSites& o, const ::ge::ChainOpSpec& op, const MmeShape& s, uint8_t* img) const {
        const std::array<uint64_t, 3u> abc{op.mme_addr_a, op.mme_addr_b, op.mme_addr_c};
        for (const AddressSite *a = addresses_.data() + o.address_beg, *end = addresses_.data() + o.address_end; a != end; ++a) {
            const uint64_t va = abc[a->from] + s.delta[a->engine][a->from];
            put(img + a->low, static_cast<uint32_t>(va));
            put(img + a->high, static_cast<uint32_t>(va >> 32u));
        }
    }

    std::vector<AddressSite> addresses_;
    std::vector<Run>         runs_;
    std::vector<BoxSite>     boxes_;
    std::vector<OpSites>     sites_;
};

// Finds the relocations of one structure after another. Its buffers stay, so that a build touches no new memory.
class RelocationFinder {
public:
    // `real` is the compile of `ops`. False: refused, *why says which rule.
    template <class Compile>
    bool find(const Ops& ops, const ListShape& list, const ShapeBook& book, const ::ge::CompiledChainImages& real,
              Compile&& compile, Relocations& out, std::string* why) {
        count_words(ops, list, book);
        if (words_ >= 0x01000000u || ops.size() * 5u * ProbeList::kBoxStep >= 0x10000000u) return no(why, "too long");
        if (real.tpc_img.size() % 4u != 0u || real.mme_img.size() % 4u != 0u) return no(why, "image is not whole words");
        std::string err;
        for (uint32_t set = 0u; set < 2u; ++set) {
            const ProbeList probe(ops, list, book, first_, set);
            if (!compile(probe.ops(), probe_out_, &err)) return no(why, "probe compile: " + err);
            if (!same_frame(real, probe_out_)) return no(why, "a copied word changes the chain's frame");
            img_[set].resize(image_bytes(probe_out_));
            place_image(probe_out_, img_[set].data());
        }
        if (!scan(ops, img_[0], img_[1])) return no(why, "a changed word names nothing");
        if (!sort_sites(ops, list, book)) return no(why, "a word has no place");
        out.addresses_ = addresses_;  // copies, just as long as they need to be
        out.runs_      = runs_;
        out.boxes_     = boxes_;
        out.sites_     = sites_;
        std::vector<uint32_t> held(ops.size(), kNone);
        out.write(ops, list, book, held, img_[0].data());
        return image_equals(real, img_[0].data()) || no(why, "the patched image is not the compiled one");
    }

private:
    using Image       = std::vector<uint8_t>;
    using AddressSite = Relocations::AddressSite;
    using Run         = Relocations::Run;
    using BoxSite     = Relocations::BoxSite;
    using OpSites     = Relocations::OpSites;
    static constexpr uint32_t kBoxBurst = Relocations::kBoxBurst, kBoxLast = Relocations::kBoxLast;
    static constexpr uint32_t kBoxBytes = Relocations::kBoxBytes;

    struct Site {
        uint32_t off, word;
    };
    struct Half {
        uint32_t input, half, off;
    };

    static bool no(std::string* why, std::string text) {
        if (why != nullptr) *why = std::move(text);
        return false;
    }

    static uint32_t word_at(const Image& img, size_t off) noexcept {
        uint32_t w = 0u;
        std::memcpy(&w, img.data() + off, sizeof(w));
        return w;
    }

    static uint32_t op_words(const ::ge::ChainOpSpec& op, const ShapeBook& book, uint32_t shape) noexcept {
        if (op.engine_group != ::ge::kScalGroupTpc) return book.mme_shape(shape).engines * kDescWords;
        return static_cast<uint32_t>(op.tpc.tensors.size()) * kTensorWords + static_cast<uint32_t>(op.tpc.srfs.size());
    }

    void count_words(const Ops& ops, const ListShape& list, const ShapeBook& book) {
        first_.assign(1u, 0u);
        op_of_.clear();
        for (uint32_t i = 0u; i < ops.size(); ++i) {
            first_.push_back(first_.back() + op_words(ops[i], book, list.shapes[i]));
            op_of_.resize(first_.back(), i);
        }
        words_ = first_.back();
    }

    bool scan(const Ops& ops, const Image& a, const Image& b) {
        found_.clear();
        boxes_.clear();
        // Most of an image is the same in both: whole blocks are passed over at once.
        constexpr size_t kBlock = 256u;
        const auto same_block = [&](size_t off) {
            return off + kBlock <= a.size() && std::memcmp(a.data() + off, b.data() + off, kBlock) == 0;
        };
        for (size_t off = 0u; off + 4u <= a.size(); off += 4u) {
            while (same_block(off)) off += kBlock;
            if (off + 4u > a.size()) break;
            const uint32_t wa = word_at(a, off), wb = word_at(b, off);
            if (wa == wb) continue;
            const uint32_t g = wa - ProbeList::kWordTag[0];
            if (g < words_ && wb - ProbeList::kWordTag[1] == g) {
                found_.push_back(Site{static_cast<uint32_t>(off), g});
                continue;
            }
            if (!scan_box(ops, a, b, off)) return false;
            off += kBoxBytes - 4u;
        }
        return true;
    }

    bool scan_box(const Ops& ops, const Image& a, const Image& b, size_t off) {
        const uint32_t from = word_at(a, off) - ProbeList::kBoxTag[0], i = from / (5u * ProbeList::kBoxStep);
        if (off + kBoxBytes > a.size() || word_at(b, off) - ProbeList::kBoxTag[1] != from) return false;
        if (i >= ops.size() || ops[i].engine_group != ::ge::kScalGroupTpc) return false;
        ::ge::TpcLaunchParams p;
        for (uint32_t d = 0u; d < 5u; ++d) {
            p.base_cord[d] = ProbeList::kBoxTag[0] + (5u * i + d) * ProbeList::kBoxStep;
            p.grid_size[d] = ops[i].tpc.grid_size[d];
            p.box_size[d]  = ops[i].tpc.box_size[d];
            if (p.grid_size[d] > ProbeList::kBoxStep) return false;
        }
        const Box seen = read_box(a, off);
        uint32_t  box = 0u, below = 1u;  // the number of the box that starts where this one does
        for (uint32_t d = 0u; d < 5u; ++d) {
            box += (seen[2u * d] - p.base_cord[d]) / std::max(1u, p.box_size[d]) * below;
            below *= box_steps(p.grid_size[d], p.box_size[d]);
        }
        if (box >= box_count(p) || box_at(p, box) != seen) return false;
        boxes_.push_back(BoxSite{static_cast<uint32_t>(off), i, box});
        return true;
    }

    static Box read_box(const Image& img, size_t off) noexcept {
        Box v{};
        v[0] = word_at(img, off);
        for (uint32_t c = 1u; c < 9u; ++c) v[c] = word_at(img, off + kBoxBurst + 4u * (c - 1u));
        v[9] = word_at(img, off + kBoxLast);
        return v;
    }

    // Orders what scan() found by operator. False when a word or a box has no place.
    bool sort_sites(const Ops& ops, const ListShape& list, const ShapeBook& book) {
        group_sites(ops.size());
        std::stable_sort(boxes_.begin(), boxes_.end(), [](const BoxSite& x, const BoxSite& y) {
            return x.op != y.op ? x.op < y.op : x.box < y.box;
        });
        addresses_.clear();
        runs_.clear();
        sites_.assign(ops.size(), OpSites{});
        size_t at = 0u, box = 0u;
        for (uint32_t i = 0u; i < ops.size(); ++i) {
            const size_t end = ends_[i];
            OpSites&     o   = sites_[i];
            o.run_beg = static_cast<uint32_t>(runs_.size()), o.address_beg = static_cast<uint32_t>(addresses_.size());
            const MmeForm* f = ops[i].engine_group == ::ge::kScalGroupTpc ? nullptr : &book.mme_form(list.shapes[i]);
            if (!add_op_sites(ops[i], f, i, at, end)) return false;
            o.run_end = static_cast<uint32_t>(runs_.size()), o.address_end = static_cast<uint32_t>(addresses_.size());
            at        = end;
            o.box_beg = static_cast<uint32_t>(box);
            const uint32_t n = f == nullptr ? box_count(ops[i].tpc) : 0u;
            for (uint32_t k = 0u; k < n; ++k, ++box) {
                if (box >= boxes_.size() || boxes_[box].op != i || boxes_[box].box != k) return false;
            }
            o.box_end = static_cast<uint32_t>(box);
        }
        return at == found_.size() && box == boxes_.size();
    }

    // Puts the sites of each operator together, in image order, and notes where each operator's sites end.
    void group_sites(size_t n_ops) {
        ends_.assign(n_ops + 1u, 0u);
        for (const Site& s : found_) ++ends_[op_of_[s.word] + 1u];
        for (size_t i = 0u; i < n_ops; ++i) ends_[i + 1u] += ends_[i];
        sorted_.resize(found_.size());
        for (const Site& s : found_) sorted_[ends_[op_of_[s.word]]++] = s;
        found_.swap(sorted_);
    }

    // The places found_[beg, end) of operator `i` as runs and address pairs; `f` is null for a TPC launch.
    bool add_op_sites(const ::ge::ChainOpSpec& op, const MmeForm* f, uint32_t i, size_t beg, size_t end) {
        const uint32_t n      = first_[i + 1u] - first_[i];
        const uint32_t block  = f == nullptr ? static_cast<uint32_t>(op.tpc.tensors.size()) * kTensorWords : kDescWords;
        const uint32_t inputs = f == nullptr ? static_cast<uint32_t>(op.tpc.tensors.size()) : 3u * f->engines;
        seen_.assign(n, 0u);
        halves_.clear();
        for (size_t s = beg; s < end; ++s) {
            const uint32_t w = found_[s].word - first_[i], off = found_[s].off;
            seen_[w]         = 1u;
            uint32_t   half  = 0u;
            const auto input = address_input(f, w, block, half);
            if (input != kNone) halves_.push_back({input, half, off});
            Run* const last = s > beg ? &runs_.back() : nullptr;
            if (last != nullptr && off == last->off + 4u * last->words && w == uint32_t(last->word) + last->words &&
                w % block != 0u) {
                ++last->words;
            } else {
                runs_.push_back(Run{off, static_cast<uint16_t>(w), 1u});
            }
        }
        for (uint32_t w = 0u; w < n; ++w) {
            if (seen_[w] == 0u && (f == nullptr || !is_fixed_word(w % kDescWords, f->sob_at))) return false;
        }
        return add_addresses(f == nullptr, inputs);
    }

    // Pairs the halves of each input as they follow each other in the image. False: a half alone.
    bool add_addresses(bool tpc, uint32_t inputs) {
        std::stable_sort(halves_.begin(), halves_.end(), [](const Half& x, const Half& y) {
            return x.input != y.input ? x.input < y.input : x.half < y.half;
        });
        size_t at = 0u;
        for (uint32_t k = 0u; k < inputs; ++k) {
            const auto count = [&](uint32_t half) {
                const size_t from = at;
                while (at < halves_.size() && halves_[at].input == k && halves_[at].half == half) ++at;
                return at - from;
            };
            const size_t lows = at, n = count(0u);
            if (count(1u) != n) return false;
            for (size_t c = lows; c < lows + n; ++c) {
                addresses_.push_back(AddressSite{halves_[c].off, halves_[c + n].off,
                                                 static_cast<uint16_t>(tpc ? k * sizeof(::ge::BlockTpcTensor) : k % 3u),
                                                 static_cast<uint16_t>(tpc ? 0u : k / 3u)});
            }
        }
        return at == halves_.size();
    }

    // The address word `w` is a half of, else kNone.
    static uint32_t address_input(const MmeForm* f, uint32_t w, uint32_t block, uint32_t& half) noexcept {
        if (f == nullptr) {
            half = w % kTensorWords;
            return w < block && half < 2u ? w / kTensorWords : kNone;
        }
        for (uint32_t k = 0u; k < 3u; ++k) {
            half = w % kDescWords - f->addr_at[k];
            if (half < 2u) return 3u * (w / kDescWords) + k;
        }
        return kNone;
    }

    std::array<Image, 2u>     img_;     // the two probe compiles
    ::ge::CompiledChainImages probe_out_;
    std::vector<uint32_t>     first_;   // number of each operator's first word
    std::vector<uint32_t>     op_of_;   // operator of each word
    std::vector<Site>         found_, sorted_;
    std::vector<size_t>       ends_;    // where each operator's sites end
    std::vector<uint8_t>      seen_;    // of an operator's words
    std::vector<Half>         halves_;  // of an operator's addresses
    std::vector<AddressSite>  addresses_;
    std::vector<Run>          runs_;
    std::vector<BoxSite>      boxes_;
    std::vector<OpSites>      sites_;
    uint32_t                  words_ = 0u;
};

// ------------------------------------------------------------------------------------------------- template store

// Card visible memory cut into pieces that join again when they come back, so that images of any size fit in turn.
class SlicePool {
public:
    static constexpr size_t kBlockBytes = 8u << 20u, kGrain = 4096u;

    HostEcbArena& arena() noexcept { return arena_; }

    HostEcbSlice take(size_t bytes) {
        const size_t need = static_cast<size_t>(chain_align_up(bytes, kGrain));
        if (bytes == 0u || need > kBlockBytes) return {};
        for (Block& b : blocks_) {
            for (auto it = b.free.begin(); it != b.free.end(); ++it) {
                if (it->second >= need) return cut(b, it, need);
            }
        }
        const HostEcbSlice whole = arena_.alloc(kBlockBytes);
        if (!whole.valid()) return {};
        blocks_.push_back(Block{whole, {{0u, kBlockBytes}}});
        return cut(blocks_.back(), blocks_.back().free.begin(), need);
    }

    void give(const HostEcbSlice& s) {
        for (Block& b : blocks_) {
            if (s.host_ptr < b.whole.host_ptr || s.host_ptr >= b.whole.host_ptr + b.whole.bytes) continue;
            auto it = b.free.emplace(static_cast<size_t>(s.host_ptr - b.whole.host_ptr), s.bytes).first;
            used_ -= s.bytes;
            const auto after = std::next(it);
            if (after != b.free.end() && it->first + it->second == after->first) {
                it->second += after->second;
                b.free.erase(after);
            }
            if (it == b.free.begin()) return;
            const auto before = std::prev(it);
            if (before->first + before->second != it->first) return;
            before->second += it->second;
            b.free.erase(it);
            return;
        }
    }

    size_t used_bytes() const noexcept { return used_; }

private:
    using FreeMap = std::map<size_t, size_t>;  // offset, bytes
    struct Block {
        HostEcbSlice whole;
        FreeMap      free;
    };

    HostEcbSlice cut(Block& b, FreeMap::iterator it, size_t need) {
        const size_t off = it->first, left = it->second - need;
        b.free.erase(it);
        if (left != 0u) b.free.emplace(off + need, left);
        used_ += need;
        return HostEcbSlice{b.whole.host_ptr + off, b.whole.dev_va + off, b.whole.core_addr + static_cast<uint32_t>(off),
                            static_cast<uint32_t>(need)};
    }

    HostEcbArena      arena_;
    std::deque<Block> blocks_;
    size_t            used_ = 0u;
};

struct TemplateStats {
    uint64_t hits    = 0u;
    uint64_t misses  = 0u;  // no template of this structure
    uint64_t busy    = 0u;  // every image of it may still be read, and no room for one more
    uint64_t built   = 0u;
    uint64_t copies  = 0u;  // images made beside a busy one
    uint64_t refused = 0u;  // structures no template can stand in for
    uint64_t evicted = 0u;
    uint64_t no_room = 0u;
};

// How often each structure was asked for lately. A build costs many compiles and about half the structures of recorded
// router picks never come again, so a template is only made for a structure asked for a few times, and once memory is
// full only for one asked for more often than the one that would have to go.
class AskCounts {
public:
    void note(uint64_t key) noexcept {
        if (++asks_ % counts_.size() == 0u) {
            for (uint8_t& c : counts_) c = static_cast<uint8_t>(c / 2u);
        }
        uint8_t& c = counts_[key % counts_.size()];
        if (c < 255u) ++c;
    }
    uint32_t of(uint64_t key) const noexcept { return counts_[key % counts_.size()]; }

private:
    std::vector<uint8_t> counts_ = std::vector<uint8_t>(16384u, uint8_t(0u));  // about 200 steps of 80 chains
    uint64_t             asks_   = 0u;
};

// Templates by structure, least recently used out first, all images within the arena's cap.
class TemplateStore {
public:
    static constexpr uint32_t kMostImages = 8u;  // of one template: a layer's chain starts while earlier layers' run

    HostEcbArena& arena() noexcept { return pool_.arena(); }

    // The chain to launch `ops` with, its image patched, or nullptr: compile. The caller then tells the launch's
    // completion target with launched(), or not_launched(). done(target): is that launch over?
    template <class Done>
    const ::ge::PreparedChain* take(uint64_t key, const ListShape& list, const Ops& ops,
                                    const ::ge::ChainBuildOptions& opts, const ShapeBook& book, Done&& done) {
        const auto it = by_key_.find(key);
        if (it == by_key_.end() || !same_options(it->second->opts, opts) || !list.same_structure(it->second->rows)) {
            return ++stats_.misses, nullptr;
        }
        Template& t  = *it->second;
        Image*    im = idle_image(t, done);
        if (im == nullptr) im = copy_image(t, done);
        if (im == nullptr) return ++stats_.busy, nullptr;
        t.relocations.write(ops, list, book, im->held, im->at.host_ptr);
        im->target = kInFlight;
        order_.splice(order_.begin(), order_, it->second);
        taken_    = im;
        taken_of_ = &t;
        ++t.hits;
        ++stats_.hits;
        return &im->chain;
    }

    // What take() gave last: its template's hits, and whether its bytes are those of a compile.
    uint64_t taken_hits() const noexcept { return taken_of_ != nullptr ? taken_of_->hits : 0u; }
    bool     taken_equals(const ::ge::CompiledChainImages& c) const noexcept {
        return taken_ != nullptr && c.tpc_img.size() == taken_->chain.tpc_image_bytes &&
               c.mme_img.size() == taken_->chain.mme_image_bytes && image_equals(c, taken_->at.host_ptr);
    }
    void launched(uint64_t target) noexcept {
        if (taken_ != nullptr) taken_->target = target;
        taken_ = nullptr;
    }
    void not_launched() noexcept { launched(0u); }

    bool known_refused(uint64_t key) const { return refused_.count(key) != 0u; }

    // The structure whose template goes next when memory is full; 0: none has to go, or none that still answers.
    uint64_t next_to_go() const noexcept {
        return stats_.evicted != 0u && !order_.empty() && order_.back().live ? order_.back().key : 0u;
    }

    // Compiles the template of `ops` and gives it its first image. `owner`: the card's facts.
    template <class Compile, class Done>
    bool build(const ::ge::PreparedChain& owner, uint64_t key, const ListShape& list, const Ops& ops,
               const ::ge::ChainBuildOptions& opts, const ShapeBook& book, Compile&& compile, Done&& done) {
        if (by_key_.count(key) != 0u) return false;
        ::ge::CompiledChainImages& c = compiled_;
        Template                   t;
        last_refusal_.clear();
        if (!compile(ops, c, &last_refusal_)) return refuse(key);
        if (c.mme_eb_elided != list.dropped) return last_refusal_ = "engine barriers follow another rule", refuse(key);
        if (!finder_.find(ops, list, book, c, compile, t.relocations, &last_refusal_)) return refuse(key);
        t.key        = key;
        t.rows       = list.rows;
        t.opts       = opts;
        t.bytes      = image_bytes(c);
        t.mme_offset = mme_offset(c);
        const HostEcbSlice at = room(t.bytes, nullptr, done);
        if (!at.valid()) return ++stats_.no_room, false;
        place_image(c, at.host_ptr);
        t.images.push_back(Image{at, chain_at(owner, c, at), list.shapes, 0u});
        meta_bytes_ += t.meta_bytes();
        order_.push_front(std::move(t));
        by_key_[key] = order_.begin();
        ++stats_.built;
        return true;
    }

    // No template answers any more (the kernels they name were loaded anew); their memory stays under the reuse rule.
    void forget() {
        by_key_.clear();
        refused_.clear();
        for (Template& t : order_) t.live = false;
    }

    size_t               size() const noexcept { return by_key_.size(); }
    size_t               image_bytes_used() const noexcept { return pool_.used_bytes(); }
    size_t               meta_bytes() const noexcept { return meta_bytes_; }
    const TemplateStats& stats() const noexcept { return stats_; }
    const std::string&   last_refusal() const noexcept { return last_refusal_; }
    // Test hook: a wrong relocation in the newest template.
    void plant_wrong_address(size_t i) { order_.front().relocations.plant_wrong_address(i); }

private:
    static constexpr uint64_t kInFlight = std::numeric_limits<uint64_t>::max();
    static constexpr size_t   kMostRefused = 4096u;

    struct Image {
        HostEcbSlice          at;
        ::ge::PreparedChain   chain;
        std::vector<uint32_t> held;         // shape each operator's words are of
        uint64_t              target = 0u;  // completion target of the last launch; 0: none
    };
    struct Template {
        uint64_t                key = 0u;
        std::vector<OpRow>      rows;
        ::ge::ChainBuildOptions opts{};
        Relocations             relocations;
        std::deque<Image>       images;
        size_t                  bytes = 0u, mme_offset = 0u;
        uint64_t                hits  = 0u;
        bool                    live  = true;
        size_t meta_bytes() const noexcept { return relocations.bytes() + rows.size() * sizeof(OpRow); }
    };
    using Order = std::list<Template>;

    bool refuse(uint64_t key) {
        if (refused_.size() >= kMostRefused) refused_.clear();
        refused_.insert(key);
        return ++stats_.refused, false;
    }

    // The reuse rule. A counter only grows, so a target at or below a proven one needs no look.
    template <class Done>
    bool idle(const Image& im, Done&& done) {
        if (im.target <= proven_) return true;
        if (im.target == kInFlight || !done(im.target)) return false;
        proven_ = im.target;
        return true;
    }

    // The image launched longest ago, when the card is done with it.
    template <class Done>
    Image* idle_image(Template& t, Done&& done) {
        const auto it = std::min_element(t.images.begin(), t.images.end(),
                                         [](const Image& a, const Image& b) { return a.target < b.target; });
        return it != t.images.end() && idle(*it, done) ? &*it : nullptr;
    }

    // One more image, copied from a busy one (the card only reads images, so its bytes stand still).
    template <class Done>
    Image* copy_image(Template& t, Done&& done) {
        if (t.images.size() >= kMostImages) return nullptr;
        const HostEcbSlice at = room(t.bytes, &t, done);
        if (!at.valid()) return nullptr;
        const Image& from = t.images.back();
        std::memcpy(at.host_ptr, from.at.host_ptr, t.bytes);
        Image im{at, from.chain, from.held, 0u};
        if (im.chain.has_tpc()) im.chain.tpc_exec_dev_va = at.dev_va;
        if (im.chain.has_mme()) im.chain.mme_exec_dev_va = at.dev_va + t.mme_offset;
        im.chain.tpc_dyn_core_addr = at.core_addr;
        im.chain.mme_dyn_core_addr = at.core_addr + static_cast<uint32_t>(t.mme_offset);
        t.images.push_back(std::move(im));
        ++stats_.copies;
        return &t.images.back();
    }

    // Memory for an image: free, new, or that of the least recently used idle templates (never of `keep`).
    template <class Done>
    HostEcbSlice room(size_t bytes, const Template* keep, Done&& done) {
        HostEcbSlice at = pool_.take(bytes);
        while (!at.valid() && evict(keep, done)) at = pool_.take(bytes);
        return at;
    }

    template <class Done>
    bool evict(const Template* keep, Done&& done) {
        for (auto it = order_.end(); it != order_.begin();) {
            --it;
            const auto free = [&](const Image& im) { return idle(im, done); };
            if (&*it == keep || !std::all_of(it->images.begin(), it->images.end(), free)) continue;
            for (const Image& im : it->images) pool_.give(im.at);
            meta_bytes_ -= it->meta_bytes();
            if (it->live) by_key_.erase(it->key);
            order_.erase(it);
            ++stats_.evicted;
            return true;
        }
        return false;
    }

    SlicePool                                     pool_;
    RelocationFinder                              finder_;
    ::ge::CompiledChainImages                     compiled_;  // of the last build
    Order                                         order_;  // most recently used first
    std::unordered_map<uint64_t, Order::iterator> by_key_;
    std::unordered_set<uint64_t>                  refused_;
    Image*                                        taken_      = nullptr;
    Template*                                     taken_of_   = nullptr;
    uint64_t                                      proven_     = 0u;  // the highest target known done
    size_t                                        meta_bytes_ = 0u;
    TemplateStats                                 stats_;
    std::string                                   last_refusal_;
};

}  // namespace ecb_patch

// The templates of one loop on one card. `Card` is ::ge::DirectScalCard, or a stand in for host tests with an
// open_image_memory (stage1_images.hpp) of its own.
template <class Card>
class CmEcbPatch {
public:
    using Ops = ecb_patch::Ops;
    static constexpr size_t   kMaxBytes          = 64u << 20u;  // card visible host memory default (64 MiB)
    static constexpr uint64_t kCheckedHits       = 2000u;       // of a start, compared with a fresh compile
    static constexpr uint64_t kCheckedOfTemplate = 2u;
    static constexpr uint32_t kAsksForTemplate   = 3u;

    static size_t pool_bytes() noexcept {
        static const size_t v = []() -> size_t {
            const char* s = std::getenv("BANZ_CORE_CM_ECB_POOL_MIB");
            if (s == nullptr || s[0] < '0' || s[0] > '9') return kMaxBytes;
            char*               end = nullptr;
            const unsigned long mib = std::strtoul(s, &end, 10);
            if (end == s || *end != '\0') return kMaxBytes;
            const unsigned long clamped = mib < 64ul ? 64ul : (mib > 512ul ? 512ul : mib);
            return static_cast<size_t>(clamped) << 20u;
        }();
        return v;
    }

    // To be called before the first layer of a step and whenever a plan is built: matrix templates may be others behind
    // the same pointers.
    void renew_plans() noexcept {
        if (book_ != nullptr) book_->renew_plans();
        renewed_ = true;
    }

    // Launches `ops` from the template of their structure after the table copy `table_copy` (0: none pending; set to 0
    // once it is done). False: the caller compiles and launches `ops` itself, exactly as without templates.
    bool launch(Card& dev, const CmEcbSignature& sig, const Ops& ops, const ::ge::ChainBuildOptions& opts,
                uint64_t& table_copy) {
        const bool timed = ++launches_ % kTimedOf == 0u;
        const auto t0    = timed ? Clock::now() : Clock::time_point{};
        if (!bind(dev) || !reader_.read(ops, opts, *book_, list_)) return ++unknown_, false;
        const uint64_t key = key_of(sig, list_.hash);
        asked_.note(key);
        const auto* p = store_->take(key, list_, ops, opts, *book_, done_on(dev));
        if (p == nullptr) return want(key, ops, opts), false;
        if (timed) hit_us_ += us(t0, Clock::now()), ++timed_;
        if (must_check() && !check(dev, ops, opts)) return store_->not_launched(), false;
        if (table_copy != 0u) {
            if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, table_copy, 5000.0, nullptr)) return store_->not_launched(), false;
            table_copy = 0u;
        }
        // A launch that fails tells no target: the card may have seen it, so the image is never written again.
        if (!dev.launch_chain_async(*p, nullptr)) return false;
        store_->launched(dev.last_async_chain_target());
        if (const uint64_t n = store_->stats().hits; n == kFirstLine || n % kEveryLine == 0u) say(dev.module_id());
        return true;
    }

    // Builds the template launch() last asked for, if any. To be called once a layer's chains are out: the card has work
    // then, and a build costs three compiles and a scan of their images, about as much as 15 compiles.
    void prepare(Card& dev) {
        if (wanted_key_ == 0u || !bind(dev) || !open_memory(dev)) return;
        const auto     t0  = Clock::now();
        const uint64_t key = std::exchange(wanted_key_, 0u);
        if (!reader_.read(wanted_, wanted_opts_, *book_, list_)) return;
        ::ge::PreparedChain owner;
        owner.owner_scal        = dev.scal_handle();
        owner.owner_instance_id = dev.scal_instance_id();
        owner.kernel_epoch      = dev.kernel_epoch();
        const auto compile = [&](const Ops& ops, ::ge::CompiledChainImages& out, std::string* err) {
            return dev.compile_temp_images(ops, wanted_opts_, out, err);
        };
        store_->build(owner, key, list_, wanted_, wanted_opts_, *book_, compile, done_on(dev));
        build_us_ += us(t0, Clock::now());
    }

    // Drops every template and its memory; the card must be open and idle.
    void clear() {
        if (store_ != nullptr && store_->stats().hits != 0u) say(module_);
        store_.reset();
        book_.reset();
        wanted_key_ = 0u;
    }

    const ecb_patch::TemplateStore* store() const noexcept { return store_.get(); }
    ecb_patch::TemplateStore*       store() noexcept { return store_.get(); }
    uint64_t                        checked() const noexcept { return checked_; }
    uint64_t                        wrong() const noexcept { return wrong_; }
    uint64_t                        unknown() const noexcept { return unknown_; }
    uint64_t                        built() const noexcept { return store_ != nullptr ? store_->stats().built : 0u; }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr uint64_t kFirstLine = 2000u, kEveryLine = 40000u;  // launches
    static constexpr uint64_t kTimedOf   = 16u;                         // one launch of so many is timed

    static double us(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    }
    static auto done_on(Card& dev) {
        return [&dev](uint64_t target) { return dev.compute_done(target); };
    }
    static uint64_t key_of(const CmEcbSignature& s, uint64_t layout) noexcept {
        const uint64_t h = ecb_patch::mix(ecb_patch::mix(layout, uint64_t(s.rows_bucket) << 32u | s.active_slots),
                                          uint64_t(s.phase) << 8u | s.mode);
        return h == 0u ? 1u : h;
    }

    // The store of this opening of the card; templates made before a kernel was loaded anew are forgotten. False: off,
    // the card gave no memory or a patched image was once not the compiled one.
    bool bind(Card& dev) {
        if (store_ == nullptr || instance_ != dev.scal_instance_id()) {
            store_    = std::make_unique<ecb_patch::TemplateStore>();
            book_     = std::make_unique<ecb_patch::ShapeBook>();
            instance_ = dev.scal_instance_id();
            epoch_    = dev.kernel_epoch();
            module_   = dev.module_id();
            off_ = opened_ = false;
            wanted_key_    = 0u;
        }
        if (epoch_ != dev.kernel_epoch() || (std::exchange(renewed_, false) && code_loads_changed())) {
            store_->forget();
            epoch_      = dev.kernel_epoch();
            wanted_key_ = 0u;
        }
        return !off_;
    }

    // Whether the kernel texts a cold core loads at once (banz/tpc_code_load.hpp) are others than the last time: their
    // commands are part of the layout.
    bool code_loads_changed() {
        ::ge::TpcCodeRegions now = ::ge::tpc_code_regions_snapshot();
        if (now == code_) return false;
        const auto same = [](const ::ge::TpcCodeRegion& a, const ::ge::TpcCodeRegion& b) {
            return a.text_va == b.text_va && a.text_bytes == b.text_bytes;
        };
        const bool changed = !code_ || !now || !std::equal(now->begin(), now->end(), code_->begin(), code_->end(), same);
        code_              = std::move(now);
        return changed;
    }

    bool open_memory(Card& dev) {
        if (opened_) return true;
        std::string err;
        opened_ = open_image_memory(dev, store_->arena(), ecb_patch::SlicePool::kBlockBytes, pool_bytes(), &err);
        off_    = !opened_;
        if (off_) std::fprintf(stderr, "[WARN] expert chain templates off: %s\n", err.c_str());
        return opened_;
    }

    // Keeps one unknown list for prepare(). Its matrix templates are named by the book's copies: the plan that owns the
    // caller's may be gone by then.
    void want(uint64_t key, const Ops& ops, const ::ge::ChainBuildOptions& opts) {
        if (wanted_key_ != 0u || asked_.of(key) < kAsksForTemplate || store_->known_refused(key)) return;
        const uint64_t loser = store_->next_to_go();
        if (loser != 0u && asked_.of(loser) >= asked_.of(key)) return;
        wanted_      = ops;
        wanted_opts_ = opts;
        wanted_key_  = key;
        for (size_t i = 0u; i < wanted_.size(); ++i) {
            if (wanted_[i].mme_tmpl != nullptr) wanted_[i].mme_tmpl = &book_->mme_shape(list_.shapes[i]).tmpl;
        }
    }

    bool must_check() const noexcept {
        return checked_ < kCheckedHits || store_->taken_hits() <= kCheckedOfTemplate || !list_.proven;
    }

    // The image just patched against a compile of the same list. A difference turns templates off for good.
    bool check(Card& dev, const Ops& ops, const ::ge::ChainBuildOptions& opts) {
        const bool first = checked_++ == 0u;
        if (dev.compile_temp_images(ops, opts, fresh_, nullptr) && store_->taken_equals(fresh_)) {
            for (size_t i = 0u; i < ops.size(); ++i) {
                const uint32_t id = list_.shapes[i];
                (ops[i].engine_group == ::ge::kScalGroupTpc ? book_->tpc_shape(id).proven : book_->mme_shape(id).proven) = true;
            }
            if (first) {
                std::fprintf(stderr, "[INFO] expert chain templates on module %u: first patched image equals its compile, "
                                     "%zu bytes\n", dev.module_id(), fresh_.tpc_img.size() + fresh_.mme_img.size());
            }
            return true;
        }
        ++wrong_;
        off_ = true;
        std::fprintf(stderr, "[ERROR] expert chain template differs from its compile: templates off, compiled\n");
        return false;
    }

    void say(uint32_t module) const {
        const ecb_patch::TemplateStats& s = store_->stats();
        const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
        const auto avg = [](double sum, uint64_t n) { return n != 0u ? sum / static_cast<double>(n) : 0.0; };
        std::fprintf(stderr,
                     "[STATS] expert chain templates on module %u: hits=%llu misses=%llu busy=%llu unknown=%llu | us: "
                     "patch=%.1f build=%.0f | templates=%zu copies=%llu evicted=%llu refused=%llu no_room=%llu "
                     "MiB=%.1f+%.1f shapes=%zu checked=%llu wrong=%llu\n",
                     module, ull(s.hits), ull(s.misses), ull(s.busy), ull(unknown_), avg(hit_us_, timed_),
                     avg(build_us_, s.built + s.refused), store_->size(), ull(s.copies), ull(s.evicted), ull(s.refused),
                     ull(s.no_room), static_cast<double>(store_->image_bytes_used()) / 1048576.0,
                     static_cast<double>(store_->meta_bytes()) / 1048576.0, book_->size(), ull(checked_), ull(wrong_));
    }

    std::unique_ptr<ecb_patch::TemplateStore> store_;
    std::unique_ptr<ecb_patch::ShapeBook>     book_;
    ecb_patch::ListReader                     reader_;
    ecb_patch::ListShape                      list_;
    Ops                                       wanted_;
    ::ge::ChainBuildOptions                   wanted_opts_{};
    uint64_t                                  wanted_key_ = 0u;
    ::ge::CompiledChainImages                 fresh_;
    ::ge::TpcCodeRegions                      code_;
    ecb_patch::AskCounts                      asked_;
    uint64_t                                  instance_ = 0u, epoch_ = 0u, checked_ = 0u, wrong_ = 0u, unknown_ = 0u;
    uint32_t                                  module_ = 0u;
    uint64_t                                  launches_ = 0u, timed_ = 0u;
    bool                                      opened_ = false, off_ = false, renewed_ = true;
    double                                    hit_us_ = 0.0, build_us_ = 0.0;
};

}  // namespace banz::core::experts
