#pragma once
// Prompt launch capture for the Qwen4 runner: one hash per call of the three prompt launch routines
// (prefill flash, batched TPC group, batched MME group), so a prompt piece can be compared before and
// after it moves onto the parts registry. Compiled in only with -DBANZ_QWEN4_PROMPT_CAPTURE; without it
// BANZ_QWEN4_PROMPT_NOTE expands to nothing and the runner binary is unchanged.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

namespace banz::parts::qwen4 {

constexpr uint64_t kCaptureSeed = 14695981039346656037ULL;

inline uint64_t capture_fold(uint64_t h, const void* p, std::size_t n) noexcept {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

template <class T>
uint64_t capture_pod(uint64_t h, const T& v) noexcept {
    static_assert(std::is_integral_v<T> || std::is_enum_v<T>, "capture only padding-free scalars");
    return capture_fold(h, &v, sizeof(v));
}

enum class PromptRoutine : uint8_t { Flash = 1, TpcGroup = 2, MmeGroup = 3 };

inline const char* prompt_routine_name(PromptRoutine r) noexcept {
    switch (r) {
        case PromptRoutine::Flash: return "flash";
        case PromptRoutine::TpcGroup: return "tpc_grp";
        case PromptRoutine::MmeGroup: return "mme_grp";
    }
    return "unknown";
}

struct PromptCaptureRow {
    PromptRoutine routine;
    std::string tag;
    uint64_t hash;
};

// Keeps every row in call order; with a sink each row is also written as one line.
class PromptCapture {
public:
    explicit PromptCapture(std::FILE* sink = nullptr) noexcept : sink_(sink) {}
    void add(PromptRoutine r, const char* tag, uint64_t h) {
        rows_.push_back({r, tag ? tag : "", h});
        if (sink_ == nullptr) return;
        std::fprintf(sink_, "[PROMPT-CAPTURE] %zu %s %s %016llx\n", rows_.size() - 1u, prompt_routine_name(r),
                     rows_.back().tag.c_str(), static_cast<unsigned long long>(h));
    }
    const std::vector<PromptCaptureRow>& rows() const noexcept { return rows_; }
    void clear() noexcept { rows_.clear(); }
    uint64_t digest() const noexcept {
        uint64_t h = capture_pod(kCaptureSeed, static_cast<uint32_t>(rows_.size()));
        for (const auto& row : rows_) {
            h = capture_pod(h, row.routine);
            h = capture_fold(h, row.tag.data(), row.tag.size());
            h = capture_pod(h, row.hash);
        }
        return h;
    }

private:
    std::FILE* sink_;
    std::vector<PromptCaptureRow> rows_;
};

inline PromptCapture& prompt_capture_global() {
    static PromptCapture capture(stderr);
    return capture;
}

// Group hash: op count, then each op's own hash in order.
template <class Op, class PerOp>
uint64_t hash_prompt_ops(const std::vector<Op>& ops, PerOp per_op) noexcept {
    uint64_t h = capture_pod(kCaptureSeed, static_cast<uint32_t>(ops.size()));
    for (const auto& op : ops) h = capture_pod(h, static_cast<uint64_t>(per_op(op)));
    return h;
}

// One batched MME op: shape and the three VAs (the same fields as the runner's group cache key).
template <class MmeOp>
uint64_t hash_prompt_mme_op(const MmeOp& op) noexcept {
    uint64_t h = kCaptureSeed;
    h = capture_pod(h, op.m_pad); h = capture_pod(h, op.k); h = capture_pod(h, op.n);
    h = capture_pod(h, op.a);     h = capture_pod(h, op.b); h = capture_pod(h, op.c);
    return h;
}

// Flash arguments that pick the launch; card and cache pointers and the timeout are left out.
template <class FlashArgs>
uint64_t hash_prompt_flash_args(const FlashArgs& fa) noexcept {
    uint64_t h = kCaptureSeed;
    h = capture_pod(h, fa.flash_kernel_va);    h = capture_pod(h, fa.enabled);
    h = capture_pod(h, fa.prefer_fp8);         h = capture_pod(h, fa.exp2_poly);
    h = capture_pod(h, fa.sm1p_kernel_va);     h = capture_pod(h, fa.single_pass_softmax);
    h = capture_pod(h, fa.use_resident_template);
    h = capture_pod(h, fa.resident_max_template_tiles);
    h = capture_pod(h, fa.resident_double_buffer);
    h = capture_pod(h, fa.int4_kv_swizzled);   h = capture_pod(h, fa.kv_is_bf16_linear);
    h = capture_pod(h, fa.kv_is_pure3bit);     h = capture_pod(h, fa.kv_is_paged);
    h = capture_pod(h, fa.block_tokens);       h = capture_pod(h, fa.num_blocks);
    h = capture_pod(h, fa.max_blocks);         h = capture_pod(h, fa.block_table_va);
    h = capture_pod(h, fa.use_fwht);           h = capture_pod(h, fa.use_qo_fwht);
    h = capture_pod(h, fa.qsa_slot);           h = capture_pod(h, fa.h_q);
    h = capture_pod(h, fa.h_kv);               h = capture_pod(h, fa.t_q);
    h = capture_pod(h, fa.q_offset);           h = capture_pod(h, fa.t_kv);
    h = capture_pod(h, fa.chunk_q);            h = capture_pod(h, fa.q_bf16_va);
    h = capture_pod(h, fa.k_va);               h = capture_pod(h, fa.k_scales_va);
    h = capture_pod(h, fa.v_va);               h = capture_pod(h, fa.v_scales_va);
    h = capture_pod(h, fa.out_bf16_va);        h = capture_pod(h, fa.sram_base);
    h = capture_pod(h, fa.sram_budget);        h = capture_pod(h, fa.sram_total_end);
    h = capture_pod(h, fa.pinned_base);        h = capture_pod(h, fa.pinned_bytes);
    return h;
}

}  // namespace banz::parts::qwen4

#ifdef BANZ_QWEN4_PROMPT_CAPTURE
#define BANZ_QWEN4_PROMPT_NOTE(routine, tag, hash_expr) \
    ::banz::parts::qwen4::prompt_capture_global().add((routine), (tag), (hash_expr))
#else
#define BANZ_QWEN4_PROMPT_NOTE(routine, tag, hash_expr) ((void)0)
#endif
