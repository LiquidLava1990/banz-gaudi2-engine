// SPDX-License-Identifier: Apache-2.0
// Model-agnostic lean sink attention switch (banz/core/attention/sink_lean.hpp).
#include "banz/core/attention/sink_lean.hpp"

#include "banz/core/attention/kv_page_fp4.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/step_executor.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::attention {
namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

constexpr int32_t  kFlagSoftcap          = 1 << 17;
constexpr int32_t  kFlagSharedKv         = 1 << 18;
constexpr int32_t  kMaxDq                = 10 * 64;
constexpr int32_t  kMaxDv                = 8 * 64;
constexpr int32_t  kLeanWidth            = 512;
constexpr uint32_t kProvenHeadsPerMember = 4u;
constexpr uint32_t kProvenRowsPerMember  = 1u;
constexpr uint64_t kLoadPlaceholderVa    = 0x1000ull;

enum SinkTensor : size_t {
    kQ, kKCache, kVCache, kBlockTables, kSeqMeta, kMask, kAttnSink, kWinCache, kRowSlots, kTensors
};
enum SinkSrf : size_t { kMaskMode, kSlidingWindow, kNumKvHeads, kEmitUnnormalized, kFlags, kSrfs };

constexpr std::array<std::string_view, kTensors> kTensorNames{
    "q", "k_cache", "v_cache", "block_tables", "seq_meta", "mask_or_indices", "attn_sink", "win_cache", "row_slots"};
constexpr std::array<std::string_view, kSrfs> kSrfNames{
    "mask_mode", "sliding_window", "num_kv_heads", "emit_unnormalized", "flags"};

struct SinkSlots {
    std::array<size_t, kTensors> tensor{};
    std::array<size_t, kSrfs>    srf{};
    size_t                       tensors = 0u, srfs = 0u;
    std::string                  missing;
};

template <size_t N>
bool place(const std::vector<std::string_view>& names, const std::array<std::string_view, N>& want,
           std::array<size_t, N>& out, std::string& missing) {
    for (size_t i = 0; i < N; ++i) {
        const auto it = std::find(names.begin(), names.end(), want[i]);
        if (it == names.end()) {
            missing = std::string(want[i]);
            return false;
        }
        out[i] = static_cast<size_t>(it - names.begin());
    }
    return true;
}

SinkSlots resolve_slots(const char* full_kernel) {
    SinkSlots s;
    if (full_kernel == nullptr) {
        s.missing = "(null kernel name)";
        return s;
    }
    const binders::KernelArgLayout* layout = binders::LayoutRegistry::builtin().find(full_kernel);
    if (layout == nullptr) {
        s.missing = full_kernel;
        return s;
    }
    std::vector<std::string_view> tensors, srfs;
    for (const binders::KernelArg& a : layout->args) {
        (a.type == binders::ArgType::Tensor ? tensors : srfs).push_back(a.name);
    }
    s.tensors = tensors.size();
    s.srfs    = srfs.size();
    if (place(tensors, kTensorNames, s.tensor, s.missing)) place(srfs, kSrfNames, s.srf, s.missing);
    return s;
}

const SinkSlots& sink_slots(const char* full_kernel) {
    static std::mutex                                 mu;
    static std::unordered_map<std::string, SinkSlots> cache;
    const std::lock_guard<std::mutex>                 lock(mu);
    const std::string                                 key(full_kernel ? full_kernel : "");
    auto it = cache.find(key);
    if (it == cache.end()) {
        it = cache.emplace(key, resolve_slots(full_kernel)).first;
    }
    return it->second;
}

struct SinkFields {
    int32_t d_qk = 0, h_q = 0, num_q = 0, d_v = 0, block_tokens = 0, num_cache_blocks = 0, max_blocks = 0, rows = 0;
    int32_t sink_heads = 0, win_width = 0, ring_rows = 0, win_heads = 0, ring_slots = 0, slot_rows = 0;
    int32_t mask_mode = 0, window = 0, kv_heads = 1, emit_unnormalized = 0, flags = 0;
    bool    pages_fit = false;
};

int32_t dim_of(const ge::BlockTpcTensor& t, size_t d) noexcept {
    const std::array<uint32_t, 5> sizes{t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
    return static_cast<int32_t>(sizes[d]);
}

bool is_type(const ge::BlockTpcTensor& t, uint32_t dtype) noexcept { return (t.tensor_config & 0xFu) == dtype; }

bool is_bf16(const ge::BlockTpcTensor& t) noexcept { return is_type(t, static_cast<uint32_t>(ge::kTpcDtBf16)); }

bool is_fp4_pages(const ge::BlockTpcTensor& t) noexcept {
    return is_type(t, static_cast<uint32_t>(ge::kTpcDtUint8)) && t.dim_0_size == kKvqLine &&
           kvq_latent_rows(t.dim_1_size) != 0u;
}

SinkFields read_fields(const ge::TpcLaunchParams& p, const SinkSlots& s, bool fp4_kv) {
    const auto t   = [&](SinkTensor i) -> const ge::BlockTpcTensor& { return p.tensors[s.tensor[i]]; };
    const auto srf = [&](SinkSrf i) { return static_cast<int32_t>(p.srfs[s.srf[i]]); };
    SinkFields f;
    f.d_qk                  = dim_of(t(kQ), 0u);
    f.h_q                   = dim_of(t(kQ), 1u);
    f.num_q                 = dim_of(t(kQ), 2u);
    f.d_v                   = dim_of(t(kVCache), 0u);
    f.block_tokens          = dim_of(t(kKCache), 1u);
    f.num_cache_blocks      = dim_of(t(kKCache), 3u);
    f.max_blocks            = dim_of(t(kBlockTables), 0u);
    f.mask_mode             = srf(kMaskMode);
    const int32_t mask_rows = (f.mask_mode == 2 || f.mask_mode == 3) ? dim_of(t(kMask), 1u) : f.num_q;
    f.rows                  = std::min({f.num_q, dim_of(t(kBlockTables), 1u), dim_of(t(kSeqMeta), 1u), mask_rows});
    f.sink_heads            = dim_of(t(kAttnSink), 0u);
    f.win_width             = dim_of(t(kWinCache), 0u);
    f.ring_rows             = dim_of(t(kWinCache), 1u);
    f.win_heads             = dim_of(t(kWinCache), 2u);
    f.ring_slots            = dim_of(t(kWinCache), 3u);
    f.slot_rows             = dim_of(t(kRowSlots), 0u);
    f.window                = f.mask_mode == 3 ? std::max(srf(kSlidingWindow), 0) : 0;
    f.kv_heads              = srf(kNumKvHeads) > 0 ? srf(kNumKvHeads) : 1;
    f.emit_unnormalized     = srf(kEmitUnnormalized);
    f.flags                 = srf(kFlags);
    const auto fits         = [fp4_kv](const ge::BlockTpcTensor& c) { return is_bf16(c) || (fp4_kv && is_fp4_pages(c)); };
    f.pages_fit             = fits(t(kKCache)) && fits(t(kVCache)) && is_bf16(t(kWinCache));
    if (fp4_kv) {
        f.d_v          = f.d_qk;
        f.block_tokens = static_cast<int32_t>(latent_block_rows(t(kKCache).dim_0_size, t(kKCache).dim_1_size));
    }
    return f;
}

std::string as_text(int32_t v) { return std::to_string(v); }

std::string full_refusal(const SinkFields& f) {
    if (f.d_qk <= 0 || f.d_qk > kMaxDq || f.d_v <= 0 || f.d_v > kMaxDv) {
        return "head widths d_qk " + as_text(f.d_qk) + ", d_v " + as_text(f.d_v) + " (1 to 640, 1 to 512)";
    }
    if (f.block_tokens <= 0 || f.num_cache_blocks <= 0 || f.max_blocks <= 0) return "an empty KV pool or block table";
    if (f.sink_heads < f.h_q) return "attn_sink holds " + as_text(f.sink_heads) + " heads of " + as_text(f.h_q);
    if ((f.flags & kFlagSoftcap) != 0) return "the softcap flag";
    if (f.mask_mode == 2) return "mask_mode 2 (no tree list in the sink kernel)";
    if (f.window == 0) return {};
    const bool ring_holds = f.ring_rows >= f.window && f.win_width >= std::max(f.d_qk, f.d_v) &&
                            f.win_heads >= f.kv_heads && f.ring_slots > 0 && f.slot_rows >= f.rows;
    return ring_holds ? std::string() : "win_cache or row_slots cannot hold the window split";
}

std::string lean_refusal(const SinkFields& f, const ge::TpcLaunchParams& p) {
    if (f.mask_mode != 3 || f.window == 0) return "mask_mode " + as_text(f.mask_mode) + " without a list window";
    if (f.d_qk != kLeanWidth || f.d_v != kLeanWidth) return "head widths not 512";
    if ((f.flags & kFlagSharedKv) == 0) return "no shared KV flag";
    if (f.emit_unnormalized != 0) return "emit_unnormalized";
    if ((f.block_tokens & (f.block_tokens - 1)) != 0) return "page block " + as_text(f.block_tokens) + " not 2^k";
    if (f.ring_rows != f.window) return "ring rows " + as_text(f.ring_rows) + " not the window " + as_text(f.window);
    if (!f.pages_fit) return "KV not in the lean build's page format";
    if (p.box_size[0] != kProvenHeadsPerMember || p.box_size[1] != kProvenRowsPerMember) {
        return "member box " + std::to_string(p.box_size[0]) + " x " + std::to_string(p.box_size[1]) + " not proven";
    }
    return {};
}

bool is_sink_kernel(std::string_view k, const char* full_kernel) noexcept {
    if (k.size() > 2u && k.substr(k.size() - 2u) == ".o") k.remove_suffix(2u);
    return full_kernel != nullptr && k == full_kernel;
}

bool load_lean_build(const std::string& elf_dir, const char* kernel, const char* full_name, const char* log_tag,
                     ge::TpcKernelRegistry& reg, std::string* err) {
    const std::string        path = elf_dir + "/" + kernel + ".o";
    const ge::TpcKernelSlot* full = reg.find(full_name);
    if (full == nullptr || !full->loaded) return fail(err, "sink lean: no full sink build loaded from " + elf_dir);
    const std::optional<ge::TpcKernelImage> img = ge::load_tpc_elf_text(path, kernel, /*reject_rodata=*/true);
    if (!img.has_value()) return fail(err, "sink lean: " + path + " is missing or holds .rodata");
    if (img->raw_size == 0u) {
        return fail(err, "sink lean: " + path + " has " + std::to_string(img->raw_size) + " B of .text (empty)");
    }
    if (img->small_vlm != full->image.small_vlm) {
        return fail(err, "sink lean: " + path + " VLM mode is not the full build's");
    }
    if (!reg.register_image(*img, kLoadPlaceholderVa, err, nullptr)) return false;
    std::fprintf(stderr,
                 "[INFO] %s: %s loaded (.text %u B, full build %u B); sink launches in members of %u "
                 "heads x %u row take it, other fitting launches the full build, refused launches stop the step\n",
                 log_tag ? log_tag : "sink lean", kernel, img->raw_size, full->raw_text_bytes, kProvenHeadsPerMember,
                 kProvenRowsPerMember);
    return true;
}

}  // namespace

bool sink_lean_requested(const char* env_var) noexcept {
    if (env_var == nullptr) return false;
    const char* v = std::getenv(env_var);
    return v != nullptr && v[0] == '1';
}

SinkVerdict sink_lean_verdict(const ge::TpcLaunchParams& p, const char* full_kernel, bool fp4_kv) {
    const SinkSlots& s = sink_slots(full_kernel);
    if (!s.missing.empty()) return {SinkFit::Refused, "the sink layout lacks '" + s.missing + "'"};
    if (p.tensors.size() != s.tensors || p.srfs.size() != s.srfs) {
        return {SinkFit::Refused, std::to_string(p.tensors.size()) + " tensors and " + std::to_string(p.srfs.size()) +
                                      " SRFs, the signature has " + std::to_string(s.tensors) + " and " +
                                      std::to_string(s.srfs)};
    }
    const SinkFields f = read_fields(p, s, fp4_kv);
    if (std::string why = full_refusal(f); !why.empty()) return {SinkFit::Refused, std::move(why)};
    if (std::string why = lean_refusal(f, p); !why.empty()) return {SinkFit::Full, std::move(why)};
    return {SinkFit::Lean, {}};
}

SinkLeanSwitch SinkLeanSwitch::from(const ge::TpcKernelRegistry& reg, bool requested, const SinkLeanConfig& cfg,
                                    bool bf16_rows) {
    if (!requested) return SinkLeanSwitch();
    const ge::TpcKernelSlot* fp4 =
        (bf16_rows || cfg.lean_fp4_kernel == nullptr) ? nullptr : reg.find(cfg.lean_fp4_kernel);
    const bool               fp4_kv = fp4 != nullptr && fp4->loaded;
    const ge::TpcKernelSlot* slot   = fp4_kv ? fp4 : (cfg.lean_kernel ? reg.find(cfg.lean_kernel) : nullptr);
    const bool uploaded = slot != nullptr && slot->loaded && slot->hbm_va != 0ull && slot->hbm_va != kLoadPlaceholderVa;
    if (!uploaded) return SinkLeanSwitch(SinkLeanImage{});
    const uint64_t hash = slot->code_hash != 0ull ? slot->code_hash : slot->fnv1a_hash;
    return SinkLeanSwitch(SinkLeanImage{slot->hbm_va, hash, slot->image.small_vlm, fp4_kv});
}

bool SinkLeanSwitch::apply(const banz::OpDispatchRecord& rec, ge::TpcLaunchParams& p, const SinkLeanConfig& cfg,
                           std::string* err) const {
    if (!on_ || !is_sink_kernel(rec.tpc_kernel_name, cfg.full_kernel)) return true;
    const std::string where =
        std::string(cfg.env_var ? cfg.env_var : "SINK_LEAN") + "=1: '" + rec.op_name + "' (layer " +
        as_text(rec.layer_idx) + ")";
    if (image_.text_va == 0ull) return fail(err, where + ": the lean sink ELF is not on the card");
    const SinkVerdict v = sink_lean_verdict(p, cfg.full_kernel, image_.fp4_kv);
    if (v.fit == SinkFit::Refused) return fail(err, where + ": the sink kernel refuses this launch: " + v.why);
    if (v.fit == SinkFit::Lean) {
        p.kernel_text_hbm_va = image_.text_va;
        p.code_hash          = image_.code_hash;
        p.small_vlm          = image_.small_vlm;
    }
    return true;
}

bool load_sink_lean_kernel(const std::string& elf_dir, ge::TpcKernelRegistry& reg, bool fp4_kv,
                           const SinkLeanConfig& cfg, std::string* err) {
    if (!fp4_kv) return load_lean_build(elf_dir, cfg.lean_kernel, cfg.full_kernel, cfg.log_tag, reg, err);
    return load_lean_build(elf_dir, cfg.lean_fp4_kernel, cfg.full_kernel, cfg.log_tag, reg, err) &&
           load_lean_build(elf_dir, cfg.lean_kernel, cfg.bf16_mtp_kernel, cfg.log_tag, reg, err);
}

}  // namespace banz::core::attention
