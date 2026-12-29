// How both Qwen4 runners take their levers: from the registry, the environment, a model spec and a request. `L` is the
// runner's EngineLevers; its own fields it takes itself, around these calls.
#pragma once

#include "banz/core/shared_levers.hpp"
#include "banz/core/switch_rows.hpp"
#include "banz_qwen4_p3_helpers.hpp"

#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace banz_qwen4_p3 {

inline bool refuse_swz_f8(std::string* err) {
    if (err) *err = kQwen4PrmoeSwzF8RefuseMsg;
    return false;
}

inline bool is_swz_f8_name(std::string_view name) noexcept {
    return name == "prmoe_swz_f8" || name == "qwen4_swz_f8";
}

// Registry to runner, the levers both runners have. False when the refused weight order is on.
template <typename L>
bool pull_common_levers(L& l, std::string* err) {
    const banz::SpeedLevers& r = l.registry;
    if (banz::core::lever_is_set(r, "prmoe_swz_f8")) {
        if (r.prmoe_swz_f8) return refuse_swz_f8(err);
        l.swz_f8 = false;
    }
    if (banz::core::lever_is_set(r, "qwen4_swz_f8")) {
        if (r.get_string(*banz::SpeedLevers::find_id("qwen4_swz_f8")) == "true") return refuse_swz_f8(err);
        l.swz_f8 = false;
    }
    banz::core::pull_shared_levers(l, r);
    l.each_own_lever([&r](std::string_view name, auto& mine, auto& theirs) { if (banz::core::lever_is_set(r, name)) mine = theirs; });
    if (banz::core::lever_is_set(r, "kv_mode")) {
        l.kv_mode = r.kv_mode;
        l.fwht_kv = (r.kv_mode == banz::KvMode::FwhtInt4);
    }
    if (banz::core::lever_is_set(r, "sram_lm_head_shortlist"))
        l.sram_lm_head_shortlist = std::string(banz::to_string(r.sram_lm_head_shortlist));
    if (banz::core::lever_is_set(r, "reasoning_effort"))
        l.reasoning_effort = std::string(banz::to_string(r.reasoning_effort));
    return true;
}

// Runner to registry, the levers both runners have.
template <typename L>
void push_common_levers(L& l) noexcept {
    banz::core::push_shared_levers(l, l.registry);
    sync_qwen4_swz_registry_field(l.registry, l.swz_f8);
    l.registry.kv_mode             = l.kv_mode;
    l.registry.edma5_sram_prefetch = l.edma5_sram_prefetch;
    l.each_own_lever([](std::string_view, auto& mine, auto& theirs) { theirs = mine; });
}

// The names both runners treat in a way of their own; nothing for all others.
template <typename L>
std::optional<bool> set_common_case(L& l, std::string_view k, const std::string& v, std::string* err) {
    const auto no = [&](const std::string& why) { if (err) *err = why; return std::optional<bool>(false); };
    bool on = false;
    if (is_swz_f8_name(k) || k == "swz_f8" || k == "prmoe_f8mac" || k == "pure3bit") {
        if (!banz::core::parse_switch_bool(v, on)) return no((is_swz_f8_name(k) ? "invalid boolean for " : "invalid bool for ") + std::string(k) + ": " + v);
    }
    if (is_swz_f8_name(k)) {
        if (on) return refuse_swz_f8(err);
        l.swz_f8 = false;
        sync_qwen4_swz_registry_field(l.registry, false);
        return true;
    }
    if (k == "swz_f8") {
        l.swz_f8 = on;
        if (on) l.fp8_hw = true, l.prmoe_f8mac = false;
        return true;
    }
    if (k == "prmoe_f8mac") {
        if (on && l.swz_f8) return no("prmoe_f8mac=on is incompatible with swz_f8=on (set swz_f8=off first)");
        l.prmoe_f8mac = on;
        return true;
    }
    if (k == "pure3bit") {
        const auto r = l.registry.set("kv_mode", on ? "pure3bit" : "int4", banz::LeverSource::Cli);
        if (!r.ok()) return no(r.error);
        l.kv_mode = l.registry.kv_mode;
        l.fwht_kv = false;
        return true;
    }
    if (k == "moe_scale_mode" || k == "mme_moe_scale_mode") {
        if (!parse_moe_scale_mode(v, l.moe_scale_mode)) return no("invalid moe_scale_mode (expected splitk128|sram_bf16|per_nblk128|per_expert): " + v);
        if constexpr (requires { l.moe_scale_mode_explicit; }) l.moe_scale_mode_explicit = true;
        return true;
    }
    if (k == "mme_attn_fast_f8") return no("mme_attn_fast_f8 is disabled pending companion dispatch edit in shared tools/banz_mme_attn_dispatch.hpp");
    if (k == "flash_exp2_poly") return no("flash_exp2_poly is disabled pending companion dispatch edit in shared tools/banz_mme_prefill_flash_dispatch.hpp");
    if (k == "wy_chunk_size" && v != "16" && v != "64") return no("wy_chunk_size must be 16 or 64");
    return std::nullopt;
}

// A name of the registry (which holds the KV and context policy): set there, then taken over.
template <typename L>
bool set_registry_lever(L& l, std::string_view k, const std::string& v, std::string* err) {
    const auto r = l.registry.set(k, v, banz::LeverSource::Cli, banz::LeverApplyOptions::permissive());
    if (!r.ok()) { if (err) *err = r.error; return false; }
    const auto take = [k](std::string_view name, auto& mine, const auto& theirs) { if (name == k) mine = theirs; };
    banz::core::each_shared_lever(l, l.registry, take);
    l.each_own_lever(take);
    if (k == "kv_mode") l.kv_mode = l.registry.kv_mode, l.fwht_kv = l.kv_mode == banz::KvMode::FwhtInt4;
    if (k == "reasoning_effort") l.reasoning_effort = std::string(banz::to_string(l.registry.reasoning_effort));
    if constexpr (requires { l.prmoe_f8mac_grp; }) if (k == "prmoe_grp8_decode") l.prmoe_f8mac_grp = l.prmoe_grp8_decode;
    return true;
}

// One "key=val": the special names, the runner's rows, the registry.
template <typename L>
bool set_lever(L& l, const std::string& kv, std::string* err) {
    const auto eq = kv.find('=');
    if (eq == std::string::npos) { if (err) *err = "expected key=val, got: " + kv; return false; }
    const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1u);
    if (const auto done = l.set_own(k, v, err)) return *done;
    if (const auto done = set_common_case(l, k, v, err)) return *done;
    if (const auto* row = banz::core::find_switch(L::rows(), k)) {
        if (!banz::core::set_switch_row(l, *row, v, err)) return false;
        if (!banz::core::switch_word_known(L::kMirrored, k)) return true;
        const void* at = nullptr;
        if (const auto* field = std::get_if<bool L::*>(&row->field)) at = &(l.**field);
        const auto give = [at](std::string_view, const auto& mine, auto& theirs) { if (static_cast<const void*>(&mine) == at) theirs = mine; };
        banz::core::each_shared_lever(l, l.registry, give);
        l.each_own_lever(give);
        return true;
    }
    if (banz::SpeedLevers::find_id(k).has_value()) return set_registry_lever(l, k, v, err);
    if (err) *err = "unknown lever: " + k;
    return false;
}

// The levers the environment set in the registry (already applied there), each through set_kv; all others keep the
// runner's own default. False when the refused weight order is on.
template <typename L>
bool apply_env_levers(L& l, std::string* err) {
    for (const char* name : {"BANZ_LEVER_PRMOE_SWZ_F8", "BANZ_LEVER_QWEN4_SWZ_F8"}) {
        const char* raw = std::getenv(name);
        bool        on  = false;
        if (raw && raw[0] && banz::core::parse_switch_bool(raw, on) && on) return refuse_swz_f8(err);
    }
    const auto& cat = banz::SpeedLevers::catalog();
    for (size_t i = 0u; i < cat.size(); ++i) {
        if (l.registry.sources[i] != banz::LeverSource::Env) continue;
        std::string kerr;
        if (!l.set_kv(std::string(cat[i].name) + "=" + std::string(l.registry.get_string(cat[i].id)), &kerr) &&
            is_swz_f8_name(cat[i].name)) {
            if (err) *err = kerr;
            return false;
        }
    }
    return true;
}

// A model spec: its canonical levers, then its "runner_levers" through set_kv, then the policy locks. `l` changes only
// when all of it holds. Defaults only: an explicit MoE scale mode is never made by a spec.
template <typename L>
bool apply_spec_levers(L& l, const std::string& path, std::string* err) {
    L           next = l;
    std::string raw_json;
    if (!load_model_spec_file(next.registry, path, err, &raw_json)) return false;
    if (!next.pull_from_registry(err)) return false;
    if (!apply_model_spec_runner_levers_json(
            raw_json, [&next](const std::string& kv, std::string* ke) { return next.set_kv(kv, ke); }, err)) {
        return false;
    }
    if constexpr (requires { next.moe_scale_mode_explicit; }) next.moe_scale_mode_explicit = l.moe_scale_mode_explicit;
    next.sync_to_registry();
    if (!validate_model_spec_policy_locks(next.registry, err)) return false;
    l = std::move(next);
    return true;
}

// A request's levers. strict_production() by default, so a request cannot flip an experimental lever;
// `allow_experimental` is for offline self tests.
template <typename L>
bool apply_request_levers(L& l, std::string_view json_utf8, std::string* err, bool allow_experimental) {
    banz::SpeedLevers trial = l.registry;
    const auto opts = allow_experimental ? banz::LeverApplyOptions::permissive()
                                         : banz::LeverApplyOptions::strict_production();
    const auto res  = trial.merge_levers_json(json_utf8, banz::LeverSource::RuntimeApi, opts);
    if (!res.ok()) { if (err) *err = res.error; return false; }
    const auto& cat = banz::SpeedLevers::catalog();
    for (size_t i = 0u; i < cat.size(); ++i) {
        if (trial.sources[i] == banz::LeverSource::RuntimeApi && is_swz_f8_name(cat[i].name) &&
            trial.get_string(cat[i].id) == "true") {
            return refuse_swz_f8(err);
        }
    }
    l.registry = std::move(trial);
    const auto set_all = [&l, &cat] {
        for (size_t i = 0u; i < cat.size(); ++i) {
            if (l.registry.sources[i] != banz::LeverSource::RuntimeApi) continue;
            (void)l.set_kv(std::string(cat[i].name) + "=" + std::string(l.registry.get_string(cat[i].id)), nullptr);
        }
    };
    if constexpr (requires { l.allow_experimental; }) {
        const bool before = l.allow_experimental;
        if (allow_experimental) l.allow_experimental = true;
        set_all();
        l.allow_experimental = before;
    } else {
        set_all();
    }
    return true;
}

}  // namespace banz_qwen4_p3
