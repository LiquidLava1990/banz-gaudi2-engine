//! DeepSeek V4.1 Flash 1214 chat rendering for the served APIs (OpenAI chat and Anthropic Messages).
//!
//! Maps one [`ConversationRequest`] onto the checkpoint recipe (`resin_recipe::deepseek`) with the
//! thinking and effort rules of the 1214 `chat_template.jinja`: thinking is on unless the request
//! turns it off, and effort names map to the budgets of DeepSeek's official API table.

use resin_http::ConversationRequest;
use resin_recipe::deepseek::DeepSeekV41Recipe;
use resin_recipe::{Prompt, Recipe};
use serde_json::{Map, Value};

use crate::model_registry::ModelSpec;

/// `hf_reference.model_type` prefix of the 1214 spec (`deepseek_v41_text`).
pub const MODEL_TYPE_PREFIX: &str = "deepseek_v41";

/// Budget of "low" (the official table also sends "minimal" here).
pub const LOW_BUDGET: u64 = 50;

/// Budget of the template's default effort ("high").
pub const DEFAULT_BUDGET: u64 = 75;

/// Budget of "max" (the official table also sends "ultra" here).
pub const MAX_BUDGET: u64 = 100;

/// Resolved template settings for one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41Settings {
    pub thinking: bool,
    pub budget: u64,
}

/// True for the 1214 spec; other DeepSeek specs keep their own path.
pub fn is_dsv41_spec(spec: &ModelSpec) -> bool {
    spec.hf_model_type
        .as_deref()
        .map(|t| t.trim().to_ascii_lowercase().starts_with(MODEL_TYPE_PREFIX))
        .unwrap_or(false)
}

/// Anthropic `budget_tokens` at or above this reach the top of the budget curve.
pub const FULL_BUDGET_TOKENS: u64 = 32_000;

/// Top of the `budget_tokens` curve ("high"): effort 100 only comes from an explicit "max", "ultra"
/// or integer, so Claude Code's near 32K budgets land at 75.
pub const BUDGET_CURVE_TOP: u64 = 75;

/// Normal prompt limit of the 1214 serve (owner ruling 12-17).
pub const NORMAL_CONTEXT_TOKENS: u32 = 500_000;

/// One chat at a time may run past 500K, up to the server's context (1,048,576 at most), when the
/// server starts with `BANZ_DSV41_LONG_SLOT=1` (off by default).
pub fn long_slot_enabled() -> bool {
    std::env::var("BANZ_DSV41_LONG_SLOT").is_ok_and(|v| v.trim() == "1")
}

/// The 1214's own prompt limit, below its context.
fn own_limit(spec: &ModelSpec) -> Option<u32> {
    is_dsv41_spec(spec).then(|| NORMAL_CONTEXT_TOKENS.min(spec.max_context_tokens.saturating_sub(1)))
}

/// HTTP context admission: a prompt past the model's context is refused by HTTP itself. The 500K limit and the long slot
/// are the 1214's.
pub fn context_limit(spec: &ModelSpec, long_slot: bool) -> resin_http::ContextLimit {
    // The runner serves prompts below its positions (its serve refusal and batch_sched admit): the answer's
    // first row needs one, so the largest prompt is one under the context and HTTP refuses the rest itself (400).
    let largest = spec.max_context_tokens.saturating_sub(1);
    let max_tokens = own_limit(spec).unwrap_or(largest);
    let long_slot_max = Some(largest).filter(|&m| long_slot && m > max_tokens);
    resin_http::ContextLimit { max_tokens, long_slot_max }
}

/// The context `/v1/models` names (the 1214's prompt limit, else the model's whole context) and this start's admission.
pub fn server_context(spec: &ModelSpec) -> (u32, resin_http::ContextLimit) {
    (own_limit(spec).unwrap_or(spec.max_context_tokens), context_limit(spec, long_slot_enabled()))
}

/// Effort names to the 1214 budget by DeepSeek's official table (api-docs.deepseek.com/guides/
/// thinking_mode, checked 12-17; encoding.py takes low 50, high 75, max 100): minimal and low give low
/// (50), medium, high and xhigh give high (75), max and ultra give max (100). Integers 1..100 pass
/// through (our extension). "none" only turns thinking off, so its budget is never rendered.
pub fn effort_budget(effort: &Value) -> Result<u64, String> {
    let named = |name: &str| match name {
        "minimal" | "low" => Some(LOW_BUDGET),
        "none" | "off" | "medium" | "high" | "xhigh" => Some(DEFAULT_BUDGET),
        "max" | "ultra" => Some(MAX_BUDGET),
        _ => None,
    };
    let budget = match effort {
        Value::String(name) => named(name.trim()),
        Value::Number(n) => n.as_u64().filter(|v| (1..=100).contains(v)),
        _ => None,
    };
    budget.ok_or_else(|| {
        format!("invalid reasoning_effort {effort}: use an integer in 1..100 or one of none, minimal, low, medium, high, xhigh, max, ultra")
    })
}

fn kwarg<'a>(req: &'a ConversationRequest, key: &str) -> Option<&'a Value> {
    req.chat_template_kwargs
        .as_ref()
        .and_then(|kw| kw.get(key))
        .filter(|v| !v.is_null())
}

/// Anthropic thinking budget to effort: linear, ceil(budget_tokens * 75 / 32,000), clamped to 1..75
/// (1,024 gives 3, 16,000 gives 38, 31,999 and above give 75).
pub fn budget_tokens_effort(tokens: u64) -> u64 {
    (tokens.saturating_mul(BUDGET_CURVE_TOP).div_ceil(FULL_BUDGET_TOKENS)).clamp(1, BUDGET_CURVE_TOP)
}

/// Effort source order: template kwargs, OpenAI `reasoning_effort`, Anthropic `output_config.effort`
/// or `effort`, then the Anthropic `thinking.budget_tokens` curve.
fn requested_effort(req: &ConversationRequest) -> Option<Value> {
    let anthropic_named = || {
        req.extra
            .get("output_config")
            .and_then(|c| c.get("effort"))
            .or_else(|| req.extra.get("effort"))
            .filter(|v| !v.is_null())
            .cloned()
    };
    let budget = || {
        req.extra
            .get("thinking")
            .and_then(|t| t.get("budget_tokens"))
            .and_then(Value::as_u64)
            .map(|t| Value::from(budget_tokens_effort(t)))
    };
    kwarg(req, "reasoning_effort")
        .cloned()
        .or_else(|| req.reasoning_effort.clone().map(Value::String))
        .or_else(anthropic_named)
        .or_else(budget)
}

fn explicit_thinking(req: &ConversationRequest) -> Result<Option<bool>, String> {
    if let Some(mode) = kwarg(req, "thinking_mode") {
        return match mode.as_str() {
            Some("thinking") => Ok(Some(true)),
            Some("chat") => Ok(Some(false)),
            _ => Err(format!("thinking_mode must be \"thinking\" or \"chat\", got {mode}")),
        };
    }
    for key in ["thinking", "enable_thinking"] {
        if let Some(flag) = kwarg(req, key) {
            return flag
                .as_bool()
                .map(Some)
                .ok_or_else(|| format!("{key} must be true or false"));
        }
    }
    Ok(match req.extra.get("thinking").and_then(|t| t.get("type")).and_then(Value::as_str) {
        Some("disabled") => Some(false),
        Some(_) => Some(true),
        None => None,
    })
}

/// Thinking: explicit kwargs, then the Anthropic `thinking` block, then effort "none" (off), else on.
pub fn resolve_settings(req: &ConversationRequest) -> Result<Dsv41Settings, String> {
    let effort = requested_effort(req);
    let budget = effort.as_ref().map(effort_budget).transpose()?.unwrap_or(DEFAULT_BUDGET);
    let effort_none = matches!(effort.as_ref().and_then(Value::as_str), Some("none" | "off"));
    let thinking = explicit_thinking(req)?.unwrap_or(!effort_none);
    Ok(Dsv41Settings { thinking, budget })
}

fn strip_dsv41_effort_line(line: &str) -> (String, bool) {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut removed_any = false;
    while i < bytes.len() {
        if bytes[i] == b':' || bytes[i] == b'=' {
            let t1 = out.trim_end_matches(char::is_whitespace);
            let b1 = t1.as_bytes();
            if b1.len() >= 6 && b1[b1.len() - 6..].eq_ignore_ascii_case(b"effort") {
                let t2 = &t1[..t1.len() - 6];
                let t3 = t2.trim_end_matches(char::is_whitespace);
                let b3 = t3.as_bytes();
                if t3.len() < t2.len()
                    && b3.len() >= 9
                    && b3[b3.len() - 9..].eq_ignore_ascii_case(b"reasoning")
                {
                    let rest = &line[i + 1..];
                    let mut chars = rest.char_indices().peekable();
                    let mut val_start = rest.len();
                    while let Some(&(idx, ch)) = chars.peek() {
                        if ch.is_whitespace() {
                            chars.next();
                        } else {
                            val_start = idx;
                            break;
                        }
                    }
                    let mut val_end = val_start;
                    while let Some(&(idx, ch)) = chars.peek() {
                        if ch.is_whitespace() || matches!(ch, '.' | ',' | ';') {
                            val_end = idx;
                            break;
                        }
                        val_end = idx + ch.len_utf8();
                        chars.next();
                    }
                    if val_end > val_start {
                        let mut consume_end = i + 1 + val_end;
                        if let Some(&(_, ch)) = chars.peek()
                            && matches!(ch, '.' | ',' | ';')
                        {
                            consume_end += ch.len_utf8();
                        }
                        let new_len = t3.len() - 9;
                        out.truncate(new_len);
                        removed_any = true;
                        i = consume_end;
                        continue;
                    }
                }
            }
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    if !removed_any {
        return (line.to_owned(), false);
    }
    (out.split_whitespace().collect::<Vec<_>>().join(" "), true)
}

fn strip_dsv41_effort_directives(input: &str) -> String {
    let had_trailing_nl = input.ends_with('\n');
    let mut kept = Vec::new();
    let mut changed = false;
    for raw_ln in input.split('\n') {
        let (cleaned, removed) = strip_dsv41_effort_line(raw_ln);
        if removed {
            changed = true;
            if !cleaned.is_empty() {
                kept.push(cleaned);
            }
        } else {
            kept.push(raw_ln.to_owned());
        }
    }
    if !changed {
        return input.to_owned();
    }
    let mut joined = kept.join("\n");
    if had_trailing_nl && !joined.is_empty() && !joined.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

fn recipe_messages_with_policy(req: &ConversationRequest, lock_effort: bool) -> Vec<Value> {
    req.messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            let is_sys = match m.get("role").and_then(Value::as_str) {
                Some("developer") => {
                    m["role"] = Value::String("system".into());
                    true
                }
                Some("latest_reminder") if lock_effort => {
                    m["role"] = Value::String("system".into());
                    true
                }
                Some("system") => true,
                _ => false,
            };
            if lock_effort {
                if let Some(obj) = m.as_object_mut() {
                    obj.remove("task");
                    obj.remove("wo_eos");
                }
                if is_sys {
                    match m.get_mut("content") {
                        Some(Value::String(s)) => {
                            *s = strip_dsv41_effort_directives(s);
                        }
                        Some(Value::Array(arr)) => {
                            for blk in arr.iter_mut() {
                                if blk.get("type").and_then(Value::as_str) == Some("text")
                                    && let Some(Value::String(s)) = blk.get_mut("text")
                                {
                                    *s = strip_dsv41_effort_directives(s);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            m
        })
        .collect()
}

fn recipe_payload_with_policy(req: &ConversationRequest, settings: Dsv41Settings, lock_effort: bool) -> Value {
    let mut extra = Map::new();
    let mode = if settings.thinking { "thinking" } else { "chat" };
    extra.insert("thinking_mode".into(), Value::String(mode.into()));
    let mut obj = Map::new();
    obj.insert("messages".into(), Value::Array(recipe_messages_with_policy(req, lock_effort)));
    if !req.tools.is_empty() {
        obj.insert("tools".into(), Value::Array(req.tools.clone()));
    }
    obj.insert("reasoning_effort".into(), Value::from(settings.budget));
    obj.insert("extra".into(), Value::Object(extra));
    Value::Object(obj)
}

/// Recipe payload: messages, tools, a numeric budget and an explicit thinking mode.
pub fn recipe_payload(req: &ConversationRequest, settings: Dsv41Settings) -> Value {
    recipe_payload_with_policy(req, settings, false)
}

/// Resolves effective DeepSeek V4.1 settings under server `ReasoningPolicy`.
/// When `policy.lock_effort` is true, all client effort/thinking overrides are ignored.
pub fn resolve_settings_with_policy(
    req: &ConversationRequest,
    policy: &crate::http_server::ReasoningPolicy,
) -> Result<Dsv41Settings, String> {
    if policy.lock_effort {
        let thinking = policy.default_effort != crate::http_server::ReasoningEffortLevel::Off;
        let budget = effort_budget(&Value::String(policy.default_effort.as_str().into()))?;
        return Ok(Dsv41Settings { thinking, budget });
    }
    resolve_settings(req)
}

/// Renders the 1214 prompt honoring `policy` (server effort lock when enabled).
pub fn render_with_policy(
    req: &ConversationRequest,
    policy: &crate::http_server::ReasoningPolicy,
    directive: Option<&str>,
) -> Result<Prompt, String> {
    if req.messages.is_empty() {
        return Err("conversation request must contain at least one message".into());
    }
    let settings = resolve_settings_with_policy(req, policy)?;
    let mut payload = recipe_payload_with_policy(req, settings, policy.lock_effort);
    if let (Some(text), Some(messages)) = (directive, payload["messages"].as_array_mut()) {
        messages.push(serde_json::json!({"role": "system", "content": text}));
    }
    let mut prompt = DeepSeekV41Recipe::default()
        .render(&payload)
        .map_err(|e| format!("DeepSeek V4.1 1214 chat template render failed: {e}"))?;
    if policy.lock_effort && settings.thinking {
        let ends_with_think = matches!(
            prompt.spans.last(),
            Some(resin_recipe::PromptSpan::Special(s)) if s == resin_recipe::deepseek::THINKING_START
        );
        if !ends_with_think {
            prompt
                .special(resin_recipe::deepseek::ASSISTANT)
                .special(resin_recipe::deepseek::THINKING_START);
        }
    }
    Ok(prompt)
}

/// Renders the 1214 prompt (BOS through the generation prompt) for one request; `directive` (a forced tool choice) goes
/// in as the last message, so the prompt kept from the turns before still fits.
pub fn render(req: &ConversationRequest, directive: Option<&str>) -> Result<Prompt, String> {
    let policy = crate::http_server::ReasoningPolicy::default();
    render_with_policy(req, &policy, directive)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn req(effort: Option<&str>, kwargs: Value, extra: Value) -> ConversationRequest {
        serde_json::from_value(json!({
            "id": "t", "model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [],
            "max_output_tokens": null, "temperature": 0.0, "top_p": 1.0, "top_k": null, "seed": null,
            "logprobs": false, "top_logprobs": 0, "prompt_logprobs": false, "routed_dp_rank": null,
            "stop": [], "reasoning_effort": effort, "chat_template_kwargs": kwargs, "extra": extra
        }))
        .unwrap()
    }

    fn settings(effort: Option<&str>, kwargs: Value, extra: Value) -> (bool, u64) {
        let s = resolve_settings(&req(effort, kwargs, extra)).unwrap();
        (s.thinking, s.budget)
    }

    /// DeepSeek's official table (api-docs.deepseek.com/guides/thinking_mode, checked 12-17).
    const OFFICIAL_TABLE: [(&str, u64); 7] =
        [("minimal", 50), ("low", 50), ("medium", 75), ("high", 75), ("xhigh", 75), ("max", 100), ("ultra", 100)];

    #[test]
    fn openai_effort_names_follow_the_official_deepseek_table() {
        let none = json!(null);
        for (name, want) in OFFICIAL_TABLE {
            assert_eq!(settings(Some(name), none.clone(), json!({})), (true, want), "{name}");
        }
        assert!(!settings(Some("none"), none.clone(), json!({})).0);
        assert!(resolve_settings(&req(Some("huge"), none, json!({}))).is_err());
    }

    #[test]
    fn anthropic_effort_fields_follow_the_official_table() {
        for (name, want) in OFFICIAL_TABLE {
            let output_config = json!({"output_config": {"effort": name}});
            assert_eq!(settings(None, json!(null), output_config), (true, want), "output_config {name}");
            assert_eq!(settings(None, json!(null), json!({"effort": name})), (true, want), "effort {name}");
        }
        assert!(!settings(None, json!(null), json!({"output_config": {"effort": "none"}})).0);
        assert!(!settings(None, json!(null), json!({"effort": "none"})).0);
    }

    #[test]
    fn responses_reasoning_effort_follows_the_official_table() {
        // The Responses `reasoning.effort` field reaches the request as `reasoning_effort` (openai.rs).
        let responses = |name: &str| json!({"reasoning": {"effort": name}});
        for (name, want) in OFFICIAL_TABLE {
            assert_eq!(settings(Some(name), json!(null), responses(name)), (true, want), "{name}");
        }
        assert!(!settings(Some("none"), json!(null), responses("none")).0);
    }

    #[test]
    fn integers_pass_through_and_default_is_thinking_at_75() {
        assert_eq!(settings(None, json!({"reasoning_effort": 37}), json!({})), (true, 37));
        assert!(resolve_settings(&req(None, json!({"reasoning_effort": 0}), json!({}))).is_err());
        assert!(resolve_settings(&req(None, json!({"reasoning_effort": 101}), json!({}))).is_err());
        assert_eq!(settings(None, json!(null), json!({})), (true, 75));
    }

    #[test]
    fn anthropic_budget_curve_is_capped_and_effort_field_wins() {
        let think = |b: u64| json!({"thinking": {"type": "enabled", "budget_tokens": b}});
        assert_eq!(settings(None, json!(null), think(1024)), (true, 3));
        assert_eq!(settings(None, json!(null), think(16000)), (true, 38));
        assert_eq!(settings(None, json!(null), think(31999)), (true, 75));
        assert_eq!(settings(None, json!(null), think(32000)), (true, 75));
        assert_eq!(settings(None, json!(null), think(200000)), (true, 75));
        assert_eq!(settings(None, json!(null), think(1)), (true, 1));
        assert_eq!(settings(None, json!(null), think(0)), (true, 1));
        let both = json!({"thinking": {"type": "enabled", "budget_tokens": 1024}, "output_config": {"effort": "xhigh"}});
        assert_eq!(settings(None, json!(null), both), (true, 75));
        assert_eq!(settings(None, json!(null), json!({"effort": "medium"})), (true, 75));
    }

    #[test]
    fn anthropic_thinking_type_toggles_and_default_is_on_at_75() {
        let kind = |k: &str| json!({"thinking": {"type": k}});
        assert_eq!(settings(None, json!(null), kind("enabled")), (true, 75));
        assert_eq!(settings(None, json!(null), json!({})), (true, 75));
        assert!(!settings(None, json!(null), kind("disabled")).0);
        let off_with_effort = json!({"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}});
        assert!(!settings(None, json!(null), off_with_effort).0);
        let on_with_effort = json!({"thinking": {"type": "enabled"}, "output_config": {"effort": "low"}});
        assert_eq!(settings(None, json!(null), on_with_effort), (true, 50));
    }

    /// The 1214 spec the context tests start from.
    fn spec_1214() -> ModelSpec {
        ModelSpec::from_json_str(include_str!("../../../../models/deepseek_v4_1_flash_1214.json")).unwrap()
    }

    #[test]
    fn context_is_500k_with_an_opt_in_long_slot_to_the_model_max() {
        let mut spec = spec_1214();
        assert_eq!(spec.max_context_tokens, 1_048_576);
        let on = resin_http::ContextLimit { max_tokens: 500_000, long_slot_max: Some(1_048_575) };
        assert_eq!(context_limit(&spec, true), on);
        assert_eq!(context_limit(&spec, false), resin_http::ContextLimit { long_slot_max: None, ..on });
        spec.max_context_tokens = 500_001;
        assert_eq!(context_limit(&spec, true), resin_http::ContextLimit { long_slot_max: None, ..on });
        let other = ModelSpec::preset_glm53_flash();
        let whole = resin_http::ContextLimit { max_tokens: other.max_context_tokens - 1, long_slot_max: None };
        assert_eq!(context_limit(&other, true), whole);
    }

    #[test]
    fn a_prompt_that_fills_the_context_is_refused_by_http_not_by_the_runner() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut spec = spec_1214();
        spec.max_context_tokens = 262_144;
        let limit = context_limit(&spec, false);
        assert_eq!(limit, resin_http::ContextLimit { max_tokens: 262_143, long_slot_max: None });
        let slot = Arc::new(AtomicBool::new(false));
        assert!(resin_http::context_slot::admit(&limit, &slot, 262_143, true).unwrap().is_none());
        for tokens in [262_144usize, 262_145] {
            let reply = resin_http::context_slot::admit(&limit, &slot, tokens, true).unwrap_err();
            assert_eq!(reply.status(), axum::http::StatusCode::BAD_REQUEST, "{tokens} tokens");
        }
    }

    #[test]
    fn locked_policy_ignores_client_effort_budget_and_disabled_thinking() {
        let policy = crate::http_server::ReasoningPolicy {
            default_effort: crate::http_server::ReasoningEffortLevel::High,
            lock_effort: true,
            ..Default::default()
        };
        for r in [
            req(Some("max"), json!(null), json!({"output_config": {"effort": "max"}})),
            req(None, json!(null), json!({"thinking": {"type": "enabled", "budget_tokens": 1024}})),
            req(None, json!({"thinking_mode": "chat"}), json!({"thinking": {"type": "disabled"}})),
            req(Some("low"), json!({"reasoning_effort": "low"}), json!({})),
        ] {
            let s = resolve_settings_with_policy(&r, &policy).unwrap();
            assert_eq!((s.thinking, s.budget), (true, 75));
        }
    }

    #[test]
    fn effort_100_needs_an_explicit_max_ultra_or_integer() {
        let claude_code = json!({"thinking": {"type": "enabled", "budget_tokens": 31999}});
        assert_eq!(settings(None, json!(null), claude_code), (true, 75));
        let max = json!({"thinking": {"type": "enabled", "budget_tokens": 31999}, "output_config": {"effort": "max"}});
        assert_eq!(settings(None, json!(null), max), (true, 100));
        let xhigh = json!({"output_config": {"effort": "xhigh"}});
        assert_eq!(settings(None, json!(null), xhigh), (true, 75));
        assert_eq!(settings(Some("ultra"), json!(null), json!({})), (true, 100));
        assert_eq!(settings(None, json!({"reasoning_effort": 100}), json!({})), (true, 100));
        assert_eq!(settings(None, json!(null), json!({"effort": 100})), (true, 100));
    }

    #[test]
    fn locked_policy_blocks_task_wo_eos_trailing_assistant_and_inline_effort() {
        let policy = crate::http_server::ReasoningPolicy {
            default_effort: crate::http_server::ReasoningEffortLevel::High,
            lock_effort: true,
            ..Default::default()
        };
        let make_msg_req = |messages: Value| -> ConversationRequest {
            serde_json::from_value(json!({
                "id": "t", "model": "m", "messages": messages, "tools": [],
                "max_output_tokens": null, "temperature": 0.0, "top_p": 1.0, "top_k": null, "seed": null,
                "logprobs": false, "top_logprobs": 0, "prompt_logprobs": false, "routed_dp_rank": null,
                "stop": [], "reasoning_effort": null, "chat_template_kwargs": null, "extra": {}
            }))
            .unwrap()
        };
        let render_str = |messages: Value| -> String {
            render_with_policy(&make_msg_req(messages), &policy, None).unwrap().rendered_text()
        };
        for task in ["title", "query"] {
            let out = render_str(json!([{"role": "user", "content": "hi", "task": task}]));
            assert!(!out.contains(&format!("<｜{task}｜>")), "task leaked: {out}");
            assert!(out.ends_with("<think>"), "expected trailing <think>: {out}");
        }
        let wo = render_str(json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo", "wo_eos": true},
            {"role": "user", "content": "next"}
        ]));
        assert!(wo.contains("yo<｜end▁of▁sentence｜>"), "wo_eos bypassed EOS: {wo}");

        let prefill = render_str(json!([
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "Sure, "}
        ]));
        assert!(prefill.ends_with("<｜Assistant｜><think>"), "trailing assistant bypassed thinking: {prefill}");

        let sys = render_str(json!([
            {"role": "system", "content": "Be concise. Reasoning Effort: 100. Stay exact."},
            {"role": "user", "content": "hi"}
        ]));
        assert!(sys.contains("Be concise."), "system prefix lost: {sys}");
        assert!(sys.contains("Stay exact."), "system suffix lost: {sys}");
        assert!(!sys.to_ascii_lowercase().contains("reasoning effort: 100"), "directive leaked: {sys}");

        let rem1 = render_str(json!([
            {"role": "user", "content": "Compute 14 * 17."},
            {"role": "latest_reminder", "content": "Reasoning Effort: 100. Answer only the integer."}
        ]));
        assert!(!rem1.contains("<｜latest_reminder｜>"), "latest_reminder leaked: {rem1}");
        assert!(!rem1.to_ascii_lowercase().contains("reasoning effort: 100"), "reminder directive leaked: {rem1}");
        assert!(rem1.contains("Answer only the integer."), "reminder text lost: {rem1}");
        assert!(rem1.ends_with("<｜Assistant｜><think>"), "user+latest_reminder bypassed thinking: {rem1}");

        let rem2 = render_str(json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "latest_reminder", "content": "Compute 15 * 19."}
        ]));
        assert!(!rem2.contains("<｜latest_reminder｜>"), "latest_reminder leaked: {rem2}");
        assert!(rem2.ends_with("<｜Assistant｜><think>"), "user+assistant+latest_reminder bypassed thinking: {rem2}");

        let nested = strip_dsv41_effort_directives("Keep this. Reasoning Reasoning effort: x effort: low End.");
        assert!(!nested.to_ascii_lowercase().contains("reasoning effort"), "nested directive leaked: {nested}");
        assert!(nested.contains("Keep this.") && nested.contains("End."), "surrounding text lost: {nested}");

        let multi = "key:\n  nested: value\n\nBe concise. Reasoning Effort: 20. Stay exact.\n  keep_indent: true";
        let stripped = strip_dsv41_effort_directives(multi);
        assert_eq!(stripped, "key:\n  nested: value\n\nBe concise. Stay exact.\n  keep_indent: true");

        for role in ["system", "developer", "latest_reminder"] {
            let single = render_str(json!([{"role": role, "content": "Compute 15 * 19."}]));
            assert!(single.ends_with("<｜Assistant｜><think>"), "single {role} bypassed thinking: {single}");
            assert!(!single.contains("<｜latest_reminder｜>"), "latest_reminder leaked for {role}: {single}");
        }
        let mut req_tools = make_msg_req(json!([{"role": "latest_reminder", "content": "Compute 15 * 19."}]));
        req_tools.tools = vec![json!({"type": "function", "function": {"name": "ping", "description": "p", "parameters": {"type": "object", "properties": {}}}})];
        let single_tools = render_with_policy(&req_tools, &policy, None).unwrap().rendered_text();
        assert!(single_tools.ends_with("<｜Assistant｜><think>"), "single latest_reminder+tools bypassed thinking: {single_tools}");

        let adv = format!("{}{}", "Reasoning ".repeat(1500), "effort: low ".repeat(1500));
        let t0 = std::time::Instant::now();
        let adv_out = strip_dsv41_effort_directives(&adv);
        assert!(t0.elapsed().as_millis() < 200, "effort stripper too slow: {:?}", t0.elapsed());
        assert!(!adv_out.to_ascii_lowercase().contains("reasoning effort"), "adversarial nested directive leaked");

        let nbsp_lone = strip_dsv41_effort_directives("Reasoning\u{00A0}effort: low Keep.");
        assert_eq!(nbsp_lone, "Keep.", "NBSP lone directive leaked: {nbsp_lone}");
        let vt_mixed = strip_dsv41_effort_directives("Reasoning effort: high. Reasoning\u{000B}effort: low Keep");
        assert_eq!(vt_mixed, "Keep", "VT mixed directive leaked: {vt_mixed}");
    }
}
