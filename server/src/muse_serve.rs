//! Muse-Glimmer for the served APIs: a request to its prompt (`resin_recipe::muse`) and the reply's tokens to the
//! server's stream deltas. Used only when the served spec is this model.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use resin_http::ConversationRequest;
use resin_recipe::muse::{MuseParser, MuseRecipe, MuseTokens};
use resin_recipe::{
    AttributedEvent, AttributedText, Decoder, Error, Event, FinishReason, Prompt, Recipe, ResponseParser, Tokenizer,
    TokenizerDecoder, TokenizerEncoder,
};
use serde_json::{Value, json};

use crate::http_server::ReasoningEffortLevel;
use crate::model_registry::ModelSpec;
use crate::runner_bridge::{ParsedStreamDelta, next_unique_tool_call_id};

/// `hf_reference.model_type` prefix of the served specs.
pub const MODEL_TYPE_PREFIX: &str = "muse_glimmer";

pub fn is_muse_spec(spec: &ModelSpec) -> bool {
    spec.hf_model_type.as_deref().is_some_and(|t| t.trim().to_ascii_lowercase().starts_with(MODEL_TYPE_PREFIX))
}

/// The template always thinks; "off" becomes its smallest strength.
fn effort_name(effort: ReasoningEffortLevel) -> &'static str {
    match effort {
        ReasoningEffortLevel::Off => "low",
        other => other.as_str(),
    }
}

/// The day of a time since 1970 in UTC, YYYY-MM-DD.
pub fn day_of(since_1970: Duration) -> String {
    let mut days = since_1970.as_secs() / 86_400;
    let mut year = 1970;
    let leap = |y: u64| (y.is_multiple_of(4) && !y.is_multiple_of(100)) || y.is_multiple_of(400);
    while days >= 365 + u64::from(leap(year)) {
        days -= 365 + u64::from(leap(year));
        year += 1;
    }
    let lengths = [31, 28 + u64::from(leap(year)), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut month = 0;
    while days >= lengths[month] {
        days -= lengths[month];
        month += 1;
    }
    format!("{year:04}-{:02}-{:02}", month + 1, days + 1)
}

/// The prompt of a request; `lock_effort` prevents caller system prompts from overriding server effort.
pub fn render_with_lock(
    req: &ConversationRequest,
    effort: ReasoningEffortLevel,
    lock_effort: bool,
    directive: Option<&str>,
) -> Result<Prompt, String> {
    let mut messages = req.messages.clone();
    if let Some(text) = directive {
        crate::http_server::prepend_system_header(&mut messages, text);
    }
    let today = day_of(SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default());
    let date = req.chat_template_kwargs.as_ref().and_then(|k| k.get("current_date")).cloned().unwrap_or(json!(today));
    let recipe = MuseRecipe {
        reasoning_effort: Some(effort_name(effort).into()),
        current_date: None,
        lock_effort,
    };
    recipe
        .render(&json!({"messages": messages, "tools": req.tools, "current_date": date}))
        .map_err(|e| format!("Muse chat template render failed: {e}"))
}

/// The prompt of a request; `directive` (a forced tool choice) goes in front of the instructions.
pub fn render(req: &ConversationRequest, effort: ReasoningEffortLevel, directive: Option<&str>) -> Result<Prompt, String> {
    render_with_lock(req, effort, false, directive)
}

/// The hot path's decoder: text without the source spans nobody reads here.
struct TextOnly(TokenizerDecoder);

impl Decoder for TextOnly {
    fn push(&mut self, ids: &[u32], _: u32) -> Result<AttributedText, Error> {
        self.0.push_text_slice_only(ids).map(AttributedText::plain)
    }
    fn finish(&mut self) -> Result<AttributedText, Error> {
        self.0.finish_text_only().map(AttributedText::plain)
    }
    fn reset(&mut self) {
        self.0.reset();
    }
}

/// One reply's tokens to stream deltas.
pub struct ReplyStream {
    parser: MuseParser,
    drop_tools: bool,
}

impl ReplyStream {
    pub fn new(tokenizer: &Arc<Tokenizer>, tools: &[Value], drop_tools: bool) -> Result<Self, String> {
        let make = || {
            let marks = MuseTokens::resolve(&TokenizerEncoder::new(Arc::clone(tokenizer))?)?;
            MuseParser::new(marks, Box::new(TextOnly(TokenizerDecoder::new_text_only(Arc::clone(tokenizer)))), tools)
        };
        make().map(|parser| Self { parser, drop_tools }).map_err(|e| format!("reply parser: {e}"))
    }

    pub fn push(&mut self, token: u32) -> Result<Vec<ParsedStreamDelta>, String> {
        let events = self.parser.feed(&[token]).map_err(|e| format!("reply parser: {e}"))?;
        Ok(self.deltas(events))
    }

    pub fn finish(&mut self, cut: bool) -> Vec<ParsedStreamDelta> {
        let reason = if cut { FinishReason::Length } else { FinishReason::Stop };
        let events = self.parser.finish(reason).unwrap_or_default();
        self.deltas(events)
    }

    fn deltas(&self, events: Vec<AttributedEvent>) -> Vec<ParsedStreamDelta> {
        let one = |event: AttributedEvent| match event.event {
            Event::ReasoningDelta { delta } => Some(ParsedStreamDelta::Reasoning(delta)),
            Event::TextDelta { delta } => Some(ParsedStreamDelta::Text(delta)),
            _ if self.drop_tools => None,
            Event::ToolCallStart { index, name, .. } => {
                Some(ParsedStreamDelta::ToolCallStart { index, id: next_unique_tool_call_id(), name })
            }
            Event::ToolCallArgumentsDelta { index, delta } => Some(ParsedStreamDelta::ToolCallArgumentsDelta { index, delta }),
        };
        events.into_iter().filter_map(one).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> ConversationRequest {
        serde_json::from_value(json!({
            "id": "t", "model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [],
            "max_output_tokens": null, "temperature": 0.0, "top_p": 1.0, "top_k": null, "seed": null,
            "logprobs": false, "top_logprobs": 0, "prompt_logprobs": false, "routed_dp_rank": null,
            "stop": [], "reasoning_effort": null, "chat_template_kwargs": {"current_date": "2026-12-25"}, "extra": {}
        }))
        .unwrap()
    }

    #[test]
    fn days_follow_the_calendar() {
        for (days, want) in [(0, "1970-01-01"), (59, "1970-03-01"), (789, "1972-02-29"), (11_016, "2000-02-29"), (20_812, "2026-12-25")] {
            assert_eq!(day_of(Duration::from_secs(days * 86_400 + 5)), want);
        }
    }

    #[test]
    fn effort_and_date_reach_the_prompt() {
        for (effort, budget) in [(ReasoningEffortLevel::High, "256"), (ReasoningEffortLevel::XHigh, "512"), (ReasoningEffortLevel::Off, "8")] {
            let text = render(&request(), effort, None).unwrap().rendered_text();
            assert!(text.contains(&format!("Reasoning strength: {budget}.")), "{text}");
            assert!(text.contains("Current date: 2026-12-25."), "{text}");
        }
        assert!(render(&request(), ReasoningEffortLevel::High, Some("Use a tool.")).unwrap().rendered_text().contains("\n\nUse a tool.\n\n"));
    }

    /// With the model's own tokenizer: thinking, text split inside a character, and a tool call.
    #[test]
    fn a_reply_becomes_deltas() {
        let Ok(path) = std::env::var("MUSE_TOKENIZER") else { return eprintln!("SKIP: MUSE_TOKENIZER is not set") };
        let tokenizer = Arc::new(Tokenizer::from_file(path).unwrap());
        let reply = " to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Grüße 🙂<|eom|><|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"a\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let ids = tokenizer.encode(reply, false).unwrap().get_ids().to_vec();
        for drop_tools in [false, true] {
            let mut stream = ReplyStream::new(&tokenizer, &[], drop_tools).unwrap();
            let mut out: Vec<_> = ids.iter().flat_map(|&id| stream.push(id).unwrap()).collect();
            out.extend(stream.finish(false));
            let text: String = out.iter().filter_map(|d| if let ParsedStreamDelta::Text(t) = d { Some(t.as_str()) } else { None }).collect();
            let thought: String = out.iter().filter_map(|d| if let ParsedStreamDelta::Reasoning(t) = d { Some(t.as_str()) } else { None }).collect();
            assert_eq!((thought.as_str(), text.as_str()), ("hm", "Grüße 🙂"));
            let called = out.iter().any(|d| matches!(d, ParsedStreamDelta::ToolCallArgumentsDelta { delta, .. } if delta == "{\"a\":1}"));
            assert_eq!(called, !drop_tools);
        }
    }
}
