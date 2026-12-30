//! Muse-Glimmer's conversation format: every message names its recipient ("to=self" is thinking, "to=user" the answer,
//! any other name a tool). The prompt follows the model folder's chat_template.jinja; pictures, tool namespaces and
//! deferred tools are refused by name.

mod call;
mod render;

use serde_json::Value;

use crate::parser::{EventSink, Grammar, Parser, emit_tool, tokens};
use crate::{AttributedText, Decoder, Encoder, Error, FinishReason, Prompt, Recipe, RecipeDefaults, ResponseParser};

tokens! { MuseTokens {
    start => ["<|start|>"],
    message => ["<|message|>"],
    message_end => ["<|eom|>"],
    turn_end => ["<|eot|>"],
}}

enum State {
    /// Between `<|start|>` and `<|message|>`: who the message is for.
    Header(String),
    Thinking,
    Text,
    Tool(String),
    Done,
}

/// Splits a reply by its messages' recipients. A tool call is given when its message ends.
pub type MuseParser = Parser<MuseGrammar>;
pub struct MuseGrammar {
    tokens: MuseTokens,
    state: State,
    tools: Vec<Value>,
    tool_index: usize,
}

impl MuseParser {
    /// A parser for a prompt that ends inside the open header ("<|start|>assistant"). `tools`: the request's own, whose
    /// schemas say which arguments are text.
    pub fn new(tokens: MuseTokens, decoder: Box<dyn Decoder>, tools: &[Value]) -> Result<Self, Error> {
        tokens.validate()?;
        let state = State::Header(String::new());
        Ok(Self::with_grammar(MuseGrammar { tokens, state, tools: tools.to_vec(), tool_index: 0 }, decoder))
    }
}

/// What a message of this header holds.
fn addressed(header: &str) -> State {
    match header.split_whitespace().find_map(|word| word.strip_prefix("to=")) {
        Some("self") => State::Thinking,
        None | Some("user" | "commentary") => State::Text,
        Some(_) => State::Tool(String::new()),
    }
}

impl MuseGrammar {
    /// Gives the calls of a tool message that ended; one that holds none is text, or nothing when the limit `cut` it.
    fn end_message(&mut self, cut: bool, events: &mut EventSink) {
        let State::Tool(body) = std::mem::replace(&mut self.state, State::Header(String::new())) else { return };
        match call::parse(&body, &self.tools) {
            Some(calls) => {
                for (name, arguments) in calls {
                    emit_tool(&mut self.tool_index, name, Value::Object(arguments).to_string(), events);
                }
            }
            None if cut || body.is_empty() => {}
            None => events.text(AttributedText::plain(body), false),
        }
    }
}

impl Grammar for MuseGrammar {
    fn channel(&self) -> Option<&'static str> {
        match self.state {
            State::Text => Some("content"),
            State::Thinking => Some("reasoning"),
            State::Tool(_) => Some("tool"),
            State::Header(_) | State::Done => None,
        }
    }
    fn is_control(&self, id: u32) -> bool {
        self.tokens.ids().contains(&id)
    }
    fn ended(&self) -> bool {
        matches!(self.state, State::Done)
    }
    fn text(&mut self, text: AttributedText, events: &mut EventSink) -> Result<(), Error> {
        match &mut self.state {
            _ if text.is_empty() => {}
            State::Header(held) | State::Tool(held) => held.push_str(&text),
            State::Thinking => events.text(text, true),
            State::Text => events.text(text, false),
            State::Done => {}
        }
        Ok(())
    }
    fn control(&mut self, id: u32, events: &mut EventSink) -> Result<(), Error> {
        if id == self.tokens.message {
            if let State::Header(header) = &self.state {
                self.state = addressed(header);
            }
            return Ok(());
        }
        self.end_message(false, events);
        self.state = if id == self.tokens.turn_end { State::Done } else { State::Header(String::new()) };
        Ok(())
    }
    fn finish(&mut self, reason: FinishReason, events: &mut EventSink) -> Result<(), Error> {
        self.end_message(reason == FinishReason::Length, events);
        Ok(())
    }
}

#[derive(Clone, Debug, Default, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MuseRecipe {
    /// "low", "medium", "high" or "xhigh" (the template's default).
    pub reasoning_effort: Option<String>,
    /// YYYY-MM-DD; left out of the prompt when absent.
    pub current_date: Option<String>,
    /// When true, strips caller "reasoning strength:" lines and always emits server strength.
    #[serde(default, skip)]
    pub lock_effort: bool,
}

impl Recipe for MuseRecipe {
    fn from_config(params: Value, _: &RecipeDefaults<'_>) -> Result<Self, Error> {
        crate::recipe::params(params)
    }
    fn render(&self, request: &Value) -> Result<Prompt, Error> {
        let mut opts = crate::recipe::options("Muse", self, request)?;
        opts.lock_effort = self.lock_effort;
        if self.lock_effort {
            opts.reasoning_effort = self.reasoning_effort.clone();
        }
        render::prompt(&opts, request)
    }
    fn create_parser(
        &self,
        encoder: &dyn Encoder,
        decoder: Box<dyn Decoder>,
        request: &Value,
        _prompt_ids: &[u32],
    ) -> Result<Box<dyn ResponseParser>, Error> {
        let tools = crate::render::list(&request["tools"]);
        Ok(Box::new(MuseParser::new(MuseTokens::resolve(encoder)?, decoder, tools)?))
    }
    fn stop_token_ids(&self, encoder: &dyn Encoder) -> Result<Vec<u32>, Error> {
        ["<|end_of_text|>", "<|eot|>"].iter().map(|mark| encoder.special_id(mark)).collect()
    }
}
