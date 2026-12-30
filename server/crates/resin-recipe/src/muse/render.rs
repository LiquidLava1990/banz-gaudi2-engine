//! The prompt, part by part as the model folder's chat_template.jinja writes it.
use serde_json::{Value, json};

use super::MuseRecipe;
use crate::json::spaced;
use crate::render::{function, list, messages, object_arguments, text, truthy};
use crate::{Error, Prompt};

const ABOUT: &str = "You are an open source large language model trained by Meta Superintelligence Labs";
const CUTOFF: &str = "Knowledge cutoff: 2026-02-28.";
const TOOLS_HEAD: &str = include_str!("tools_head.txt");
const TOOLS_TAIL: &str = include_str!("tools_tail.txt");
const TO_SELF: &str = "- \"self\": private reasoning and tool planning.\n";
const TO_COMMENTARY: &str = "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
const TO_TOOL: &str = "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
const TO_USER: &str = "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";

/// Caller text that can spell no control token.
fn esc(value: &str) -> String {
    value.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}
fn esc_header(value: &str) -> String {
    esc(value).replace(['\r', '\n'], " ")
}
fn esc_attr(value: &str) -> String {
    let name = esc_header(value).replace('&', "&amp;").replace('"', "&quot;");
    name.replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

fn content(value: &Value) -> Result<String, Error> {
    let kinds = ["text", "input_text", "output_text"];
    match value {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(esc(text)),
        Value::Array(parts) => parts
            .iter()
            .map(|part| match text(&part["type"]) {
                kind if kinds.contains(&kind) => Ok(esc(text(&part["text"]))),
                kind => Err(Error::new(format!("a content part of type {kind:?} is not served; only text is"))),
            })
            .collect(),
        _ => Err(Error::new("message content must be text or content parts")),
    }
}

fn strength(effort: Option<&str>) -> Result<u32, Error> {
    match effort.unwrap_or("xhigh") {
        "low" => Ok(8),
        "medium" => Ok(32),
        "high" => Ok(256),
        "xhigh" => Ok(512),
        other => Err(Error::new(format!("reasoning_effort {other:?}: expected low, medium, high or xhigh"))),
    }
}

fn tool_line(tool: &Value) -> Result<String, Error> {
    let f = function(tool);
    if tool["type"] == "namespace" || truthy(&f["defer_loading"]) {
        return Err(Error::new("a tool namespace or a deferred tool is not served"));
    }
    let quoted = |v: &Value| esc(&spaced(&json!(text(v))));
    let parameters = match &f["parameters"] {
        p if !truthy(p) => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_owned(),
        p if p.get("additionalProperties").is_none() => {
            let whole = spaced(p);
            format!("{}, \"additionalProperties\": false}}", &whole[..whole.len() - 1])
        }
        p => spaced(p),
    };
    let (name, description) = (quoted(&f["name"]), quoted(&f["description"]));
    Ok(format!("\n{{\"name\": {name}, \"description\": {description}, \"parameters\": {}}}", esc(&parameters)))
}

fn tool_part(tools: &[Value]) -> Result<String, Error> {
    let lines = tools.iter().map(tool_line).collect::<Result<String, Error>>()?;
    Ok(format!("{}{lines}\n\n{}", TOOLS_HEAD.trim_end(), TOOLS_TAIL.trim_end()))
}

fn recipients(tools: &[Value]) -> String {
    let (mut about, mut names) = (format!("{TO_SELF}{TO_COMMENTARY}"), String::new());
    if let Some(first) = tools.first() {
        about += TO_TOOL;
        names = format!("\"[func_name] (e.g., {})\", ", esc_header(text(&function(first)["name"])));
    }
    format!(
        "Use the appropriate recipient for each message:\n\n{about}{TO_USER}\n# Valid recipients: \"self\", \"commentary\", {names}\"user\"."
    )
}

fn strip_effort_line(line: &str) -> (String, bool) {
    let keys: [&[u8]; 2] = [b"strength", b"effort"];
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut removed_any = false;
    while i < bytes.len() {
        if bytes[i] == b':' || bytes[i] == b'=' {
            let t1 = out.trim_end_matches(char::is_whitespace);
            let b1 = t1.as_bytes();
            let mut key_len = 0usize;
            for key in keys {
                if b1.len() >= key.len() && b1[b1.len() - key.len()..].eq_ignore_ascii_case(key) {
                    key_len = key.len();
                    break;
                }
            }
            if key_len > 0 {
                let t2 = &t1[..t1.len() - key_len];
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

fn strip_effort_directives(input: &str) -> String {
    let had_trailing_nl = input.ends_with('\n');
    let mut kept = Vec::new();
    let mut changed = false;
    for raw_ln in input.split('\n') {
        let (cleaned, removed) = strip_effort_line(raw_ln);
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

fn system(recipe: &MuseRecipe, instructions: &str, tools: &[Value]) -> Result<String, Error> {
    let mut parts = vec![ABOUT.to_owned(), CUTOFF.to_owned()];
    parts.extend(recipe.current_date.as_deref().filter(|d| !d.is_empty()).map(|d| format!("Current date: {d}.")));
    let cleaned_instructions = if recipe.lock_effort {
        strip_effort_directives(instructions)
    } else {
        instructions.to_owned()
    };
    if !cleaned_instructions.is_empty() {
        parts.push(cleaned_instructions.clone());
    }
    if !tools.is_empty() {
        parts.push(tool_part(tools)?);
    }
    let budget = strength(recipe.reasoning_effort.as_deref())?;
    if recipe.lock_effort || !cleaned_instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {budget}."));
    }
    parts.push(recipients(tools));
    Ok(parts.join("\n\n"))
}

/// The first message's text when it is an instruction. "Effort" is the template's own word for something else.
fn instructions(first: &Value) -> Result<Option<String>, Error> {
    if !["system", "developer"].contains(&text(&first["role"])) {
        return Ok(None);
    }
    let words = [("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"),
                 ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")];
    Ok(Some(words.iter().fold(content(&first["content"])?, |text, (from, to)| text.replace(from, to))))
}

fn message(prompt: &mut Prompt, header: &str, body: &str, end: &str) {
    prompt.special("<|start|>").text(header).special("<|message|>").text(body).special(end);
}

fn call(call: &Value) -> Result<String, Error> {
    let f = function(call);
    let mut out = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(text(&f["name"])));
    for (key, value) in object_arguments(&f["arguments"])?.iter() {
        let value = value.as_str().map_or_else(|| spaced(value), str::to_owned);
        out += &format!("<atem:parameter name=\"{}\">{}</atem:parameter>\n", esc_attr(key), esc(&value));
    }
    Ok(out + "</atem:invoke>\n</atem:function_calls>")
}

fn assistant(prompt: &mut Prompt, m: &Value, last_end: &str) -> Result<(), Error> {
    let thought = [&m["reasoning_content"], &m["reasoning"]].into_iter().map(text).find(|t| !t.is_empty());
    if let Some(thought) = thought {
        message(prompt, "assistant to=self", &esc(thought), "<|eom|>");
    }
    let (body, calls) = (content(&m["content"])?, list(&m["tool_calls"]));
    if calls.is_empty() {
        if !body.is_empty() || thought.is_none() {
            message(prompt, "assistant to=user", &body, "<|eot|>");
        }
        return Ok(());
    }
    if !body.is_empty() {
        message(prompt, "assistant to=commentary", &body, "<|eom|>");
    }
    for (i, c) in calls.iter().enumerate() {
        let end = if i + 1 == calls.len() { last_end } else { "<|eom|>" };
        message(prompt, &format!("assistant to={}", esc_header(text(&function(c)["name"]))), &call(c)?, end);
    }
    Ok(())
}

fn tool_result(prompt: &mut Prompt, m: &Value, all: &[Value]) -> Result<(), Error> {
    let id = text(&m["tool_call_id"]);
    let calls = all.iter().flat_map(|m| list(&m["tool_calls"]));
    let called = calls.filter(|c| !id.is_empty() && c["id"] == id).map(|c| text(&function(c)["name"])).next_back();
    let name = Some(text(&m["name"])).filter(|n| !n.is_empty()).or(called).unwrap_or(id);
    if name.is_empty() {
        return Err(Error::new("a tool message has no name and no matching tool_call_id"));
    }
    let body = format!("<tool_output name=\"{}\">\n{}\n</tool_output>", esc_attr(name), content(&m["content"])?);
    message(prompt, &format!("tool {}", esc_header(name)), &body, "<|eot|>");
    Ok(())
}

pub(super) fn prompt(recipe: &MuseRecipe, request: &Value) -> Result<Prompt, Error> {
    let all = messages(request, "Muse")?;
    let first = instructions(&all[0])?;
    let rest = &all[usize::from(first.is_some())..];
    let about = first.unwrap_or_default();
    let mut prompt = Prompt::new();
    prompt.special("<|begin_of_text|>");
    message(&mut prompt, "system", &system(recipe, &about, list(&request["tools"]))?, "<|eot|>");
    for (i, m) in rest.iter().enumerate() {
        let role = text(&m["role"]);
        let more = rest.get(i + 1).is_some_and(|next| next["role"] == role);
        match role {
            "system" | "developer" => {
                let raw = content(&m["content"])?;
                let body = if recipe.lock_effort { strip_effort_directives(&raw) } else { raw };
                message(&mut prompt, role, &body, "<|eot|>");
            }
            "user" => message(&mut prompt, role, &content(&m["content"])?, "<|eot|>"),
            "tool" => tool_result(&mut prompt, m, all)?,
            "assistant" => assistant(&mut prompt, m, if more { "<|eom|>" } else { "<|eot|>" })?,
            other => return Err(Error::new(format!("a message of role {other:?} is not known"))),
        }
    }
    prompt.special("<|start|>").text("assistant");
    Ok(prompt)
}
