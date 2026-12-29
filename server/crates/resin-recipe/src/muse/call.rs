//! Tool calls as the model writes them: `<atem:invoke name="N">` with `<atem:parameter name="K">V</atem:parameter>`.
use serde_json::{Map, Value};

use crate::render::{function, schema_is_text, schema_takes_text, text_or_null};

/// How one kind of element opens and closes, and what closes the element around it.
struct Kind {
    open: &'static str,
    close: &'static str,
    outer: &'static str,
}
const INVOKE: Kind = Kind { open: "<atem:invoke name=\"", close: "</atem:invoke>", outer: "</atem:function_calls>" };
const PARAMETER: Kind = Kind { open: "<atem:parameter name=\"", close: "</atem:parameter>", outer: "</atem:invoke>" };

/// Every call of a message, or None when it holds none or one is not whole.
pub(super) fn parse(body: &str, tools: &[Value]) -> Option<Vec<(String, Map<String, Value>)>> {
    let mut calls = Vec::new();
    for (name, inner) in elements(body, INVOKE)? {
        let schema = tools.iter().map(function).find(|f| f["name"] == name.as_str()).map(|f| &f["parameters"]["properties"]);
        let arguments = elements(inner, PARAMETER)?
            .into_iter()
            .map(|(key, raw)| {
                let value = argument(raw, schema.map(|s| &s[key.as_str()]));
                (key, value)
            })
            .collect();
        calls.push((name, arguments));
    }
    (!calls.is_empty()).then_some(calls)
}

/// The (name, inside) pairs of one kind of element; None when one does not close.
fn elements(text: &str, kind: Kind) -> Option<Vec<(String, &str)>> {
    let (mut found, mut rest) = (Vec::new(), text);
    while let Some((_, after)) = rest.split_once(kind.open) {
        let (name, after) = after.split_once("\">")?;
        let (inside, after) = inside_of(after, &kind)?;
        found.push((unescape(name), inside));
        rest = after;
    }
    Some(found)
}

/// Splits at the close that ends the element. A value may hold the marks itself (a file about this very format), so a
/// close counts when the next element, the outer close or nothing follows it; when none does, the first one counts.
fn inside_of<'a>(text: &'a str, kind: &Kind) -> Option<(&'a str, &'a str)> {
    let ends = |after: &str| {
        let next = after.trim_start();
        next.is_empty() || next.starts_with(kind.open) || next.starts_with(kind.outer)
    };
    let closes = text.match_indices(kind.close).map(|(at, mark)| (&text[..at], &text[at + mark.len()..]));
    closes.clone().find(|(_, after)| ends(after)).or_else(|| closes.clone().next())
}

/// Text where the schema says text or the value is no JSON; else the JSON value.
fn argument(raw: &str, declared: Option<&Value>) -> Value {
    let text = || Value::String(raw.to_owned());
    match declared {
        Some(schema) if schema_is_text(schema) => text(),
        Some(schema) if schema_takes_text(schema) => text_or_null(raw),
        _ => serde_json::from_str(raw).unwrap_or_else(|_| text()),
    }
}

fn unescape(name: &str) -> String {
    name.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}
