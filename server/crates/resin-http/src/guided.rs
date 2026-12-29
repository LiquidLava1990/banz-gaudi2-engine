//! A request's answer format, compiled for the runner. Every spelling a client may use (OpenAI chat `response_format`,
//! Responses `text.format`, Anthropic `output_config.format`, `output_format`, `guided_json`, `structured_outputs.json`)
//! becomes one table of nodes (`banz/core/guided/plan.hpp`); what the table cannot say is refused by name, never dropped.
//! Strict tools and a forced tool call are served unbound, as without this module: coding clients send both by themselves,
//! and a refusal would end their session.
//! Where a schema leaves a choice to the writer the table may be narrower than the schema, never wider.

use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Value, json};

const MAX_KEYS: usize = 64;
const MAX_NODES: usize = 4096;
/// Values a range of whole numbers may leave: the table names each one.
const MAX_RANGE: i64 = 1024;
/// Words about a value that bind nothing (`format` is one by the JSON Schema standard).
const REMARKS: [&str; 14] = [
    "title", "description", "default", "examples", "example", "$schema", "$id", "$comment", "$defs", "definitions",
    "deprecated", "readOnly", "writeOnly", "format",
];
const TYPES: [&str; 7] = ["object", "array", "string", "number", "integer", "boolean", "null"];

/// The runner's table of the request's answer format, `None` when it asks for none, or why it is refused.
pub fn plan_of(tools: &[Value], extra: &BTreeMap<String, Value>) -> Result<Option<Value>, String> {
    refuse_unknown(extra)?;
    let Some((name, schema)) = schema_in(extra)? else { return Ok(None) };
    if !tools.is_empty() && !choice_is(extra, &["none"]) {
        return Err(format!("{name} together with tools is not supported; send tool_choice \"none\" or no tools"));
    }
    compile(&schema).map(Some).map_err(|why| format!("{name}: {why}"))
}

/// The schema of the request's answer format and the field that names it, `None` when it asks for none.
pub fn schema_in(extra: &BTreeMap<String, Value>) -> Result<Option<(&'static str, Value)>, String> {
    let mut found: Vec<(&'static str, Value)> = Vec::new();
    for (name, format) in formats(extra) {
        if let Some(schema) = schema_of(name, format)? {
            found.push((name, schema));
        }
    }
    if let [(first, _), .., (last, _)] = found.as_slice() {
        return Err(format!("{first} and {last} both name an answer format; send one"));
    }
    Ok(found.pop())
}

fn formats(extra: &BTreeMap<String, Value>) -> Vec<(&'static str, &Value)> {
    let inner = |outer: &str, key: &str| extra.get(outer).and_then(|v| v.get(key));
    [
        ("response_format", extra.get("response_format")),
        ("text.format", inner("text", "format")),
        ("output_config.format", inner("output_config", "format")),
        ("output_format", extra.get("output_format")),
        ("guided_json", extra.get("guided_json")),
        ("structured_outputs.json", inner("structured_outputs", "json")),
    ]
    .into_iter()
    .filter_map(|(name, v)| v.filter(|v| !v.is_null()).map(|v| (name, v)))
    .collect()
}

/// Formats of other kinds than JSON that some servers take: this one follows none of them.
fn refuse_unknown(extra: &BTreeMap<String, Value>) -> Result<(), String> {
    for key in ["guided_regex", "guided_choice", "guided_grammar", "structural_tag"] {
        if extra.get(key).is_some_and(|v| !v.is_null()) {
            return Err(format!("{key} is not supported; use response_format with a json_schema"));
        }
    }
    let other = extra.get("structured_outputs").and_then(Value::as_object);
    match other.and_then(|o| o.iter().find(|(k, v)| *k != "json" && !v.is_null() && **v != Value::Bool(false))) {
        Some((key, _)) => Err(format!("structured_outputs.{key} is not supported; use structured_outputs.json")),
        None => Ok(()),
    }
}

fn choice_is(extra: &BTreeMap<String, Value>, names: &[&str]) -> bool {
    let choice = extra.get("tool_choice");
    let name = choice.and_then(Value::as_str).or_else(|| choice.and_then(|c| c.get("type")).and_then(Value::as_str));
    name.is_some_and(|n| names.contains(&n))
}

/// The schema one format field asks for (`None`: plain text).
fn schema_of(name: &str, format: &Value) -> Result<Option<Value>, String> {
    if matches!(name, "guided_json" | "structured_outputs.json") {
        let schema = match format.as_str() {
            Some(text) => serde_json::from_str(text).map_err(|e| format!("{name}: not JSON: {e}"))?,
            None => format.clone(),
        };
        return Ok(Some(schema));
    }
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") => {
            // OpenAI chat nests the schema one level deeper than Responses and Anthropic do.
            let holder = format.get("json_schema").unwrap_or(format);
            let schema = holder.get("schema").filter(|s| s.is_object());
            schema.cloned().map(Some).ok_or_else(|| format!("{name}: json_schema needs a 'schema' object"))
        }
        Some(other) => Err(format!("{name}: type {other:?} is not supported; use text, json_object or json_schema")),
        None => Err(format!("{name}: needs an object with a string 'type'")),
    }
}

/// A schema as the runner's table.
pub fn compile(schema: &Value) -> Result<Value, String> {
    let mut c = Compiler { schema, nodes: Vec::new(), known: HashMap::new(), any: None };
    let root = c.node(schema, "schema")?;
    c.flatten_choices()?;
    c.check_ends()?;
    Ok(json!({"root": root, "nodes": c.nodes}))
}

struct Compiler<'a> {
    schema: &'a Value,
    nodes: Vec<Value>,
    known: HashMap<String, usize>,
    any: Option<usize>,
}

fn only(s: &Map<String, Value>, at: &str, known: &[&str]) -> Result<(), String> {
    match s.keys().find(|k| !known.contains(&k.as_str()) && !REMARKS.contains(&k.as_str())) {
        Some(key) => Err(format!("schema keyword {key:?} at {at} is not supported")),
        None => Ok(()),
    }
}

fn count(s: &Map<String, Value>, key: &str, at: &str) -> Result<Option<u32>, String> {
    let Some(v) = s.get(key) else { return Ok(None) };
    let n = v.as_u64().and_then(|n| u32::try_from(n).ok()).filter(|n| *n < u32::MAX);
    n.map(Some).ok_or_else(|| format!("{key} at {at} must be a count"))
}

/// The values of an integer with bounds, as text; `None` without any bound.
fn whole_range(s: &Map<String, Value>, at: &str) -> Result<Option<Vec<String>>, String> {
    let bound = |key: &str, inward: i64| -> Result<Option<i64>, String> {
        let Some(v) = s.get(key) else { return Ok(None) };
        let n = v.as_i64().and_then(|n| n.checked_add(inward));
        n.map(Some).ok_or_else(|| format!("{key} at {at} must be a whole number"))
    };
    let low = bound("minimum", 0)?.max(bound("exclusiveMinimum", 1)?);
    let high = match (bound("maximum", 0)?, bound("exclusiveMaximum", -1)?) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let (low, high) = match (low, high) {
        (None, None) => return Ok(None),
        (Some(low), Some(high)) => (low, high),
        _ => return Err(format!("minimum and maximum of the integer at {at} are only supported together")),
    };
    if low > high {
        return Err(format!("minimum and maximum at {at} leave no value"));
    }
    if high.checked_sub(low).is_none_or(|n| n >= MAX_RANGE) {
        return Err(format!("minimum and maximum at {at} leave more than {MAX_RANGE} values, which is not supported"));
    }
    Ok(Some((low..=high).map(|n| n.to_string()).collect()))
}

fn is_of(v: &Value, ty: &str) -> bool {
    match ty {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "number" => v.is_number(),
        "integer" => v.is_i64() || v.is_u64(),
        "boolean" => v.is_boolean(),
        _ => v.is_null(),
    }
}

impl Compiler<'_> {
    fn push(&mut self, node: Value) -> Result<usize, String> {
        if self.nodes.len() >= MAX_NODES {
            return Err(format!("the schema has more than {MAX_NODES} parts"));
        }
        self.nodes.push(node);
        Ok(self.nodes.len() - 1)
    }

    /// Any JSON value.
    fn any(&mut self) -> Result<usize, String> {
        if let Some(id) = self.any {
            return Ok(id);
        }
        let id = self.push(Value::Null)?;
        self.any = Some(id);
        let mut of = Vec::new();
        for node in [
            json!({"kind": "object", "other": id}),
            json!({"kind": "array", "other": id}),
            json!({"kind": "string"}),
            json!({"kind": "number"}),
            json!({"kind": "fixed", "values": ["true", "false", "null"]}),
        ] {
            of.push(self.push(node)?);
        }
        self.nodes[id] = json!({"kind": "choice", "choices": of});
        Ok(id)
    }

    fn node(&mut self, schema: &Value, at: &str) -> Result<usize, String> {
        let s = match schema {
            Value::Bool(true) => return self.any(),
            Value::Object(s) => s,
            _ => return Err(format!("{at} is not a schema this server can follow")),
        };
        if let Some(target) = s.get("$ref") {
            only(s, at, &["$ref"])?;
            return self.reference(target.as_str().unwrap_or(""), at);
        }
        if let Some(all) = s.get("allOf").and_then(Value::as_array).filter(|a| a.len() == 1) {
            only(s, at, &["allOf"])?;
            return self.node(&all[0], at);
        }
        if let Some(of) = s.get("anyOf") {
            only(s, at, &["anyOf"])?;
            return self.choice(of, &format!("{at}.anyOf"));
        }
        if s.contains_key("oneOf") && s.contains_key("discriminator") {
            only(s, at, &["oneOf", "discriminator"])?;
            return self.choice(&s["oneOf"], &format!("{at}.oneOf"));
        }
        if s.contains_key("enum") || s.contains_key("const") {
            return self.fixed(s, at);
        }
        self.typed(s, at)
    }

    /// `#`, `#/$defs/Name` and the like; a schema may name itself.
    fn reference(&mut self, target: &str, at: &str) -> Result<usize, String> {
        if let Some(id) = self.known.get(target) {
            return Ok(*id);
        }
        let schema = self.schema;
        let found = target.strip_prefix('#').and_then(|p| schema.pointer(p));
        let found = found.ok_or_else(|| format!("$ref {target:?} at {at} leads nowhere in the schema"))?;
        // A choice of one: the node the others may name before its parts are known.
        let id = self.push(Value::Null)?;
        self.known.insert(target.to_owned(), id);
        let of = self.node(found, target)?;
        self.nodes[id] = json!({"kind": "choice", "choices": [of]});
        Ok(id)
    }

    fn choice(&mut self, of: &Value, at: &str) -> Result<usize, String> {
        let list = of.as_array().filter(|a| !a.is_empty()).ok_or_else(|| format!("{at} must be a list of schemas"))?;
        let mut ids = Vec::new();
        for (i, schema) in list.iter().enumerate() {
            ids.push(self.node(schema, &format!("{at}[{i}]"))?);
        }
        self.push(json!({"kind": "choice", "choices": ids}))
    }

    fn fixed(&mut self, s: &Map<String, Value>, at: &str) -> Result<usize, String> {
        only(s, at, &["enum", "const", "type"])?;
        let all = match (s.get("enum"), s.get("const")) {
            (Some(Value::Array(a)), None) => a.clone(),
            (None, Some(one)) => vec![one.clone()],
            _ => return Err(format!("{at} needs either a list 'enum' or a 'const'")),
        };
        let types = types_of(s, at)?;
        let texts: Vec<String> = all
            .iter()
            .filter(|v| types.is_empty() || types.iter().any(|t| is_of(v, t)))
            .map(Value::to_string)
            .collect();
        if texts.is_empty() {
            return Err(format!("{at} allows no value"));
        }
        self.push(json!({"kind": "fixed", "values": texts}))
    }

    fn typed(&mut self, s: &Map<String, Value>, at: &str) -> Result<usize, String> {
        let mut types = types_of(s, at)?;
        if types.is_empty() {
            let by_words = [("object", "properties"), ("object", "additionalProperties"), ("array", "items")];
            match by_words.iter().find(|(_, word)| s.contains_key(*word)) {
                Some((ty, _)) => types.push((*ty).to_owned()),
                None => {
                    only(s, at, &[])?;
                    return self.any();
                }
            }
        }
        let words: Vec<&str> = types.iter().flat_map(|t| words_of(t)).copied().chain(["type"]).collect();
        only(s, at, &words)?;
        let mut ids = Vec::new();
        for ty in &types {
            ids.push(self.of_type(ty, s, at)?);
        }
        if ids.len() == 1 { Ok(ids[0]) } else { self.push(json!({"kind": "choice", "choices": ids})) }
    }

    fn of_type(&mut self, ty: &str, s: &Map<String, Value>, at: &str) -> Result<usize, String> {
        match ty {
            "object" => self.object(s, at),
            "array" => {
                let item = match s.get("items") {
                    Some(items) => self.node(items, &format!("{at}.items"))?,
                    None => self.any()?,
                };
                self.bounded(json!({"kind": "array", "other": item}), s, ["minItems", "maxItems"], at)
            }
            "string" => self.bounded(json!({"kind": "string"}), s, ["minLength", "maxLength"], at),
            "integer" => match whole_range(s, at)? {
                Some(values) => self.push(json!({"kind": "fixed", "values": values})),
                None => self.push(json!({"kind": ty})),
            },
            "number" => self.push(json!({"kind": ty})),
            "boolean" => self.push(json!({"kind": "fixed", "values": ["true", "false"]})),
            _ => self.push(json!({"kind": "fixed", "values": ["null"]})),
        }
    }

    fn bounded(&mut self, mut node: Value, s: &Map<String, Value>, keys: [&str; 2], at: &str) -> Result<usize, String> {
        let (min, max) = (count(s, keys[0], at)?, count(s, keys[1], at)?);
        if min.unwrap_or(0) > max.unwrap_or(u32::MAX) {
            return Err(format!("{} is above {} at {at}", keys[0], keys[1]));
        }
        if let Some(n) = min {
            node["min"] = json!(n);
        }
        if let Some(n) = max {
            node["max"] = json!(n);
        }
        self.push(node)
    }

    /// Keys in any order, each at most once. Without a word on other keys an object that names keys gets no others.
    fn object(&mut self, s: &Map<String, Value>, at: &str) -> Result<usize, String> {
        let none = Map::new();
        let named = match s.get("properties") {
            Some(p) => p.as_object().ok_or_else(|| format!("properties at {at} must be an object"))?,
            None => &none,
        };
        let other = match s.get("additionalProperties") {
            Some(Value::Bool(false)) => None,
            None if !named.is_empty() => None,
            None | Some(Value::Bool(true)) => Some(self.any()?),
            Some(schema) => Some(self.node(schema, &format!("{at}.additionalProperties"))?),
        };
        let mut required = Vec::new();
        for r in s.get("required").and_then(Value::as_array).into_iter().flatten() {
            required.push(r.as_str().ok_or_else(|| format!("required at {at} must list names"))?);
        }
        let mut keys = Vec::new();
        for (name, schema) in named {
            let id = self.node(schema, &format!("{at}.{name}"))?;
            keys.push(key(name, id, required.contains(&name.as_str())));
        }
        for name in required.iter().filter(|r| !named.contains_key(**r)) {
            let id = other.ok_or_else(|| format!("{at} requires {name:?} but does not allow it"))?;
            if !keys.contains(&key(name, id, true)) {
                keys.push(key(name, id, true));
            }
        }
        if keys.len() > MAX_KEYS {
            return Err(format!("{at} names more than {MAX_KEYS} keys"));
        }
        let mut node = json!({"kind": "object", "keys": keys});
        if let Some(id) = other {
            node["other"] = json!(id);
        }
        self.push(node)
    }

    /// The runner wants choices of plain nodes: a choice in a choice gives its own ones instead.
    fn flatten_choices(&mut self) -> Result<(), String> {
        let before = self.nodes.clone();
        for (id, node) in self.nodes.iter_mut().enumerate().filter(|(_, n)| n["kind"] == "choice") {
            let mut plain: Vec<usize> = Vec::new();
            let mut seen = vec![id];
            let mut todo = ids_in(&before[id], "choices");
            todo.reverse();
            while let Some(one) = todo.pop() {
                if before[one]["kind"] != "choice" {
                    if !plain.contains(&one) {
                        plain.push(one);
                    }
                } else if !seen.contains(&one) {
                    seen.push(one);
                    todo.extend(ids_in(&before[one], "choices").into_iter().rev());
                }
            }
            if plain.is_empty() {
                return Err("a $ref in the schema only names itself".into());
            }
            node["choices"] = json!(plain);
        }
        Ok(())
    }

    /// Every part has an answer that ends (a value that must hold itself has none).
    fn check_ends(&self) -> Result<(), String> {
        let mut ends = vec![false; self.nodes.len()];
        loop {
            let now: Vec<bool> = self.nodes.iter().map(|n| can_end(n, &ends)).collect();
            if now == ends {
                break;
            }
            ends = now;
        }
        if ends.iter().all(|e| *e) { Ok(()) } else { Err("a part of the schema must hold itself without end".into()) }
    }
}

fn key(name: &str, id: usize, required: bool) -> Value {
    let quoted = Value::from(name).to_string();
    json!({"text": &quoted[1..quoted.len() - 1], "node": id, "required": required})
}

fn ids_in(node: &Value, list: &str) -> Vec<usize> {
    node[list].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|n| n as usize).collect()
}

fn can_end(n: &Value, ends: &[bool]) -> bool {
    let end = |v: &Value| v.as_u64().is_some_and(|id| ends[id as usize]);
    match n["kind"].as_str() {
        Some("object") => n["keys"].as_array().is_none_or(|keys| keys.iter().all(|k| k["required"] != true || end(&k["node"]))),
        Some("array") => n["min"].as_u64().unwrap_or(0) == 0 || end(&n["other"]),
        Some("choice") => ids_in(n, "choices").iter().any(|id| ends[*id]),
        _ => true,
    }
}

fn words_of(ty: &str) -> &'static [&'static str] {
    match ty {
        "object" => &["properties", "required", "additionalProperties"],
        "array" => &["items", "minItems", "maxItems"],
        "string" => &["minLength", "maxLength"],
        "integer" => &["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"],
        _ => &[],
    }
}

fn types_of(s: &Map<String, Value>, at: &str) -> Result<Vec<String>, String> {
    let list = match s.get("type") {
        None => return Ok(Vec::new()),
        Some(Value::Array(a)) => a.clone(),
        Some(one) => vec![one.clone()],
    };
    let mut out: Vec<String> = Vec::new();
    for t in &list {
        let name = t.as_str().filter(|n| TYPES.contains(n)).ok_or_else(|| format!("type {t} at {at} is not a JSON type"))?;
        out.push(name.to_owned());
    }
    // An integer is a number too.
    if out.iter().any(|t| t == "number") {
        out.retain(|t| t != "integer");
    }
    if out.is_empty() { Err(format!("type at {at} is empty")) } else { Ok(out) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(extra: Value) -> Result<Option<Value>, String> {
        plan_of(&[], &serde_json::from_value(extra).unwrap())
    }

    fn schema() -> Value {
        json!({"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}},
               "required": ["city", "n"], "additionalProperties": false})
    }

    #[test]
    fn every_spelling_of_one_format_gives_the_same_plan() {
        let want = compile(&schema()).unwrap();
        for extra in [
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "strict": true, "schema": schema()}}}),
            json!({"text": {"format": {"type": "json_schema", "name": "x", "schema": schema()}}}),
            json!({"output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema()}}}),
            json!({"output_format": {"type": "json_schema", "schema": schema()}}),
            json!({"guided_json": schema()}),
            json!({"guided_json": schema().to_string()}),
            json!({"structured_outputs": {"json": schema()}}),
        ] {
            assert_eq!(ask(extra.clone()).unwrap(), Some(want.clone()), "{extra}");
        }
    }

    #[test]
    fn plain_requests_have_no_plan() {
        for extra in [
            json!({}),
            json!({"response_format": {"type": "text"}}),
            json!({"response_format": null, "guided_regex": null}),
            json!({"text": {"format": {"type": "text"}, "verbosity": "low"}}),
            json!({"output_config": {"effort": "max"}}),
        ] {
            assert_eq!(ask(extra.clone()).unwrap(), None, "{extra}");
        }
    }

    #[test]
    fn what_cannot_be_followed_is_refused_by_name() {
        let with = |s: Value| json!({"guided_json": s});
        for (extra, word) in [
            (json!({"guided_regex": "a+"}), "guided_regex"),
            (json!({"guided_choice": ["a"]}), "guided_choice"),
            (json!({"structured_outputs": {"regex": "a"}}), "structured_outputs.regex"),
            (json!({"response_format": {"type": "xml"}}), "xml"),
            (json!({"response_format": "json"}), "response_format"),
            (json!({"response_format": {"type": "json_schema"}}), "schema"),
            (json!({"response_format": {"type": "json_object"}, "guided_json": schema()}), "both"),
            (with(json!({"type": "string", "pattern": "a+"})), "pattern"),
            (with(json!({"type": "object", "properties": {"n": {"type": "integer", "minimum": 1}}})), "schema.n"),
            (with(json!({"type": "integer", "minimum": 0, "maximum": 5000})), "1024"),
            (with(json!({"type": "integer", "minimum": 0.5, "maximum": 3})), "whole number"),
            (with(json!({"type": "integer", "minimum": 4, "exclusiveMaximum": 4})), "no value"),
            (with(json!({"type": "number", "minimum": 0})), "minimum"),
            (with(json!({"oneOf": [{"type": "string"}]})), "oneOf"),
            (with(json!({"$ref": "#/$defs/no"})), "leads nowhere"),
            (with(json!({"$ref": "#"})), "itself"),
            (with(json!({"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]})), "without end"),
            (with(json!({"type": "what"})), "what"),
            (with(json!({"enum": [1], "type": "string"})), "no value"),
            (with(json!({"type": "array", "minItems": 3, "maxItems": 2})), "minItems"),
            (with(json!({"type": "object", "properties": {"a": {}}, "required": ["b"]})), "requires"),
        ] {
            let why = ask(extra.clone()).expect_err(&extra.to_string());
            assert!(why.contains(word), "{extra}: {why}");
        }
    }

    #[test]
    fn strict_and_forced_tools_are_served_unbound() {
        let tool = |strict: Value| vec![json!({"name": "f", "parameters": {}, "strict": strict})];
        let plan = |tools: &[Value], extra: Value| plan_of(tools, &serde_json::from_value(extra).unwrap());
        for choice in [json!("auto"), json!("none"), json!({"type": "auto"}), Value::Null, json!("required"), json!({"type": "any"}), json!({"type": "tool", "name": "f"})] {
            for strict in [json!(true), json!(false), json!(null)] {
                assert_eq!(plan(&tool(strict), json!({"tool_choice": choice})).unwrap(), None);
            }
        }
        let format = json!({"response_format": {"type": "json_object"}});
        assert!(plan(&tool(json!(null)), format).unwrap_err().contains("tools"));
    }

    #[test]
    fn a_schema_that_names_itself_and_unions_compile() {
        let tree = json!({"$ref": "#/$defs/node", "$defs": {"node": {"type": "object", "properties": {
            "v": {"type": ["integer", "null"]}, "kind": {"const": "n"}, "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]},
            "all": {"type": "array", "items": {"$ref": "#/$defs/node"}}}, "required": ["v", "next"]}}});
        let plan = compile(&tree).unwrap();
        let nodes = plan["nodes"].as_array().unwrap();
        assert!(nodes.iter().all(|n| n["kind"].is_string()), "{plan}");
        for n in nodes.iter().filter(|n| n["kind"] == "choice") {
            assert!(ids_in(n, "choices").iter().all(|id| nodes[*id]["kind"] != "choice"), "{plan}");
        }
    }

    /// The runner's test (engine/tests/test_core_guided.cpp) reads the same plans and tries the replies on them.
    #[test]
    fn plans_are_the_ones_the_runner_is_tested_with() {
        let text = include_str!("../../../../engine/tests/data/guided_plans.txt");
        let of = |word: &str| -> Vec<Value> {
            text.lines().filter_map(|l| l.strip_prefix(word)).map(|l| serde_json::from_str(l).expect(l)).collect()
        };
        let (schemas, plans) = (of("schema "), of("plan "));
        let got: Vec<Value> = schemas.iter().map(|s| compile(s).expect("plan")).collect();
        got.iter().for_each(|plan| println!("plan {plan}"));
        assert_eq!(got.len(), 10);
        assert_eq!(got, plans);
    }

    #[test]
    fn keys_are_json_text() {
        let plan = compile(&json!({"type": "object", "properties": {"a\"b": true}})).unwrap();
        assert!(plan["nodes"].as_array().unwrap().iter().any(|n| n["keys"][0]["text"] == "a\\\"b"), "{plan}");
    }
}
