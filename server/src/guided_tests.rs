//! Answer formats over HTTP with a fake runner that writes down what it was asked: a format reaches the runner as the
//! plan it follows or the client gets a clear refusal, and with the switch off every line is the one of before.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::http_server::{
    BackendMode, BanzHttpApp, ServerConfig, build_http_app, render_chat_prompt, runner_bridge_config, with_told_format,
};
use crate::model_registry::{ModelRegistry, ModelSpec};

/// argv: folder for the request log and the switch the runner saw, then what its ready line adds.
const FAKE_RUNNER: &str = r#"
import json, os, sys
folder, more = sys.argv[1], json.loads(sys.argv[2])
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
with open(os.path.join(folder, "switch"), "w") as f:
    json.dump([os.environ.get("BANZ_CORE_GUIDED"), os.environ.get("BANZ_CORE_GUIDED_TOKENIZER")], f)
emit(dict({"event": "ready", "model": "fake", "protocol_version": 2, "max_slots": 8, "continuous_batching": True}, **more))
for raw in sys.stdin:
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
    if cmd == "shutdown":
        sys.exit(0)
    if cmd != "enqueue":
        continue
    if msg["max_tokens"] != 1:
        with open(os.path.join(folder, "requests"), "a") as log:
            log.write(raw)
    emit({"event": "token", "req_id": msg["req_id"], "tok": 77, "text": "ok"})
    emit({"event": "done", "req_id": msg["req_id"], "done": True, "finish_reason": "stop",
          "stats": {"output_tokens": 1, "prompt_tokens": len(msg["prompt_ids"])}})
"#;

struct Fixture {
    app: BanzHttpApp,
    folder: PathBuf,
}

impl Fixture {
    async fn start(name: &str, guided: bool, ready: Value) -> Self {
        let base = std::env::var_os("BANZ_TEST_SCRATCH_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let folder = base.join(format!("guided_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("test folder");
        let args = ["-u", "-c", FAKE_RUNNER, folder.to_str().expect("utf8 folder"), &ready.to_string()];
        let cfg = ServerConfig {
            runner_bin: Some("python3".into()),
            runner_args: args.map(str::to_owned).to_vec(),
            backend: BackendMode::Runner,
            guided,
            ..config()
        };
        let app = build_http_app(&cfg, &ModelRegistry::with_builtin_presets()).expect("app");
        let fixture = Self { app, folder };
        let started = Instant::now();
        while fixture.send(Request::get("/ready").body(Body::empty()).unwrap()).await.0 != StatusCode::OK {
            assert!(started.elapsed() < Duration::from_secs(10), "the server never got ready");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        fixture
    }

    async fn send(&self, ask: Request<Body>) -> (StatusCode, String) {
        let reply = self.app.router.clone().oneshot(ask).await.expect("response");
        let status = reply.status();
        let bytes = reply.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    async fn post(&self, path: &str, more: Value) -> (StatusCode, String) {
        let mut body = json!({"model": model(), "temperature": 0.0});
        let put = body.as_object_mut().unwrap();
        if path == "/v1/responses" {
            put.extend(json!({"input": "go", "max_output_tokens": 64}).as_object().unwrap().clone());
        } else {
            let turn = json!({"messages": [{"role": "user", "content": "go"}], "max_tokens": 64});
            put.extend(turn.as_object().unwrap().clone());
        }
        put.extend(more.as_object().expect("object").clone());
        let ask = Request::post(path).header(header::CONTENT_TYPE, "application/json");
        self.send(ask.body(Body::from(body.to_string())).unwrap()).await
    }

    /// The lines of the real chats the runner got, in order, without the request's number and time bound parts.
    fn lines(&self) -> Vec<Value> {
        let log = std::fs::read_to_string(self.folder.join("requests")).unwrap_or_default();
        let bare = |l: &str| {
            let mut line: Value = serde_json::from_str(l).expect("log line");
            for key in ["id", "req_id", "seed"] {
                line.as_object_mut().unwrap().remove(key);
            }
            line
        };
        log.lines().map(bare).collect()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if let Some(bridge) = self.app.runner_bridge.as_ref() {
            bridge.shutdown();
        }
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

/// Any preset does: nothing here depends on the model.
fn model() -> String {
    ModelRegistry::with_builtin_presets().model_ids()[0].to_string()
}

fn config() -> ServerConfig {
    ServerConfig {
        model_id: model(),
        dry_run_cpu_only: true,
        enable_demo: true,
        apply_env_levers: false,
        ..ServerConfig::default()
    }
}

fn schema() -> Value {
    json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": false})
}

fn chat_format() -> Value {
    json!({"response_format": {"type": "json_schema", "json_schema": {"name": "a", "strict": true, "schema": schema()}}})
}

fn follows() -> Value {
    json!({"guided_json": true})
}

/// Today: a mask that allows every token and the schema nowhere in the runner's line, and the fields nobody reads.
#[tokio::test]
async fn off_drops_the_schema_as_before() {
    let server = Fixture::start("off", false, follows()).await;
    let (status, _) = server.post("/v1/chat/completions", chat_format()).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = server.post("/v1/chat/completions", json!({"guided_json": schema()})).await;
    assert_eq!(status, StatusCode::OK);
    let lines = server.lines();
    assert_eq!(lines.len(), 2);
    assert!(lines.iter().all(|l| l.get("guided").is_none()));
    assert_eq!(lines[0]["vocab_bitmask"]["enforced_via_vocab_scan"], false);
    assert!(lines[1].get("vocab_bitmask").is_none());
    let seen = std::fs::read_to_string(server.folder.join("switch")).unwrap();
    assert_eq!(seen, "[null, null]");
}

#[tokio::test]
async fn every_spelling_reaches_the_runner_as_one_plan() {
    let server = Fixture::start("spellings", true, follows()).await;
    let flat = json!({"type": "json_schema", "name": "a", "schema": schema()});
    let asks = [
        ("/v1/chat/completions", chat_format()),
        ("/v1/chat/completions", json!({"guided_json": schema()})),
        ("/v1/chat/completions", json!({"structured_outputs": {"json": schema()}})),
        ("/v1/responses", json!({"text": {"format": flat}})),
        ("/v1/messages", json!({"output_config": {"format": flat}})),
        ("/v1/messages", json!({"output_format": flat})),
    ];
    for (path, more) in &asks {
        let (status, text) = server.post(path, more.clone()).await;
        assert_eq!(status, StatusCode::OK, "{path} {more}: {text}");
    }
    let plan = resin_http::guided::compile(&schema()).expect("plan");
    let lines = server.lines();
    assert_eq!(lines.len(), asks.len());
    for (line, ask) in lines.iter().zip(&asks) {
        assert_eq!(line["guided"], plan, "{ask:?}");
        assert!(line.get("vocab_bitmask").is_none(), "{ask:?}");
    }
    let seen = std::fs::read_to_string(server.folder.join("switch")).unwrap();
    assert!(seen.starts_with("[\"1\""), "{seen}");
}

#[tokio::test]
async fn what_cannot_be_followed_is_a_bad_request() {
    let server = Fixture::start("refused", true, follows()).await;
    let asks = [
        ("/v1/chat/completions", json!({"guided_regex": "a+"}), "guided_regex"),
        ("/v1/chat/completions", json!({"guided_json": {"type": "string", "pattern": "a+"}}), "pattern"),
        ("/v1/responses", json!({"text": {"format": {"type": "grammar"}}}), "text.format"),
        ("/v1/messages", json!({"output_config": {"format": {"type": "json_schema"}}}), "output_config.format"),
    ];
    for (path, more, word) in asks {
        let (status, text) = server.post(path, more.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {more}: {text}");
        assert!(text.contains(word) && text.contains("invalid_request_error"), "{path} {more}: {text}");
    }
    assert!(server.lines().is_empty());
}

/// A runner that does not say it follows formats never gets one, and the client is told.
#[tokio::test]
async fn a_runner_that_cannot_follow_is_not_asked() {
    let server = Fixture::start("cannot", true, json!({})).await;
    let (status, text) = server.post("/v1/chat/completions", chat_format()).await;
    assert_ne!(status, StatusCode::OK, "{text}");
    assert!(text.contains("cannot follow an answer format"), "{status} {text}");
    assert!(server.lines().is_empty());
    assert_eq!(server.post("/v1/chat/completions", json!({})).await.0, StatusCode::OK);
}

/// The switch changes nothing for chats without a format, with or without tools.
#[tokio::test]
async fn chats_without_a_format_are_the_same_either_way() {
    let tools = json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": schema()}}]});
    let asks = [json!({}), tools, json!({"response_format": {"type": "text"}})];
    let mut seen = Vec::new();
    for guided in [false, true] {
        let server = Fixture::start(&format!("plain_{guided}"), guided, follows()).await;
        for more in &asks {
            assert_eq!(server.post("/v1/chat/completions", more.clone()).await.0, StatusCode::OK);
        }
        seen.push(server.lines());
    }
    assert_eq!(seen[0].len(), asks.len());
    assert_eq!(seen[0], seen[1]);
}

#[test]
fn only_a_runner_can_follow_formats() {
    let cfg = ServerConfig { guided: true, backend: BackendMode::Ffi, ..config() };
    let err = build_http_app(&cfg, &ModelRegistry::with_builtin_presets()).err().expect("refused");
    assert!(err.contains("BANZ_CORE_GUIDED") && err.contains("runner"), "{err}");
}

/// The runner needs the token bytes: it gets the tokenizer this server reads, and nothing at all with the switch off.
#[test]
fn the_runner_gets_the_servers_tokenizer() {
    let env = |guided: bool, model_dir: Option<&str>, tokenizer: Option<&str>| {
        let cfg = ServerConfig {
            runner_bin: Some("runner".into()),
            model_dir: model_dir.map(Into::into),
            tokenizer_path: tokenizer.map(Into::into),
            guided,
            ..config()
        };
        runner_bridge_config(&cfg, 1).expect("config").runner_env
    };
    let on = |path: &str| {
        let pair = |k: &str, v: &str| (k.to_owned(), v.into());
        vec![pair("BANZ_CORE_GUIDED", "1"), pair("BANZ_CORE_GUIDED_TOKENIZER", path)]
    };
    assert_eq!(env(true, Some("/m"), None), on("/m/tokenizer.json"));
    assert_eq!(env(true, Some("/m"), Some("/t.json")), on("/t.json"));
    assert!(env(false, Some("/m"), Some("/t.json")).is_empty());
}

/// The model reads the schema it is held to: where its own template has a place for it there, else in the system message.
#[test]
fn the_prompt_names_the_schema_only_with_a_format() {
    let told = "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";
    let user = json!({"role": "user", "content": "go"});
    let system = |content: Value| json!([{"role": "system", "content": content}, user]);
    let text = |spec: &ModelSpec, messages: &Value, extra: Value| {
        let request = serde_json::from_value(json!({
            "id": "t", "model": "m", "messages": messages, "tools": [], "max_output_tokens": null, "temperature": 0.0,
            "top_p": 1.0, "top_k": null, "seed": null, "logprobs": false, "top_logprobs": 0, "prompt_logprobs": false,
            "routed_dp_rank": null, "stop": [], "reasoning_effort": null, "chat_template_kwargs": null, "extra": extra
        }));
        let request = with_told_format(spec, request.expect("request"));
        render_chat_prompt(spec, &request).map(|prompt| prompt.rendered_text())
    };
    let folder = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../models")).expect("models");
    let specs = folder.filter_map(|f| ModelSpec::from_json_str(&std::fs::read_to_string(f.ok()?.path()).ok()?).ok());
    let mut tried = Vec::new();
    for spec in specs.filter(|spec| text(spec, &json!([user]), json!({})).is_ok()) {
        tried.push(spec.model_id.clone());
        for messages in [json!([user]), system(json!("Be brief.")), system(json!([{"type": "text", "text": "Be brief."}]))] {
            let with = text(&spec, &messages, chat_format()).expect("prompt");
            let plain = text(&spec, &messages, json!({})).expect("prompt");
            let (before, after) = with.split_once(told.trim_start()).unwrap_or_else(|| panic!("{with}"));
            assert_eq!(serde_json::Deserializer::from_str(after).into_iter::<Value>().next().unwrap().unwrap(), schema(), "{with}");
            assert!(messages.as_array().unwrap().len() == 1 || (before.ends_with("\n\n") && before.trim_end().ends_with("Be brief.")), "{with}");
            assert!(!plain.contains("Response Format"), "{plain}");
        }
    }
    println!("prompts of {tried:?}");
    assert!(tried.len() >= 2, "{tried:?}");
}

#[tokio::test]
async fn the_runner_gets_the_longer_prompt() {
    let server = Fixture::start("told", true, follows()).await;
    for more in [json!({}), chat_format()] {
        assert_eq!(server.post("/v1/chat/completions", more).await.0, StatusCode::OK);
    }
    let sizes: Vec<usize> = server.lines().iter().map(|l| l["prompt_ids"].as_array().unwrap().len()).collect();
    assert!(sizes[1] > sizes[0], "{sizes:?}");
}
