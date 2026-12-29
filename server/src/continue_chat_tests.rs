//! Open chats across a runner restart, over HTTP, with a fake runner that dies in the middle of a reply.
//! The fake writes reply token n only when the prompt ends with exactly the tokens 0 to n-1, so a token that is lost,
//! repeated or out of order shows up as wrong text.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::http_server::{BackendMode, BanzHttpApp, ServerConfig, build_http_app};
use crate::model_registry::ModelRegistry;

/// argv: folder for the request log and the run counter, then the plan as JSON:
/// `texts` (reply tokens), `chats` (die once this many are open), `deaths` (one per run: `after` tokens, `how`),
/// `boot_s` (start time of the later runs), `reads_forever` (a continued chat never gets past its prompt).
const FAKE_RUNNER: &str = r#"
import json, os, sys, time
folder, plan = sys.argv[1], json.loads(sys.argv[2])
runs = os.path.join(folder, "runs")
run = os.path.getsize(runs) if os.path.exists(runs) else 0
open(runs, "a").write("x")
death = plan["deaths"][run] if run < len(plan["deaths"]) else None
if run:
    time.sleep(plan.get("boot_s", 0))
texts, held, poisoned = plan["texts"], [], False
FIRST = 1000

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def written(prompt):
    for n in range(min(len(prompt), len(texts)), 0, -1):
        if prompt[-n:] == list(range(FIRST, FIRST + n)):
            return n
    return 0

def write(msg, stop):
    n = written(msg["prompt_ids"])
    last = min(n + msg["max_tokens"], len(texts), stop)
    for i in range(n, last):
        emit({"event": "token", "req_id": msg["req_id"], "tok": FIRST + i, "text": texts[i]})
    return n, last

def finish(msg):
    n, last = write(msg, len(texts))
    emit({"event": "done", "req_id": msg["req_id"], "done": True, "finish_reason": "stop" if last == len(texts) else "length",
          "stats": {"output_tokens": last - n, "prompt_tokens": len(msg["prompt_ids"]), "checkpoint_id": 70 + run}})

def die():
    if death["how"] == "poison":
        for m in held:
            emit({"event": "error", "req_id": m["req_id"], "error": "forward_verify_block(batched_df2) failed"})
        return True
    if death["how"] == "half":
        sys.stdout.write('{"event": "token", "req_id": %d, "tok": 10' % held[0]["req_id"])
        sys.stdout.flush()
    os._exit(1)

emit({"event": "ready", "model": "fake", "protocol_version": 2, "max_slots": 8, "continuous_batching": True, "prefix_checkpoints": True})
for raw in sys.stdin:
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "ping":
        emit({"event": "pong", "seq": msg.get("seq", 0)})
    if cmd == "shutdown":
        sys.exit(0)
    if cmd == "cancel":
        open(os.path.join(folder, "cancels"), "a").write("x")
        emit({"event": "cancelled", "req_id": msg["req_id"]})
    if cmd != "enqueue":
        continue
    if msg["max_tokens"] == 1:
        emit({"event": "done", "req_id": msg["req_id"], "tok": 77, "text": "ok", "done": True})
        continue
    if poisoned:
        emit({"event": "error", "req_id": msg["req_id"], "error": "device compute stream poisoned after CG timeout (restart runner)"})
        continue
    with open(os.path.join(folder, "requests"), "a") as log:
        log.write(json.dumps(dict(msg, run=run)) + "\n")
    if run and plan.get("reads_forever") and written(msg["prompt_ids"]):
        continue
    if death is None:
        finish(msg)
        continue
    write(msg, death["after"])
    held.append(msg)
    if len(held) == plan.get("chats", 1):
        poisoned = die()
"#;

struct Fixture {
    app: BanzHttpApp,
    folder: PathBuf,
}

impl Fixture {
    async fn start(name: &str, plan: Value, continue_chats: bool) -> Self {
        let base = std::env::var_os("BANZ_TEST_SCRATCH_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let folder = base.join(format!("continue_chat_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).expect("test folder");
        let args = ["-u", "-c", FAKE_RUNNER, folder.to_str().expect("utf8 folder"), &plan.to_string()];
        let cfg = ServerConfig {
            model_id: "glm53_flash".into(),
            dry_run_cpu_only: true,
            enable_demo: true,
            apply_env_levers: false,
            backend: BackendMode::Runner,
            runner_bin: Some("python3".into()),
            runner_args: args.map(str::to_owned).to_vec(),
            continue_chats,
            ..ServerConfig::default()
        };
        let app = build_http_app(&cfg, &ModelRegistry::with_builtin_presets()).expect("app");
        let fixture = Self { app, folder };
        fixture.wait_until_ready().await;
        fixture
    }

    async fn wait_until_ready(&self) {
        let started = Instant::now();
        while started.elapsed() < Duration::from_secs(10) {
            let ask = Request::get("/ready").body(Body::empty()).unwrap();
            if self.app.router.clone().oneshot(ask).await.unwrap().status() == StatusCode::OK {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the server never got ready");
    }

    /// The chats the fake runner accepted, in order.
    fn requests(&self) -> Vec<Value> {
        let log = std::fs::read_to_string(self.folder.join("requests")).unwrap_or_default();
        log.lines().map(|l| serde_json::from_str(l).expect("log line")).collect()
    }

    async fn ask(&self, extra: Value) -> (StatusCode, Value) {
        ask(self.app.router.clone(), extra).await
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

async fn ask(router: Router, extra: Value) -> (StatusCode, Value) {
    let resp = post(router, extra).await;
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).expect("json reply"))
}

async fn post(router: Router, extra: Value) -> axum::response::Response {
    let mut body = json!({"model": "glm53_flash", "max_tokens": 64, "temperature": 0.0,
        "messages": [{"role": "user", "content": "go"}]});
    let fields = extra.as_object().expect("object").clone();
    body.as_object_mut().unwrap().extend(fields);
    let ask = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    router.oneshot(ask).await.expect("response")
}

fn words(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("w{i} ")).collect()
}

fn text_of(reply: &Value) -> &str {
    reply["choices"][0]["message"]["content"].as_str().unwrap_or("").trim_end()
}

fn full_text(n: usize) -> String {
    words(n).concat().trim_end().to_owned()
}

/// The part of a reply that must not change: message, finish reason and usage, without the random tool call ids.
fn comparable(mut reply: Value) -> Value {
    if let Some(calls) = reply["choices"][0]["message"]["tool_calls"].as_array_mut() {
        calls.iter_mut().for_each(|c| c["id"] = Value::Null);
    }
    json!([reply["choices"], reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"]])
}

/// Asks once without a death and once with the given ones, and returns both replies plus what the runner was asked.
async fn with_and_without(name: &str, mut plan: Value, deaths: Value, extra: Value) -> (Value, Value, Vec<Value>) {
    plan["deaths"] = json!([]);
    let calm = Fixture::start(&format!("{name}_calm"), plan.clone(), true).await;
    let (status, expected) = calm.ask(extra.clone()).await;
    assert_eq!(status, StatusCode::OK, "{expected}");
    plan["deaths"] = deaths;
    let shaken = Fixture::start(name, plan, true).await;
    let (status, got) = shaken.ask(extra).await;
    assert_eq!(status, StatusCode::OK, "{got}");
    (comparable(expected), comparable(got), shaken.requests())
}

fn ids(request: &Value) -> Vec<u64> {
    request["prompt_ids"].as_array().unwrap().iter().filter_map(Value::as_u64).collect()
}

fn assert_continued(requests: &[Value], tokens_kept: u64) {
    assert_eq!(requests.len(), 2, "one chat, one continuation");
    let kept: Vec<u64> = (1000..1000 + tokens_kept).collect();
    assert_eq!(ids(&requests[1]), [ids(&requests[0]), kept].concat());
    let (before, after) = (&requests[0]["max_tokens"], &requests[1]["max_tokens"]);
    assert_eq!(before.as_u64().unwrap() - after.as_u64().unwrap(), tokens_kept);
}

#[tokio::test]
async fn greedy_chat_goes_on_after_the_runner_dies_with_a_token_half_written() {
    let plan = json!({"texts": words(9)});
    let deaths = json!([{"after": 4, "how": "half"}]);
    let (expected, got, requests) = with_and_without("greedy", plan, deaths, json!({})).await;
    assert_eq!(got, expected);
    assert_continued(&requests, 4);
}

#[tokio::test]
async fn chat_that_had_not_written_yet_starts_again() {
    let plan = json!({"texts": words(5)});
    let deaths = json!([{"after": 0, "how": "exit"}]);
    let (expected, got, requests) = with_and_without("unwritten", plan, deaths, json!({})).await;
    assert_eq!(got, expected);
    assert_continued(&requests, 0);
}

#[tokio::test]
async fn sampled_chat_goes_on_with_its_settings_and_new_random_numbers() {
    let plan = json!({"texts": words(9)});
    let deaths = json!([{"after": 3, "how": "exit"}]);
    let extra = json!({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 5, "presence_penalty": 0.5});
    let (expected, got, requests) = with_and_without("sampled", plan, deaths, extra).await;
    assert_eq!(got, expected);
    assert_continued(&requests, 3);
    for key in ["temperature", "top_p", "top_k", "presence_penalty"] {
        assert_eq!(requests[0][key], requests[1][key], "{key}");
    }
    assert!(requests[1]["seed"].is_u64());
    assert_ne!(requests[0]["seed"], requests[1]["seed"], "the first draws must not repeat");
}

#[tokio::test]
async fn tool_call_cut_in_its_arguments_arrives_once_and_whole() {
    let texts = ["Sure. ", "<tool_", "call>{\"name\":\"add\",", "\"arguments\":{\"a\"", ":1,\"b\":2}}", "</tool_call>"];
    let extra = json!({"tools": [{"type": "function", "function": {"name": "add",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}}]});
    let deaths = json!([{"after": 4, "how": "exit"}]);
    let (expected, got, requests) = with_and_without("tools", json!({"texts": texts}), deaths, extra).await;
    assert_eq!(got[0][0]["message"]["tool_calls"].as_array().map(Vec::len), Some(1), "{got}");
    assert_eq!(got, expected);
    assert_continued(&requests, 4);
}

#[tokio::test]
async fn stop_string_cut_in_half_still_stops_and_never_shows() {
    let plan = json!({"texts": ["abc ", "ST", "OP", " never"]});
    let deaths = json!([{"after": 2, "how": "exit"}]);
    let (expected, got, requests) = with_and_without("stop", plan, deaths, json!({"stop": ["STOP"]})).await;
    assert_eq!(got, expected);
    let content = got[0][0]["message"]["content"].as_str().unwrap_or("");
    assert_eq!(content.trim_end(), "abc");
    assert_eq!(got[0][0]["finish_reason"], "stop");
    assert_continued(&requests, 2);
}

#[tokio::test]
async fn eight_chats_go_on_after_a_failed_step_on_a_poisoned_card() {
    let plan = json!({"texts": words(12), "chats": 8, "deaths": [{"after": 5, "how": "poison"}]});
    let fixture = Fixture::start("eight", plan, true).await;
    let mut chats = tokio::task::JoinSet::new();
    for _ in 0..8 {
        chats.spawn(ask(fixture.app.router.clone(), json!({})));
    }
    let replies = chats.join_all().await;
    for (status, reply) in &replies {
        assert_eq!((*status, text_of(reply)), (StatusCode::OK, full_text(12).as_str()), "{reply}");
        assert_eq!(reply["usage"]["completion_tokens"], 12);
    }
    let requests = fixture.requests();
    assert_eq!(requests.iter().filter(|r| r["run"] == 1).count(), 8);
    assert_eq!(requests.len(), 16);
    assert_eq!(fixture.app.runner_bridge.as_ref().unwrap().snapshot().restarts, 1);
}

#[tokio::test]
async fn second_death_ends_the_chat_with_the_error() {
    let deaths = json!([{"after": 3, "how": "exit"}, {"after": 6, "how": "exit"}]);
    let fixture = Fixture::start("twice", json!({"texts": words(9), "deaths": deaths}), true).await;
    let (status, reply) = fixture.ask(json!({})).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{reply}");
    assert!(reply.to_string().contains("runner exited"), "{reply}");
    assert_eq!(fixture.requests().len(), 2, "continued once, not twice");
}

#[tokio::test]
async fn flag_off_ends_the_chat_with_the_error_as_before() {
    let deaths = json!([{"after": 3, "how": "exit"}]);
    let fixture = Fixture::start("off", json!({"texts": words(9), "deaths": deaths}), false).await;
    let (status, reply) = fixture.ask(json!({})).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{reply}");
    fixture.wait_until_ready().await;
    assert_eq!(fixture.requests().len(), 1);
}

#[tokio::test]
async fn finished_reply_without_its_closing_frame_is_not_continued() {
    let deaths = json!([{"after": 4, "how": "exit"}]);
    let fixture = Fixture::start("ended", json!({"texts": words(9), "deaths": deaths}), true).await;
    let (status, reply) = fixture.ask(json!({"max_tokens": 4})).await;
    assert_eq!((status, text_of(&reply)), (StatusCode::OK, full_text(4).as_str()), "{reply}");
    assert_eq!(reply["choices"][0]["finish_reason"], "length");
    fixture.wait_until_ready().await;
    assert_eq!(fixture.requests().len(), 1);
}

#[tokio::test]
async fn structured_answer_is_not_continued() {
    let deaths = json!([{"after": 2, "how": "exit"}]);
    let fixture = Fixture::start("json", json!({"texts": words(9), "deaths": deaths}), true).await;
    let (status, _) = fixture.ask(json!({"response_format": {"type": "json_object"}})).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    fixture.wait_until_ready().await;
    assert_eq!(fixture.requests().len(), 1);
}

async fn read_until(body: &mut Body, needle: &str) {
    let mut seen = String::new();
    while !seen.contains(needle) {
        let frame = tokio::time::timeout(Duration::from_secs(5), body.frame()).await.expect("stream stalled");
        let data = frame.expect("stream ended early").expect("frame").into_data().unwrap_or_default();
        seen.push_str(&String::from_utf8_lossy(&data));
    }
}

/// Waits until the fake runner's one byte per entry file `name` holds `n` entries.
async fn wait_for_entries(folder: &Path, name: &str, n: u64) {
    let started = Instant::now();
    while std::fs::metadata(folder.join(name)).map_or(0, |m| m.len()) < n {
        assert!(started.elapsed() < Duration::from_secs(5), "{name} never reached {n}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn client_that_left_during_the_restart_is_not_continued() {
    let plan = json!({"texts": words(9), "deaths": [{"after": 3, "how": "exit"}], "boot_s": 1.0});
    let fixture = Fixture::start("gone", plan, true).await;
    let mut body = post(fixture.app.router.clone(), json!({"stream": true})).await.into_body();
    read_until(&mut body, "w2").await;
    wait_for_entries(&fixture.folder, "runs", 2).await;
    drop(body);
    fixture.wait_until_ready().await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(fixture.requests().len(), 1, "nobody reads the answer");
    let (status, reply) = fixture.ask(json!({})).await;
    assert_eq!((status, text_of(&reply)), (StatusCode::OK, full_text(9).as_str()), "{reply}");
}

#[tokio::test]
async fn client_that_left_while_the_new_runner_reads_frees_the_runner() {
    let plan = json!({"texts": words(9), "deaths": [{"after": 3, "how": "exit"}], "reads_forever": true});
    let fixture = Fixture::start("reading", plan, true).await;
    let mut body = post(fixture.app.router.clone(), json!({"stream": true})).await.into_body();
    read_until(&mut body, "w2").await;
    wait_for_entries(&fixture.folder, "runs", 2).await;
    while fixture.requests().len() < 2 {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    drop(body);
    wait_for_entries(&fixture.folder, "cancels", 1).await;
    let (status, reply) = fixture.ask(json!({})).await;
    assert_eq!((status, text_of(&reply)), (StatusCode::OK, full_text(9).as_str()), "{reply}");
}

#[tokio::test]
async fn streamed_chat_shows_every_token_once() {
    let plan = json!({"texts": words(30), "deaths": [{"after": 17, "how": "half"}]});
    let fixture = Fixture::start("streamed", plan, true).await;
    let body = post(fixture.app.router.clone(), json!({"stream": true})).await.into_body();
    let sse = String::from_utf8(body.collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let text: String = sse
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l.strip_prefix("data: ")?).ok())
        .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(text.trim_end(), full_text(30));
    assert!(sse.contains("[DONE]") && !sse.contains("error"), "{sse}");
}
