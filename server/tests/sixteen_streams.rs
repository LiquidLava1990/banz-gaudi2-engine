//! 16 and more streaming chats at once, over real sockets, against a fake runner with 24 seats: every chat is sent to
//! the runner side by side, streams its text in order and ends, one client that stops reading holds up nobody else,
//! and the tables all chats share are large enough that a chat's next turn still finds what its last one left.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use banz_f1_server::http_server::{
    BackendMode, BanzHttpApp, BootCheckState, PromptTokenizer, ServerConfig, build_http_app_with_tokenizer,
};
use banz_f1_server::model_registry::ModelSpec;
use resin_recipe::Prompt;
use serde_json::{Value, json};

const SPEC: &str = include_str!("../../models/deepseek_v4_1_flash_1214.json");
const SEATS: usize = 24;
/// Only stops a hang; every test ends in a few seconds.
const LIMIT: Duration = Duration::from_secs(40);

/// argv: chats that must be seated before the first token of any (a smaller cap anywhere never starts), seats, and
/// tokens a chat. A step of 2 ms gives every chat its next token: token i of the chat with seed s reads "s:i ", and
/// seed 900 gets 16 of 16 KiB each instead. A chat's checkpoint stays in its seat (0 bytes); its last word says whether
/// the request named the checkpoint this seed saved before.
const FAKE_RUNNER: &str = r#"
import json, queue, sys, threading, time
start_at, seats, tokens = (int(a) for a in sys.argv[1:4])
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
lines = queue.Queue()
def read():
    for raw in sys.stdin:
        lines.put(json.loads(raw))
    lines.put({"cmd": "shutdown"})
threading.Thread(target=read, daemon=True).start()
emit({"event": "ready", "protocol_version": 2, "max_slots": seats, "continuous_batching": True, "prefix_checkpoints": True})
sys.stdout.flush()
live, saved, next_ck, started = {}, {}, 1, False
def take(msg):
    cmd = msg["cmd"]
    if cmd == "shutdown":
        sys.exit(0)
    if cmd == "ping":
        emit({"event": "pong", "seq": msg["seq"]})
    elif cmd == "cancel":
        live.pop(msg["req_id"], None)
        emit({"event": "cancelled", "req_id": msg["req_id"]})
    elif cmd == "evict_slot":
        emit({"event": "slot_evicted", "checkpoint_id": msg["checkpoint_id"]})
    elif cmd == "enqueue" and msg["max_tokens"] == 1:
        emit({"event": "done", "req_id": msg["req_id"], "tok": 7, "text": "ok", "finish_reason": "stop"})
    elif cmd == "enqueue" and len(live) >= seats:
        emit({"event": "error", "req_id": msg["req_id"], "error": "more chats than seats"})
    elif cmd == "enqueue":
        live[msg["req_id"]] = [msg, 0]
def step():
    global next_ck
    for rid, chat in list(live.items()):
        msg, i = chat
        seed = msg["seed"]
        if i < tokens:
            text, burst = ("x" * 16384, 16) if seed == 900 else (f"{seed}:{i} ", 1)
            for _ in range(burst):
                emit({"event": "token", "req_id": rid, "tok": 10 + i % 50, "text": text, "is_thinking": False})
            chat[1] += 1
            continue
        hit = seed in saved and msg.get("checkpoint_id") == saved[seed]
        emit({"event": "token", "req_id": rid, "tok": 9, "text": "warm" if hit else "cold", "is_thinking": False})
        emit({"event": "done", "req_id": rid, "finish_reason": "stop", "checkpoint_id": next_ck, "checkpoint_bytes": 0,
              "checkpoint_tokens": len(msg["prompt_ids"]) - 3, "slot_id": 0, "stats": {"output_tokens": tokens + 1}})
        saved[seed] = next_ck
        next_ck += 1
        del live[rid]
while True:
    if not started or not live:
        take(lines.get())
    while not lines.empty():
        take(lines.get())
    started = started or len(live) >= start_at
    if started:
        step()
        time.sleep(0.002)
    sys.stdout.flush()
"#;

struct Server {
    app: BanzHttpApp,
    addr: SocketAddr,
}

impl Server {
    async fn start(start_at: usize, tokens: usize) -> Self {
        let spec = ModelSpec::from_json_str(SPEC).expect("spec");
        let words = Arc::new(PromptTokenizer::DeterministicFallback { vocab_size: spec.vocab_size });
        let runner = ["-u", "-c", FAKE_RUNNER, &start_at.to_string(), &SEATS.to_string(), &tokens.to_string()];
        let cfg = ServerConfig { runner_args: runner.map(str::to_owned).to_vec(), ..config() };
        let app = build_http_app_with_tokenizer(&cfg, spec, words).expect("app");
        let started = Instant::now();
        while app.telemetry.boot_check() != BootCheckState::Pass {
            assert!(started.elapsed() < LIMIT, "the server never got ready");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = socket.local_addr().expect("address");
        tokio::spawn(resin_http::serve_router_with_shutdown(socket, app.router.clone(), std::future::pending()));
        Self { app, addr }
    }

    /// One turn of every chat in `asks` at the same time, each on a connection and a thread of its own.
    async fn turn(&self, asks: Vec<Value>) -> Vec<Reply> {
        let addr = self.addr;
        let open = asks.into_iter().map(|ask| tokio::task::spawn_blocking(move || Client::send(addr, &ask).read_all()));
        let mut replies = Vec::new();
        for reply in open.collect::<Vec<_>>() {
            replies.push(reply.await.expect("client thread"));
        }
        replies
    }

    /// Nothing refused, cancelled, dropped or restarted, and every seat is free again.
    fn assert_clean(&self, chats: usize) {
        let s = self.app.runner_bridge.as_ref().expect("bridge").snapshot();
        let booted = 1;
        assert_eq!(s.requests_completed as usize, chats + booted, "{s:?}");
        let lost = [s.requests_failed, s.requests_cancelled, s.stalled_client_drops, s.slot_timeouts, s.restarts];
        assert_eq!(lost, [0; 5], "{s:?}");
        assert_eq!((s.inflight, s.zombie_slots), (0, 0), "{s:?}");
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.app.shutdown_runner();
    }
}

fn config() -> ServerConfig {
    ServerConfig {
        world_size: 4,
        dry_run_cpu_only: true,
        enable_demo: true,
        apply_env_levers: false,
        enable_prefix_prefill_skip: true,
        backend: BackendMode::Runner,
        runner_bin: Some("python3".into()),
        ..ServerConfig::default()
    }
}

struct Reply {
    text: String,
    pieces: usize,
    finish: Option<String>,
    ended: bool,
    first: Instant,
    last: Instant,
}

struct Client {
    wire: BufReader<TcpStream>,
}

impl Client {
    fn send(addr: SocketAddr, ask: &Value) -> Self {
        let mut socket = TcpStream::connect(addr).expect("connect");
        socket.set_read_timeout(Some(LIMIT)).expect("read limit");
        let body = ask.to_string();
        write!(
            socket,
            "POST /v1/chat/completions HTTP/1.1\r\nhost: t\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        )
        .expect("send");
        let mut wire = BufReader::new(socket);
        let status = line(&mut wire);
        while !line(&mut wire).is_empty() {}
        assert!(status.contains(" 200 "), "{status}");
        Self { wire }
    }

    /// The next HTTP chunk; `None` at the end of the body.
    fn chunk(&mut self) -> Option<Vec<u8>> {
        let size = usize::from_str_radix(&line(&mut self.wire), 16).expect("chunk size");
        let mut data = vec![0u8; size];
        self.wire.read_exact(&mut data).expect("chunk");
        line(&mut self.wire);
        (size > 0).then_some(data)
    }

    fn read_all(mut self) -> Reply {
        let now = Instant::now();
        let mut reply = Reply { text: String::new(), pieces: 0, finish: None, ended: false, first: now, last: now };
        let mut waiting = Vec::new();
        while let Some(data) = self.chunk() {
            waiting.extend_from_slice(&data);
            while let Some(end) = waiting.windows(2).position(|w| w == b"\n\n") {
                let event: Vec<u8> = waiting.drain(..end + 2).collect();
                let event = String::from_utf8(event).expect("utf8 event");
                if let Some(data) = event.trim_end().strip_prefix("data: ") {
                    reply.read(data);
                }
            }
        }
        reply
    }
}

fn line(wire: &mut BufReader<TcpStream>) -> String {
    let mut text = String::new();
    wire.read_line(&mut text).expect("line");
    text.trim_end().to_owned()
}

impl Reply {
    fn read(&mut self, data: &str) {
        assert!(!self.ended, "an event after [DONE]: {data}");
        if data == "[DONE]" {
            self.ended = true;
            return;
        }
        let event: Value = serde_json::from_str(data).expect("event json");
        assert!(event.get("error").is_none(), "{event}");
        let choice = &event["choices"][0];
        if let Some(piece) = choice["delta"]["content"].as_str().filter(|p| !p.is_empty()) {
            self.last = Instant::now();
            if self.pieces == 0 {
                self.first = self.last;
            }
            self.pieces += 1;
            self.text.push_str(piece);
        }
        if let Some(why) = choice["finish_reason"].as_str() {
            self.finish = Some(why.to_owned());
        }
    }

    fn assert_whole(&self, seed: usize, tokens: usize, last_word: &str) {
        let text: String = (0..tokens).map(|i| format!("{seed}:{i} ")).chain([last_word.to_owned()]).collect();
        assert!(self.text == text, "chat {seed}: text lost or out of order: {:.200}", self.text);
        assert!(self.pieces >= tokens, "chat {seed}: {} pieces for {tokens} tokens", self.pieces);
        assert_eq!((self.finish.as_deref(), self.ended), (Some("stop"), true), "chat {seed}");
    }
}

fn ask(seed: usize, messages: &[Value]) -> Value {
    json!({"model": spec_id(), "stream": true, "max_tokens": 8000, "seed": seed, "temperature": 0.0, "messages": messages})
}

fn spec_id() -> String {
    ModelSpec::from_json_str(SPEC).expect("spec").model_id
}

fn user(text: impl Into<String>) -> Value {
    json!({"role": "user", "content": text.into()})
}

async fn within<T>(work: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(LIMIT, work).await.expect("the chats hang")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sixteen_chats_stream_side_by_side_in_order() {
    let (chats, tokens) = (16, 300);
    let server = Server::start(chats, tokens).await;
    let asks = (0..chats).map(|s| ask(s, &[user(format!("chat {s}"))])).collect();
    let replies = within(server.turn(asks)).await;
    for (seed, reply) in replies.iter().enumerate() {
        reply.assert_whole(seed, tokens, "cold");
    }
    let all_began = replies.iter().map(|r| r.first).max().unwrap();
    let one_ended = replies.iter().map(|r| r.last).min().unwrap();
    assert!(all_began < one_ended, "a chat waited for another to end");
    server.assert_clean(chats);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chats_beyond_the_seats_wait_and_none_is_dropped() {
    let (chats, tokens) = (40, 60);
    let server = Server::start(SEATS, tokens).await;
    let asks = (0..chats).map(|s| ask(s, &[user(format!("chat {s}"))])).collect();
    for (seed, reply) in within(server.turn(asks)).await.iter().enumerate() {
        reply.assert_whole(seed, tokens, "cold");
    }
    server.assert_clean(chats);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_stops_reading_holds_up_nobody_else() {
    let (others, tokens) = (15, 600);
    let server = Server::start(others + 1, tokens).await;
    let addr = server.addr;
    let stuck = tokio::task::spawn_blocking(move || Client::send(addr, &ask(900, &[user("I stop reading")])));
    let asks = (0..others).map(|s| ask(s, &[user(format!("chat {s}"))])).collect();
    for (seed, reply) in within(server.turn(asks)).await.iter().enumerate() {
        reply.assert_whole(seed, tokens, "cold");
    }
    let s = server.app.runner_bridge.as_ref().unwrap().snapshot();
    assert_eq!((s.requests_completed, s.requests_failed), (others as u64 + 1, 0), "{s:?}");
    assert_eq!(s.stalled_client_drops, 1, "only the stuck chat is let go: {s:?}");
    drop(stuck.await.expect("the stuck client connected"));
}

/// 16 chats of 14K tokens are more than the default byte budget holds by the estimate for a runner that reports no size.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sixteen_long_chats_find_their_seats_again() {
    let chats = 16;
    let server = Server::start(chats, 1).await;
    let long: String = (0..14_000).map(|i| format!("w{i} ")).collect();
    let first: Vec<_> = (0..chats).map(|s| vec![user(format!("chat {s} {long}"))]).collect();
    let asks = first.iter().enumerate().map(|(s, m)| ask(s, m)).collect();
    for (seed, reply) in within(server.turn(asks)).await.iter().enumerate() {
        reply.assert_whole(seed, 1, "cold");
    }
    let second = first.into_iter().enumerate().map(|(s, mut messages)| {
        messages.extend([json!({"role": "assistant", "content": "yes"}), user("and then?")]);
        ask(s, &messages)
    });
    for (seed, reply) in within(server.turn(second.collect())).await.iter().enumerate() {
        reply.assert_whole(seed, 1, "warm");
    }
    let sent = server.app.runner_bridge.as_ref().unwrap().snapshot().slot_evictions_sent;
    assert_eq!(sent, 0, "the server gave up checkpoints the runner still holds");
}

/// Each message is a span of its own: 24 chats of 40 messages, all of them read from the cache on the next turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_next_turn_of_every_chat_reads_its_history_from_the_cache() {
    const MESSAGES: u64 = 40;
    let raw = json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
        "added_tokens": [{"id": 0, "content": "<|m|>", "single_word": false, "lstrip": false, "rstrip": false,
                          "normalized": false, "special": true}],
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"<|m|>": 0, "word": 1, "?": 2}, "unk_token": "?"},
    });
    let words = PromptTokenizer::from_json_bytes(raw.to_string().as_bytes(), "<words>").expect("tokenizer");
    let words = Arc::new(words.with_prefix_tok_cache(true));
    let cfg = ServerConfig { runner_args: ["-c", "input()"].map(str::to_owned).to_vec(), ..config() };
    let spec = ModelSpec::from_json_str(SPEC).expect("spec");
    let app = build_http_app_with_tokenizer(&cfg, spec, Arc::clone(&words)).expect("app");
    let history = |chat: u64| {
        let mut prompt = Prompt::new();
        for m in 0..MESSAGES {
            prompt.special("<|m|>").text(format!("chat {chat} message {m} {}", "word ".repeat(30)));
        }
        prompt
    };
    let chats = 0..SEATS as u64;
    for _turn in 0..2 {
        for chat in chats.clone() {
            words.encode_prompt(&history(chat)).expect("encoded");
        }
    }
    app.shutdown_runner();
    let seen = words.prefix_tok_cache_stats().expect("cache on");
    let spans = SEATS as u64 * MESSAGES;
    assert_eq!((seen.misses, seen.exact_hits), (spans, spans), "{seen:?}");
}
