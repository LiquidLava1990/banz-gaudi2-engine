//! What coding clients send beside the plain forms, seen by the engine's side of the queue.

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use resin_http::{ContextLimit, ConversationRequest, GenerationJob, RequestCheck, RouteConfig, Sampling, TokenCounter, router};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

const PIXEL: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

fn post(path: &str, body: &Value) -> Request<Body> {
    Request::post(path).header(header::CONTENT_TYPE, "application/json").body(Body::from(body.to_string())).unwrap()
}

/// The request as the engine gets it (streamed, so the reply is not waited for), or the refusal.
async fn sent(path: &str, mut body: Value, routes: RouteConfig, counter: Option<TokenCounter>) -> Result<ConversationRequest, (StatusCode, Value)> {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(1);
    body["model"] = json!("m");
    body["stream"] = json!(true);
    let response = router("m", jobs, counter, routes, None).oneshot(post(path, &body)).await.unwrap();
    let status = response.status();
    if let Ok(job) = receiver.try_recv() {
        return Ok(job.request);
    }
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    Err((status, serde_json::from_slice(&bytes).unwrap()))
}

#[tokio::test]
async fn fields_sent_as_null_count_as_left_out() {
    let ask = json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 5, "tools": null, "temperature": null, "top_p": null, "stop": null,
                     "stop_sequences": null, "stream_options": null, "tool_choice": null, "response_format": null, "thinking": null});
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let request = sent(path, ask.clone(), RouteConfig::default(), None).await.unwrap();
        assert!(request.tools.is_empty() && request.stop.is_empty() && request.extra.is_empty(), "{path}: {request:?}");
        assert_eq!((request.temperature, request.top_p), (1.0, 1.0));
    }
}

#[tokio::test]
async fn sampling_left_out_is_the_models_own() {
    let routes = || RouteConfig { sampling: Sampling { temperature: 0.7, top_p: 0.95, top_k: Some(64) }, ..RouteConfig::default() };
    for (path, text) in [("/v1/chat/completions", "messages"), ("/v1/messages", "messages"), ("/v1/responses", "input")] {
        let ask = |more: Value| {
            let mut body = json!({"max_tokens": 5});
            body[text] = json!([{"role": "user", "content": "x"}]);
            body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            if path == "/v1/responses" {
                body.as_object_mut().unwrap().remove("max_tokens");
            }
            body
        };
        let left_out = sent(path, ask(json!({"top_p": null})), routes(), None).await.unwrap();
        assert_eq!((left_out.temperature, left_out.top_p, left_out.top_k), (0.7, 0.95, Some(64)), "{path}");
        let own = sent(path, ask(json!({"temperature": 0.0, "top_p": 1.0, "top_k": 5})), routes(), None).await.unwrap();
        assert_eq!((own.temperature, own.top_p, own.top_k), (0.0, 1.0, Some(5)), "{path}");
        assert!(sent(path, ask(json!({"top_p": 1.5})), routes(), None).await.is_err(), "{path}");
    }
}

#[tokio::test]
async fn faults_are_told_in_each_protocols_form() {
    let check = RequestCheck(Arc::new(|request| if request.messages[0]["role"] == "alien" { Err("no such role".into()) } else { Ok(()) }));
    let routes = RouteConfig { request_check: Some(check), ..RouteConfig::default() };
    for (path, top) in [("/v1/chat/completions", Value::Null), ("/v1/messages", json!("error"))] {
        for (body, word) in [(json!({"messages": [{"role": "alien"}], "max_tokens": 5}), "no such role"), (json!({"messages": "hi", "max_tokens": 5}), "messages")] {
            let (status, error) = sent(path, body, routes.clone(), None).await.unwrap_err();
            assert_eq!((status, &error["type"], &error["error"]["type"]), (StatusCode::BAD_REQUEST, &top, &json!("invalid_request_error")), "{error}");
            assert!(error["error"]["message"].as_str().unwrap().contains(word), "{error}");
        }
    }
}

#[tokio::test]
async fn a_prompt_past_the_context_starts_a_compaction() {
    let counter: TokenCounter = Arc::new(|_, reply| drop(reply.send(Ok(120))));
    let routes = RouteConfig { context_limit: Some(ContextLimit { max_tokens: 100, long_slot_max: None }), ..RouteConfig::default() };
    let ask = json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": 5});
    let (status, error) = sent("/v1/messages", ask.clone(), routes.clone(), Some(counter.clone())).await.unwrap_err();
    assert_eq!((status, &error["error"]["message"]), (StatusCode::BAD_REQUEST, &json!("prompt is too long: 120 tokens > 100 maximum")));
    let (status, error) = sent("/v1/chat/completions", ask, routes, Some(counter)).await.unwrap_err();
    assert_eq!((status, &error["error"]["code"]), (StatusCode::BAD_REQUEST, &json!("context_length_exceeded")));
    assert!(error["error"]["message"].as_str().unwrap().starts_with("This model's maximum context length is 100 tokens."));
}

#[tokio::test]
async fn a_responses_reply_comes_back_as_one_message_a_turn() {
    let call = |id: &str| json!({"type": "function_call", "id": "fc", "call_id": id, "name": "f", "arguments": "{}", "status": "completed"});
    let input = json!([
        {"role": "user", "content": [{"type": "input_text", "text": "a"}, {"type": "input_image", "image_url": "data:image/png;base64,AA=="}]},
        {"type": "reasoning", "id": "rs", "summary": [{"type": "summary_text", "text": "hm"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "b"}]}, call("1"), call("2"),
        {"type": "function_call_output", "call_id": "1", "output": "r1"}, {"type": "function_call_output", "call_id": "2", "output": [{"type": "input_text", "text": "r2"}]},
        {"type": "reasoning", "summary": []}, {"type": "message", "role": "assistant", "content": "c"}, {"role": "user", "content": "d"},
    ]);
    let routes = || RouteConfig { image_passthrough: false, ..RouteConfig::default() };
    let messages = sent("/v1/responses", json!({"input": input}), routes(), None).await.unwrap().messages;
    let roles: Vec<_> = messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "tool", "assistant", "user"]);
    assert_eq!(messages[0]["content"][0], json!({"type": "text", "text": "a"}));
    assert!(messages[0]["content"][1]["text"].as_str().unwrap().contains("text-only"));
    assert_eq!((&messages[1]["reasoning_content"], &messages[1]["content"][0]["text"]), (&json!("hm"), &json!("b")));
    assert_eq!((&messages[1]["tool_calls"][0]["id"], &messages[1]["tool_calls"][1]["id"]), (&json!("1"), &json!("2")));
    assert_eq!(messages[3]["content"], json!([{"type": "text", "text": "r2"}]));
    let odd = sent("/v1/responses", json!({"input": [{"type": "web_search_call"}]}), routes(), None).await.unwrap_err();
    assert_eq!(odd.0, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn a_picture_in_a_tools_result_is_shown_after_the_results() {
    let picture = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PIXEL}});
    let result = |id: &str, content: Value| json!({"type": "tool_result", "tool_use_id": id, "content": content});
    let turn = json!([result("1", json!([{"type": "text", "text": "a.png"}, picture])), result("2", json!("two")), {"type": "text", "text": "Go on."}]);
    let ask = json!({"max_tokens": 5, "messages": [{"role": "user", "content": turn}]});
    let seeing = RouteConfig { image_passthrough: true, ..RouteConfig::default() };
    let messages = sent("/v1/messages", ask.clone(), seeing, None).await.unwrap().messages;
    assert_eq!(messages.len(), 3);
    assert!(messages[0]["content"].as_str().unwrap().contains("shown after the tool results"));
    let parts = messages[2]["content"].as_array().unwrap();
    assert_eq!((&parts[0]["type"], &parts[1]["text"]), (&json!("image_url"), &json!("Go on.")));
    let blind = sent("/v1/messages", ask, RouteConfig::default(), None).await.unwrap().messages;
    assert!(blind[0]["content"].as_str().unwrap().contains("text-only"));
    assert_eq!(blind[2]["content"], "Go on.");
}

#[tokio::test]
async fn one_model_is_given_by_its_name_or_an_alias() {
    let routes = RouteConfig { model_aliases: vec!["other".into()], ..RouteConfig::default() };
    for (path, status) in [("/v1/models/m", StatusCode::OK), ("/v1/models/other", StatusCode::OK), ("/v1/models/none", StatusCode::NOT_FOUND)] {
        let (jobs, _receiver) = mpsc::channel::<GenerationJob>(1);
        let response = router("m", jobs, None, routes.clone(), None).oneshot(Request::get(path).body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(response.status(), status, "{path}");
    }
}

#[tokio::test]
async fn the_list_carries_the_aliases_and_the_facts_of_the_host() {
    let facts = serde_json::Map::from_iter([("cards".to_owned(), json!(4))]);
    let told = RouteConfig { model_aliases: vec!["other".into()], model_facts: facts, ..RouteConfig::default() };
    for (routes, aliases, cards) in [(told, json!(["other"]), json!(4)), (RouteConfig::default(), json!(null), json!(null))] {
        let (jobs, _receiver) = mpsc::channel::<GenerationJob>(1);
        let response = router("m", jobs, None, routes, None).oneshot(Request::get("/v1/models").body(Body::empty()).unwrap()).await.unwrap();
        let list: Value = serde_json::from_slice(&to_bytes(response.into_body(), 65_536).await.unwrap()).unwrap();
        assert_eq!((&list["data"][0]["aliases"], &list["data"][0]["cards"]), (&aliases, &cards));
    }
}
