use std::ops::ControlFlow;

use sml_infer::openai::{chat_request_body, decode_chat_stream, http_error, parse_model_list};
use sml_infer::sse::read_events;
use sml_infer::{ChatMessage, FinishReason, GenerateRequest, InferError, Role, Usage};

fn collect(stream: &str) -> (Vec<String>, Result<sml_infer::Completion, InferError>) {
    let mut deltas = Vec::new();
    let result = decode_chat_stream(stream.as_bytes(), &mut |d| {
        deltas.push(d.to_owned());
        ControlFlow::Continue(())
    });
    (deltas, result)
}

// OpenAI-style stream with `include_usage`: role chunk, content, finish, then a usage-only chunk.
const OPENAI_STREAM: &str = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"}}]}\n\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo ☕\"}}]}\n\n\
data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\"prompt_tokens_details\":{\"cached_tokens\":8}}}\n\n\
data: [DONE]\n\n";

#[test]
fn decodes_openai_stream_with_usage_and_cache_hits() {
    let (deltas, result) = collect(OPENAI_STREAM);
    let c = result.unwrap();
    assert_eq!(deltas, ["Hel", "lo ☕"]);
    assert_eq!(c.text, "Hello ☕");
    assert_eq!(c.finish, FinishReason::Stop);
    assert_eq!(
        c.usage,
        Some(Usage {
            prompt_tokens: 12,
            completion_tokens: 3,
            cached_prompt_tokens: Some(8)
        })
    );
}

// Ollama-style: CRLF line endings, usage on the finishing chunk, length stop.
#[test]
fn decodes_crlf_stream_with_usage_on_final_chunk() {
    let stream = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\r\n\r\n\
                  data: {\"choices\":[{\"delta\":{\"content\":\"b\"},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\r\n\r\n\
                  data: [DONE]\r\n\r\n";
    let (_, result) = collect(stream);
    let c = result.unwrap();
    assert_eq!(c.text, "ab");
    assert_eq!(c.finish, FinishReason::Length);
    assert_eq!(c.usage.unwrap().cached_prompt_tokens, None);
}

#[test]
fn callback_break_cancels_after_that_delta() {
    let mut seen = 0;
    let c = decode_chat_stream(OPENAI_STREAM.as_bytes(), &mut |_| {
        seen += 1;
        ControlFlow::Break(())
    })
    .unwrap();
    assert_eq!(seen, 1);
    assert_eq!(c.text, "Hel");
    assert_eq!(c.finish, FinishReason::Cancelled);
    assert_eq!(c.usage, None);
}

#[test]
fn provider_error_inside_stream_is_an_error() {
    let stream = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n\
                  data: {\"error\":{\"message\":\"model overloaded\"}}\n\n";
    let (_, result) = collect(stream);
    assert!(matches!(result, Err(InferError::Provider(m)) if m == "model overloaded"));
}

#[test]
fn malformed_json_is_a_decode_error() {
    let (_, result) = collect("data: {not json\n\n");
    assert!(matches!(result, Err(InferError::Decode(_))));
}

#[test]
fn stream_without_done_or_finish_still_returns_text() {
    let (_, result) = collect("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}");
    let c = result.unwrap();
    assert_eq!(c.text, "partial");
    assert!(matches!(c.finish, FinishReason::Other(_)));
}

#[test]
fn sse_joins_multiline_data_and_skips_comments_and_fields() {
    let mut events = Vec::new();
    let stopped = read_events(
        ": keep-alive\nevent: message\nid: 7\ndatafoo: nope\ndata: one\ndata:two\ndata\n\ndata: three\n"
            .as_bytes(),
        |d| {
            events.push(d.to_owned());
            ControlFlow::Continue(())
        },
    )
    .unwrap();
    assert!(!stopped);
    assert_eq!(events, ["one\ntwo\n", "three"]);
}

#[test]
fn request_body_includes_only_set_fields() {
    let mut req = GenerateRequest {
        model: "llama3.2:3b".into(),
        messages: vec![
            ChatMessage::new(Role::System, "rules"),
            ChatMessage::new(Role::User, "hi"),
        ],
        ..Default::default()
    };
    let body = chat_request_body(&req, true);
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert!(body.get("max_tokens").is_none() && body.get("stop").is_none());

    req.max_tokens = Some(256);
    req.stop = vec!["\n[User]:".into()];
    req.seed = Some(42);
    let body = chat_request_body(&req, false);
    assert_eq!(body["max_tokens"], 256);
    assert_eq!(body["stop"][0], "\n[User]:");
    assert_eq!(body["seed"], 42);
    assert!(body.get("stream_options").is_none());
}

#[test]
fn http_errors_use_provider_message_or_truncated_body() {
    let e = http_error(401, r#"{"error":{"message":"bad key","type":"auth"}}"#);
    assert!(matches!(e, InferError::Http { status: 401, ref message } if message == "bad key"));
    let long = "x".repeat(2_000);
    let InferError::Http { message, .. } = http_error(502, &long) else {
        panic!()
    };
    assert_eq!(message.len(), 500);
}

#[test]
fn parses_model_lists() {
    let ids =
        parse_model_list(r#"{"object":"list","data":[{"id":"qwen2.5:0.5b"},{"id":"llama3.2"}]}"#)
            .unwrap();
    assert_eq!(ids, ["qwen2.5:0.5b", "llama3.2"]);
    assert!(parse_model_list("{}").is_err());
}
