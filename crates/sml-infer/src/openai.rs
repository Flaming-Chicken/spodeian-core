//! OpenAI-compatible chat wire format: request body builder, streaming chunk decoder,
//! and model list parser. Pure functions; any transport supplies the bytes.
//!
//! Works with OpenAI-style hosts and local servers that speak the same API (Ollama
//! `/v1`, LM Studio, llama.cpp `server`, vLLM).

use std::io::BufRead;
use std::ops::ControlFlow;

use serde_json::{Value, json};

use crate::backend::{Completion, FinishReason, GenerateRequest, InferError, Usage};
use crate::sse;

/// Builds the JSON body for `POST /chat/completions`. Streaming requests ask for a
/// final usage chunk (`stream_options.include_usage`), which servers that don't know
/// the option ignore.
pub fn chat_request_body(request: &GenerateRequest, stream: bool) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("model".into(), json!(request.model));
    map.insert("messages".into(), json!(request.messages));
    map.insert("stream".into(), json!(stream));
    if stream {
        map.insert("stream_options".into(), json!({ "include_usage": true }));
    }
    if let Some(v) = request.max_tokens {
        map.insert("max_tokens".into(), json!(v));
    }
    if let Some(v) = request.temperature {
        map.insert("temperature".into(), json!(v));
    }
    if let Some(v) = request.top_p {
        map.insert("top_p".into(), json!(v));
    }
    if let Some(v) = request.seed {
        map.insert("seed".into(), json!(v));
    }
    if !request.stop.is_empty() {
        map.insert("stop".into(), json!(request.stop));
    }
    Value::Object(map)
}

/// Decodes a streamed `chat.completions` response (SSE bytes) into a [`Completion`],
/// passing each text delta to `on_delta`. Stops early, with
/// [`FinishReason::Cancelled`], when `on_delta` returns [`ControlFlow::Break`].
pub fn decode_chat_stream<R: BufRead>(
    reader: R,
    on_delta: &mut dyn FnMut(&str) -> ControlFlow<()>,
) -> Result<Completion, InferError> {
    let mut text = String::new();
    let mut usage = None;
    let mut finish: Option<FinishReason> = None;
    let mut failure: Option<InferError> = None;

    let stopped_early = sse::read_events(reader, |data| {
        if data == "[DONE]" {
            return ControlFlow::Break(());
        }
        let chunk: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(e) => {
                failure = Some(InferError::Decode(format!("{e}: {data}")));
                return ControlFlow::Break(());
            }
        };
        if let Some(message) = error_message(&chunk) {
            failure = Some(InferError::Provider(message));
            return ControlFlow::Break(());
        }
        if let Some(u) = parse_usage(&chunk) {
            usage = Some(u);
        }
        let Some(choice) = chunk.get("choices").and_then(|c| c.get(0)) else {
            return ControlFlow::Continue(());
        };
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            finish = Some(map_finish(reason));
        }
        match choice.pointer("/delta/content").and_then(Value::as_str) {
            Some(delta) if !delta.is_empty() => {
                text.push_str(delta);
                if on_delta(delta).is_break() {
                    finish = Some(FinishReason::Cancelled);
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            }
            _ => ControlFlow::Continue(()),
        }
    })?;

    if let Some(err) = failure {
        return Err(err);
    }
    // `[DONE]` also stops the reader early; only a callback break sets `Cancelled`.
    let finish = match finish {
        Some(f) => f,
        None if stopped_early => FinishReason::Other("stream ended without finish_reason".into()),
        None => FinishReason::Other("stream ended early".into()),
    };
    Ok(Completion {
        text,
        usage,
        finish,
    })
}

/// Turns a non-2xx response body into an error, using the provider's `error.message`
/// when the body has one.
pub fn http_error(status: u16, body: &str) -> InferError {
    let message = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| error_message(&v))
        .unwrap_or_else(|| body.chars().take(500).collect());
    InferError::Http { status, message }
}

/// Parses `GET /models` (`{"data":[{"id":...}]}`) into model ids.
pub fn parse_model_list(body: &str) -> Result<Vec<String>, InferError> {
    let value: Value =
        serde_json::from_str(body).map_err(|e| InferError::Decode(format!("model list: {e}")))?;
    let data = value
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| InferError::Decode("model list has no `data` array".into()))?;
    Ok(data
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_owned))
        .collect())
}

fn error_message(value: &Value) -> Option<String> {
    let err = value.get("error")?;
    Some(
        err.get("message")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| err.to_string()),
    )
}

fn parse_usage(chunk: &Value) -> Option<Usage> {
    let u = chunk.get("usage")?;
    let count = |p: &str| {
        u.pointer(p)
            .and_then(Value::as_u64)
            .map(|n| n.min(u32::MAX as u64) as u32)
    };
    Some(Usage {
        prompt_tokens: count("/prompt_tokens")?,
        completion_tokens: count("/completion_tokens").unwrap_or(0),
        cached_prompt_tokens: count("/prompt_tokens_details/cached_tokens"),
    })
}

fn map_finish(reason: &str) -> FinishReason {
    match reason {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        other => FinishReason::Other(other.to_owned()),
    }
}
