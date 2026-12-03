//! End-to-end through the real `ureq` transport against a one-shot local HTTP server.
#![cfg(all(feature = "http", not(target_arch = "wasm32")))]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::ops::ControlFlow;
use std::thread;

use sml_infer::http::OpenAiCompatBackend;
use sml_infer::{ChatMessage, FinishReason, GenerateRequest, InferError, InferenceBackend, Role};

/// Serves one request with `status` and `body`, and returns what the client sent.
fn serve_once(
    status: &str,
    content_type: &str,
    body: &str,
) -> (String, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (status, content_type, body) =
        (status.to_owned(), content_type.to_owned(), body.to_owned());
    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut head = String::new();
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = v.trim().parse().unwrap();
            }
            head.push_str(&line);
            if line == "\r\n" {
                break;
            }
        }
        let mut request_body = vec![0; length];
        reader.read_exact(&mut request_body).unwrap();
        head.push_str(&String::from_utf8(request_body).unwrap());
        let mut stream = stream;
        write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        head
    });
    (url, handle)
}

fn request() -> GenerateRequest {
    GenerateRequest {
        model: "smollm2:360m".into(),
        messages: vec![ChatMessage::new(Role::User, "hi")],
        max_tokens: Some(8),
        ..Default::default()
    }
}

#[test]
fn streams_a_completion_from_a_local_server() {
    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n\
               data: {\"choices\":[{\"delta\":{\"content\":\" there\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2}}\n\n\
               data: [DONE]\n\n";
    let (url, server) = serve_once("200 OK", "text/event-stream", sse);
    let backend = OpenAiCompatBackend::new(&url)
        .unwrap()
        .with_api_key("sk-local")
        .unwrap();

    let mut deltas = Vec::new();
    let c = backend
        .generate(&request(), &mut |d| {
            deltas.push(d.to_owned());
            ControlFlow::Continue(())
        })
        .unwrap();

    assert_eq!(deltas, ["Hi", " there"]);
    assert_eq!(c.finish, FinishReason::Stop);
    assert_eq!(c.usage.unwrap().completion_tokens, 2);

    let sent = server.join().unwrap();
    assert!(sent.starts_with("POST /v1/chat/completions"));
    assert!(sent.contains("Bearer sk-local"));
    assert!(sent.contains("\"stream\":true") && sent.contains("\"max_tokens\":8"));
}

#[test]
fn http_error_status_maps_to_provider_message() {
    let (url, server) = serve_once(
        "404 Not Found",
        "application/json",
        r#"{"error":{"message":"model not found"}}"#,
    );
    let backend = OpenAiCompatBackend::new(&url).unwrap();
    let err = backend
        .generate(&request(), &mut |_| ControlFlow::Continue(()))
        .unwrap_err();
    assert!(
        matches!(err, InferError::Http { status: 404, ref message } if message == "model not found")
    );
    server.join().unwrap();
}

#[test]
fn lists_models_from_a_local_server() {
    let (url, server) = serve_once(
        "200 OK",
        "application/json",
        r#"{"data":[{"id":"qwen2.5:0.5b"}]}"#,
    );
    let models = OpenAiCompatBackend::new(&url)
        .unwrap()
        .list_models()
        .unwrap();
    assert_eq!(models, ["qwen2.5:0.5b"]);
    assert!(server.join().unwrap().starts_with("GET /v1/models"));
}

#[test]
fn unreachable_server_is_an_io_error() {
    // Bind then drop to get a port nothing listens on.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let backend = OpenAiCompatBackend::new(&format!("http://127.0.0.1:{port}/v1")).unwrap();
    assert!(matches!(backend.list_models(), Err(InferError::Io(_))));
}
