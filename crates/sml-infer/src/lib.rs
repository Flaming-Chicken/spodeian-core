//! # sml-infer
//!
//! One [`InferenceBackend`] trait for every route a chat turn can take: a bundled
//! local model, a local server (Ollama, LM Studio), a user's own API key, or a cloud
//! host. This first release ships the OpenAI-compatible route:
//!
//! - [`sse`] and [`openai`] are pure decoders (no I/O, compile on `wasm32`), so any
//!   transport can feed them bytes.
//! - `http::OpenAiCompatBackend` (feature `http`, native targets) streams
//!   `/v1/chat/completions` over a blocking `ureq` connection.
//!
//! Generation streams text deltas to a callback. Returning
//! [`std::ops::ControlFlow::Break`] from the callback cancels the request: the stream
//! stops at the next delta and the result reports [`FinishReason::Cancelled`].
//!
//! **Stability:** experimental (0.x). The trait will gain capability queries when the
//! in-process Candle backend lands.

pub mod backend;
pub mod openai;
pub mod sse;

#[cfg(all(feature = "http", not(target_arch = "wasm32")))]
pub mod http;

pub use backend::{
    ChatMessage, Completion, FinishReason, GenerateRequest, InferError, InferenceBackend, Role,
    Usage,
};
