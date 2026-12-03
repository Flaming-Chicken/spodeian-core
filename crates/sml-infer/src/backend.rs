//! Backend-neutral request, result and error types, and the [`InferenceBackend`] trait.

use std::ops::ControlFlow;

use serde::{Deserialize, Serialize};

/// Who wrote a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

/// One message in a chat transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

/// A chat generation request. Optional fields left `None` use the backend's defaults.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerateRequest {
    /// Model id as the backend knows it (for example `"llama3.2:3b"` on Ollama).
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub seed: Option<u64>,
    /// Stop sequences, such as `"\n[User]:"` for the multi-speaker stop in M2 ensembles.
    pub stop: Vec<String>,
}

/// Token counts reported by the backend. `cached_prompt_tokens` is set when the
/// backend reports prompt-cache hits (it feeds the Spark cost breakdown).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_prompt_tokens: Option<u32>,
}

/// Why generation ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// The model finished or hit a stop sequence.
    Stop,
    /// `max_tokens` was reached.
    Length,
    /// The caller's callback returned [`ControlFlow::Break`].
    Cancelled,
    /// The stream ended without a reason, or with one this crate doesn't map.
    Other(String),
}

/// The full result of a generation: all text received, usage if reported, and why it ended.
#[derive(Debug, Clone, PartialEq)]
pub struct Completion {
    pub text: String,
    pub usage: Option<Usage>,
    pub finish: FinishReason,
}

/// Errors from any backend.
#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("http {status}: {message}")]
    Http { status: u16, message: String },
    #[error("provider error: {0}")]
    Provider(String),
    #[error("could not decode response: {0}")]
    Decode(String),
    #[error("invalid configuration: {0}")]
    Config(String),
}

/// A source of chat completions.
///
/// `on_delta` receives each piece of generated text as it arrives. Return
/// [`ControlFlow::Continue`] to keep going or [`ControlFlow::Break`] to cancel.
pub trait InferenceBackend {
    fn generate(
        &self,
        request: &GenerateRequest,
        on_delta: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Completion, InferError>;
}
