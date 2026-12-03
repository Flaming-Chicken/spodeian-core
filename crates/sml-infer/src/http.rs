//! Native blocking transport for OpenAI-compatible servers (feature `http`).

use std::io::BufReader;
use std::ops::ControlFlow;
use std::time::Duration;

use crate::backend::{Completion, GenerateRequest, InferError, InferenceBackend};
use crate::openai;

/// Default Ollama OpenAI-compatible endpoint.
pub const OLLAMA_LOCAL: &str = "http://127.0.0.1:11434/v1";
/// Default LM Studio endpoint.
pub const LM_STUDIO_LOCAL: &str = "http://127.0.0.1:1234/v1";

/// Streams chat completions from any OpenAI-compatible server: Ollama, LM Studio,
/// llama.cpp `server`, vLLM, or a hosted API with the user's own key (BYOK).
///
/// An API key is only ever sent over HTTPS or to a loopback address.
pub struct OpenAiCompatBackend {
    base_url: String,
    api_key: Option<String>,
    agent: ureq::Agent,
}

impl std::fmt::Debug for OpenAiCompatBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiCompatBackend")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl OpenAiCompatBackend {
    /// `base_url` is the API root, such as `https://api.example.com/v1` or
    /// [`OLLAMA_LOCAL`]. A trailing `/` is ignored.
    pub fn new(base_url: &str) -> Result<Self, InferError> {
        check_url(base_url)?;
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(10)))
            .build()
            .into();
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key: None,
            agent,
        })
    }

    /// Adds a bearer API key. Refused unless the URL is HTTPS or loopback, so a key
    /// can't leak over plain HTTP.
    pub fn with_api_key(mut self, key: impl Into<String>) -> Result<Self, InferError> {
        if !self.base_url.starts_with("https://") && !is_loopback(&self.base_url) {
            return Err(InferError::Config(
                "an API key needs an https:// URL or a loopback address".into(),
            ));
        }
        self.api_key = Some(key.into());
        Ok(self)
    }

    /// Lists the server's model ids (`GET /models`). Doubles as a reachability probe
    /// for local servers.
    pub fn list_models(&self) -> Result<Vec<String>, InferError> {
        let mut request = self.agent.get(format!("{}/models", self.base_url));
        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let response = request.call().map_err(transport)?;
        let status = response.status().as_u16();
        let body = response.into_body().read_to_string().map_err(transport)?;
        if !(200..300).contains(&status) {
            return Err(openai::http_error(status, &body));
        }
        openai::parse_model_list(&body)
    }
}

impl InferenceBackend for OpenAiCompatBackend {
    fn generate(
        &self,
        request: &GenerateRequest,
        on_delta: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Completion, InferError> {
        let body = openai::chat_request_body(request, true).to_string();
        let mut http = self
            .agent
            .post(format!("{}/chat/completions", self.base_url))
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream");
        if let Some(key) = &self.api_key {
            http = http.header("Authorization", format!("Bearer {key}"));
        }
        let response = http.send(body.as_bytes()).map_err(transport)?;
        let status = response.status().as_u16();
        let mut body = response.into_body();
        if !(200..300).contains(&status) {
            let text = body.read_to_string().unwrap_or_default();
            return Err(openai::http_error(status, &text));
        }
        // Dropping the reader on cancel closes the connection, so the server stops too.
        openai::decode_chat_stream(BufReader::new(body.into_reader()), on_delta)
    }
}

fn transport(e: ureq::Error) -> InferError {
    InferError::Io(std::io::Error::other(e))
}

fn check_url(url: &str) -> Result<(), InferError> {
    if url.starts_with("https://") || url.starts_with("http://") {
        Ok(())
    } else {
        Err(InferError::Config(format!(
            "base URL must start with http:// or https://: {url}"
        )))
    }
}

/// True when the URL's host is `localhost`, `127.0.0.0/8` or `[::1]`.
fn is_loopback(url: &str) -> bool {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split('/').next().unwrap_or("");
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = if let Some(v6) = host_port.strip_prefix('[') {
        v6.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost")
        || host == "::1"
        || host
            .parse::<std::net::Ipv4Addr>()
            .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_detection() {
        assert!(is_loopback("http://127.0.0.1:11434/v1"));
        assert!(is_loopback("http://localhost:1234/v1"));
        assert!(is_loopback("http://[::1]:8080/v1"));
        assert!(is_loopback("http://user:pw@127.5.0.1/v1"));
        assert!(!is_loopback("http://192.168.1.10:11434/v1"));
        assert!(!is_loopback("http://localhost.evil.com/v1"));
        assert!(!is_loopback("http://127.0.0.1.evil.com/v1"));
    }

    #[test]
    fn api_key_refused_over_plain_http_to_remote_host() {
        let remote = OpenAiCompatBackend::new("http://192.168.1.10:11434/v1").unwrap();
        assert!(matches!(
            remote.with_api_key("sk-x"),
            Err(InferError::Config(_))
        ));
        let local = OpenAiCompatBackend::new(OLLAMA_LOCAL).unwrap();
        assert!(local.with_api_key("sk-x").is_ok());
        let tls = OpenAiCompatBackend::new("https://api.example.com/v1/").unwrap();
        assert!(tls.with_api_key("sk-x").is_ok());
    }

    #[test]
    fn bad_scheme_rejected_and_key_redacted_in_debug() {
        assert!(OpenAiCompatBackend::new("ftp://x").is_err());
        let b = OpenAiCompatBackend::new(OLLAMA_LOCAL)
            .unwrap()
            .with_api_key("sk-secret")
            .unwrap();
        assert!(!format!("{b:?}").contains("sk-secret"));
    }
}
