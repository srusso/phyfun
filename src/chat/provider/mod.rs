//! The provider seam: everything that differs between chat APIs (URL, headers, request body,
//! stream decoding, error messages) lives behind `Provider`. Only Anthropic exists for now; a
//! new provider is one file here plus one line in `config.rs`. `claude_code` is not an HTTP
//! provider: it runs the Claude Code command instead (see `config::Backend`).

pub mod anthropic;
pub mod claude_code;

use std::fmt;

pub enum Role {
    User,
    Assistant,
}

/// One turn of the conversation as the chat keeps it: plain text, provider-neutral.
pub struct Turn {
    pub role: Role,
    pub text: String,
}

/// Everything the worker thread needs. Owned data only: nothing from the simulation crosses threads.
pub struct Request {
    pub model: String,
    pub key: String,
    pub system: String,
    pub turns: Vec<Turn>,
    pub max_tokens: u32,
    /// Whether the provider may use its refusal fallback (turned off for a session if rejected).
    pub allow_fallbacks: bool,
}

// By hand, so the key can never end up in a log or panic message.
impl fmt::Debug for Request {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Request")
            .field("model", &self.model)
            .field("key", &"***")
            .field("turns", &self.turns.len())
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

/// One server-sent event: the `event:` name and the joined `data:` lines.
#[derive(Debug, Clone, PartialEq)]
pub struct SseEvent {
    pub event: String,
    pub data: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    Refusal,
    Other(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Usage {
    /// All input tokens: fresh, cache reads and cache writes.
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// The part of `input_tokens` that came from the prompt cache.
    pub cached_tokens: u64,
}

/// What the worker thread tells the main thread.
#[derive(Debug, Clone, PartialEq)]
pub enum ChatEvent {
    /// Append to the reply.
    Delta(String),
    /// A gray line, e.g. which fallback model answered.
    Note(String),
    Done { stop: StopReason, usage: Option<Usage> },
    /// User-readable, never contains the key.
    Error(String),
    /// The API rejected `fallbacks`; the controller stops sending it for this session.
    FallbacksRejected,
}

/// What a decoder remembers between stream events.
#[derive(Debug, Default)]
pub struct DecodeState {
    pub requested_model: String,
    pub usage: Usage,
    pub stop: Option<StopReason>,
}

impl DecodeState {
    pub fn new(requested_model: &str) -> Self {
        Self { requested_model: requested_model.to_string(), ..Default::default() }
    }
}

/// A chat API. Pure: builds the HTTP request and decodes stream events, so tests need no network.
/// worker.rs does the I/O for every provider the same way.
pub trait Provider: Send + Sync {
    fn key_env(&self) -> &'static str;
    fn default_model(&self) -> &'static str;
    /// A table of model suggestions for `/models`.
    fn models_help(&self) -> &'static str;
    fn url(&self) -> String;
    /// Headers other than content-type. These carry the key.
    fn headers(&self, req: &Request) -> Vec<(&'static str, String)>;
    fn body(&self, req: &Request) -> serde_json::Value;
    /// Decodes one SSE event into zero or more chat events.
    fn decode(&self, event: &SseEvent, state: &mut DecodeState) -> Vec<ChatEvent>;
    /// A short message for a non-2xx response body.
    fn error_message(&self, status: u16, body: &str, model: &str) -> String;
}

/// Replaces every occurrence of the key with `***`.
pub fn redact(text: &str, key: &str) -> String {
    if key.is_empty() { text.to_string() } else { text.replace(key, "***") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redact_removes_the_key() {
        assert_eq!(redact("bad key sk-abc here sk-abc", "sk-abc"), "bad key *** here ***");
        assert_eq!(redact("nothing", ""), "nothing");
    }

    #[test]
    fn request_debug_hides_the_key() {
        let req = Request {
            model: "m".into(),
            key: "sk-secret".into(),
            system: String::new(),
            turns: vec![],
            max_tokens: 1,
            allow_fallbacks: true,
        };
        assert!(!format!("{req:?}").contains("sk-secret"));
    }
}
