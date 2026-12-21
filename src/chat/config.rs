//! Chat settings: backend, model, autopause, sending the source, and the API key. The flag wins
//! over the environment variable, which wins over the default.

use super::provider::{Provider, anthropic::Anthropic, claude_code};
use std::fmt;

/// How questions reach Claude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Backend {
    /// The Anthropic API, billed to an API key.
    Api,
    /// The `claude` command (Claude Code), on the user's Claude subscription.
    ClaudeCode,
}

impl Backend {
    pub fn parse(text: &str) -> Option<Backend> {
        match text {
            "api" | "anthropic" => Some(Backend::Api),
            "claude-code" | "claude" => Some(Backend::ClaudeCode),
            _ => None,
        }
    }
}

static ANTHROPIC: Anthropic = Anthropic;

/// The chat API in use. A new provider is a new file in `provider/` plus a line here.
pub fn provider() -> &'static dyn Provider {
    &ANTHROPIC
}

pub struct Config {
    pub backend: Backend,
    pub model: String,
    /// Whether opening the panel pauses the simulation.
    pub autopause: bool,
    /// Whether the simulation's source goes into the system prompt.
    pub source: bool,
    /// Log token counts (never the key) to stderr.
    pub debug: bool,
    key: Option<String>,
}

// By hand, so the key can never end up in a log or panic message.
impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("backend", &self.backend)
            .field("model", &self.model)
            .field("autopause", &self.autopause)
            .field("source", &self.source)
            .field("key", &self.key.as_ref().map(|_| "***"))
            .finish()
    }
}

impl Config {
    /// `model_flag` and `provider_flag` are the `--model` and `--provider` values, if given. `env`
    /// looks up an environment variable. Without a choice, the API is used when there is a key,
    /// then Claude Code when it is installed, and otherwise the API (whose panel explains both).
    pub fn read(
        model_flag: Option<String>,
        provider_flag: Option<Backend>,
        env: &dyn Fn(&str) -> Option<String>,
        claude_code_installed: bool,
    ) -> Self {
        let provider = provider();
        let non_empty = |name: &str| env(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let flag_on = |name: &str, default: bool| match non_empty(name).as_deref() {
            Some("0") | Some("false") | Some("off") => false,
            Some(_) => true,
            None => default,
        };
        let key = non_empty(provider.key_env());
        let backend = provider_flag
            .or_else(|| non_empty("PHYFUN_CHAT_PROVIDER").and_then(|v| Backend::parse(&v)))
            .unwrap_or(if key.is_none() && claude_code_installed { Backend::ClaudeCode } else { Backend::Api });
        Config {
            backend,
            model: model_flag
                .or_else(|| non_empty("PHYFUN_CHAT_MODEL"))
                .unwrap_or_else(|| provider.default_model().to_string()),
            autopause: flag_on("PHYFUN_CHAT_AUTOPAUSE", true),
            source: flag_on("PHYFUN_CHAT_SOURCE", true),
            debug: non_empty("PHYFUN_CHAT_DEBUG").is_some_and(|v| v == "1"),
            key,
        }
    }

    pub fn from_process(model_flag: Option<String>, provider_flag: Option<Backend>) -> Self {
        Self::read(model_flag, provider_flag, &|name| std::env::var(name).ok(), claude_code::is_installed())
    }

    /// Whether a question can be sent: Claude Code needs no key.
    pub fn ready(&self) -> bool {
        self.backend == Backend::ClaudeCode || self.key.is_some()
    }

    pub fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }

    /// For tests.
    #[cfg(test)]
    pub fn with_key(mut self, key: &str) -> Self {
        self.key = Some(key.to_string());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string())
    }

    #[test]
    fn defaults() {
        let config = Config::read(None, None, &env(&[]), false);
        assert_eq!(config.model, "claude-opus-5-5");
        assert!(config.autopause && config.source);
        assert_eq!(config.key(), None);
    }

    #[test]
    fn flag_beats_env_beats_default() {
        let vars = &[("PHYFUN_CHAT_MODEL", "from-env")];
        assert_eq!(Config::read(None, None, &env(vars), false).model, "from-env");
        assert_eq!(Config::read(Some("from-flag".into()), None, &env(vars), false).model, "from-flag");
    }

    #[test]
    fn switches_and_key() {
        let vars = &[("PHYFUN_CHAT_AUTOPAUSE", "0"), ("PHYFUN_CHAT_SOURCE", "0"), ("ANTHROPIC_API_KEY", " sk-x \n")];
        let config = Config::read(None, None, &env(vars), false);
        assert!(!config.autopause && !config.source);
        assert_eq!(config.key(), Some("sk-x"));
        // An empty key counts as unset.
        assert_eq!(Config::read(None, None, &env(&[("ANTHROPIC_API_KEY", "  ")]), false).key(), None);
    }

    #[test]
    fn debug_output_hides_the_key() {
        let config = Config::read(None, None, &env(&[("ANTHROPIC_API_KEY", "sk-secret-123")]), false);
        assert!(!format!("{config:?}").contains("sk-secret-123"));
    }

    #[test]
    fn backend_choice() {
        let read = |vars: &'static [(&'static str, &'static str)], flag, installed| Config::read(None, flag, &env(vars), installed).backend;
        // A key wins, then an installed Claude Code; with neither, the API (which says what to do).
        assert_eq!(read(&[("ANTHROPIC_API_KEY", "sk-x")], None, true), Backend::Api);
        assert_eq!(read(&[], None, true), Backend::ClaudeCode);
        assert_eq!(read(&[], None, false), Backend::Api);
        // An explicit choice beats both, and the flag beats the environment.
        assert_eq!(read(&[("ANTHROPIC_API_KEY", "sk-x"), ("PHYFUN_CHAT_PROVIDER", "claude-code")], None, false), Backend::ClaudeCode);
        assert_eq!(read(&[("PHYFUN_CHAT_PROVIDER", "claude-code")], Some(Backend::Api), true), Backend::Api);
        assert!(Config::read(None, Some(Backend::ClaudeCode), &env(&[]), true).ready());
        assert!(!Config::read(None, Some(Backend::Api), &env(&[]), true).ready());
    }
}
