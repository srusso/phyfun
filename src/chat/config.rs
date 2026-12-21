//! Chat settings: model, autopause, sending the source, and the API key. The flag wins over the
//! environment variable, which wins over the default.

use super::provider::{Provider, anthropic::Anthropic};
use std::fmt;

static ANTHROPIC: Anthropic = Anthropic;

/// The chat API in use. A new provider is a new file in `provider/` plus a line here.
pub fn provider() -> &'static dyn Provider {
    &ANTHROPIC
}

pub struct Config {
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
            .field("model", &self.model)
            .field("autopause", &self.autopause)
            .field("source", &self.source)
            .field("key", &self.key.as_ref().map(|_| "***"))
            .finish()
    }
}

impl Config {
    /// `model_flag` is the `--model` value, if given. `env` looks up an environment variable.
    pub fn read(model_flag: Option<String>, env: &dyn Fn(&str) -> Option<String>) -> Self {
        let provider = provider();
        let non_empty = |name: &str| env(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let flag_on = |name: &str, default: bool| match non_empty(name).as_deref() {
            Some("0") | Some("false") | Some("off") => false,
            Some(_) => true,
            None => default,
        };
        Config {
            model: model_flag
                .or_else(|| non_empty("PHYFUN_CHAT_MODEL"))
                .unwrap_or_else(|| provider.default_model().to_string()),
            autopause: flag_on("PHYFUN_CHAT_AUTOPAUSE", true),
            source: flag_on("PHYFUN_CHAT_SOURCE", true),
            debug: non_empty("PHYFUN_CHAT_DEBUG").is_some_and(|v| v == "1"),
            key: non_empty(provider.key_env()),
        }
    }

    pub fn from_process(model_flag: Option<String>) -> Self {
        Self::read(model_flag, &|name| std::env::var(name).ok())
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
        let config = Config::read(None, &env(&[]));
        assert_eq!(config.model, "claude-opus-5-5");
        assert!(config.autopause && config.source);
        assert_eq!(config.key(), None);
    }

    #[test]
    fn flag_beats_env_beats_default() {
        let vars = &[("PHYFUN_CHAT_MODEL", "from-env")];
        assert_eq!(Config::read(None, &env(vars)).model, "from-env");
        assert_eq!(Config::read(Some("from-flag".into()), &env(vars)).model, "from-flag");
    }

    #[test]
    fn switches_and_key() {
        let vars = &[("PHYFUN_CHAT_AUTOPAUSE", "0"), ("PHYFUN_CHAT_SOURCE", "0"), ("ANTHROPIC_API_KEY", " sk-x \n")];
        let config = Config::read(None, &env(vars));
        assert!(!config.autopause && !config.source);
        assert_eq!(config.key(), Some("sk-x"));
        // An empty key counts as unset.
        assert_eq!(Config::read(None, &env(&[("ANTHROPIC_API_KEY", "  ")])).key(), None);
    }

    #[test]
    fn debug_output_hides_the_key() {
        let config = Config::read(None, &env(&[("ANTHROPIC_API_KEY", "sk-secret-123")]));
        assert!(!format!("{config:?}").contains("sk-secret-123"));
    }
}
