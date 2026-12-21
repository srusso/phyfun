//! The Claude Code backend: instead of calling the API with a key, phyfun runs the `claude`
//! command (Claude Code) in print mode, so questions go through the user's Claude subscription.
//! With `--output-format stream-json --include-partial-messages` Claude Code prints one JSON
//! object per line, and the `stream_event` lines carry the API's own stream events, so the
//! Anthropic decoder reads them. worker.rs runs the process; this file is pure, for the tests.

use super::anthropic::Anthropic;
use super::{ChatEvent, DecodeState, Provider, Request, Role, SseEvent, StopReason, Turn};
use serde_json::Value;

pub const COMMAND: &str = "claude";

pub const MODELS_HELP: &str = "Through Claude Code, on your Claude subscription:\n\
     claude-opus-5-5     default\n\
     claude-sonnet-5-5   faster\n\
     claude-haiku-5-5    fastest\n\
     claude-fable-5-2    most capable, slower\n\
     Aliases such as opus, sonnet and haiku work too.";

/// Arguments for one question. Claude Code gets no tools and no settings, MCP servers or slash
/// commands, so it only answers: it can't read or change files. The prompt goes on stdin.
pub fn args(req: &Request) -> Vec<String> {
    let mut args: Vec<String> = [
        "--print",
        "--output-format",
        "stream-json",
        "--verbose", // stream-json needs it in print mode
        "--include-partial-messages",
        "--tools",
        "",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--model",
    ]
    .map(String::from)
    .to_vec();
    args.push(req.model.clone());
    args.push("--system-prompt".into());
    args.push(req.system.clone());
    args
}

/// Each print-mode run starts a fresh session, so earlier turns are written into the prompt.
/// The last turn is the new question (with its snapshot of the simulation).
pub fn prompt(turns: &[Turn]) -> String {
    let Some((current, earlier)) = turns.split_last() else {
        return String::new();
    };
    if earlier.is_empty() {
        return current.text.clone();
    }
    let mut text = String::from("Earlier in this conversation:\n\n");
    for turn in earlier {
        let who = match turn.role {
            Role::User => "User",
            Role::Assistant => "You (assistant)",
        };
        text.push_str(&format!("[{who}]\n{}\n\n", turn.text));
    }
    text.push_str("The new question:\n\n");
    text.push_str(&current.text);
    text
}

/// Decodes one line of Claude Code's output into zero or more chat events.
pub fn decode_line(line: &str, state: &mut DecodeState) -> Vec<ChatEvent> {
    // Never fail on an unexpected shape: Claude Code adds line types over time.
    let Ok(data) = serde_json::from_str::<Value>(line) else {
        return Vec::new();
    };
    match data["type"].as_str() {
        Some("stream_event") => {
            let event = &data["event"];
            let name = event["type"].as_str().unwrap_or("").to_string();
            Anthropic.decode(&SseEvent { event: name, data: event.to_string() }, state)
        }
        // The last line of every run. Normally the stream's message_stop has already ended the
        // reply; this catches runs that fail before or without one (not logged in, usage limit).
        Some("result") => {
            if data["is_error"].as_bool() == Some(true) {
                let message = data["result"].as_str().filter(|text| !text.is_empty()).unwrap_or("unknown error");
                vec![ChatEvent::Error(error_message(message))]
            } else {
                vec![ChatEvent::Done { stop: state.stop.clone().unwrap_or(StopReason::EndTurn), usage: Some(state.usage) }]
            }
        }
        _ => Vec::new(),
    }
}

/// A Claude Code error, with a hint when it is about signing in.
pub fn error_message(message: &str) -> String {
    let lower = message.to_lowercase();
    if lower.contains("login") || lower.contains("log in") || lower.contains("logged in") {
        format!("Claude Code: {message}\nRun `claude` once in a terminal and log in with your Claude account.")
    } else {
        format!("Claude Code: {message}")
    }
}

/// Whether `claude` is on the PATH.
pub fn is_installed() -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| dir.join(COMMAND).is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(role: Role, text: &str) -> Turn {
        Turn { role, text: text.into() }
    }

    fn request() -> Request {
        Request {
            model: "claude-haiku-5-5".into(),
            key: String::new(),
            system: "You explain physics.".into(),
            turns: vec![turn(Role::User, "why?")],
            max_tokens: 1000,
            allow_fallbacks: false,
        }
    }

    #[test]
    fn arguments_turn_off_tools_and_carry_model_and_system_prompt() {
        let args = args(&request());
        let after = |flag: &str| args.iter().position(|a| a == flag).map(|i| args[i + 1].as_str());
        assert_eq!(after("--tools"), Some(""));
        assert_eq!(after("--output-format"), Some("stream-json"));
        assert_eq!(after("--model"), Some("claude-haiku-5-5"));
        assert_eq!(after("--system-prompt"), Some("You explain physics."));
        assert!(args.iter().any(|a| a == "--print"));
        assert!(args.iter().any(|a| a == "--include-partial-messages"));
    }

    #[test]
    fn prompt_writes_out_earlier_turns() {
        assert_eq!(prompt(&[turn(Role::User, "first")]), "first");
        let text = prompt(&[turn(Role::User, "q1"), turn(Role::Assistant, "a1"), turn(Role::User, "q2")]);
        assert!(text.starts_with("Earlier in this conversation:"));
        assert!(text.contains("[User]\nq1") && text.contains("[You (assistant)]\na1"));
        assert!(text.ends_with("The new question:\n\nq2"));
        assert_eq!(prompt(&[]), "");
    }

    #[test]
    fn decodes_a_run() {
        // Lines as Claude Code 2.1 prints them, shortened.
        let lines = [
            r#"{"type":"system","subtype":"init","model":"claude-haiku-5-5","tools":[]}"#,
            r#"{"type":"stream_event","event":{"type":"message_start","message":{"model":"claude-haiku-5-5","usage":{"input_tokens":2,"cache_creation_input_tokens":632,"cache_read_input_tokens":0}}}}"#,
            r#"{"type":"stream_event","event":{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}}"#,
            r#"{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"O"}}}"#,
            r#"{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"K"}}}"#,
            r#"{"type":"assistant","message":{"content":[{"type":"text","text":"OK"}]}}"#,
            r#"{"type":"stream_event","event":{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}}"#,
            r#"{"type":"stream_event","event":{"type":"message_stop"}}"#,
        ];
        let mut state = DecodeState::new("claude-haiku-5-5");
        let events: Vec<ChatEvent> = lines.iter().flat_map(|line| decode_line(line, &mut state)).collect();
        let usage = super::super::Usage { input_tokens: 634, output_tokens: 4, cached_tokens: 0 };
        assert_eq!(
            events,
            vec![
                ChatEvent::Delta("O".into()),
                ChatEvent::Delta("K".into()),
                ChatEvent::Done { stop: StopReason::EndTurn, usage: Some(usage) },
            ]
        );
    }

    #[test]
    fn an_error_result_becomes_an_error_with_a_login_hint() {
        let mut state = DecodeState::new("m");
        let line = r#"{"type":"result","subtype":"success","is_error":true,"result":"Not logged in - Please run /login"}"#;
        match decode_line(line, &mut state).as_slice() {
            [ChatEvent::Error(text)] => assert!(text.contains("Not logged in") && text.contains("log in")),
            other => panic!("{other:?}"),
        }
        let ok = r#"{"type":"result","subtype":"success","is_error":false,"result":"OK"}"#;
        assert!(matches!(decode_line(ok, &mut state).as_slice(), [ChatEvent::Done { .. }]));
        assert!(decode_line("not json", &mut state).is_empty());
    }
}
