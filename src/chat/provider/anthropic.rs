//! The Anthropic Messages API (https://platform.claude.com/docs/en/build-with-claude/streaming).

use super::*;
use serde_json::{Value, json};

const URL: &str = "https://api.anthropic.com/v1/messages";
const API_VERSION: &str = "2026-10-21";
/// Needed (only) when the request carries `fallbacks`.
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
/// Short chat answers don't need more thinking; it cuts latency and cost. Opus 5.5 and Haiku 5.5
/// default to "medium", so it is set explicitly.
const EFFORT: &str = "low";

pub struct Anthropic;

/// Models whose safety classifiers can decline a request and that support server-side fallback.
/// Haiku 5.5 has none, and unknown ids don't get it either.
fn supports_fallbacks(model: &str) -> bool {
    matches!(model, "claude-opus-5-5" | "claude-opus-5" | "claude-sonnet-5-5")
        || model.starts_with("claude-fable-5")
}

fn uses_fallbacks(req: &Request) -> bool {
    req.allow_fallbacks && supports_fallbacks(&req.model)
}

impl Provider for Anthropic {
    fn key_env(&self) -> &'static str {
        "ANTHROPIC_API_KEY"
    }

    fn default_model(&self) -> &'static str {
        "claude-opus-5-5"
    }

    fn models_help(&self) -> &'static str {
        "claude-opus-5-5     $4 / $20 per M tokens   default\n\
         claude-sonnet-5-5   $2 / $10                faster, cheaper\n\
         claude-haiku-5-5    $0.10 / $0.50           fastest, cheapest\n\
         claude-fable-5-2    $8 / $40                most capable, slower"
    }

    fn url(&self) -> String {
        URL.to_string()
    }

    fn headers(&self, req: &Request) -> Vec<(&'static str, String)> {
        let mut headers = vec![
            ("x-api-key", req.key.clone()),
            ("anthropic-version", API_VERSION.to_string()),
        ];
        if uses_fallbacks(req) {
            headers.push(("anthropic-beta", FALLBACK_BETA.to_string()));
        }
        headers
    }

    fn body(&self, req: &Request) -> Value {
        let messages: Vec<Value> = req
            .turns
            .iter()
            .map(|turn| {
                let role = match turn.role {
                    Role::User => "user",
                    Role::Assistant => "assistant",
                };
                json!({ "role": role, "content": turn.text })
            })
            .collect();
        // No temperature/top_p/top_k (rejected with a 400 on this API version), no thinking field
        // (adaptive thinking is the default and can't be disabled on Opus 5.5), and the last
        // message is the user's: prefill is a 400 on these models.
        let mut body = json!({
            "model": req.model,
            "max_tokens": req.max_tokens,
            "stream": true,
            "system": req.system,
            "messages": messages,
            "output_config": { "effort": EFFORT },
            // Automatic prompt caching of the system prompt and earlier turns.
            "cache_control": { "type": "ephemeral" },
        });
        if uses_fallbacks(req) {
            body["fallbacks"] = json!("default");
        }
        body
    }

    fn decode(&self, event: &SseEvent, state: &mut DecodeState) -> Vec<ChatEvent> {
        // Never fail on an unexpected shape: the API adds fields and event types over time.
        let Ok(data) = serde_json::from_str::<Value>(&event.data) else {
            return Vec::new();
        };
        let kind = data["type"].as_str().unwrap_or(&event.event);
        match kind {
            "message_start" => {
                let message = &data["message"];
                let usage = &message["usage"];
                let count = |field: &str| usage[field].as_u64().unwrap_or(0);
                state.usage.cached_tokens = count("cache_read_input_tokens");
                state.usage.input_tokens = count("input_tokens")
                    + count("cache_read_input_tokens")
                    + count("cache_creation_input_tokens");
                match message["model"].as_str() {
                    // A sticky fallback: the requested model isn't the one answering.
                    Some(model) if model != state.requested_model => {
                        vec![ChatEvent::Note(format!("(answered by {model})"))]
                    }
                    _ => Vec::new(),
                }
            }
            "content_block_start" => {
                let block = &data["content_block"];
                if block["type"] == "fallback" {
                    let note = match block["to"]["model"].as_str() {
                        Some(model) => format!("(answered by fallback model {model})"),
                        None => "(answered by a fallback model)".to_string(),
                    };
                    vec![ChatEvent::Note(note)]
                } else {
                    Vec::new()
                }
            }
            "content_block_delta" => {
                let delta = &data["delta"];
                match (delta["type"].as_str(), delta["text"].as_str()) {
                    (Some("text_delta"), Some(text)) if !text.is_empty() => {
                        vec![ChatEvent::Delta(text.to_string())]
                    }
                    // thinking_delta, signature_delta and anything new: ignored.
                    _ => Vec::new(),
                }
            }
            "message_delta" => {
                if let Some(reason) = data["delta"]["stop_reason"].as_str() {
                    state.stop = Some(match reason {
                        "end_turn" => StopReason::EndTurn,
                        "max_tokens" => StopReason::MaxTokens,
                        "refusal" => StopReason::Refusal,
                        other => StopReason::Other(other.to_string()),
                    });
                }
                // Usage in message_delta is cumulative, so it replaces the count.
                if let Some(out) = data["usage"]["output_tokens"].as_u64() {
                    state.usage.output_tokens = out;
                }
                Vec::new()
            }
            "message_stop" => vec![ChatEvent::Done {
                stop: state.stop.clone().unwrap_or(StopReason::EndTurn),
                usage: Some(state.usage),
            }],
            "error" => {
                let error = &data["error"];
                let message = error["message"].as_str().unwrap_or("unknown error");
                let text = match error["type"].as_str() {
                    Some("overloaded_error") => "Claude is overloaded, try again in a moment".into(),
                    Some("rate_limit_error") => "rate limited, try again in a moment".into(),
                    _ => message.to_string(),
                };
                vec![ChatEvent::Error(text)]
            }
            _ => Vec::new(), // ping, content_block_stop, unknown
        }
    }

    fn error_message(&self, status: u16, body: &str, model: &str) -> String {
        let parsed: Option<Value> = serde_json::from_str(body).ok();
        let message = parsed
            .as_ref()
            .and_then(|v| v["error"]["message"].as_str())
            .map(str::to_string)
            .unwrap_or_else(|| body.chars().take(200).collect());
        let hint = match status {
            401 | 403 => " - check ANTHROPIC_API_KEY".to_string(),
            404 => format!(" - unknown model '{model}'? try /models"),
            429 => " - rate limited, try again in a moment".to_string(),
            500..=599 => " - Claude is overloaded or down, try again".to_string(),
            _ => String::new(), // 400: the message is usually precise
        };
        format!("{status} {message}{hint}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(model: &str, turns: usize) -> Request {
        let turns = (0..turns)
            .map(|i| Turn {
                role: if i % 2 == 0 { Role::User } else { Role::Assistant },
                text: format!("turn {i}"),
            })
            .collect();
        Request {
            model: model.into(),
            key: "sk-test".into(),
            system: "system".into(),
            turns,
            max_tokens: 8000,
            allow_fallbacks: true,
        }
    }

    fn sse(event: &str, data: &str) -> SseEvent {
        SseEvent { event: event.into(), data: data.into() }
    }

    #[test]
    fn body_for_one_and_several_turns() {
        let body = Anthropic.body(&request("claude-opus-5-5", 1));
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "turn 0");
        assert_eq!(body["system"], "system");
        assert_eq!(body["stream"], true);
        let body = Anthropic.body(&request("claude-opus-5-5", 3));
        assert_eq!(body["messages"].as_array().unwrap().len(), 3);
        assert_eq!(body["messages"][2]["role"], "user");
    }

    #[test]
    fn body_has_effort_and_caching_but_no_sampling_or_thinking() {
        let body = Anthropic.body(&request("claude-opus-5-5", 1));
        assert_eq!(body["output_config"]["effort"], "low");
        assert_eq!(body["cache_control"]["type"], "ephemeral");
        for field in ["temperature", "top_p", "top_k", "thinking"] {
            assert!(body.get(field).is_none(), "{field} must not be sent");
        }
    }

    #[test]
    fn fallbacks_only_for_models_that_support_them() {
        let opus = request("claude-opus-5-5", 1);
        assert_eq!(Anthropic.body(&opus)["fallbacks"], "default");
        assert!(Anthropic.headers(&opus).contains(&("anthropic-beta", FALLBACK_BETA.to_string())));
        let haiku = request("claude-haiku-5-5", 1);
        assert!(Anthropic.body(&haiku).get("fallbacks").is_none());
        assert!(Anthropic.headers(&haiku).iter().all(|(name, _)| *name != "anthropic-beta"));
        let mut rejected = request("claude-opus-5-5", 1);
        rejected.allow_fallbacks = false;
        assert!(Anthropic.body(&rejected).get("fallbacks").is_none());
    }

    #[test]
    fn headers_have_version_and_key() {
        let headers = Anthropic.headers(&request("claude-haiku-5-5", 1));
        assert!(headers.contains(&("anthropic-version", "2026-10-21".to_string())));
        assert!(headers.contains(&("x-api-key", "sk-test".to_string())));
    }

    fn run(events: &[(&str, &str)], model: &str) -> Vec<ChatEvent> {
        let mut state = DecodeState::new(model);
        events.iter().flat_map(|(e, d)| Anthropic.decode(&sse(e, d), &mut state)).collect()
    }

    const START: (&str, &str) = (
        "message_start",
        r#"{"type":"message_start","message":{"model":"claude-opus-5-5","usage":{"input_tokens":10,"cache_read_input_tokens":200,"cache_creation_input_tokens":30,"output_tokens":1}}}"#,
    );

    #[test]
    fn decodes_a_full_stream() {
        let events = run(
            &[
                START,
                ("ping", r#"{"type":"ping"}"#),
                ("content_block_start", r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#),
                ("content_block_delta", r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}"#),
                ("content_block_delta", r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"abc"}}"#),
                ("content_block_stop", r#"{"type":"content_block_stop","index":0}"#),
                ("content_block_start", r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#),
                ("content_block_delta", r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hel"}}"#),
                ("content_block_delta", r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"lo"}}"#),
                ("content_block_stop", r#"{"type":"content_block_stop","index":1}"#),
                ("message_delta", r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":15}}"#),
                ("message_stop", r#"{"type":"message_stop"}"#),
            ],
            "claude-opus-5-5",
        );
        assert_eq!(
            events,
            vec![
                ChatEvent::Delta("Hel".into()),
                ChatEvent::Delta("lo".into()),
                ChatEvent::Done {
                    stop: StopReason::EndTurn,
                    usage: Some(Usage { input_tokens: 240, output_tokens: 15, cached_tokens: 200 }),
                },
            ]
        );
    }

    #[test]
    fn decodes_max_tokens_and_refusal() {
        for (reason, expected) in [("max_tokens", StopReason::MaxTokens), ("refusal", StopReason::Refusal)] {
            let delta = format!(r#"{{"type":"message_delta","delta":{{"stop_reason":"{reason}"}},"usage":{{"output_tokens":1}}}}"#);
            let events = run(&[START, ("message_delta", &delta), ("message_stop", "{}")], "claude-opus-5-5");
            assert!(matches!(&events[0], ChatEvent::Done { stop, .. } if *stop == expected));
        }
    }

    #[test]
    fn error_event_gets_a_hint() {
        let events = run(
            &[("error", r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#)],
            "m",
        );
        assert_eq!(events, vec![ChatEvent::Error("Claude is overloaded, try again in a moment".into())]);
    }

    #[test]
    fn fallback_block_and_other_model_give_notes() {
        let events = run(
            &[("content_block_start", r#"{"type":"content_block_start","index":0,"content_block":{"type":"fallback","from":{"model":"a"},"to":{"model":"claude-sonnet-5"},"trigger":{"type":"refusal","category":null}}}"#)],
            "claude-opus-5-5",
        );
        assert!(matches!(&events[0], ChatEvent::Note(n) if n.contains("claude-sonnet-5")));
        let events = run(&[START], "claude-sonnet-5-5");
        assert_eq!(events, vec![ChatEvent::Note("(answered by claude-opus-5-5)".into())]);
    }

    #[test]
    fn unknown_events_and_deltas_give_nothing() {
        let events = run(
            &[
                ("brand_new", r#"{"type":"brand_new","x":1}"#),
                ("content_block_delta", r#"{"type":"content_block_delta","delta":{"type":"citations_delta"}}"#),
                ("content_block_start", r#"{"type":"content_block_start","content_block":{"type":"tool_use"}}"#),
                ("message_delta", "not json"),
            ],
            "m",
        );
        assert!(events.is_empty());
    }

    #[test]
    fn http_errors_have_hints() {
        let body = r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#;
        let msg = Anthropic.error_message(401, body, "m");
        assert_eq!(msg, "401 invalid x-api-key - check ANTHROPIC_API_KEY");
        let msg = Anthropic.error_message(404, r#"{"error":{"message":"model: nonsense"}}"#, "nonsense");
        assert!(msg.contains("try /models") && msg.contains("'nonsense'"));
        let long = "x".repeat(500);
        let msg = Anthropic.error_message(400, &long, "m");
        assert_eq!(msg.len(), "400 ".len() + 200);
        assert!(Anthropic.error_message(529, "{}", "m").contains("overloaded"));
    }
}
