//! The background thread that sends one request and reads the streamed reply. It never touches
//! macroquad or the simulation; it only sends `ChatEvent`s back over a channel.

use super::provider::{ChatEvent, DecodeState, Provider, Request, redact};
use super::sse;
use std::io::{BufReader, Read};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

/// A request in flight. Dropping it ignores the rest of the reply.
pub struct Pending {
    pub rx: Receiver<ChatEvent>,
    cancel: Arc<AtomicBool>,
}

impl Pending {
    /// For tests: a pending request fed by hand.
    #[cfg(test)]
    pub fn fake() -> (Sender<ChatEvent>, Pending) {
        let (tx, rx) = mpsc::channel();
        (tx, Pending { rx, cancel: Arc::new(AtomicBool::new(false)) })
    }

    /// Stops the worker at its next line. A worker stuck in a blocking read ends later on its
    /// own, and its failed `send` is harmless.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

pub fn spawn(provider: &'static dyn Provider, req: Request) -> Pending {
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let thread_cancel = Arc::clone(&cancel);
    std::thread::spawn(move || run(provider, req, tx, thread_cancel));
    Pending { rx, cancel }
}

enum Outcome {
    Finished,
    /// A 400 complaining about `fallbacks`: try again without it.
    FallbacksRejected,
}

fn run(provider: &dyn Provider, mut req: Request, tx: Sender<ChatEvent>, cancel: Arc<AtomicBool>) {
    let mut outcome = attempt(provider, &req, &tx, &cancel);
    if matches!(outcome, Outcome::FallbacksRejected) {
        let _ = tx.send(ChatEvent::FallbacksRejected);
        req.allow_fallbacks = false;
        outcome = attempt(provider, &req, &tx, &cancel);
    }
    let _ = outcome;
}

fn attempt(provider: &dyn Provider, req: &Request, tx: &Sender<ChatEvent>, cancel: &AtomicBool) -> Outcome {
    // Every error text passes through here, so the key can't leak.
    let fail = |text: String| {
        let _ = tx.send(ChatEvent::Error(redact(&text, &req.key)));
        Outcome::Finished
    };

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_recv_response(Some(Duration::from_secs(120))) // until the response headers
        .timeout_recv_body(None) // streams can be long
        .http_status_as_error(false) // keep error bodies readable
        .build()
        .into();
    let mut request = agent.post(provider.url()).header("content-type", "application/json");
    for (name, value) in provider.headers(req) {
        request = request.header(name, value);
    }
    let mut response = match request.send_json(provider.body(req)) {
        Ok(response) => response,
        Err(e) => return fail(format!("network: {e}")),
    };

    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        let mut body = String::new();
        let _ = response.body_mut().as_reader().take(64 * 1024).read_to_string(&mut body);
        let message = provider.error_message(status, &body, &req.model);
        if status == 400 && req.allow_fallbacks && message.contains("fallbacks") {
            return Outcome::FallbacksRejected;
        }
        return fail(message);
    }

    // SSE: events arrive as `event:` / `data:` lines ended by a blank line.
    let reader = BufReader::new(response.body_mut().as_reader());
    let mut state = DecodeState::new(&req.model);
    for event in sse::events(reader) {
        if cancel.load(Ordering::Relaxed) {
            return Outcome::Finished;
        }
        let event = match event {
            Ok(event) => event,
            Err(e) => return fail(format!("network: {e}")),
        };
        for chat_event in provider.decode(&event, &mut state) {
            let finished = matches!(chat_event, ChatEvent::Done { .. } | ChatEvent::Error(_));
            let chat_event = match chat_event {
                ChatEvent::Error(text) => ChatEvent::Error(redact(&text, &req.key)),
                other => other,
            };
            if tx.send(chat_event).is_err() {
                return Outcome::Finished; // the receiver is gone
            }
            if finished {
                return Outcome::Finished;
            }
        }
    }
    fail("stream ended early".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::config;
    use crate::chat::provider::{Role, Turn};

    /// Sends one real question. Run with `cargo test -- --ignored live_`; needs ANTHROPIC_API_KEY.
    #[test]
    #[ignore]
    fn live_anthropic_says_ok() {
        let Ok(key) = std::env::var("ANTHROPIC_API_KEY") else {
            eprintln!("ANTHROPIC_API_KEY is not set, skipping");
            return;
        };
        let req = Request {
            model: "claude-haiku-5-5".into(),
            key,
            system: "You answer as briefly as possible.".into(),
            turns: vec![Turn { role: Role::User, text: "Reply with just OK".into() }],
            max_tokens: 2000,
            allow_fallbacks: true,
        };
        let pending = spawn(config::provider(), req);
        let mut text = String::new();
        loop {
            match pending.rx.recv_timeout(Duration::from_secs(60)).expect("no reply") {
                ChatEvent::Delta(t) => text.push_str(&t),
                ChatEvent::Done { .. } => break,
                ChatEvent::Error(e) => panic!("{e}"),
                _ => {}
            }
        }
        assert!(text.contains("OK"), "got {text:?}");
    }
}
