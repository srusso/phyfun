//! Agent chat: a panel opened with a tap of Ctrl, where you ask Claude about the simulation on
//! screen. This module is the controller (transcript, input, commands, the request in flight).
//! It has no macroquad calls: `ui.rs` reads the keys and draws, and passes plain data in.

pub mod config;
pub mod input;
pub mod layout;
pub mod prompt;
pub mod provider;
pub mod sse;
pub mod ui;
pub mod worker;

use crate::simulations;
use config::{Backend, Config};
use input::{InputField, VisualLine};
use layout::{Line, LineKind, Measure};
use prompt::{Exchange, RunStatus, SystemInfo};
use provider::{ChatEvent, Request, StopReason, Usage, claude_code};
use worker::Pending;

/// History sent to the model, in characters (the system prompt is not part of it).
const HISTORY_BUDGET: usize = 80_000;
/// A ceiling, not a target: thinking tokens count against it and the prompt keeps answers short.
const MAX_TOKENS: u32 = 8000;

const WELCOME: &str = "Ask about what you see. Click the simulation to pause it.";
const AUTOPAUSE_NOTE: &str = "(paused - click the simulation to resume)";
const HELP: &str = "Keys: Enter send, Shift+Enter newline, Esc stop or close, Ctrl tap close,\n\
Up/Down earlier messages, PageUp/PageDown or wheel scroll, Ctrl/Cmd+C copy last reply,\n\
Ctrl/Cmd+V paste, Ctrl+L clear. Click the simulation to pause or resume it.\n\
Commands: /help, /sims, /sim <name or number>, /model [id], /models, /clear, /context,\n\
/autopause [on|off], /source [on|off]";

/// A key press the panel understands, already decoded by `ui.rs`.
#[derive(Debug, Clone, PartialEq)]
pub enum ChatKey {
    Enter,
    ShiftEnter,
    Escape,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    /// Ctrl+L.
    Clear,
    /// Ctrl/Cmd+C: copy the last reply.
    Copy,
    /// Ctrl/Cmd+V with the clipboard text.
    Paste(String),
    Char(char),
}

/// What `ui.rs` read this frame.
#[derive(Default)]
pub struct FrameInput {
    /// A lone, quick tap of Ctrl.
    pub ctrl_tap: bool,
    /// Keys for the panel. Only filled while it is open.
    pub keys: Vec<ChatKey>,
    /// Scroll from the mouse wheel over the panel, in pixels (positive scrolls up).
    pub scroll_px: f32,
}

/// What the controller needs from the simulation, lazily.
pub struct Ctx<'a> {
    /// A snapshot of the simulation followed by this question.
    pub snapshot: &'a dyn Fn(&str) -> String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PauseAction {
    Pause,
    Resume,
}

pub struct FrameResult {
    /// The panel has the keyboard: keys must not reach the simulation.
    pub captured: bool,
    pub pause: Option<PauseAction>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EntryKind {
    User,
    Reply,
    Note,
    Error,
}

/// One block of the transcript, with its wrapped lines cached.
pub struct Entry {
    pub kind: EntryKind,
    pub raw: String,
    /// Shown after a reply but not copied: " [stopped]", " [cut off]", ...
    pub suffix: String,
    cache: Option<(u32, usize, Vec<Line>)>,
}

impl Entry {
    fn new(kind: EntryKind, raw: impl Into<String>) -> Self {
        Entry { kind, raw: raw.into(), suffix: String::new(), cache: None }
    }

    /// The lines for this width. Re-wrapped only when the width changes or the text grows.
    pub fn lines(&mut self, width: f32, measure: Measure) -> &[Line] {
        let key = (width.to_bits(), self.raw.len() + self.suffix.len());
        if self.cache.as_ref().is_none_or(|(w, len, _)| (*w, *len) != key) {
            let lines = match self.kind {
                EntryKind::Reply => layout::layout_markdown(&format!("{}{}", self.raw, self.suffix), width, measure),
                EntryKind::User => plain(&format!("you: {}", self.raw), width, measure),
                _ => plain(&self.raw, width, measure),
            };
            self.cache = Some((key.0, key.1, lines));
        }
        &self.cache.as_ref().expect("just filled").2
    }
}

fn plain(text: &str, width: f32, measure: Measure) -> Vec<Line> {
    layout::wrap_plain(text, width, measure)
        .into_iter()
        .map(|line| Line {
            kind: LineKind::Text,
            prefix: String::new(),
            segments: if line.is_empty() { Vec::new() } else { vec![(line, layout::Style::Normal)] },
        })
        .collect()
}

pub struct Chat {
    pub open: bool,
    pub input: InputField,
    /// The input's visual lines, kept up to date by `ui.rs` for Up/Down.
    pub input_lines: Vec<VisualLine>,
    pub entries: Vec<Entry>,
    /// Pixels scrolled up from the bottom of the transcript (0 follows new text).
    pub scroll_px: f32,
    /// Height of the transcript area, set by `ui.rs`, for PageUp/PageDown.
    pub view_height: f32,
    pub usage: Option<Usage>,
    /// Text for `ui.rs` to put on the clipboard.
    pub copy_request: Option<String>,
    pub config: Config,
    info: SystemInfo,
    exchanges: Vec<Exchange>,
    pending: Option<Pending>,
    /// The transcript entry the streaming reply goes to.
    reply_index: Option<usize>,
    /// True while the simulation is paused only because the panel opened.
    paused_by_chat: bool,
    fallbacks_ok: bool,
    welcomed: bool,
    spawner: Box<dyn Fn(Request) -> Pending>,
    /// A simulation to switch to, for main.rs to pick up with `take_switch`.
    switch_to: Option<(usize, &'static simulations::Entry)>,
}

impl Chat {
    pub fn new(config: Config, info: SystemInfo) -> Self {
        let spawner: Box<dyn Fn(Request) -> Pending> = match config.backend {
            Backend::Api => Box::new(|req: Request| worker::spawn(config::provider(), req)),
            Backend::ClaudeCode => Box::new(worker::spawn_claude_code),
        };
        Self::with_spawner(config, info, spawner)
    }

    /// The spawner starts a request; tests pass one that doesn't touch the network.
    pub fn with_spawner(config: Config, info: SystemInfo, spawner: Box<dyn Fn(Request) -> Pending>) -> Self {
        Chat {
            open: false,
            input: InputField::default(),
            input_lines: vec![(0, 0)],
            entries: Vec::new(),
            scroll_px: 0.0,
            view_height: 0.0,
            usage: None,
            copy_request: None,
            config,
            info,
            exchanges: Vec::new(),
            pending: None,
            reply_index: None,
            paused_by_chat: false,
            fallbacks_ok: true,
            welcomed: false,
            spawner,
            switch_to: None,
        }
    }

    pub fn is_streaming(&self) -> bool {
        self.pending.is_some()
    }

    /// Whether questions can be sent (an API key, or Claude Code).
    pub fn ready(&self) -> bool {
        self.config.ready()
    }

    /// The model, and the route when it isn't the API, for the panel's header.
    pub fn model_label(&self) -> String {
        match self.config.backend {
            Backend::Api => self.config.model.clone(),
            Backend::ClaudeCode => format!("{} via Claude Code", self.config.model),
        }
    }

    fn models_help(&self) -> &'static str {
        match self.config.backend {
            Backend::Api => config::provider().models_help(),
            Backend::ClaudeCode => claude_code::MODELS_HELP,
        }
    }

    /// How the snapshot describes the simulation.
    pub fn run_status(&self, paused: bool, finished: bool) -> RunStatus {
        if finished {
            RunStatus::Finished
        } else if paused && self.paused_by_chat {
            RunStatus::PausedByChat
        } else if paused {
            RunStatus::PausedByUser
        } else {
            RunStatus::Running
        }
    }

    /// The user paused or resumed by hand: their choice wins over autopause.
    /// The simulation the user asked to switch to, once.
    pub fn take_switch(&mut self) -> Option<(usize, &'static simulations::Entry)> {
        self.switch_to.take()
    }

    /// main.rs has switched to another simulation (paused). The visible transcript stays; the
    /// conversation sent to Claude starts afresh, since it was about the old simulation.
    pub fn switched(&mut self, info: SystemInfo) {
        self.stop_streaming();
        let text = format!("Now showing {} {}. Ask away: this is a fresh conversation about it.", info.number, info.name);
        self.info = info;
        self.exchanges.clear();
        self.usage = None;
        self.note(&text);
        // Closing the panel then starts it, as if the panel had paused it.
        self.paused_by_chat = self.open && self.config.autopause;
    }

    /// Asks main.rs to switch to the simulation named or numbered `query`.
    fn request_switch(&mut self, query: &str) {
        match simulations::find(query) {
            Some(found) => self.switch_to = Some(found),
            None => self.note(&format!("no simulation called \"{query}\"; /sims lists them")),
        }
    }

    pub fn manual_toggle(&mut self) {
        self.paused_by_chat = false;
    }

    /// One frame: drains replies, applies keys, and handles opening and closing.
    pub fn frame(&mut self, input: &FrameInput, ctx: &Ctx, running: bool) -> FrameResult {
        let was_open = self.open;
        self.poll();
        if was_open {
            self.scroll_px = (self.scroll_px + input.scroll_px).max(0.0);
            for key in &input.keys {
                self.apply_key(key, ctx);
            }
        }
        if input.ctrl_tap {
            self.open = !self.open;
        }
        let pause = match (was_open, self.open) {
            (false, true) => self.on_open(running),
            (true, false) => self.on_close(),
            _ => None,
        };
        FrameResult { captured: was_open || self.open, pause }
    }

    fn on_open(&mut self, running: bool) -> Option<PauseAction> {
        if !self.welcomed {
            self.welcomed = true;
            self.note(WELCOME);
            if !self.ready() {
                self.entries.push(Entry::new(EntryKind::Note, no_key_note()));
            }
        }
        if self.config.autopause && running {
            self.paused_by_chat = true;
            if self.entries.last().is_none_or(|e| e.raw != AUTOPAUSE_NOTE) {
                self.note(AUTOPAUSE_NOTE);
            }
            return Some(PauseAction::Pause);
        }
        None
    }

    fn on_close(&mut self) -> Option<PauseAction> {
        // Esc or Ctrl closes the panel; a request in flight keeps running and shows when it reopens.
        if std::mem::take(&mut self.paused_by_chat) { Some(PauseAction::Resume) } else { None }
    }

    fn note(&mut self, text: &str) {
        self.entries.push(Entry::new(EntryKind::Note, text));
    }

    fn error(&mut self, text: &str) {
        self.entries.push(Entry::new(EntryKind::Error, text));
    }

    /// Applies events from the worker thread. Never blocks.
    pub fn poll(&mut self) {
        loop {
            let Some(pending) = &self.pending else { return };
            match pending.rx.try_recv() {
                Ok(event) => self.on_event(event),
                Err(std::sync::mpsc::TryRecvError::Empty) => return,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.fail("the request stopped unexpectedly");
                    return;
                }
            }
        }
    }

    fn on_event(&mut self, event: ChatEvent) {
        match event {
            ChatEvent::Delta(text) => {
                if let Some(i) = self.reply_index {
                    self.entries[i].raw.push_str(&text);
                }
            }
            ChatEvent::Note(text) => self.note(&text),
            ChatEvent::FallbacksRejected => self.fallbacks_ok = false,
            ChatEvent::Done { stop, usage } => {
                if let Some(i) = self.reply_index {
                    match stop {
                        StopReason::MaxTokens => self.entries[i].suffix = " [cut off]".into(),
                        StopReason::Refusal => self.entries[i].suffix = " [Claude declined to answer this]".into(),
                        _ => {}
                    }
                    let mut text = self.entries[i].raw.clone();
                    // A reply can end with "SWITCH: <name>": hide that line and switch.
                    if let Some((shown, name)) = prompt::split_switch(&text) {
                        self.entries[i].raw = shown.clone();
                        text = shown;
                        self.request_switch(&name);
                    }
                    if let Some(exchange) = self.exchanges.last_mut() {
                        exchange.reply = Some(text).filter(|t| !t.is_empty());
                    }
                }
                if usage.is_some() {
                    self.usage = usage;
                }
                if let (true, Some(u)) = (self.config.debug, usage) {
                    eprintln!("[chat] input {} (cached {}) output {}", u.input_tokens, u.cached_tokens, u.output_tokens);
                }
                self.pending = None;
                self.reply_index = None;
            }
            ChatEvent::Error(text) => self.fail(&text),
        }
    }

    /// The request failed: show the error, keep the question so Up then Enter resends it.
    fn fail(&mut self, text: &str) {
        self.pending = None;
        self.drop_empty_reply();
        self.error(text);
    }

    fn drop_empty_reply(&mut self) {
        if let Some(i) = self.reply_index.take()
            && self.entries[i].raw.is_empty()
        {
            self.entries.remove(i);
        }
    }

    /// Cancels the request in flight. What was received stays, marked as stopped.
    fn stop_streaming(&mut self) {
        let Some(pending) = self.pending.take() else { return };
        pending.cancel();
        if let Some(i) = self.reply_index {
            if self.entries[i].raw.is_empty() {
                self.drop_empty_reply();
            } else {
                self.entries[i].suffix = " [stopped]".into();
                self.reply_index = None;
            }
        }
    }

    fn apply_key(&mut self, key: &ChatKey, ctx: &Ctx) {
        match key {
            ChatKey::Escape => {
                if self.is_streaming() {
                    self.stop_streaming();
                } else {
                    self.open = false;
                }
            }
            ChatKey::Enter => self.submit(ctx),
            ChatKey::ShiftEnter => self.input.insert_newline(),
            ChatKey::Backspace => self.input.backspace(),
            ChatKey::Delete => self.input.delete(),
            ChatKey::Left => self.input.left(),
            ChatKey::Right => self.input.right(),
            ChatKey::Up => self.input.up(&self.input_lines),
            ChatKey::Down => self.input.down(&self.input_lines),
            ChatKey::Home => self.input.home(),
            ChatKey::End => self.input.end(),
            ChatKey::PageUp => self.scroll_px += 0.8 * self.view_height,
            ChatKey::PageDown => self.scroll_px = (self.scroll_px - 0.8 * self.view_height).max(0.0),
            ChatKey::Clear => self.clear(),
            ChatKey::Copy => {
                let last = self.entries.iter().rev().find(|e| e.kind == EntryKind::Reply && !e.raw.is_empty());
                self.copy_request = last.map(|e| e.raw.clone());
            }
            ChatKey::Paste(text) => self.input.paste(text),
            ChatKey::Char(c) => self.input.insert_char(*c),
        }
    }

    fn submit(&mut self, ctx: &Ctx) {
        let text = self.input.text().trim().to_string();
        if text.is_empty() {
            return;
        }
        if text.starts_with('/') {
            self.input.take();
            self.command(&text, ctx);
            return;
        }
        if self.is_streaming() {
            return; // the input shows "(waiting for reply, Esc to stop)"
        }
        if !self.ready() {
            self.entries.push(Entry::new(EntryKind::Note, no_key_note()));
            return;
        }
        // Claude Code signs in by itself and needs no key.
        let key = self.config.key().unwrap_or("").to_string();
        self.input.take();
        self.entries.push(Entry::new(EntryKind::User, &text));
        // The snapshot goes in this user turn, not in the system prompt: the system prompt then
        // stays identical all session and keeps being cached, and earlier turns never change.
        self.exchanges.push(Exchange { question: (ctx.snapshot)(&text), reply: None });
        self.start_request(key);
    }

    fn start_request(&mut self, key: String) {
        let req = Request {
            model: self.config.model.clone(),
            key,
            system: prompt::system_prompt(&self.info, self.config.source),
            turns: prompt::build_turns(&self.exchanges, HISTORY_BUDGET),
            max_tokens: MAX_TOKENS,
            allow_fallbacks: self.fallbacks_ok,
        };
        self.pending = Some((self.spawner)(req));
        self.entries.push(Entry::new(EntryKind::Reply, ""));
        self.reply_index = Some(self.entries.len() - 1);
        self.scroll_px = 0.0;
    }

    fn clear(&mut self) {
        self.stop_streaming();
        self.entries.clear();
        self.exchanges.clear();
        self.usage = None;
        self.scroll_px = 0.0;
        self.reply_index = None;
    }

    fn command(&mut self, text: &str, ctx: &Ctx) {
        let mut parts = text.split_whitespace();
        let name = parts.next().unwrap_or("");
        let argument = parts.next();
        match name {
            "/help" => self.note(HELP),
            "/sims" => {
                let text = format!("{}\nSwitch with /sim <name or number>, or just ask.", self.info.catalogue);
                self.note(&text);
            }
            "/sim" => match argument {
                Some(query) => self.request_switch(query),
                None => self.note("usage: /sim <name or number>; /sims lists them"),
            },
            "/models" => self.note(self.models_help()),
            "/model" => match argument {
                Some(id) => {
                    self.stop_streaming();
                    self.config.model = id.to_string();
                    self.note(&format!("model set to {id}"));
                }
                None => {
                    let text = format!("model: {}\n{}", self.model_label(), self.models_help());
                    self.note(&text);
                }
            },
            "/clear" => self.clear(),
            "/context" => {
                let system = prompt::system_prompt(&self.info, self.config.source);
                let text = format!(
                    "System prompt: {} chars (source {}).\nThe next question would send:\n{}",
                    system.chars().count(),
                    if self.config.source { "on" } else { "off" },
                    (ctx.snapshot)("<your question>")
                );
                self.note(&text);
            }
            "/autopause" => {
                if let Some(on) = parse_on_off(argument) {
                    self.config.autopause = on;
                }
                let text = format!("autopause is {}", if self.config.autopause { "on" } else { "off" });
                self.note(&text);
            }
            "/source" => {
                if let Some(on) = parse_on_off(argument) {
                    self.config.source = on;
                }
                let text = format!("sending the source code: {}", if self.config.source { "on" } else { "off" });
                self.note(&text);
            }
            _ => self.note("unknown command, try /help"),
        }
    }
}

fn parse_on_off(argument: Option<&str>) -> Option<bool> {
    match argument {
        Some("on") => Some(true),
        Some("off") => Some(false),
        _ => None,
    }
}

fn no_key_note() -> String {
    format!(
        "Set {} and restart to chat. Get a key at https://platform.claude.com.\n\
         Or, to use your Claude subscription instead, install Claude Code (https://claude.com/claude-code), \
         log in by running `claude` once, and restart.",
        config::provider().key_env()
    )
}

/// Detects a lone tap of Ctrl: pressed and released within 0.5 s with nothing else pressed in
/// between. So Ctrl+V, Ctrl+C, Ctrl+click and a long hold never toggle the panel.
#[derive(Default)]
pub struct CtrlTap {
    down_at: Option<f64>,
    clean: bool,
}

impl CtrlTap {
    /// `other_pressed`: any other key or mouse button went down this frame. Returns true when
    /// a tap just completed.
    pub fn update(&mut self, now: f64, ctrl_pressed: bool, other_pressed: bool, ctrl_released: bool) -> bool {
        if ctrl_pressed {
            self.down_at = Some(now);
            self.clean = true;
        }
        if other_pressed {
            self.clean = false;
        }
        if ctrl_released {
            let tapped = self.clean && self.down_at.is_some_and(|t| now - t < 0.5);
            self.down_at = None;
            self.clean = false;
            return tapped;
        }
        false
    }
}

/// Key repeat for a held key: fires when first pressed, again after 0.4 s, then every 0.035 s.
/// (`is_key_pressed` ignores the OS repeat.)
#[derive(Default)]
pub struct Repeater {
    held: Option<f32>,
    next: f32,
}

impl Repeater {
    pub fn update(&mut self, down: bool, dt: f32) -> bool {
        if !down {
            self.held = None;
            return false;
        }
        match &mut self.held {
            None => {
                self.held = Some(0.0);
                self.next = 0.4;
                true
            }
            Some(held) => {
                *held += dt;
                if *held >= self.next {
                    self.next += 0.035;
                    true
                } else {
                    false
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::mpsc::Sender;

    type Sent = Rc<RefCell<Vec<(Request, Sender<ChatEvent>)>>>;

    fn info() -> SystemInfo {
        SystemInfo {
            number: 1,
            name: "slope".into(),
            readme_line: "A block.".into(),
            describe: String::new(),
            source: "src".into(),
            catalogue: "1. slope: A block.".into(),
        }
    }

    fn chat(key: Option<&str>) -> (Chat, Sent) {
        let mut config = Config::read(None, Some(Backend::Api), &|_| None, false);
        if let Some(key) = key {
            config = config.with_key(key);
        }
        let sent: Sent = Rc::default();
        let sink = Rc::clone(&sent);
        let spawner = Box::new(move |req: Request| {
            let (tx, pending) = Pending::fake();
            sink.borrow_mut().push((req, tx));
            pending
        });
        (Chat::with_spawner(config, info(), spawner), sent)
    }

    fn snapshot(q: &str) -> String {
        format!("SNAP {q}")
    }

    fn keys(chat: &mut Chat, keys: Vec<ChatKey>) {
        let ctx = Ctx { snapshot: &snapshot };
        chat.frame(&FrameInput { keys, ..Default::default() }, &ctx, false);
    }

    fn type_text(chat: &mut Chat, text: &str) {
        let mut all: Vec<ChatKey> = text.chars().map(ChatKey::Char).collect();
        all.push(ChatKey::Enter);
        keys(chat, all);
    }

    fn open(chat: &mut Chat, running: bool) -> FrameResult {
        let ctx = Ctx { snapshot: &snapshot };
        chat.frame(&FrameInput { ctrl_tap: true, ..Default::default() }, &ctx, running)
    }

    fn last(chat: &Chat) -> &Entry {
        chat.entries.last().unwrap()
    }

    #[test]
    fn question_streams_and_finishes_with_usage() {
        let (mut chat, sent) = chat(Some("k"));
        open(&mut chat, false);
        type_text(&mut chat, "why?");
        assert_eq!(sent.borrow().len(), 1);
        let req = &sent.borrow()[0].0;
        assert_eq!(req.turns.len(), 1);
        assert_eq!(req.turns[0].text, "SNAP why?");
        assert!(chat.is_streaming());
        let tx = sent.borrow()[0].1.clone();
        tx.send(ChatEvent::Delta("Be".into())).unwrap();
        tx.send(ChatEvent::Delta("cause".into())).unwrap();
        tx.send(ChatEvent::Done {
            stop: StopReason::MaxTokens,
            usage: Some(Usage { input_tokens: 3100, output_tokens: 220, cached_tokens: 0 }),
        })
        .unwrap();
        keys(&mut chat, vec![]);
        assert!(!chat.is_streaming());
        let reply = last(&chat);
        assert_eq!((reply.raw.as_str(), reply.suffix.as_str()), ("Because", " [cut off]"));
        assert_eq!(chat.usage.unwrap().output_tokens, 220);
    }

    #[test]
    fn sim_command_and_a_switch_line_ask_main_to_switch() {
        let (mut chat, sent) = chat(Some("k"));
        open(&mut chat, true);
        type_text(&mut chat, "/sim muons");
        assert_eq!(chat.take_switch().map(|(n, e)| (n, e.name)), simulations::find("muons").map(|(n, e)| (n, e.name)));
        assert!(chat.take_switch().is_none());
        type_text(&mut chat, "/sim nothing-like-this");
        assert!(chat.take_switch().is_none() && last(&chat).raw.contains("/sims"));

        type_text(&mut chat, "show me the twin paradox");
        let tx = sent.borrow()[0].1.clone();
        tx.send(ChatEvent::Delta("Switching to the twins.\nSWITCH: twin-paradox".into())).unwrap();
        tx.send(ChatEvent::Done { stop: StopReason::EndTurn, usage: None }).unwrap();
        keys(&mut chat, vec![]);
        assert_eq!(last(&chat).raw, "Switching to the twins.");
        let (number, entry) = chat.take_switch().expect("no switch");
        assert_eq!(entry.name, "twin-paradox");

        // main.rs switches: the history sent to Claude starts afresh, the transcript stays.
        let info = SystemInfo { number, name: entry.name.into(), ..info() };
        chat.switched(info);
        assert!(last(&chat).raw.contains("twin-paradox"));
        assert!(chat.exchanges.is_empty());
        // The panel paused the first simulation, so closing it starts the new one.
        assert_eq!(open(&mut chat, false).pause, Some(PauseAction::Resume));
    }

    #[test]
    fn follow_up_sends_the_history() {
        let (mut chat, sent) = chat(Some("k"));
        open(&mut chat, false);
        type_text(&mut chat, "one");
        let tx = sent.borrow()[0].1.clone();
        tx.send(ChatEvent::Delta("A".into())).unwrap();
        tx.send(ChatEvent::Done { stop: StopReason::EndTurn, usage: None }).unwrap();
        keys(&mut chat, vec![]);
        type_text(&mut chat, "two");
        let texts: Vec<String> = sent.borrow()[1].0.turns.iter().map(|t| t.text.clone()).collect();
        assert_eq!(texts, ["SNAP one", "A", "SNAP two"]);
        keys(&mut chat, vec![ChatKey::Clear]);
        assert!(chat.entries.is_empty());
        type_text(&mut chat, "three");
        assert_eq!(sent.borrow()[2].0.turns.len(), 1);
    }

    #[test]
    fn escape_cancels_and_later_events_are_ignored() {
        let (mut chat, sent) = chat(Some("k"));
        open(&mut chat, false);
        type_text(&mut chat, "q");
        let tx = sent.borrow()[0].1.clone();
        tx.send(ChatEvent::Delta("part".into())).unwrap();
        keys(&mut chat, vec![]);
        keys(&mut chat, vec![ChatKey::Escape]);
        assert!(chat.open, "the first Esc only stops the reply");
        assert!(!chat.is_streaming());
        assert_eq!(last(&chat).suffix, " [stopped]");
        let _ = tx.send(ChatEvent::Delta("late".into()));
        keys(&mut chat, vec![]);
        assert_eq!(last(&chat).raw, "part");
        keys(&mut chat, vec![ChatKey::Escape]);
        assert!(!chat.open, "Esc when idle closes the panel");
    }

    #[test]
    fn a_cancelled_question_is_not_sent_again() {
        let (mut chat, sent) = chat(Some("k"));
        open(&mut chat, false);
        type_text(&mut chat, "first");
        keys(&mut chat, vec![ChatKey::Escape]);
        type_text(&mut chat, "second");
        assert_eq!(sent.borrow()[1].0.turns.len(), 1);
    }

    #[test]
    fn enter_while_streaming_is_ignored() {
        let (mut chat, sent) = chat(Some("k"));
        open(&mut chat, false);
        type_text(&mut chat, "one");
        type_text(&mut chat, "two");
        assert_eq!(sent.borrow().len(), 1);
        assert_eq!(chat.input.text(), "two", "the text stays in the input");
    }

    #[test]
    fn no_key_shows_the_note_and_sends_nothing() {
        let (mut chat, sent) = chat(None);
        open(&mut chat, false);
        type_text(&mut chat, "hello");
        assert!(sent.borrow().is_empty());
        assert!(last(&chat).raw.contains("ANTHROPIC_API_KEY"));
        // Commands still work.
        type_text(&mut chat, "/help");
    }

    #[test]
    fn an_error_keeps_the_question_and_drops_the_empty_reply() {
        let (mut chat, sent) = chat(Some("k"));
        open(&mut chat, false);
        type_text(&mut chat, "q");
        sent.borrow()[0].1.send(ChatEvent::Error("401 bad".into())).unwrap();
        keys(&mut chat, vec![]);
        assert_eq!(last(&chat).kind, EntryKind::Error);
        assert_eq!(chat.entries[chat.entries.len() - 2].kind, EntryKind::User);
        // Up then Enter resends.
        keys(&mut chat, vec![ChatKey::Up, ChatKey::Enter]);
        assert_eq!(sent.borrow().len(), 2);
    }

    #[test]
    fn commands() {
        let (mut chat, _) = chat(Some("k"));
        open(&mut chat, false);
        type_text(&mut chat, "/model claude-haiku-5-5");
        assert_eq!(chat.config.model, "claude-haiku-5-5");
        type_text(&mut chat, "/autopause off");
        assert!(!chat.config.autopause);
        type_text(&mut chat, "/source off");
        assert!(!chat.config.source);
        type_text(&mut chat, "/context");
        assert!(last(&chat).raw.contains("SNAP <your question>") && last(&chat).raw.contains("source off"));
        type_text(&mut chat, "/nonsense");
        assert_eq!(last(&chat).raw, "unknown command, try /help");
        type_text(&mut chat, "/clear");
        assert!(chat.entries.is_empty());
    }

    #[test]
    fn copy_takes_the_last_reply_without_its_suffix() {
        let (mut chat, sent) = chat(Some("k"));
        open(&mut chat, false);
        type_text(&mut chat, "q");
        let tx = sent.borrow()[0].1.clone();
        tx.send(ChatEvent::Delta("**raw** text".into())).unwrap();
        tx.send(ChatEvent::Done { stop: StopReason::MaxTokens, usage: None }).unwrap();
        keys(&mut chat, vec![ChatKey::Copy]);
        assert_eq!(chat.copy_request.as_deref(), Some("**raw** text"));
    }

    #[test]
    fn rejected_fallbacks_are_remembered() {
        let (mut chat, sent) = chat(Some("k"));
        open(&mut chat, false);
        type_text(&mut chat, "a");
        assert!(sent.borrow()[0].0.allow_fallbacks);
        let tx = sent.borrow()[0].1.clone();
        tx.send(ChatEvent::FallbacksRejected).unwrap();
        tx.send(ChatEvent::Done { stop: StopReason::EndTurn, usage: None }).unwrap();
        keys(&mut chat, vec![]);
        type_text(&mut chat, "b");
        assert!(!sent.borrow()[1].0.allow_fallbacks);
    }

    #[test]
    fn opening_pauses_a_running_simulation_and_closing_resumes() {
        let (mut chat, _) = chat(Some("k"));
        assert_eq!(open(&mut chat, true).pause, Some(PauseAction::Pause));
        assert_eq!(chat.run_status(true, false), RunStatus::PausedByChat);
        assert_eq!(open(&mut chat, false).pause, Some(PauseAction::Resume));
        assert_eq!(chat.run_status(false, false), RunStatus::Running);
    }

    #[test]
    fn a_manual_toggle_clears_the_flag() {
        let (mut chat, _) = chat(Some("k"));
        open(&mut chat, true);
        chat.manual_toggle(); // the user clicked to resume
        assert_eq!(chat.run_status(false, false), RunStatus::Running);
        assert_eq!(open(&mut chat, false).pause, None, "closing must not touch the simulation");
        // A click that pauses by hand: reported as the user's pause.
        assert_eq!(chat.run_status(true, false), RunStatus::PausedByUser);
    }

    #[test]
    fn opening_on_a_paused_simulation_sets_no_flag() {
        let (mut chat, _) = chat(Some("k"));
        assert_eq!(open(&mut chat, false).pause, None);
        assert_eq!(open(&mut chat, false).pause, None);
    }

    #[test]
    fn autopause_can_be_turned_off() {
        let (mut chat, _) = chat(Some("k"));
        chat.config.autopause = false;
        assert_eq!(open(&mut chat, true).pause, None);
    }

    #[test]
    fn closed_panel_does_not_capture_keys() {
        let (mut chat, _) = chat(Some("k"));
        let ctx = Ctx { snapshot: &snapshot };
        let result = chat.frame(&FrameInput::default(), &ctx, true);
        assert!(!result.captured);
        assert!(open(&mut chat, false).captured);
    }

    #[test]
    fn ctrl_tap_toggles_only_when_clean_and_quick() {
        let mut tap = CtrlTap::default();
        assert!(!tap.update(0.0, true, false, false));
        assert!(tap.update(0.2, false, false, true), "a lone tap toggles");
        // Ctrl+V: another key goes down while Ctrl is held.
        tap.update(1.0, true, false, false);
        tap.update(1.1, false, true, false);
        assert!(!tap.update(1.2, false, false, true));
        // Ctrl+click: a mouse press counts as another key.
        tap.update(2.0, true, false, false);
        tap.update(2.1, false, true, false);
        assert!(!tap.update(2.2, false, false, true));
        // A long hold.
        tap.update(3.0, true, false, false);
        assert!(!tap.update(3.6, false, false, true));
        // Press and release in one frame.
        assert!(tap.update(4.0, true, false, true));
    }

    #[test]
    fn repeater_timing() {
        let mut repeater = Repeater::default();
        assert!(repeater.update(true, 0.016), "fires when first pressed");
        let mut t = 0.0;
        let mut fires = Vec::new();
        for _ in 0..80 {
            t += 0.01;
            if repeater.update(true, 0.01) {
                fires.push(t);
            }
        }
        assert!(fires[0] > 0.39 && fires[0] < 0.42, "{fires:?}");
        assert!(fires[1] - fires[0] < 0.05 && fires[1] - fires[0] >= 0.03, "{fires:?}");
        assert!(!repeater.update(false, 0.01));
        assert!(repeater.update(true, 0.01), "fires again after a release");
    }
}
