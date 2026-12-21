//! What the model sees: the system prompt (fixed for the session), a snapshot of the simulation
//! sent with every question, and the history trimmed to a budget. Pure functions.

use super::provider::{Role, Turn};

/// Whether the simulation is running, as the model is told.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RunStatus {
    Running,
    PausedByUser,
    PausedByChat,
    Finished,
}

impl RunStatus {
    fn describe(self) -> &'static str {
        match self {
            RunStatus::Running => "RUNNING",
            RunStatus::PausedByUser => "PAUSED (by the user)",
            RunStatus::PausedByChat => "PAUSED (automatically, because the chat is open)",
            RunStatus::Finished => "FINISHED (final state on screen)",
        }
    }
}

pub struct Snapshot {
    pub status: RunStatus,
    /// Simulated time per real second.
    pub time_scale: f64,
    /// Physics time step.
    pub dt: f64,
    /// Real seconds since start or restart, and how many of them the simulation was running.
    pub wall_s: f64,
    pub running_s: f64,
    /// The HUD text as drawn.
    pub hud: Vec<String>,
    /// Extra values from `Simulation::state`.
    pub extra: Vec<String>,
}

/// A snapshot followed by the question. It goes in the user turn, not the system prompt, so the
/// system prompt stays byte-identical for the whole session and keeps being cached.
pub fn format_snapshot(snapshot: &Snapshot, question: &str) -> String {
    let mut out = String::from("<snapshot>\n");
    out.push_str(&format!("State: {}\n", snapshot.status.describe()));
    out.push_str(&format!(
        "Time scale: {} simulated unit per real second, physics step {:.6}\n",
        snapshot.time_scale, snapshot.dt
    ));
    out.push_str(&format!(
        "Real time since start or restart: {:.1} s, of which running: {:.1} s\n",
        snapshot.wall_s, snapshot.running_s
    ));
    out.push_str("On screen (HUD, top-left):\n");
    if snapshot.hud.is_empty() {
        out.push_str("  (nothing)\n");
    }
    for line in &snapshot.hud {
        out.push_str(&format!("  {line}\n"));
    }
    if !snapshot.extra.is_empty() {
        out.push_str("Extra state:\n");
        for line in &snapshot.extra {
            out.push_str(&format!("  {line}\n"));
        }
    }
    out.push_str("</snapshot>\n\n");
    out.push_str(question);
    out
}

/// What the system prompt says about the simulation being watched.
pub struct SystemInfo {
    pub number: usize,
    pub name: String,
    pub readme_line: String,
    pub describe: String,
    /// The source file with its tests cut off.
    pub source: String,
    /// Every simulation, one "number. name: what it shows" line each, so the chat can list them
    /// and switch.
    pub catalogue: String,
}

/// The line a reply ends with to switch simulations, e.g. "SWITCH: muons".
pub const SWITCH_PREFIX: &str = "SWITCH:";

/// Splits a reply into its text and the simulation named by a final "SWITCH: <name>" line.
pub fn split_switch(reply: &str) -> Option<(String, String)> {
    let trimmed = reply.trim_end();
    let (before, last) = match trimmed.rfind('\n') {
        Some(i) => (&trimmed[..i], &trimmed[i + 1..]),
        None => ("", trimmed),
    };
    let name = last.trim().strip_prefix(SWITCH_PREFIX)?.trim().trim_matches('`');
    (!name.is_empty()).then(|| (before.trim_end().to_string(), name.to_string()))
}

pub fn system_prompt(info: &SystemInfo, include_source: bool) -> String {
    let describe = if info.describe.trim().is_empty() {
        "(no description; rely on the README line, the HUD and the source)"
    } else {
        info.describe.trim()
    };
    let mut prompt = format!(
        r##"You are a physics tutor inside "phyfun", a set of real-time physics simulations written in Rust
with macroquad. The user is watching the simulation "{name}" (#{number}): {readme}

Each user message starts with a <snapshot> of the simulation taken when the question was sent:
whether it is running, paused or finished, the text on screen (HUD), and extra state. Answer about
what the user is looking at and use the snapshot's numbers. If the simulation was running, it has
moved on since; say so if it matters. If something is not in the snapshot, the description or the
source, say you can't see it rather than guessing.

How to answer:
- Be brief: a few sentences or a few bullets, under about 150 words unless the user asks for more.
- Explain the physics first, then how the simulation shows it. Mention a key to press or what to
  watch for when it helps.
- The chat uses a small ASCII-only pixel font. Write plain ASCII: no LaTeX, no Unicode symbols.
  Write Greek letters as words (gamma, beta, tau, mu), powers with ^ (c^2), roots as sqrt(), and
  use ->, <=, >=, ~ for arrows and approximations.
- Formatting: paragraphs, "- " bullets, "1. " lists, "# " headings, `inline code` and ``` code
  blocks only. No tables, bold or italics.
- Controls every simulation has: SPACE or a click on the simulation pauses and resumes (restarts
  when finished), Q quits, a tap of Ctrl opens and closes this chat. Simulation-specific keys are
  in the description, the HUD and the source.
- Talk about the physics, not the code, unless the user asks about the code.

## All simulations
The user can switch to any of these, by typing /sim <name or number> or by asking you:
{catalogue}

If the user asks you to switch (open, show, go to, try) another simulation, reply with one short
sentence and make the last line of the reply exactly "{prefix} <name>", using the name from the
list above. The app then switches. Never write that line in any other case.

## About this simulation
{describe}
"##,
        name = info.name,
        number = info.number,
        readme = info.readme_line,
        catalogue = info.catalogue,
        prefix = SWITCH_PREFIX,
    );
    if include_source {
        prompt.push_str("\n## Source code\n");
        prompt.push_str(&info.source);
    }
    prompt
}

/// One question as sent (snapshot included) and its answer, if it got one.
#[derive(Debug, Clone)]
pub struct Exchange {
    pub question: String,
    pub reply: Option<String>,
}

/// The newest turns that fit `budget` characters. The last exchange is the current question and
/// is always kept. Earlier ones are kept as whole question/answer pairs, newest first, so the
/// list starts with a user turn. Questions that got no answer (cancelled or failed) are left
/// out, so turns always alternate.
pub fn build_turns(exchanges: &[Exchange], budget: usize) -> Vec<Turn> {
    let Some((current, earlier)) = exchanges.split_last() else {
        return Vec::new();
    };
    let mut used = current.question.chars().count();
    let mut kept: Vec<&Exchange> = Vec::new();
    for exchange in earlier.iter().rev() {
        let Some(reply) = exchange.reply.as_deref().filter(|r| !r.is_empty()) else {
            continue;
        };
        let size = exchange.question.chars().count() + reply.chars().count();
        if used + size > budget {
            break;
        }
        used += size;
        kept.push(exchange);
    }
    let mut turns = Vec::new();
    for exchange in kept.into_iter().rev() {
        turns.push(Turn { role: Role::User, text: exchange.question.clone() });
        turns.push(Turn { role: Role::Assistant, text: exchange.reply.clone().unwrap_or_default() });
    }
    turns.push(Turn { role: Role::User, text: current.question.clone() });
    turns
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(status: RunStatus, extra: Vec<String>) -> Snapshot {
        Snapshot {
            status,
            time_scale: 1.0,
            dt: 1.0 / 120.0,
            wall_s: 42.34,
            running_s: 30.1,
            hud: vec!["Lightning v = 0.60c".into()],
            extra,
        }
    }

    #[test]
    fn snapshot_says_whether_it_is_paused() {
        for (status, word) in [
            (RunStatus::Running, "State: RUNNING"),
            (RunStatus::PausedByUser, "State: PAUSED (by the user)"),
            (RunStatus::PausedByChat, "State: PAUSED (automatically, because the chat is open)"),
            (RunStatus::Finished, "State: FINISHED (final state on screen)"),
        ] {
            let text = format_snapshot(&snapshot(status, vec![]), "why?");
            assert!(text.contains(word), "{text}");
            assert!(text.ends_with("</snapshot>\n\nwhy?"));
        }
    }

    #[test]
    fn snapshot_layout() {
        let text = format_snapshot(&snapshot(RunStatus::Running, vec!["beta = 0.60".into()]), "q");
        assert!(text.contains("physics step 0.008333"));
        assert!(text.contains("42.3 s, of which running: 30.1 s"));
        assert!(text.contains("On screen (HUD, top-left):\n  Lightning v = 0.60c\n"));
        assert!(text.contains("Extra state:\n  beta = 0.60\n"));
    }

    #[test]
    fn extra_state_block_is_left_out_when_empty() {
        let text = format_snapshot(&snapshot(RunStatus::Running, vec![]), "q");
        assert!(!text.contains("Extra state"));
    }

    fn info() -> SystemInfo {
        SystemInfo {
            number: 23,
            name: "simultaneity".into(),
            readme_line: "Two lightning flashes.".into(),
            describe: "Scene 1 is lightning.".into(),
            source: "fn main() {}".into(),
            catalogue: "1. slope: A block.\n23. simultaneity: Two lightning flashes.".into(),
        }
    }

    #[test]
    fn system_prompt_lists_every_simulation_and_how_to_switch() {
        let prompt = system_prompt(&info(), false);
        assert!(prompt.contains("1. slope: A block."));
        assert!(prompt.contains("\"SWITCH: <name>\""));
    }

    #[test]
    fn a_final_switch_line_is_split_off() {
        assert_eq!(
            split_switch("Sure, switching to the muons.\nSWITCH: muons\n"),
            Some(("Sure, switching to the muons.".into(), "muons".into()))
        );
        assert_eq!(split_switch("SWITCH: `twin-paradox`"), Some((String::new(), "twin-paradox".into())));
        assert_eq!(split_switch("Type SWITCH: muons to switch.\nOr not."), None);
        assert_eq!(split_switch("SWITCH:"), None);
        assert_eq!(split_switch("no switch here"), None);
    }

    #[test]
    fn system_prompt_has_the_simulation() {
        let prompt = system_prompt(&info(), false);
        for part in ["simultaneity", "#23", "Two lightning flashes.", "Scene 1 is lightning."] {
            assert!(prompt.contains(part), "{part}");
        }
        assert!(!prompt.contains("fn main"));
        assert!(system_prompt(&info(), true).contains("## Source code\nfn main() {}"));
    }

    #[test]
    fn system_prompt_without_description() {
        let mut no_describe = info();
        no_describe.describe = String::new();
        assert!(system_prompt(&no_describe, false).contains("(no description;"));
    }

    fn ex(q: &str, r: Option<&str>) -> Exchange {
        Exchange { question: q.into(), reply: r.map(String::from) }
    }

    #[test]
    fn trimming_keeps_the_current_turn_and_starts_with_a_user_turn() {
        let exchanges = [ex("q1", Some("a1")), ex("q2", Some("a2")), ex("q3", None)];
        let turns = build_turns(&exchanges, 80_000);
        let texts: Vec<&str> = turns.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, ["q1", "a1", "q2", "a2", "q3"]);
        assert!(matches!(turns[0].role, Role::User));
    }

    #[test]
    fn trimming_drops_whole_old_pairs() {
        let big = "x".repeat(60);
        let exchanges = [ex("q1", Some(&big)), ex("q2", Some("a2")), ex("q3", None)];
        // Budget fits q3 + q2/a2 but not the 60-char pair.
        let turns = build_turns(&exchanges, 30);
        let texts: Vec<&str> = turns.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, ["q2", "a2", "q3"]);
        // Even a tiny budget keeps the current turn.
        assert_eq!(build_turns(&exchanges, 0).len(), 1);
    }

    #[test]
    fn unanswered_questions_are_dropped() {
        let exchanges = [ex("q1", None), ex("q2", Some("a2")), ex("q3", None), ex("q4", None)];
        let turns = build_turns(&exchanges, 80_000);
        let texts: Vec<&str> = turns.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, ["q2", "a2", "q4"]);
    }
}
