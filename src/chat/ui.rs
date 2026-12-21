//! The macroquad side of the chat: reads keys, characters and the mouse into plain data for the
//! controller, and draws the panel. Only this file and main.rs call functions that need a window.

use super::input::{VisualLine, visual_lines};
use super::layout::{Line, LineKind, Style};
use super::{Chat, ChatKey, CtrlTap, EntryKind, FrameInput, Repeater};
use macroquad::miniquad::window::{clipboard_get, clipboard_set};
use macroquad::prelude::*;

// Only two text sizes: each size caches its own glyphs.
const CHAT_SIZE: f32 = 20.0;
const HINT_SIZE: f32 = 17.0; // 0.85 * CHAT_SIZE
const LINE_H: f32 = 1.25 * CHAT_SIZE;
const PAD: f32 = 14.0;
/// Space between transcript entries.
const GAP: f32 = 8.0;
const MAX_INPUT_LINES: usize = 5;
const WHEEL_LINES: f32 = 3.0;

const KEYS_WITH_REPEAT: [KeyCode; 6] =
    [KeyCode::Backspace, KeyCode::Delete, KeyCode::Left, KeyCode::Right, KeyCode::Up, KeyCode::Down];

/// Width of the panel in pixels.
pub fn panel_width() -> f32 {
    (0.32 * screen_width()).clamp(380.0, 640.0)
}

/// The panel's left edge: where HUD text and the FPS counter must stop while it is open.
pub fn panel_left() -> f32 {
    screen_width() - panel_width()
}

/// Per-frame state of the input reading and drawing.
#[derive(Default)]
pub struct UiState {
    ctrl_tap: CtrlTap,
    repeaters: [Repeater; 6],
    /// The input text and width the cached wrapping was made for, and the wrapping.
    input_cache: Option<(String, u32, Vec<VisualLine>)>,
    last_total_height: f32,
}

/// What the frame's input means.
pub struct Input {
    pub frame: FrameInput,
    /// A left click on the simulation (outside the panel, without Ctrl): pause or resume.
    pub world_click: bool,
}

fn measure(text: &str) -> f32 {
    measure_text(text, None, CHAT_SIZE as u16, 1.0).width
}

/// Reads the keyboard and mouse once per frame.
pub fn read_input(state: &mut UiState, open: bool) -> Input {
    let dt = get_frame_time();
    let ctrl_keys = [KeyCode::LeftControl, KeyCode::RightControl];
    let ctrl_down = ctrl_keys.iter().any(|&k| is_key_down(k));
    let mod_down = ctrl_down || is_key_down(KeyCode::LeftSuper) || is_key_down(KeyCode::RightSuper);

    // Always drain typed characters, or they pile up and appear when the panel opens.
    let mut chars = Vec::new();
    while let Some(c) = get_char_pressed() {
        chars.push(c);
    }

    let pressed = get_keys_pressed();
    let ctrl_pressed = ctrl_keys.iter().any(|k| pressed.contains(k));
    let ctrl_released = ctrl_keys.iter().any(|&k| is_key_released(k));
    let other_pressed = pressed.iter().any(|k| !ctrl_keys.contains(k))
        || [MouseButton::Left, MouseButton::Right, MouseButton::Middle].into_iter().any(is_mouse_button_pressed);
    let ctrl_tap = state.ctrl_tap.update(get_time(), ctrl_pressed, other_pressed, ctrl_released);

    // Held keys repeat; keep every repeater's state current even while the panel is closed.
    let repeats: Vec<bool> = KEYS_WITH_REPEAT
        .iter()
        .zip(state.repeaters.iter_mut())
        .map(|(&k, repeater)| repeater.update(is_key_down(k), dt))
        .collect();

    let mut frame = FrameInput { ctrl_tap, ..Default::default() };
    let over_panel = open && mouse_position().0 >= panel_left();
    if open {
        // Ignore characters while Ctrl or Cmd is down: macOS also sends one for the `v` of Cmd+V.
        if !mod_down {
            frame.keys.extend(chars.into_iter().filter(|c| !c.is_control()).map(ChatKey::Char));
        }
        if pressed.contains(&KeyCode::Enter) || pressed.contains(&KeyCode::KpEnter) {
            let shift = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
            frame.keys.push(if shift { ChatKey::ShiftEnter } else { ChatKey::Enter });
        }
        let once = [
            (KeyCode::Escape, ChatKey::Escape),
            (KeyCode::Home, ChatKey::Home),
            (KeyCode::End, ChatKey::End),
            (KeyCode::PageUp, ChatKey::PageUp),
            (KeyCode::PageDown, ChatKey::PageDown),
        ];
        for (code, key) in once {
            if pressed.contains(&code) {
                frame.keys.push(key);
            }
        }
        let repeating = [ChatKey::Backspace, ChatKey::Delete, ChatKey::Left, ChatKey::Right, ChatKey::Up, ChatKey::Down];
        for (key, fired) in repeating.into_iter().zip(repeats) {
            if fired {
                frame.keys.push(key);
            }
        }
        if mod_down {
            if pressed.contains(&KeyCode::V) {
                frame.keys.push(ChatKey::Paste(clipboard_get().unwrap_or_default()));
            }
            if pressed.contains(&KeyCode::C) {
                frame.keys.push(ChatKey::Copy);
            }
            if pressed.contains(&KeyCode::L) {
                frame.keys.push(ChatKey::Clear);
            }
        }
        if over_panel {
            frame.scroll_px = mouse_wheel().1 * WHEEL_LINES * LINE_H;
        }
    }
    // On macOS a Ctrl+click is a right click: it must not pause the simulation.
    let world_click = is_mouse_button_pressed(MouseButton::Left) && !ctrl_down && !over_panel;
    Input { frame, world_click }
}

/// Puts a copied reply on the system clipboard.
pub fn flush_clipboard(chat: &mut Chat) {
    if let Some(text) = chat.copy_request.take() {
        clipboard_set(&text);
    }
}

/// "3.1k in / 220 out"
pub fn format_usage(input: u64, output: u64) -> String {
    let short = |n: u64| if n < 1000 { n.to_string() } else { format!("{:.1}k", n as f64 / 1000.0) };
    format!("{} in / {} out", short(input), short(output))
}

fn entry_color(kind: EntryKind) -> Color {
    match kind {
        EntryKind::User => SKYBLUE,
        EntryKind::Reply => WHITE,
        EntryKind::Note => GRAY,
        EntryKind::Error => RED,
    }
}

/// Draws the panel over the simulation.
pub fn draw(chat: &mut Chat, state: &mut UiState, now: f64) {
    let (sw, sh) = (screen_width(), screen_height());
    let width = panel_width();
    let left_edge = sw - width;
    let left = left_edge + PAD;
    let inner = width - 2.0 * PAD;

    draw_rectangle(left_edge, 0.0, width, sh, Color::new(0.06, 0.07, 0.09, 0.90));
    draw_line(left_edge, 0.0, left_edge, sh, 1.0, DARKGRAY);

    // Header: title, model, spinner while streaming, token usage on the right.
    let baseline = PAD + CHAT_SIZE;
    draw_text("Agent chat", left, baseline, CHAT_SIZE, WHITE);
    let model_x = left + measure("Agent chat  ");
    let model = chat.model_label();
    draw_text(&model, model_x, baseline, CHAT_SIZE, GRAY);
    if chat.is_streaming() {
        let spinner = ["|", "/", "-", "\\"][(now * 10.0) as usize % 4];
        let x = model_x + measure(&format!("{model}  "));
        draw_text(spinner, x, baseline, CHAT_SIZE, GRAY);
    } else if let Some(usage) = chat.usage {
        let text = format_usage(usage.input_tokens, usage.output_tokens);
        draw_text(&text, left + inner - measure(&text), baseline, CHAT_SIZE, GRAY);
    }
    let header_bottom = baseline + 0.5 * PAD;
    draw_line(left_edge, header_bottom, sw, header_bottom, 1.0, DARKGRAY);

    // Footer: the hint line, with the input above it.
    let hint = if chat.is_streaming() { "(waiting for reply, Esc to stop)" } else { "Enter send  Shift+Enter newline  Esc close  /help" };
    draw_text(hint, left, sh - PAD, HINT_SIZE, GRAY);

    let prompt_w = measure("> ");
    let text_width = inner - prompt_w;
    let text = chat.input.text().to_string();
    let stale = state.input_cache.as_ref().is_none_or(|(t, w, _)| *t != text || *w != text_width.to_bits());
    if stale {
        let lines = visual_lines(&text, text_width, &measure);
        state.input_cache = Some((text.clone(), text_width.to_bits(), lines));
    }
    let lines: Vec<VisualLine> = state.input_cache.as_ref().map(|c| c.2.clone()).unwrap_or_default();
    chat.input_lines = lines.clone();
    let shown = lines.len().min(MAX_INPUT_LINES);
    let caret = chat.input.caret();
    let caret_line = lines.iter().rposition(|&(start, _)| start <= caret).unwrap_or(0);
    let first = (caret_line + 1).saturating_sub(shown).min(lines.len() - shown);
    let input_h = shown as f32 * LINE_H + 6.0;
    let input_top = sh - PAD - HINT_SIZE - 6.0 - input_h;
    draw_line(left_edge, input_top - 4.0, sw, input_top - 4.0, 1.0, DARKGRAY);
    draw_text(">", left, input_top + LINE_H - 6.0, CHAT_SIZE, SKYBLUE);
    let chars: Vec<char> = text.chars().collect();
    if text.is_empty() {
        draw_text("type a question", left + prompt_w, input_top + LINE_H - 6.0, CHAT_SIZE, DARKGRAY);
    }
    for (row, &(start, end)) in lines[first..first + shown].iter().enumerate() {
        let line: String = chars[start..end].iter().collect();
        draw_text(&line, left + prompt_w, input_top + (row + 1) as f32 * LINE_H - 6.0, CHAT_SIZE, WHITE);
    }
    if (now * 2.0) as i64 % 2 == 0 && caret_line >= first && caret_line < first + shown {
        let start = lines[caret_line].0;
        let before: String = chars[start..caret.max(start)].iter().collect();
        let row = (caret_line - first) as f32;
        draw_rectangle(left + prompt_w + measure(&before), input_top + row * LINE_H + 2.0, 2.0, LINE_H - 6.0, WHITE);
    }

    // Transcript: wrapped lines, drawn upwards from the bottom of its area.
    let area_top = header_bottom + 4.0;
    let area_bottom = input_top - 10.0;
    let area_h = area_bottom - area_top;
    chat.view_height = area_h;
    let blocks: Vec<(EntryKind, &[Line])> = chat
        .entries
        .iter_mut()
        .map(|entry| {
            let kind = entry.kind;
            (kind, entry.lines(inner, &measure))
        })
        .collect();
    let total: f32 = blocks.iter().map(|(_, lines)| lines.len() as f32 * LINE_H + GAP).sum();
    // Keep the view still when the user has scrolled up and the text grows below them.
    let grown = (total - state.last_total_height).max(0.0);
    state.last_total_height = total;
    let mut scroll = chat.scroll_px;
    if scroll > 0.0 {
        scroll += grown;
    }
    scroll = scroll.clamp(0.0, (total - area_h).max(0.0));
    chat.scroll_px = scroll;

    let mut bottom = area_bottom + scroll;
    for (kind, lines) in blocks.iter().rev() {
        bottom -= GAP;
        for line in lines.iter().rev() {
            let top = bottom - LINE_H;
            // Skip lines that don't fully fit, rather than drawing partial ones.
            if top >= area_top && bottom <= area_bottom {
                draw_one_line(line, *kind, left, top, inner);
            }
            bottom = top;
        }
    }
}

fn draw_one_line(line: &Line, kind: EntryKind, left: f32, top: f32, inner: f32) {
    let baseline = top + LINE_H - 6.0;
    let base_color = match line.kind {
        LineKind::Heading => GOLD,
        LineKind::Code => {
            draw_rectangle(left - 4.0, top, inner + 8.0, LINE_H, Color::new(1.0, 1.0, 1.0, 0.07));
            LIGHTGRAY
        }
        LineKind::Text => entry_color(kind),
    };
    let mut x = left;
    if !line.prefix.is_empty() {
        draw_text(&line.prefix, x, baseline, CHAT_SIZE, base_color);
        x += measure(&line.prefix);
    }
    for (text, style) in &line.segments {
        let color = if *style == Style::Code { LIGHTGRAY } else { base_color };
        draw_text(text, x, baseline, CHAT_SIZE, color);
        x += measure(text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_is_short() {
        assert_eq!(format_usage(3100, 220), "3.1k in / 220 out");
        assert_eq!(format_usage(12, 999), "12 in / 999 out");
    }
}
