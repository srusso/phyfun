//! Text helpers shared by the simulations: labels pinned to world points, and captions wrapped
//! to fit the HUD.

use macroquad::prelude::*;
use std::cell::Cell;

thread_local! {
    static HUD_RIGHT: Cell<Option<f32>> = const { Cell::new(None) };
}

/// Right edge for HUD text, in pixels: the chat panel's left edge while it is open.
pub fn set_hud_right(x: Option<f32>) {
    HUD_RIGHT.with(|c| c.set(x));
}

fn hud_right() -> f32 {
    HUD_RIGHT.with(|c| c.get()).unwrap_or_else(screen_width)
}

/// Size of label text, in pixels: a little bigger on big screens.
pub fn label_size() -> f32 {
    (screen_height() / 55.0).clamp(18.0, 24.0)
}
/// Size of the HUD text drawn by main.rs, in pixels.
const HUD_SIZE: f32 = 28.0;

/// Where a world point lands in the window, in pixels, for a simulation showing `bounds`. The
/// same fit as main.rs's camera, so text (which the flipped world camera would mirror) can be
/// drawn next to things after `set_default_camera()`.
pub fn world_to_screen(bounds: Rect, p: Vec2) -> Vec2 {
    let aspect = screen_width() / screen_height();
    let (mut w, mut h) = (bounds.w, bounds.h);
    if w / h < aspect {
        w = h * aspect;
    } else {
        h = w / aspect;
    }
    let centre = vec2(bounds.x + bounds.w / 2.0, bounds.y + bounds.h / 2.0);
    vec2(
        (p.x - centre.x) / w * screen_width() + screen_width() / 2.0,
        screen_height() / 2.0 - (p.y - centre.y) / h * screen_height(),
    )
}

/// A piece of text pinned to a world point.
pub struct Label {
    pub at: Vec2,
    pub text: String,
    pub color: Color,
    /// 0 puts the text's left end at `at`, 0.5 centres it, 1 puts its right end there.
    pub align: f32,
}

pub fn label(labels: &mut Vec<Label>, at: Vec2, text: impl Into<String>, color: Color, align: f32) {
    labels.push(Label { at, text: text.into(), color, align });
}

/// Draws the labels in pixels. Call it at the end of `draw`: it switches to the default camera.
pub fn draw_labels(bounds: Rect, labels: &[Label]) {
    set_default_camera();
    let (w, h) = (screen_width(), screen_height());
    for l in labels {
        let at = world_to_screen(bounds, l.at);
        // Skip labels whose anchor is undefined or far off screen.
        if at.is_finite() && at.x.abs() < 4.0 * w && at.y.abs() < 4.0 * h {
            draw_label_px(at, &l.text, l.color, l.align);
        }
    }
}

/// One label at a pixel position, vertically centred on it, on a dark backing so it stays
/// readable over whatever is drawn underneath.
pub fn draw_label_px(at: Vec2, text: &str, color: Color, align: f32) {
    let size = label_size();
    let width = measure_text(text, None, size as u16, 1.0).width;
    let left = at.x - align * width;
    draw_rectangle(left - 3.0, at.y - size / 2.0, width + 6.0, size, Color::new(0.0, 0.0, 0.0, 0.6));
    draw_text(text, left, at.y + 0.28 * size, size, color);
}

/// Splits `text` into HUD lines that fit the window's width.
pub fn wrap(text: &str) -> Vec<String> {
    let max = hud_right() - 40.0;
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let candidate = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
        if !line.is_empty() && measure_text(&candidate, None, HUD_SIZE as u16, 1.0).width > max {
            lines.push(std::mem::replace(&mut line, word.to_string()));
        } else {
            line = candidate;
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}
