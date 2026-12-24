use macroquad::prelude::*;

use crate::simulation::Simulation;

use super::text::{draw_labels, label, label_size, wrap, Label};

// Units: c = 1. Lengths are in metres and times are in metres of light travel,
// so a time of 1 m is 3.3356 ns (c = 299 792 458 m/s exactly).
// Frame S is the platform (or barn); frame S' moves along +x at speed beta relative to S and
// is the train (or pole). The origin event is the same in both frames.

const NS_PER_M: f64 = 1.0e9 / 299_792_458.0;

fn ns(time: f64) -> f64 {
    time * NS_PER_M
}

fn gamma(v: f64) -> f64 {
    1.0 / (1.0 - v * v).sqrt()
}

/// Screen layout, in world units (y up). The top is the "movie", the bottom the Minkowski
/// diagram. The HUD (up to four lines) covers the top of the window, so the movie stays below
/// y = 270, and the diagram stays clear of the PAUSED text at the bottom.
const BOUNDS: Rect = Rect { x: -500.0, y: -450.0, w: 1400.0, h: 900.0 };
const MOVIE_CX: f64 = 200.0;
const MOVIE_W: f64 = 1250.0;
const DIAGRAM_CX: f64 = 200.0;
const DIAGRAM_W: f64 = 1300.0;
/// The diagram's box sits between this and a top that depends on how tall the movie is.
const DIAGRAM_BOTTOM: f64 = -395.0;
const DIAGRAM_TOP: f64 = 25.0;

/// Real seconds the movie waits at its end before looping.
const HOLD: f64 = 1.5;
/// Real seconds the lightning movie stops at each strike and sighting, so the caption can be read.
const DWELL: f64 = 2.5;

/// A spacetime event in frame S (or in whichever frame it was boosted to).
#[derive(Clone, Copy)]
struct Ev {
    t: f64,
    x: f64,
}

/// A frame moving at `beta` relative to S.
#[derive(Clone, Copy)]
struct Frame {
    beta: f64,
    gamma: f64,
}

impl Frame {
    fn new(beta: f64) -> Self {
        Frame { beta, gamma: gamma(beta) }
    }

    /// Lorentz transformation: t' = gamma (t - beta x), x' = gamma (x - beta t).
    fn boost(&self, e: Ev) -> Ev {
        Ev { t: self.gamma * (e.t - self.beta * e.x), x: self.gamma * (e.x - self.beta * e.t) }
    }

    /// Velocity in this frame of something moving at `v` in S.
    fn velocity(&self, v: f64) -> f64 {
        (v - self.beta) / (1.0 - v * self.beta)
    }

    /// The S time at which the line through `e` moving at `v` (in S) has frame time `tau`.
    /// Solves gamma ((1 - beta v) t - beta (x_e - v t_e)) = tau.
    fn time_on_line(&self, e: Ev, v: f64, tau: f64) -> f64 {
        (tau / self.gamma + self.beta * (e.x - v * e.t)) / (1.0 - self.beta * v)
    }

    /// Position in this frame, at frame time `tau`, of something that passes `e` at speed `v` (in S).
    fn position(&self, e: Ev, v: f64, tau: f64) -> f64 {
        let at_e = self.boost(e);
        at_e.x + self.velocity(v) * (tau - at_e.t)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Scene {
    Lightning,
    Barn,
    Clocks,
}

impl Scene {
    fn index(self) -> usize {
        self as usize
    }

    fn name(self) -> &'static str {
        match self {
            Scene::Lightning => "1 Lightning on a train",
            Scene::Barn => "2 Barn and pole",
            Scene::Clocks => "3 Light clocks",
        }
    }

    fn default_beta(self) -> f64 {
        match self {
            Scene::Lightning => 0.6,
            Scene::Barn => 0.9,
            Scene::Clocks => 0.6,
        }
    }

    fn beta_range(self) -> (f64, f64) {
        match self {
            Scene::Lightning => (0.1, 0.8),
            // Below gamma = 2 the 20 m pole does not fit in the 10 m barn.
            Scene::Barn => (0.88, 0.99),
            Scene::Clocks => (0.1, 0.95),
        }
    }

    fn beta_step(self) -> f64 {
        match self {
            Scene::Barn => 0.01,
            _ => 0.05,
        }
    }
}

// ---- Scene 1: lightning on a train -------------------------------------------------------

/// Einstein's thought experiment. Lightning hits the two ends of the train at t = 0 in S, just as
/// the observer in the middle of the train passes the observer on the platform at x = 0. Each
/// strike scorches the train's end and the platform below it, so each observer stands halfway
/// between two scorch marks: the train's or the platform's. The train is 200 m long in S
/// (so 200 gamma m at rest).
const STRIKE_X: f64 = 100.0;

fn front_strike() -> Ev {
    Ev { t: 0.0, x: STRIKE_X }
}

fn rear_strike() -> Ev {
    Ev { t: 0.0, x: -STRIKE_X }
}

/// Where the train observer (x = beta t) meets the front flash (x = 100 - t) and the rear flash
/// (x = -100 + t), in S.
fn front_meeting(beta: f64) -> Ev {
    let t = STRIKE_X / (1.0 + beta);
    Ev { t, x: beta * t }
}

fn rear_meeting(beta: f64) -> Ev {
    let t = STRIKE_X / (1.0 - beta);
    Ev { t, x: beta * t }
}

/// The two flashes cross where the platform observer stands, so they see both at once.
fn platform_meeting() -> Ev {
    Ev { t: STRIKE_X, x: 0.0 }
}

/// The strikes, then the sightings: what the movie stops at.
fn lightning_events(beta: f64) -> [Ev; 5] {
    [front_strike(), rear_strike(), front_meeting(beta), rear_meeting(beta), platform_meeting()]
}

/// For each observer (train, platform) and each flash (front, rear): when it struck, how long
/// its light took to reach the observer and when they saw it, in whole ns of the viewing frame.
/// Rounded so that every row adds up, and so that the observer at rest in the viewing frame
/// gets exactly equal travel times (they are equal there).
fn ledger_rows(beta: f64, train_frame: bool) -> [[(i64, i64, i64); 2]; 2] {
    let view = Frame::new(if train_frame { beta } else { 0.0 });
    let rounded = |e: Ev| ns(view.boost(e).t).round() as i64;
    let row = |strike: Ev, met: Ev, at_rest: bool| {
        let struck = rounded(strike);
        if at_rest {
            let travel = ns(view.boost(met).t - view.boost(strike).t).round() as i64;
            (struck, travel, struck + travel)
        } else {
            let seen = rounded(met);
            (struck, seen - struck, seen)
        }
    };
    [
        [row(front_strike(), front_meeting(beta), train_frame), row(rear_strike(), rear_meeting(beta), train_frame)],
        [row(front_strike(), platform_meeting(), !train_frame), row(rear_strike(), platform_meeting(), !train_frame)],
    ]
}

/// Movie layout (world y): the platform in front with its observer, the rails and the train
/// behind it, and the sky the lightning comes from.
const PLATFORM_Y: f32 = 70.0;
const RAILS_Y: f32 = 132.0;
const TRAIN_BOTTOM: f32 = 140.0;
const TRAIN_HEIGHT: f32 = 40.0;
const SKY_Y: f32 = 265.0;
/// The movie is taller than the others, so the diagram's box stops lower.
const LIGHTNING_DIAGRAM_TOP: f64 = 0.0;
/// World y of the ledger's first line, left of the diagram.
const LEDGER_TOP: f32 = -80.0;

// ---- Scene 2: barn and pole --------------------------------------------------------------

/// The barn spans x = 0..10 m in S; the pole is 20 m at rest and centred in the barn at t = 0.
const BARN_LEN: f64 = 10.0;
const POLE_LEN: f64 = 20.0;
const BARN_CENTER: Ev = Ev { t: 0.0, x: BARN_LEN / 2.0 };
/// World units per metre in the barn movie.
const BARN_SCALE: f64 = 20.0;

/// Half the time (in S) both doors stay shut. The pole is completely inside the barn for
/// |t| < a, with a = (barn - pole length in S) / (2 beta), and the doors are shut for 40% of that.
fn door_half_window(beta: f64) -> f64 {
    let pole_in_s = POLE_LEN / gamma(beta);
    0.4 * (BARN_LEN - pole_in_s) / (2.0 * beta)
}

/// The two events where a door at `x` shuts and reopens, in S.
fn door_events(beta: f64, x: f64) -> (Ev, Ev) {
    let w = door_half_window(beta);
    (Ev { t: -w, x }, Ev { t: w, x })
}

// ---- Scene 3: light clocks ---------------------------------------------------------------

/// Mirror separation. A photon bounces up and down, so one tick (a round trip) lasts 2 L = 1 m
/// of light travel (3.3 ns) at rest.
const CLOCK_L: f64 = 0.5;
/// Frame time the clock movie lasts, and world units per metre of light travel.
const CLOCK_SPAN: f64 = 6.0;
const CLOCK_SCALE: f64 = 120.0;

/// Triangle wave 0 -> 1 -> 0 with period 2: the photon's height between the mirrors.
fn triangle(s: f64) -> f64 {
    let p = s.rem_euclid(2.0);
    if p <= 1.0 { p } else { 2.0 - p }
}

/// Ticks completed by a clock moving at `u` (in the viewing frame) after frame time `tau`:
/// its proper time is tau / gamma(u), one tick per 2 L.
fn clock_ticks(u: f64, tau: f64) -> u32 {
    (tau / gamma(u) / (2.0 * CLOCK_L)).floor().max(0.0) as u32
}

// ---- Movie timeline ----------------------------------------------------------------------

/// How the movie's frame time runs: from `start` to `end` at `rate` (metres of light per
/// second), optionally slowed by a factor inside a window so brief events stay visible.
#[derive(Clone, Copy)]
struct Timeline {
    start: f64,
    end: f64,
    rate: f64,
    slow: Option<(f64, f64, f64)>,
}

impl Timeline {
    fn speed_at(&self, tau: f64) -> f64 {
        match self.slow {
            Some((from, to, factor)) if tau >= from && tau <= to => self.rate * factor,
            _ => self.rate,
        }
    }

    fn fraction(&self, tau: f64) -> f64 {
        ((tau - self.start) / (self.end - self.start)).clamp(0.0, 1.0)
    }

    fn at_fraction(&self, fraction: f64) -> f64 {
        self.start + fraction * (self.end - self.start)
    }
}

// ---- Minkowski diagram -------------------------------------------------------------------

/// The bottom of the screen: x horizontal, t vertical, same scale on both so light is at 45
/// degrees. It is drawn in the coordinates of the frame the movie is shown in (`view`), so its
/// "now" line is always horizontal and the other frame's axes are the tilted ones. Everything is
/// handed to it in S coordinates and boosted here. The box is just big enough for the given
/// ranges (in view coordinates), centred under the movie, below `top`.
struct Diagram {
    view: Frame,
    scale: f64,
    x_mid: f64,
    t_mid: f64,
    /// Size of the box in world units, and the world y of its centre.
    w: f64,
    h: f64,
    cy: f64,
}

const FAR: f64 = 1.0e4;

impl Diagram {
    fn new(view: Frame, x_min: f64, x_max: f64, t_min: f64, t_max: f64, top: f64) -> Self {
        let scale = (DIAGRAM_W / (x_max - x_min)).min((top - DIAGRAM_BOTTOM) / (t_max - t_min));
        Diagram {
            view,
            scale,
            x_mid: 0.5 * (x_min + x_max),
            t_mid: 0.5 * (t_min + t_max),
            w: scale * (x_max - x_min),
            h: scale * (t_max - t_min),
            cy: 0.5 * (top + DIAGRAM_BOTTOM),
        }
    }

    /// A box around `events` (in S), seen from `view`, with `pad` added on every side.
    fn around(view: Frame, events: &[Ev], pad: f64, top: f64) -> Self {
        let seen: Vec<Ev> = events.iter().map(|&e| view.boost(e)).collect();
        let min = |f: fn(&Ev) -> f64| seen.iter().map(f).fold(f64::MAX, f64::min);
        let max = |f: fn(&Ev) -> f64| seen.iter().map(f).fold(f64::MIN, f64::max);
        let (x_min, x_max) = (min(|e| e.x) - pad, max(|e| e.x) + pad);
        Diagram::new(view, x_min, x_max, min(|e| e.t) - pad, max(|e| e.t) + 0.5 * pad, top)
    }

    fn half_x(&self) -> f64 {
        self.w / self.scale / 2.0
    }

    fn half_t(&self) -> f64 {
        self.h / self.scale / 2.0
    }

    /// World position of a point already in view coordinates.
    fn map(&self, e: Ev) -> Vec2 {
        vec2(
            (DIAGRAM_CX + self.scale * (e.x - self.x_mid)) as f32,
            (self.cy + self.scale * (e.t - self.t_mid)) as f32,
        )
    }

    /// World position of an event given in S.
    fn point(&self, e: Ev) -> Vec2 {
        self.map(self.view.boost(e))
    }

    /// Clips the segment `a`-`b` (view coordinates) to the box (Liang-Barsky).
    fn clip(&self, a: Ev, b: Ev) -> Option<(Ev, Ev)> {
        let (dx, dt) = (b.x - a.x, b.t - a.t);
        let (mut u0, mut u1) = (0.0f64, 1.0f64);
        let edges = [
            (-dx, a.x - (self.x_mid - self.half_x())),
            (dx, (self.x_mid + self.half_x()) - a.x),
            (-dt, a.t - (self.t_mid - self.half_t())),
            (dt, (self.t_mid + self.half_t()) - a.t),
        ];
        for (p, q) in edges {
            if p == 0.0 {
                if q < 0.0 {
                    return None;
                }
            } else {
                let r = q / p;
                if p < 0.0 {
                    if r > u1 {
                        return None;
                    }
                    u0 = u0.max(r);
                } else {
                    if r < u0 {
                        return None;
                    }
                    u1 = u1.min(r);
                }
            }
        }
        Some((Ev { t: a.t + u0 * dt, x: a.x + u0 * dx }, Ev { t: a.t + u1 * dt, x: a.x + u1 * dx }))
    }

    /// Draws the segment `a`-`b` (in S) where it is inside the box.
    fn segment(&self, a: Ev, b: Ev, width: f32, color: Color) {
        if let Some((a, b)) = self.clip(self.view.boost(a), self.view.boost(b)) {
            let (a, b) = (self.map(a), self.map(b));
            draw_line(a.x, a.y, b.x, b.y, width, color);
        }
    }

    /// The worldline x = e.x + v (t - e.t) between S times `from` and `to`.
    fn worldline(&self, e: Ev, v: f64, from: f64, to: f64, width: f32, color: Color) {
        let at = |t: f64| Ev { t, x: e.x + v * (t - e.t) };
        self.segment(at(from), at(to), width, color);
    }

    /// The whole line t = beta x + c (in S): a line of simultaneity of the frame moving at beta.
    fn simultaneity(&self, beta: f64, c: f64, width: f32, color: Color) {
        let at = |x: f64| Ev { t: beta * x + c, x };
        self.segment(at(-FAR), at(FAR), width, color);
    }

    fn dot(&self, e: Ev, radius: f32, color: Color) {
        let e = self.view.boost(e);
        let inside = (e.x - self.x_mid).abs() <= self.half_x() && (e.t - self.t_mid).abs() <= self.half_t();
        if inside {
            let p = self.map(e);
            draw_poly(p.x, p.y, 20, radius, 0.0, color);
        }
    }

    /// Labels the line from `a` towards `b` (in S) just outside the box, where it leaves it.
    fn edge_label(&self, a: Ev, b: Ev, text: impl Into<String>, color: Color, labels: &mut Vec<Label>) {
        self.edge_label_if(a, b, true, text, color, labels);
    }

    /// `edge_label`, skipped if the line leaves through the top and `top` is false (to keep two
    /// steep lines' labels from landing on each other there).
    fn edge_label_if(&self, a: Ev, b: Ev, top: bool, text: impl Into<String>, color: Color, labels: &mut Vec<Label>) {
        let Some((_, end)) = self.clip(self.view.boost(a), self.view.boost(b)) else { return };
        let p = self.map(end);
        let gap = 12.0;
        let (offset, align) = if (end.t - (self.t_mid + self.half_t())).abs() < 1e-9 * self.half_t().max(1.0) {
            if !top {
                return;
            }
            (vec2(0.0, 2.0 * gap), 0.5) // top
        } else if (end.x - (self.x_mid + self.half_x())).abs() < 1e-9 * self.half_x().max(1.0) {
            (vec2(gap, 0.0), 0.0) // right
        } else if (end.x - (self.x_mid - self.half_x())).abs() < 1e-9 * self.half_x().max(1.0) {
            (vec2(-gap, 0.0), 1.0) // left
        } else {
            (vec2(0.0, -2.0 * gap), 0.5) // bottom
        };
        label(labels, p + offset, text, color, align);
    }

    /// Frame, S axes, light lines, the tilted S' axes and their calibration ticks
    /// (on the hyperbolas t^2 - x^2 = (k unit)^2).
    fn draw_axes(&self, beta: f64, unit: f64, names: (&str, &str), light: bool, labels: &mut Vec<Label>) {
        let frame = Frame::new(beta);
        let (rest_name, moving_name) = names;
        let (a, b) = (
            self.map(Ev { t: self.t_mid - self.half_t(), x: self.x_mid - self.half_x() }),
            self.map(Ev { t: self.t_mid + self.half_t(), x: self.x_mid + self.half_x() }),
        );
        draw_rectangle(a.x, a.y, b.x - a.x, b.y - a.y, Color::new(0.04, 0.04, 0.06, 1.0));
        draw_rectangle_lines(a.x, a.y, b.x - a.x, b.y - a.y, 2.0, DARKGRAY);

        let origin = Ev { t: 0.0, x: 0.0 };
        if light {
            let light = Color::new(0.45, 0.45, 0.1, 1.0);
            self.worldline(origin, 1.0, -FAR, FAR, 1.0, light);
            self.worldline(origin, -1.0, -FAR, FAR, 1.0, light);
        }
        // S axes (grey) and S' axes (orange).
        let grey = Color::new(0.55, 0.55, 0.55, 1.0);
        self.worldline(origin, 0.0, -FAR, FAR, 1.5, grey);
        self.simultaneity(0.0, 0.0, 1.5, grey);
        let orange = Color::new(0.85, 0.5, 0.15, 1.0);
        self.worldline(origin, beta, -FAR, FAR, 1.5, orange);
        self.simultaneity(beta, 0.0, 1.5, orange);
        for k in 1..=60 {
            let s = k as f64 * unit;
            for sign in [1.0, -1.0] {
                let s = sign * s;
                self.dot(Ev { t: 0.0, x: s }, 2.5, grey);
                self.dot(Ev { t: s, x: 0.0 }, 2.5, grey);
                self.dot(Ev { t: frame.gamma * s, x: frame.gamma * beta * s }, 2.5, orange);
                self.dot(Ev { t: frame.gamma * beta * s, x: frame.gamma * s }, 2.5, orange);
            }
        }

        // Axis names where the axes leave the box.
        self.edge_label(origin, Ev { t: FAR, x: 0.0 }, format!("t {rest_name}"), grey, labels);
        self.edge_label(origin, Ev { t: 0.0, x: FAR }, format!("x {rest_name}"), grey, labels);
        self.edge_label(origin, Ev { t: FAR, x: beta * FAR }, format!("t' {moving_name}"), orange, labels);
        self.edge_label_if(origin, Ev { t: beta * FAR, x: FAR }, false, format!("x' {moving_name}"), orange, labels);
    }
}

/// A stick figure standing at `feet`, with a lamp on each side (rear flash on the left, front on
/// the right) that lights up once that flash has reached them, and their name above.
fn draw_observer(feet: Vec2, lamp_y: f32, name_y: f32, name: &str, saw: [bool; 2], labels: &mut Vec<Label>) {
    draw_line(feet.x, feet.y, feet.x, feet.y + 14.0, 3.0, WHITE);
    draw_circle(feet.x, feet.y + 20.0, 6.0, WHITE);
    for (seen, side, color, flash) in [(saw[0], 1.0f32, RED, "front"), (saw[1], -1.0, SKYBLUE, "rear")] {
        let lamp = vec2(feet.x + side * 26.0, lamp_y);
        if seen {
            draw_circle(lamp.x, lamp.y, 10.0, color);
            let align = if side > 0.0 { 0.0 } else { 1.0 };
            label(labels, lamp + vec2(side * 16.0, 0.0), format!("saw {flash}"), color, align);
        } else {
            draw_circle_lines(lamp.x, lamp.y, 10.0, 2.0, GRAY);
        }
    }
    label(labels, vec2(feet.x, name_y), name, WHITE, 0.5);
}

pub struct Simultaneity {
    scene: Scene,
    betas: [f64; 3],
    /// Viewing from S' (train/pole) instead of S (platform/barn).
    train_frame: bool,
    /// Frame time of the movie, in the viewing frame.
    tau: f64,
    /// Real seconds left of the pause at the end of a loop.
    hold: f64,
    /// Real seconds left of a stop at an event.
    dwell: f64,
}

impl Simultaneity {
    pub fn new() -> Self {
        let mut sim = Simultaneity {
            scene: Scene::Lightning,
            betas: [Scene::Lightning, Scene::Barn, Scene::Clocks].map(Scene::default_beta),
            train_frame: false,
            tau: 0.0,
            hold: 0.0,
            dwell: 0.0,
        };
        sim.tau = sim.timeline().start;
        sim
    }

    fn beta(&self) -> f64 {
        self.betas[self.scene.index()]
    }

    /// The frame the movie is shown in, as a boost relative to S.
    fn view(&self) -> Frame {
        Frame::new(if self.train_frame { self.beta() } else { 0.0 })
    }

    fn view_name(&self) -> &'static str {
        match (self.scene, self.train_frame) {
            (Scene::Barn, false) => "barn frame",
            (Scene::Barn, true) => "pole frame",
            (_, false) => "platform frame",
            (_, true) => "train frame",
        }
    }

    fn timeline(&self) -> Timeline {
        let beta = self.beta();
        let view = self.view();
        match self.scene {
            Scene::Lightning => {
                let times = lightning_events(beta).map(|e| view.boost(e).t);
                let lo = times.iter().cloned().fold(f64::MAX, f64::min);
                let hi = times.iter().cloned().fold(f64::MIN, f64::max);
                let pad = 0.15 * (hi - lo);
                Timeline { start: lo - pad, end: hi + pad, rate: (hi - lo + 2.0 * pad) / 14.0, slow: None }
            }
            Scene::Barn => {
                let (exit_shut, exit_open) = door_events(beta, BARN_LEN);
                let (entrance_shut, entrance_open) = door_events(beta, 0.0);
                let times = [exit_shut, exit_open, entrance_shut, entrance_open].map(|e| view.boost(e).t);
                let lo = times.iter().cloned().fold(f64::MAX, f64::min);
                let hi = times.iter().cloned().fold(f64::MIN, f64::max);
                let rate = 5.0;
                // Slow the stretch where the doors act so it lasts about 6 s, whichever frame.
                let window = (lo - 0.5, hi + 0.5);
                let factor = ((window.1 - window.0) / (6.0 * rate)).clamp(0.05, 1.0);
                Timeline { start: lo - 11.0, end: hi + 11.0, rate, slow: Some((window.0, window.1, factor)) }
            }
            Scene::Clocks => Timeline { start: 0.0, end: CLOCK_SPAN, rate: 1.0, slow: None },
        }
    }

    /// Runs `change`, then keeps the movie at the same progress under the new timeline.
    fn retime(&mut self, change: impl FnOnce(&mut Self)) {
        let fraction = self.timeline().fraction(self.tau);
        change(self);
        self.tau = self.timeline().at_fraction(fraction);
        self.hold = 0.0;
        self.dwell = 0.0;
    }

    fn switch_scene(&mut self, scene: Scene) {
        self.scene = scene;
        self.tau = self.timeline().start;
        self.hold = 0.0;
        self.dwell = 0.0;
    }

    /// Frame times the movie stops at for DWELL seconds: the strikes and sightings.
    fn stops(&self) -> Vec<f64> {
        match self.scene {
            Scene::Lightning => lightning_events(self.beta()).map(|e| self.view().boost(e).t).to_vec(),
            _ => Vec::new(),
        }
    }

    fn diagram(&self) -> Diagram {
        let beta = self.beta();
        let view = self.view();
        match self.scene {
            Scene::Lightning => Diagram::around(view, &lightning_events(beta), 0.5 * STRIKE_X, LIGHTNING_DIAGRAM_TOP),
            Scene::Barn => {
                let (a, b) = door_events(beta, 0.0);
                let (c, d) = door_events(beta, BARN_LEN);
                let walls = [0.0, BARN_LEN].map(|x| [Ev { t: -6.0, x }, Ev { t: 6.0, x }]);
                let events = [a, b, c, d, walls[0][0], walls[0][1], walls[1][0], walls[1][1]];
                Diagram::around(view, &events, 4.0, DIAGRAM_TOP)
            }
            Scene::Clocks => {
                let origin = Ev { t: 0.0, x: 0.0 };
                let end = |v: f64| {
                    let t = view.time_on_line(origin, v, CLOCK_SPAN);
                    Ev { t, x: v * t }
                };
                Diagram::around(view, &[origin, end(0.0), end(beta)], 1.0, DIAGRAM_TOP)
            }
        }
    }

    // ---- Movie drawing --------------------------------------------------------------

    /// The x range of the lightning movie in the viewing frame: centre and world units per metre.
    /// It fits the strikes and the train's whole trip in the platform frame, and the train
    /// (at rest, 200 gamma m long) in the train frame.
    fn lightning_view(&self) -> (f64, f64) {
        let beta = self.beta();
        let (lo, hi) = if self.train_frame {
            let half = gamma(beta) * STRIKE_X;
            (-half, half)
        } else {
            (-STRIKE_X, beta * rear_meeting(beta).t + STRIKE_X)
        };
        let margin = 0.08 * (hi - lo);
        ((lo + hi) / 2.0, (MOVIE_W / (hi - lo + 2.0 * margin)).min(3.0))
    }

    fn draw_lightning(&self, labels: &mut Vec<Label>) {
        let beta = self.beta();
        let view = self.view();
        let tau = self.tau;
        let (centre, scale) = self.lightning_view();
        let wx = |x: f64| (MOVIE_CX + scale * (x - centre)) as f32;
        let (front_color, rear_color) = (RED, SKYBLUE);
        let dim = |color: Color, alpha: f32| Color::new(color.r, color.g, color.b, alpha);
        let span = self.timeline().end - self.timeline().start;

        // The platform, with a post every 25 m, and the rails. In the train frame they slide left,
        // contracted.
        let left = BOUNDS.x;
        let right = BOUNDS.x + BOUNDS.w;
        draw_rectangle(left, PLATFORM_Y - 10.0, right - left, 10.0, Color::new(0.25, 0.25, 0.28, 1.0));
        for k in -200..=200 {
            let x = wx(view.position(Ev { t: 0.0, x: k as f64 * 25.0 }, 0.0, tau));
            if x > left && x < right {
                draw_line(x, PLATFORM_Y - 10.0, x, PLATFORM_Y - 22.0, 2.0, Color::new(0.4, 0.4, 0.45, 1.0));
            }
        }
        draw_rectangle(left, RAILS_Y - 4.0, right - left, 4.0, Color::new(0.35, 0.35, 0.38, 1.0));
        // Named at the right end: in the train frame the platform observer drifts off to the left.
        let platform = if self.train_frame { format!("platform  <- {beta:.2}c") } else { "platform".to_string() };
        label(labels, vec2(right - 10.0, PLATFORM_Y + 14.0), platform, GRAY, 1.0);

        // The train: its middle passes x = 0 at t = 0 in S, and it is 200 gamma m long at rest.
        let u = view.velocity(beta);
        let middle = view.position(Ev { t: 0.0, x: 0.0 }, beta, tau);
        let half = STRIKE_X * gamma(beta) / gamma(u);
        let (rear_end, front_end) = (wx(middle - half), wx(middle + half));
        let (bottom, top) = (TRAIN_BOTTOM, TRAIN_BOTTOM + TRAIN_HEIGHT);
        draw_rectangle(rear_end, bottom, front_end - rear_end, top - bottom, Color::new(0.3, 0.17, 0.05, 1.0));
        draw_rectangle_lines(rear_end, bottom, front_end - rear_end, top - bottom, 3.0, ORANGE);
        // Windows and wheels every 20 m of train (contracted with it), and a nose at the front.
        let cars = 10;
        for k in 0..cars {
            let x = rear_end + (front_end - rear_end) * (k as f32 + 0.5) / cars as f32;
            let w = 0.5 * (front_end - rear_end) / cars as f32;
            draw_rectangle(x - w / 2.0, top - 16.0, w, 9.0, Color::new(0.9, 0.8, 0.5, 0.6));
            draw_circle(x, bottom - 2.0, 5.0, DARKGRAY);
        }
        draw_triangle(vec2(front_end, top), vec2(front_end, bottom), vec2(front_end + 18.0, bottom), ORANGE);
        if !self.train_frame {
            label(labels, vec2(front_end + 26.0, (bottom + top) / 2.0), format!("{:.2}c", beta), ORANGE, 0.0);
        }

        // Each strike: a bolt for a moment, a scorch mark left on the platform and on the train's
        // end, and its light spreading both ways at c from where it struck, in whichever frame.
        let bolt_time = 0.05 * span;
        for (strike, color, name, align) in
            [(front_strike(), front_color, "front strike", 0.0), (rear_strike(), rear_color, "rear strike", 1.0)]
        {
            let at = view.boost(strike);
            let since = tau - at.t;
            if since < 0.0 {
                continue;
            }
            let x = wx(at.x);
            if since < bolt_time {
                let zig = [0.0, 14.0, -10.0, 12.0, -6.0, 0.0];
                for k in 0..zig.len() - 1 {
                    let y = |k: usize| SKY_Y - (SKY_Y - top) * k as f32 / (zig.len() - 1) as f32;
                    draw_line(x + zig[k], y(k), x + zig[k + 1], y(k + 1), 4.0, WHITE);
                }
            }
            let site = wx(view.position(Ev { t: 0.0, x: strike.x }, 0.0, tau));
            draw_circle(site, PLATFORM_Y - 5.0, 7.0, color);
            let side = if strike.x > 0.0 { front_end } else { rear_end };
            draw_rectangle(side - 4.0, bottom, 8.0, top - bottom, color);
            label(labels, vec2(x, SKY_Y - 20.0), name, color, align);

            let r = (scale * since) as f32;
            let (y0, y1) = (PLATFORM_Y, top + 30.0);
            draw_rectangle(x - r, y0, 2.0 * r, y1 - y0, dim(color, 0.12));
            for edge in [x - r, x + r] {
                draw_line(edge, y0, edge, y1, 3.0, color);
            }
        }

        // The two observers, each with a lamp for each flash that has reached them.
        let seen = |e: Ev| tau >= view.boost(e).t;
        let on_train = vec2(wx(middle), bottom + 8.0);
        let train_saw = [seen(front_meeting(beta)), seen(rear_meeting(beta))];
        draw_observer(on_train, top + 18.0, top + 42.0, "train observer", train_saw, labels);
        let on_platform = vec2(wx(view.position(platform_meeting(), 0.0, tau)), PLATFORM_Y);
        let platform_saw = seen(platform_meeting());
        draw_observer(on_platform, PLATFORM_Y + 20.0, PLATFORM_Y + 46.0, "platform observer", [platform_saw; 2], labels);
    }

    /// The lightning scene's ledger, left of the diagram: for each observer and flash, when it
    /// struck + how long its light took to reach them = when they saw it, in the viewing frame's
    /// time. Each number shows up once it has happened.
    fn ledger(&self) -> Vec<(String, Color)> {
        let beta = self.beta();
        let view = self.view();
        let happened = |e: Ev| self.tau >= view.boost(e).t;
        let clocks = if self.train_frame { "train" } else { "platform" };
        let mut lines = vec![
            ("struck + light travel = seen".to_string(), LIGHTGRAY),
            (format!("(in ns, on {clocks} clocks)"), GRAY),
        ];
        let rows = ledger_rows(beta, self.train_frame);
        let observers = [
            ("train observer", [front_meeting(beta), rear_meeting(beta)]),
            ("platform observer", [platform_meeting(); 2]),
        ];
        let flashes = [("front", front_strike(), RED), ("rear", rear_strike(), SKYBLUE)];
        for (i, (observer, meetings)) in observers.into_iter().enumerate() {
            lines.push((observer.to_string(), WHITE));
            for (j, (flash, strike, color)) in flashes.into_iter().enumerate() {
                let (struck, travel, seen) = rows[i][j];
                let struck = match (happened(strike), struck) {
                    (false, _) => "?".to_string(),
                    (true, 0) => "0".to_string(),
                    (true, struck) => format!("{struck:+}"),
                };
                let (travel, seen) = if happened(meetings[j]) {
                    (travel.to_string(), seen.to_string())
                } else {
                    ("?".to_string(), "?".to_string())
                };
                lines.push((format!(" {flash:<6}{struck:>5} + {travel:>4} = {seen:>4}"), color));
            }
        }
        lines
    }

    fn draw_barn(&self, labels: &mut Vec<Label>) {
        let beta = self.beta();
        let view = self.view();
        let tau = self.tau;
        let reference = view.boost(BARN_CENTER).x;
        let wx = |x: f64| (MOVIE_CX + BARN_SCALE * (x - reference)) as f32;
        let (floor, roof) = (110.0f32, 210.0f32);

        let barn_middle = view.position(BARN_CENTER, 0.0, tau);
        let barn_half = 0.5 * BARN_LEN / gamma(view.velocity(0.0));
        let pole_middle = view.position(BARN_CENTER, beta, tau);
        let pole_half = 0.5 * POLE_LEN / gamma(view.velocity(beta));

        draw_line(wx(barn_middle - barn_half), floor, wx(barn_middle + barn_half), floor, 3.0, GRAY);
        draw_line(wx(barn_middle - barn_half), roof, wx(barn_middle + barn_half), roof, 3.0, GRAY);
        label(labels, vec2(wx(barn_middle), roof + 18.0), format!("barn {:.1} m", 2.0 * barn_half), GRAY, 0.5);
        label(labels, vec2(wx(pole_middle - pole_half) - 10.0, 0.5 * (floor + roof)), format!("pole {:.1} m", 2.0 * pole_half), ORANGE, 1.0);

        draw_rectangle(wx(pole_middle - pole_half), 0.5 * (floor + roof) - 7.0, (2.0 * pole_half * BARN_SCALE) as f32, 14.0, ORANGE);
        let nose = wx(pole_middle + pole_half);
        draw_triangle(vec2(nose, 0.5 * (floor + roof) + 12.0), vec2(nose, 0.5 * (floor + roof) - 12.0), vec2(nose + 16.0, 0.5 * (floor + roof)), ORANGE);

        // Doors (the barn's ends): shut ones are solid red, open ones leave a gap.
        for (x_door, edge) in [(0.0, barn_middle - barn_half), (BARN_LEN, barn_middle + barn_half)] {
            let x = wx(edge);
            if self.door_shut(x_door) {
                draw_line(x, floor, x, roof, 8.0, RED);
            } else {
                draw_line(x, floor, x, floor + 18.0, 4.0, GRAY);
                draw_line(x, roof, x, roof - 18.0, 4.0, GRAY);
            }
        }
    }

    /// Whether the door at `x` (in S) is shut at the movie's current frame time.
    fn door_shut(&self, x: f64) -> bool {
        let view = self.view();
        let (shut, open) = door_events(self.beta(), x);
        self.tau >= view.boost(shut).t && self.tau <= view.boost(open).t
    }

    /// Velocities of the platform clock and the train clock in the viewing frame.
    fn clock_velocities(&self) -> [f64; 2] {
        let view = self.view();
        [view.velocity(0.0), view.velocity(self.beta())]
    }

    /// Horizontal position of a clock moving at `u`, at frame time `tau`. Both start together
    /// at the left, or at the right when one of them drifts left, so they stay on screen.
    fn clock_x(&self, u: f64, tau: f64) -> f64 {
        let [u_platform, u_train] = self.clock_velocities();
        let start = MOVIE_CX - 150.0 - CLOCK_SCALE * CLOCK_SPAN * u_platform.min(u_train).min(0.0);
        start + CLOCK_SCALE * u * tau
    }

    fn draw_clocks(&self, labels: &mut Vec<Label>) {
        let tau = self.tau;
        let arm = (2.0 * CLOCK_L * CLOCK_SCALE / 2.0) as f32;
        let clocks = [
            (self.clock_velocities()[0], 165.0f32, SKYBLUE, "platform clock"),
            (self.clock_velocities()[1], 85.0, ORANGE, "train clock"),
        ];
        for (u, bottom, color, name) in clocks {
            let g = gamma(u);
            let x_now = self.clock_x(u, tau) as f32;
            let height = |tau: f64| bottom + arm * triangle(tau / g / CLOCK_L) as f32;

            // Mirrors.
            for y in [bottom, bottom + arm] {
                draw_line(x_now - 22.0, y, x_now + 22.0, y, 4.0, color);
            }
            // Marks where each tick happened: stacked for the clock at rest, spread out for the moving one.
            for k in 1..=clock_ticks(u, tau) {
                let when = k as f64 * 2.0 * CLOCK_L * g;
                draw_poly(self.clock_x(u, when) as f32, bottom - 9.0, 8, 3.5, 0.0, color);
            }
            // The photon's recent path, fading with age.
            let steps = 40;
            let trail = 2.0;
            for j in 0..steps {
                let (t0, t1) = (tau - trail * j as f64 / steps as f64, tau - trail * (j + 1) as f64 / steps as f64);
                if t1 < 0.0 {
                    break;
                }
                let alpha = 0.8 * (1.0 - j as f32 / steps as f32);
                draw_line(
                    self.clock_x(u, t0) as f32, height(t0),
                    self.clock_x(u, t1) as f32, height(t1),
                    2.0, Color::new(1.0, 1.0, 0.4, alpha),
                );
            }
            draw_poly(x_now, height(tau), 14, 6.0, 0.0, YELLOW);
            label(labels, vec2(x_now + 34.0, bottom + arm / 2.0), format!("{name}: {} ticks", clock_ticks(u, tau)), color, 0.0);
        }
    }

    /// What is happening in the movie right now, and what it means.
    fn caption(&self) -> String {
        let beta = self.beta();
        let view = self.view();
        let tau = self.tau;
        let has_happened = |e: Ev| tau >= view.boost(e).t;
        match self.scene {
            Scene::Lightning => {
                let struck = (has_happened(front_strike()), has_happened(rear_strike()));
                let train_saw = (has_happened(front_meeting(beta)), has_happened(rear_meeting(beta)));
                let platform_saw = has_happened(platform_meeting());
                // The train frame's numbers, as in its ledger.
                let [front, rear] = ledger_rows(beta, true)[0];
                let gap = rear.0 - front.0;
                let travel = front.1;
                let half_train = gamma(beta) * STRIKE_X;
                if !self.train_frame {
                    if train_saw.1 {
                        "The train observer also stands halfway between two scorch marks, the ones on the train, \
                         and saw the front flash first. But in their own frame they aren't moving at all. \
                         Press F to see what they conclude."
                    } else if platform_saw {
                        "The platform observer, standing still halfway between the scorch marks on the platform, \
                         sees both flashes at once. Same distance at the same speed c: so for them the strikes \
                         were simultaneous."
                    } else if train_saw.0 {
                        "The train observer meets the front flash first: they were moving toward it, so its \
                         light had less far to go."
                    } else if struck.0 {
                        "Both ends are struck at the same moment, scorching the train and the platform. The \
                         flashes spread at c, and the train carries its observer toward the front flash and \
                         away from the rear one."
                    } else {
                        "Platform frame. Lightning is about to strike both ends of the train at the same \
                         moment, just as the observer in the middle of the train passes the one on the \
                         platform. Watch which flash each of them sees first."
                    }
                    .to_string()
                } else if train_saw.1 {
                    "Both frames agree on what each observer saw: a flash reaching an eye is one event, the \
                     same in every frame. They disagree on when the strikes happened, because each frame has \
                     a different observer at rest. Neither is wrong: simultaneity depends on the frame."
                        .to_string()
                } else if platform_saw {
                    format!(
                        "The platform observer sees both flashes at once. They are moving toward the rear \
                         flash, so its light has a shorter trip, which exactly makes up for its {gap} ns late start."
                    )
                } else if train_saw.0 && struck.1 {
                    format!(
                        "The front flash reached the train observer first simply because it left first: each \
                         flash took {travel} ns to cross half the train. For the train observer the front was \
                         struck first."
                    )
                } else if train_saw.0 {
                    "The front flash already reaches the train observer, before the rear end has even been struck."
                        .to_string()
                } else if struck.1 {
                    format!(
                        "Then the rear is struck, {gap} ns later. Each flash must cross half the train, \
                         {half_train:.0} m, at c, so the one that left first will arrive first."
                    )
                } else if struck.0 {
                    format!(
                        "The FRONT is struck first. In the train frame the two strikes are {gap} ns apart: \
                         they are not simultaneous."
                    )
                } else {
                    "Train frame: the same events, but now the train is at rest and the platform slides left. \
                     Light still travels at c both ways in this frame (it does in every frame), so equal \
                     distances take equal times."
                        .to_string()
                }
            }
            Scene::Barn => {
                let pole_in_barn = POLE_LEN / gamma(beta);
                let barn_in_pole = BARN_LEN / gamma(beta);
                let (entrance, exit) = (self.door_shut(0.0), self.door_shut(BARN_LEN));
                let exit_done = has_happened(door_events(beta, BARN_LEN).1);
                let entrance_done = has_happened(door_events(beta, 0.0).1);
                if !self.train_frame {
                    if entrance && exit {
                        "Both doors are shut at the same moment, with the whole pole inside the barn.".to_string()
                    } else if entrance_done {
                        "The doors open again and the pole flies out unharmed. Press F to see it from the pole."
                            .to_string()
                    } else {
                        format!(
                            "Barn frame: the fast 20 m pole is contracted to {pole_in_barn:.1} m, short enough \
                             to fit in the 10 m barn."
                        )
                    }
                } else if exit && !entrance {
                    "The exit door shuts first, while the back of the pole is still outside, and opens before \
                     the front reaches it."
                        .to_string()
                } else if entrance && !exit {
                    "Only now does the entrance shut, behind the pole. The exit is already open again.".to_string()
                } else if exit_done && entrance_done {
                    "The pole never touched a door. \"Both shut at once\" is true in the barn frame only.".to_string()
                } else {
                    format!(
                        "Pole frame: the barn rushes left, contracted to {barn_in_pole:.1} m. The 20 m pole \
                         can't fit in it. Watch the doors."
                    )
                }
            }
            Scene::Clocks => {
                let [u_platform, u_train] = self.clock_velocities();
                let (moving, u) = if self.train_frame { ("platform", u_platform) } else { ("train", u_train) };
                format!(
                    "One tick: light goes up and back between the mirrors. The moving {moving} clock's light \
                     zigzags: {:.2}x slower.",
                    gamma(u)
                )
            }
        }
    }

    // ---- Diagram drawing ------------------------------------------------------------

    fn draw_diagram(&self, labels: &mut Vec<Label>) {
        let beta = self.beta();
        let view = self.view();
        let tau = self.tau;
        let diagram = self.diagram();
        let unit = match self.scene {
            Scene::Lightning => 100.0,
            Scene::Barn => 5.0,
            Scene::Clocks => 1.0,
        };
        let names = if self.scene == Scene::Barn { ("barn", "pole") } else { ("platform", "train") };
        diagram.draw_axes(beta, unit, names, self.scene != Scene::Lightning, labels);
        let at = |e: Ev| diagram.point(e);
        let dim = |color: Color| Color::new(color.r, color.g, color.b, 0.35);

        match self.scene {
            Scene::Lightning => {
                let (front, rear) = (front_strike(), rear_strike());
                let (met_front, met_rear) = (front_meeting(beta), rear_meeting(beta));
                let train = Frame::new(beta);
                // Both strikes lie on the platform's x axis (t = 0). The train's lines of
                // simultaneity through them are two different lines: the front strike comes first.
                for (strike, color) in [(front, RED), (rear, SKYBLUE)] {
                    let c = strike.t - beta * strike.x;
                    diagram.simultaneity(beta, c, 1.5, dim(color));
                    let text = format!("t' = {:+.0} ns", ns(train.boost(strike).t));
                    diagram.edge_label(strike, Ev { t: beta * FAR + c, x: FAR }, text, color, labels);
                }
                // The observers' worldlines: the train's middle (its ends dim) and the platform at
                // x = 0 (its scorch marks dim).
                for x in [-STRIKE_X, STRIKE_X] {
                    diagram.worldline(Ev { t: 0.0, x }, beta, -FAR, FAR, 1.0, Color::new(0.85, 0.5, 0.15, 0.25));
                    diagram.worldline(Ev { t: 0.0, x }, 0.0, -FAR, FAR, 1.0, Color::new(0.6, 0.6, 0.6, 0.25));
                }
                diagram.worldline(Ev { t: 0.0, x: 0.0 }, beta, -FAR, FAR, 2.0, ORANGE);
                diagram.worldline(Ev { t: 0.0, x: 0.0 }, 0.0, -FAR, FAR, 2.0, LIGHTGRAY);
                // Each flash travels at 45 degrees, past the first observer it meets, to the second.
                let met_platform = platform_meeting();
                for (strike, direction, met_train, color) in
                    [(front, -1.0, met_front, RED), (rear, 1.0, met_rear, SKYBLUE)]
                {
                    let last = met_train.t.max(met_platform.t);
                    let reached = view.time_on_line(strike, direction, tau).clamp(strike.t, last);
                    diagram.worldline(strike, direction, strike.t, reached, 3.0, color);
                    diagram.dot(strike, 6.0, color);
                    diagram.dot(met_train, 5.0, if tau >= view.boost(met_train).t { color } else { dim(color) });
                }
                let seen_both = tau >= view.boost(met_platform).t;
                diagram.dot(met_platform, 5.0, if seen_both { WHITE } else { dim(WHITE) });
                label(labels, at(front) + vec2(-8.0, -20.0), "front strike", RED, 1.0);
                // Above its dot, to stay clear of the "now" label while the movie stops at the
                // front flash's sighting.
                label(labels, at(rear) + vec2(-8.0, 20.0), "rear strike", SKYBLUE, 1.0);
                label(labels, at(met_front) + vec2(12.0, 0.0), "front seen on train", RED, 0.0);
                label(labels, at(met_rear) + vec2(12.0, 0.0), "rear seen on train", SKYBLUE, 0.0);
                label(labels, at(met_platform) + vec2(12.0, 0.0), "both seen on platform", WHITE, 0.0);
            }
            Scene::Barn => {
                let w = door_half_window(beta);
                let pole_in_s = POLE_LEN / gamma(beta);
                // Doors: thin lines, thick red while shut.
                for x in [0.0, BARN_LEN] {
                    let door = Ev { t: 0.0, x };
                    diagram.worldline(door, 0.0, -FAR, FAR, 2.0, GRAY);
                    diagram.worldline(door, 0.0, -w, w, 6.0, RED);
                    let (shut, open) = door_events(beta, x);
                    diagram.dot(shut, 5.0, RED);
                    diagram.dot(open, 5.0, MAROON);
                    // Lines of simultaneity of the pole through each shutting: they differ in S'.
                    diagram.simultaneity(beta, shut.t - beta * shut.x, 1.0, dim(ORANGE));
                }
                diagram.simultaneity(0.0, -w, 1.0, dim(WHITE));
                // The pole's two ends.
                for sign in [-1.0, 1.0] {
                    let end = Ev { t: 0.0, x: BARN_CENTER.x + sign * pole_in_s / 2.0 };
                    diagram.worldline(end, beta, -FAR, FAR, 3.0, ORANGE);
                }
            }
            Scene::Clocks => {
                let origin = Ev { t: 0.0, x: 0.0 };
                for (v, color) in [(0.0, SKYBLUE), (beta, ORANGE)] {
                    // Full worldline dim, travelled part bright, ticks as dots once they happen.
                    diagram.worldline(origin, v, 0.0, CLOCK_SPAN * 2.0, 1.5, dim(color));
                    let now = view.time_on_line(origin, v, tau).clamp(0.0, CLOCK_SPAN * 2.0);
                    diagram.worldline(origin, v, 0.0, now, 3.0, color);
                    let g = gamma(v);
                    for k in 1..=12 {
                        let t = k as f64 * 2.0 * CLOCK_L * g;
                        let tick = Ev { t, x: v * t };
                        diagram.dot(tick, 4.5, if t <= now { color } else { dim(color) });
                    }
                }
            }
        }

        // The movie's "now": all events with the viewing frame's time equal to tau.
        let c = view.time_on_line(Ev { t: 0.0, x: 0.0 }, 0.0, tau);
        diagram.simultaneity(view.beta, c, 3.0, LIME);
        diagram.edge_label(Ev { t: c, x: 0.0 }, Ev { t: -view.beta * FAR + c, x: -FAR }, "now", LIME, labels);
    }
}

impl Simulation for Simultaneity {
    fn step(&mut self, dt: f64) {
        let timeline = self.timeline();
        if self.hold > 0.0 {
            self.hold -= dt;
            if self.hold <= 0.0 {
                self.tau = timeline.start;
            }
            return;
        }
        if self.dwell > 0.0 {
            self.dwell -= dt;
            return;
        }
        let next = self.tau + dt * timeline.speed_at(self.tau);
        // Stop exactly at the first event this step would pass, so it counts as having happened.
        let passed = self.stops().into_iter().filter(|&t| t > self.tau && t <= next).reduce(f64::min);
        if let Some(stop) = passed {
            self.tau = stop;
            self.dwell = DWELL;
            return;
        }
        self.tau = next;
        if self.tau >= timeline.end {
            self.tau = timeline.end;
            self.hold = HOLD;
        }
    }

    fn is_over(&self) -> bool {
        false // the movie loops
    }

    fn world_bounds(&self) -> Rect {
        BOUNDS
    }

    fn draw(&self) {
        let mut labels = Vec::new();
        match self.scene {
            Scene::Lightning => self.draw_lightning(&mut labels),
            Scene::Barn => self.draw_barn(&mut labels),
            Scene::Clocks => self.draw_clocks(&mut labels),
        }
        self.draw_diagram(&mut labels);
        if self.scene == Scene::Lightning {
            for (i, (text, color)) in self.ledger().into_iter().enumerate() {
                label(&mut labels, vec2(BOUNDS.x + 10.0, LEDGER_TOP - 26.0 * i as f32), text, color, 0.0);
            }
        }

        // Text goes on top, in pixels: the world camera is flipped and would mirror it.
        draw_labels(BOUNDS, &labels);
        let keys = "1-3 scene   UP/DOWN speed   F switch frame";
        let width = measure_text(keys, None, label_size() as u16, 1.0).width;
        draw_text(keys, screen_width() - width - 20.0, 28.0, label_size(), GRAY);
    }

    fn handle_input(&mut self) {
        for (key, scene) in [
            (KeyCode::Key1, Scene::Lightning),
            (KeyCode::Key2, Scene::Barn),
            (KeyCode::Key3, Scene::Clocks),
        ] {
            if is_key_pressed(key) {
                self.switch_scene(scene);
            }
        }
        if is_key_pressed(KeyCode::F) {
            self.retime(|sim| sim.train_frame = !sim.train_frame);
        }
        let mut change = 0.0;
        if is_key_pressed(KeyCode::Up) {
            change += self.scene.beta_step();
        }
        if is_key_pressed(KeyCode::Down) {
            change -= self.scene.beta_step();
        }
        if change != 0.0 {
            let (lo, hi) = self.scene.beta_range();
            let beta = (self.beta() + change).clamp(lo, hi);
            self.retime(|sim| sim.betas[sim.scene.index()] = beta);
        }
    }

    fn hud(&self) -> Vec<String> {
        let beta = self.beta();
        let mut lines = vec![format!(
            "{}   v = {:.2}c  gamma {:.2}   {}",
            self.scene.name(),
            beta,
            gamma(beta),
            self.view_name()
        )];
        lines.extend(wrap(&self.caption()));
        lines
    }

    fn describe(&self) -> String {
        "Special relativity, c = 1. Lengths are in metres and times in metres of light travel (1 m = 3.34 ns).\n\
         Frame S is the platform (or barn); frame S' is the train (or pole), moving along +x at speed beta\n\
         relative to S. Events are stored in S and shown in the viewing frame through the Lorentz boost\n\
         t' = gamma (t - beta x), x' = gamma (x - beta t). The top of the screen is a movie of the scene, the\n\
         bottom a Minkowski (spacetime) diagram with light lines at 45 degrees, the S axes and the tilted S'\n\
         axes, and the viewing frame's 'now' line (horizontal in S, tilted in S').\n\
         Scene 1, Lightning on a train (Einstein's thought experiment): lightning hits both ends of a train\n\
         200 m long in S (200 gamma m at rest) at t = 0 in S, just as the observer in the middle of the train\n\
         passes the observer standing on the platform at x = 0. Each strike scorches the train's end and the\n\
         platform, so each observer is halfway between two scorch marks (the train's or the platform's).\n\
         The flashes spread at c in every frame. Seeing a flash is a single event (flash and observer at the\n\
         same place), so both frames agree on what each observer sees: the train observer sees the front\n\
         flash first, the platform observer sees both at once (at t = 100 m in S). They disagree on why. In\n\
         the platform frame the strikes are simultaneous; the platform observer is at rest with equal light\n\
         travel times, and the train observer meets the front flash first only because they move toward it.\n\
         In the train frame the train observer is at rest halfway between the train's ends, both flashes\n\
         travel gamma 100 m at c, so the front flash arrives first because the front strike really happened\n\
         first, by 2 gamma beta 100 m of light travel; the platform observer moves toward the rear flash, whose\n\
         shorter trip exactly makes up for its late start. Neither frame is wrong: simultaneity is relative.\n\
         A ledger left of the diagram adds it up for each observer and flash: struck + light travel = seen,\n\
         in ns on the viewing frame's clocks, each number appearing once it has happened. The same sighting\n\
         has different times in the two frames' ledgers: each frame finds the other's clocks running slow\n\
         (time dilation, as in scene 3). The movie stops for 2.5 s at each strike and sighting so the\n\
         caption can be read.\n\
         Scene 2, Barn and pole: a 20 m pole (at rest) goes through a 10 m barn with a door at each end,\n\
         at beta 0.88-0.99. In the barn frame the pole is contracted to 20/gamma m and fits inside, so both\n\
         doors can be shut at the same time. In the pole frame the barn is contracted instead and is much\n\
         shorter than the pole, and the doors shut at different times (the gap is gamma beta L_barn), so\n\
         there is no contradiction.\n\
         Scene 3, Light clocks: a photon bounces between two mirrors 1 m of light travel round trip. In\n\
         the viewing frame the moving clock's photon zigzags along a longer path, so it ticks gamma times\n\
         more slowly (time dilation); the tick counters show it.\n\
         Keys: 1, 2, 3 choose the scene, UP/DOWN change beta (steps of 0.05, or 0.01 in the barn scene),\n\
         F switches the viewing frame between platform/barn and train/pole. The movie loops with a short\n\
         pause at the end, and a change of beta or frame keeps the movie at the same progress.\n\
         Beta ranges: lightning 0.1-0.8 (default 0.6), barn 0.88-0.99 (default 0.9), clocks 0.1-0.95 (0.6)."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let beta = self.beta();
        let timeline = self.timeline();
        let view = self.view();
        let mut lines = vec![
            format!("scene = {}", self.scene.name()),
            format!("beta = {beta:.2}, gamma = {:.3}", gamma(beta)),
            format!("viewing frame = {}", self.view_name()),
            format!("movie time in the viewing frame = {:.1} m of light travel (from {:.1} to {:.1})", self.tau, timeline.start, timeline.end),
        ];
        // Event times in the viewing frame, in metres of light travel and nanoseconds.
        let mut event = |name: &str, e: Ev| {
            let t = view.boost(e).t;
            lines.push(format!("{name}: t = {t:.1} m = {:.1} ns", ns(t)));
        };
        match self.scene {
            Scene::Lightning => {
                event("front strike", front_strike());
                event("rear strike", rear_strike());
                event("train observer sees the front flash", front_meeting(beta));
                event("train observer sees the rear flash", rear_meeting(beta));
                event("platform observer sees both flashes", platform_meeting());
            }
            Scene::Barn => {
                let (exit_shut, exit_open) = door_events(beta, BARN_LEN);
                let (entrance_shut, entrance_open) = door_events(beta, 0.0);
                event("entrance door shuts", entrance_shut);
                event("exit door shuts", exit_shut);
                event("entrance door reopens", entrance_open);
                event("exit door reopens", exit_open);
                lines.push(format!("pole length in the barn frame = {:.2} m (barn is {BARN_LEN} m)", POLE_LEN / gamma(beta)));
            }
            Scene::Clocks => {
                let [platform, train] = self.clock_velocities();
                lines.push(format!("platform clock ticks = {}", clock_ticks(platform, self.tau)));
                lines.push(format!("train clock ticks = {}", clock_ticks(train, self.tau)));
            }
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boost_inverse_is_identity_and_interval_invariant() {
        let e = Ev { t: 3.0, x: -7.5 };
        let forward = Frame::new(0.8);
        let back = Frame::new(-0.8);
        let round = back.boost(forward.boost(e));
        assert!((round.t - e.t).abs() < 1e-12 && (round.x - e.x).abs() < 1e-12);
        let moved = forward.boost(e);
        let interval = |e: Ev| e.t * e.t - e.x * e.x;
        assert!((interval(moved) - interval(e)).abs() < 1e-12);
    }

    #[test]
    fn time_on_line_matches_boost() {
        let frame = Frame::new(0.7);
        let origin = Ev { t: 2.0, x: 5.0 };
        for v in [-1.0, -0.3, 0.0, 0.5, 1.0] {
            let tau = 4.2;
            let t = frame.time_on_line(origin, v, tau);
            let point = Ev { t, x: origin.x + v * (t - origin.t) };
            assert!((frame.boost(point).t - tau).abs() < 1e-9);
        }
    }

    #[test]
    fn front_flash_is_met_first_and_strikes_differ_in_train_frame() {
        let beta = 0.6;
        assert!(front_meeting(beta).t < rear_meeting(beta).t);
        // Met flashes travel at c: from the strike to the meeting point.
        let m = front_meeting(beta);
        assert!((m.t - (STRIKE_X - m.x)).abs() < 1e-12);
        // In the train frame the front strike comes first, by 2 gamma beta 100 m.
        let train = Frame::new(beta);
        let gap = train.boost(rear_strike()).t - train.boost(front_strike()).t;
        assert!((gap - 2.0 * train.gamma * beta * STRIKE_X).abs() < 1e-9);
        // And there the two flashes reach the middle of the train together.
        let (f, r) = (train.boost(front_meeting(beta)), train.boost(rear_meeting(beta)));
        assert!(f.x.abs() < 1e-9 && r.x.abs() < 1e-9);
        assert!(f.t < r.t);
    }

    #[test]
    fn platform_observer_sees_both_flashes_at_once() {
        let beta = 0.6;
        let met = platform_meeting();
        // On both flashes' light lines, and on the platform observer's worldline x = 0.
        assert!((met.x - (front_strike().x - met.t)).abs() < 1e-12);
        assert!((met.x - (rear_strike().x + met.t)).abs() < 1e-12);
        // In the train frame the rear flash's trip is shorter by exactly its late start.
        let train = Frame::new(beta);
        let trip = |strike: Ev| train.boost(met).t - train.boost(strike).t;
        let late = train.boost(rear_strike()).t - train.boost(front_strike()).t;
        assert!((trip(front_strike()) - trip(rear_strike()) - late).abs() < 1e-9);
    }

    #[test]
    fn ledger_adds_up_and_matches_the_events() {
        for k in 2..=16 {
            let beta = 0.05 * k as f64;
            for train_frame in [false, true] {
                let [train, platform] = ledger_rows(beta, train_frame);
                for (struck, travel, seen) in train.into_iter().chain(platform) {
                    assert_eq!(struck + travel, seen);
                }
                // Both frames: the train observer sees the front flash first, the platform
                // observer sees both at once.
                assert!(train[0].2 < train[1].2, "beta {beta}");
                assert_eq!(platform[0].2, platform[1].2, "beta {beta}");
                // The observer at rest has equal travel times: in each frame, the flash seen first
                // is the one that struck first.
                let at_rest = if train_frame { train } else { platform };
                assert_eq!(at_rest[0].1, at_rest[1].1, "beta {beta}");
                if train_frame {
                    assert!(train[0].0 < train[1].0);
                } else {
                    assert_eq!(train[0].0, train[1].0);
                }
            }
        }
        // beta 0.6 in the train frame: strikes 250 ns either side of 0, 417 ns to cross half the train.
        let [train, platform] = ledger_rows(0.6, true);
        assert_eq!(train, [(-250, 417, 167), (250, 417, 667)]);
        assert_eq!(platform, [(-250, 667, 417), (250, 167, 417)]);
    }

    #[test]
    fn lightning_movie_stops_at_every_event_and_only_then_changes_caption() {
        let mut sim = Simultaneity::new();
        for train_frame in [false, true] {
            for beta in [0.1, 0.5, 0.6, 0.8] {
                sim.train_frame = train_frame;
                sim.betas[Scene::Lightning.index()] = beta;
                sim.switch_scene(Scene::Lightning);
                let mut stops = sim.stops();
                stops.sort_by(f64::total_cmp);
                stops.dedup();
                let (mut changes, mut caption) = (0, sim.caption());
                while sim.hold == 0.0 {
                    sim.step(1.0 / 120.0);
                    if sim.caption() != caption {
                        assert_eq!(sim.dwell, DWELL, "caption changed between events, beta {beta}");
                        caption = sim.caption();
                        changes += 1;
                    }
                }
                assert_eq!(changes, stops.len(), "beta {beta}, train frame {train_frame}");
            }
        }
    }

    #[test]
    fn barn_doors_shut_together_in_barn_frame_but_not_in_pole_frame() {
        let beta = 0.9;
        let (exit_shut, _) = door_events(beta, BARN_LEN);
        let (entrance_shut, _) = door_events(beta, 0.0);
        assert_eq!(exit_shut.t, entrance_shut.t);
        let pole = Frame::new(beta);
        let gap = pole.boost(entrance_shut).t - pole.boost(exit_shut).t;
        assert!((gap - pole.gamma * beta * BARN_LEN).abs() < 1e-9);
        // gamma = 2: the pole is 10 m in the barn frame and the barn 5 m in the pole frame.
        let pole = Frame::new(0.75f64.sqrt());
        assert!((POLE_LEN / pole.gamma - BARN_LEN).abs() < 1e-9);
    }

    #[test]
    fn pole_is_inside_barn_while_doors_are_shut() {
        for beta in [0.88, 0.9, 0.95, 0.99] {
            let w = door_half_window(beta);
            let half = POLE_LEN / gamma(beta) / 2.0;
            for t in [-w, w] {
                let middle = BARN_CENTER.x + beta * t;
                assert!(middle - half > 0.0 && middle + half < BARN_LEN);
            }
        }
    }

    #[test]
    fn moving_light_clock_ticks_gamma_times_slower() {
        let beta = 0.6;
        let tau = 100.0;
        let rest = clock_ticks(0.0, tau) as f64;
        let moving = clock_ticks(beta, tau) as f64;
        assert!((rest / moving - gamma(beta)).abs() < 0.05);
        // A tick of the moving clock lasts 2 L gamma in S: the zigzag path is gamma times longer.
        let path = 2.0 * (CLOCK_L * CLOCK_L + (beta * CLOCK_L * gamma(beta)).powi(2)).sqrt();
        assert!((path - 2.0 * CLOCK_L * gamma(beta)).abs() < 1e-12);
    }

    #[test]
    fn timelines_are_ordered_for_every_scene_frame_and_beta() {
        let mut sim = Simultaneity::new();
        for scene in [Scene::Lightning, Scene::Barn, Scene::Clocks] {
            let (lo, hi) = scene.beta_range();
            for train_frame in [false, true] {
                for beta in [lo, 0.5 * (lo + hi), hi] {
                    sim.scene = scene;
                    sim.train_frame = train_frame;
                    sim.betas[scene.index()] = beta;
                    let timeline = sim.timeline();
                    assert!(timeline.start < timeline.end && timeline.rate > 0.0);
                }
            }
        }
    }
}
