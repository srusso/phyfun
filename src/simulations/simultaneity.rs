use macroquad::prelude::*;

use crate::simulation::Simulation;

use super::text::{draw_labels, label, label_size, Label};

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
/// diagram. The HUD (three lines) covers the top of the window, so the movie stays below
/// y = 250, and the diagram stays clear of the PAUSED text at the bottom.
const BOUNDS: Rect = Rect { x: -500.0, y: -450.0, w: 1400.0, h: 900.0 };
const MOVIE_CX: f64 = 200.0;
const MOVIE_W: f64 = 1250.0;
const DIAGRAM_CX: f64 = 200.0;
const DIAGRAM_CY: f64 = -185.0;
const DIAGRAM_W: f64 = 1300.0;
const DIAGRAM_H: f64 = 420.0;

/// Real seconds the movie waits at its end before looping.
const HOLD: f64 = 1.5;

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

/// Lightning hits the two ends of the train at t = 0 in S, when the train's middle passes x = 0.
/// The train is 200 m long in S (so 200 gamma m at rest).
const STRIKE_X: f64 = 100.0;

fn front_strike() -> Ev {
    Ev { t: 0.0, x: STRIKE_X }
}

fn rear_strike() -> Ev {
    Ev { t: 0.0, x: -STRIKE_X }
}

/// Where the observer in the middle of the train (x = beta t) meets the front flash
/// (x = 100 - t) and the rear flash (x = -100 + t), in S.
fn front_meeting(beta: f64) -> Ev {
    let t = STRIKE_X / (1.0 + beta);
    Ev { t, x: beta * t }
}

fn rear_meeting(beta: f64) -> Ev {
    let t = STRIKE_X / (1.0 - beta);
    Ev { t, x: beta * t }
}

/// Top of the platform in the movie; the train rides on it.
const GROUND_Y: f32 = 95.0;
const TRAIN_HEIGHT: f32 = 44.0;
/// Top of the movie, where the lightning comes from.
const SKY_Y: f32 = 245.0;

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
/// ranges (in view coordinates), centred under the movie.
struct Diagram {
    view: Frame,
    scale: f64,
    x_mid: f64,
    t_mid: f64,
    /// Size of the box in world units.
    w: f64,
    h: f64,
}

const FAR: f64 = 1.0e4;

impl Diagram {
    fn new(view: Frame, x_min: f64, x_max: f64, t_min: f64, t_max: f64) -> Self {
        let scale = (DIAGRAM_W / (x_max - x_min)).min(DIAGRAM_H / (t_max - t_min));
        Diagram {
            view,
            scale,
            x_mid: 0.5 * (x_min + x_max),
            t_mid: 0.5 * (t_min + t_max),
            w: scale * (x_max - x_min),
            h: scale * (t_max - t_min),
        }
    }

    /// A box around `events` (in S), seen from `view`, with `pad` added on every side.
    fn around(view: Frame, events: &[Ev], pad: f64) -> Self {
        let seen: Vec<Ev> = events.iter().map(|&e| view.boost(e)).collect();
        let min = |f: fn(&Ev) -> f64| seen.iter().map(f).fold(f64::MAX, f64::min);
        let max = |f: fn(&Ev) -> f64| seen.iter().map(f).fold(f64::MIN, f64::max);
        Diagram::new(view, min(|e| e.x) - pad, max(|e| e.x) + pad, min(|e| e.t) - pad, max(|e| e.t) + 0.5 * pad)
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
            (DIAGRAM_CY + self.scale * (e.t - self.t_mid)) as f32,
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

pub struct Simultaneity {
    scene: Scene,
    betas: [f64; 3],
    /// Viewing from S' (train/pole) instead of S (platform/barn).
    train_frame: bool,
    /// Frame time of the movie, in the viewing frame.
    tau: f64,
    /// Real seconds left of the pause at the end of a loop.
    hold: f64,
}

impl Simultaneity {
    pub fn new() -> Self {
        let mut sim = Simultaneity {
            scene: Scene::Lightning,
            betas: [Scene::Lightning, Scene::Barn, Scene::Clocks].map(Scene::default_beta),
            train_frame: false,
            tau: 0.0,
            hold: 0.0,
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
                let times = [front_strike(), rear_strike(), front_meeting(beta), rear_meeting(beta)]
                    .map(|e| view.boost(e).t);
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
    }

    fn switch_scene(&mut self, scene: Scene) {
        self.scene = scene;
        self.tau = self.timeline().start;
        self.hold = 0.0;
    }

    fn diagram(&self) -> Diagram {
        let beta = self.beta();
        let view = self.view();
        match self.scene {
            Scene::Lightning => {
                let events = [front_strike(), rear_strike(), front_meeting(beta), rear_meeting(beta)];
                Diagram::around(view, &events, 0.5 * STRIKE_X)
            }
            Scene::Barn => {
                let (a, b) = door_events(beta, 0.0);
                let (c, d) = door_events(beta, BARN_LEN);
                let walls = [0.0, BARN_LEN].map(|x| [Ev { t: -6.0, x }, Ev { t: 6.0, x }]);
                let events = [a, b, c, d, walls[0][0], walls[0][1], walls[1][0], walls[1][1]];
                Diagram::around(view, &events, 4.0)
            }
            Scene::Clocks => {
                let origin = Ev { t: 0.0, x: 0.0 };
                let end = |v: f64| {
                    let t = view.time_on_line(origin, v, CLOCK_SPAN);
                    Ev { t, x: v * t }
                };
                Diagram::around(view, &[origin, end(0.0), end(beta)], 1.0)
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

        // The platform, with a post every 25 m. In the train frame it slides left, contracted.
        let left = BOUNDS.x;
        let right = BOUNDS.x + BOUNDS.w;
        draw_rectangle(left, GROUND_Y - 10.0, right - left, 10.0, Color::new(0.25, 0.25, 0.28, 1.0));
        for k in -200..=200 {
            let x = wx(view.position(Ev { t: 0.0, x: k as f64 * 25.0 }, 0.0, tau));
            if x > left && x < right {
                draw_line(x, GROUND_Y - 10.0, x, GROUND_Y - 22.0, 2.0, Color::new(0.4, 0.4, 0.45, 1.0));
            }
        }
        label(labels, vec2(left + 10.0, GROUND_Y - 38.0), "platform", GRAY, 0.0);

        // The train: its middle passes x = 0 at t = 0 in S, and it is 200 gamma m long at rest.
        let u = view.velocity(beta);
        let middle = view.position(Ev { t: 0.0, x: 0.0 }, beta, tau);
        let half = STRIKE_X * gamma(beta) / gamma(u);
        let (rear_end, front_end) = (wx(middle - half), wx(middle + half));
        let (bottom, top) = (GROUND_Y + 8.0, GROUND_Y + 8.0 + TRAIN_HEIGHT);
        draw_rectangle(rear_end, bottom, front_end - rear_end, top - bottom, Color::new(0.3, 0.17, 0.05, 1.0));
        draw_rectangle_lines(rear_end, bottom, front_end - rear_end, top - bottom, 3.0, ORANGE);
        // Windows and wheels every 20 m of train (contracted with it), and a nose at the front.
        let cars = 10;
        for k in 0..cars {
            let x = rear_end + (front_end - rear_end) * (k as f32 + 0.5) / cars as f32;
            let w = 0.5 * (front_end - rear_end) / cars as f32;
            draw_rectangle(x - w / 2.0, top - 18.0, w, 10.0, Color::new(0.9, 0.8, 0.5, 0.6));
            draw_circle(x, bottom - 2.0, 5.0, DARKGRAY);
        }
        draw_triangle(vec2(front_end, top), vec2(front_end, bottom), vec2(front_end + 18.0, bottom), ORANGE);
        if !self.train_frame {
            label(labels, vec2(front_end + 26.0, (bottom + top) / 2.0), format!("{:.2}c", beta), ORANGE, 0.0);
        }

        // Each strike: a bolt for a moment, a scorch mark left on the platform and on the train's
        // end, and its light spreading both ways at c.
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
            draw_circle(site, GROUND_Y - 5.0, 7.0, color);
            let side = if strike.x > 0.0 { front_end } else { rear_end };
            draw_rectangle(side - 4.0, bottom, 8.0, top - bottom, color);
            label(labels, vec2(x, SKY_Y - 30.0), name, color, align);

            let r = (scale * since) as f32;
            let (y0, y1) = (bottom, top + 40.0);
            draw_rectangle(x - r, y0, 2.0 * r, y1 - y0, dim(color, 0.12));
            for edge in [x - r, x + r] {
                draw_line(edge, y0, edge, y1, 3.0, color);
            }
        }

        // The observer in the middle of the train, with a lamp for each flash that has reached them.
        let eye = vec2(wx(middle), bottom + 22.0);
        draw_circle(eye.x, eye.y + 6.0, 6.0, WHITE);
        draw_line(eye.x, eye.y, eye.x, eye.y - 14.0, 3.0, WHITE);
        for (meeting, side, color, name) in
            [(front_meeting(beta), 1.0f32, front_color, "front"), (rear_meeting(beta), -1.0, rear_color, "rear")]
        {
            let lamp = vec2(eye.x + side * 26.0, top + 24.0);
            if tau >= view.boost(meeting).t {
                draw_circle(lamp.x, lamp.y, 10.0, color);
                label(labels, lamp + vec2(side * 16.0, 0.0), format!("saw {name}"), color, if side > 0.0 { 0.0 } else { 1.0 });
            } else {
                draw_circle_lines(lamp.x, lamp.y, 10.0, 2.0, GRAY);
            }
        }
        label(labels, vec2(eye.x, top + 52.0), "observer", WHITE, 0.5);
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

    /// Two lines saying what is happening in the movie right now, and what it means.
    fn caption(&self) -> [String; 2] {
        let beta = self.beta();
        let view = self.view();
        let tau = self.tau;
        let has_happened = |e: Ev| tau >= view.boost(e).t;
        let lines = |a: &str, b: &str| [a.to_string(), b.to_string()];
        match self.scene {
            Scene::Lightning => {
                let struck = (has_happened(front_strike()), has_happened(rear_strike()));
                let seen = (has_happened(front_meeting(beta)), has_happened(rear_meeting(beta)));
                let gap = ns(2.0 * gamma(beta) * beta * STRIKE_X);
                if !self.train_frame {
                    match (struck.0, seen) {
                        (false, _) => lines(
                            "Lightning will hit both ends of the train at the same time.",
                            "Watch which flash the observer in the middle sees first.",
                        ),
                        (true, (false, _)) => lines(
                            "Both ends were hit at the same moment. The flashes race",
                            "toward the observer, who is moving toward the front one.",
                        ),
                        (true, (true, false)) => lines(
                            "The front flash reaches the observer first: the train",
                            "carried them toward it. The rear flash is still catching up.",
                        ),
                        (true, (true, true)) => lines(
                            "The observer saw the front flash first. Press F to see why,",
                            "for them, the front strike really did happen first.",
                        ),
                    }
                } else {
                    match (struck, seen) {
                        ((false, _), _) => lines(
                            "Train frame: the train is at rest, the platform slides left.",
                            "The same two lightning strikes are about to happen.",
                        ),
                        ((true, false), _) => [
                            "The FRONT is hit first! In the train frame the strikes".to_string(),
                            format!("are {gap:.0} ns apart: they are not simultaneous."),
                        ],
                        ((true, true), (false, _)) => lines(
                            "Then the rear is hit. Both flashes cross half the train",
                            "at the speed of light, so the one that left first wins.",
                        ),
                        (_, (true, false)) => lines(
                            "The front flash arrives first, simply because it left first.",
                            "The observer concludes: the front was hit before the rear.",
                        ),
                        (_, (true, true)) => lines(
                            "Both frames agree on what the observer saw. They disagree",
                            "on whether the two strikes happened at the same time.",
                        ),
                    }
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
                        lines("Both doors are shut at the same moment,", "with the whole pole inside the barn.")
                    } else if entrance_done {
                        lines("The doors open again and the pole flies out unharmed.", "Press F to see it from the pole.")
                    } else {
                        [
                            format!("Barn frame: the fast 20 m pole is contracted to {pole_in_barn:.1} m,"),
                            "short enough to fit in the 10 m barn.".to_string(),
                        ]
                    }
                } else if exit && !entrance {
                    lines("The exit door shuts first, while the back of the pole", "is still outside, and opens before the front reaches it.")
                } else if entrance && !exit {
                    lines("Only now does the entrance shut, behind the pole.", "The exit is already open again.")
                } else if exit_done && entrance_done {
                    lines("The pole never touched a door. \"Both shut at once\"", "is true in the barn frame only.")
                } else {
                    [
                        format!("Pole frame: the barn rushes left, contracted to {barn_in_pole:.1} m."),
                        "The 20 m pole can't fit in it. Watch the doors.".to_string(),
                    ]
                }
            }
            Scene::Clocks => {
                let [u_platform, u_train] = self.clock_velocities();
                let (moving, u) = if self.train_frame { ("platform", u_platform) } else { ("train", u_train) };
                [
                    "One tick: light goes up and back between the mirrors.".to_string(),
                    format!("The moving {moving} clock's light zigzags: {:.2}x slower.", gamma(u)),
                ]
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
                // The train's two ends and middle.
                for x in [-STRIKE_X, STRIKE_X] {
                    diagram.worldline(Ev { t: 0.0, x }, beta, -FAR, FAR, 1.0, Color::new(0.85, 0.5, 0.15, 0.25));
                }
                diagram.worldline(Ev { t: 0.0, x: 0.0 }, beta, -FAR, FAR, 2.0, ORANGE);
                // Each flash travels at 45 degrees until the observer meets it.
                for (strike, direction, meeting, color) in
                    [(front, -1.0, met_front, RED), (rear, 1.0, met_rear, SKYBLUE)]
                {
                    let reached = view.time_on_line(strike, direction, tau).clamp(strike.t, meeting.t);
                    diagram.worldline(strike, direction, strike.t, reached, 3.0, color);
                    diagram.dot(strike, 6.0, color);
                    diagram.dot(meeting, 5.0, if tau >= view.boost(meeting).t { color } else { dim(color) });
                }
                label(labels, at(front) + vec2(-8.0, -20.0), "front strike", RED, 1.0);
                label(labels, at(rear) + vec2(-8.0, -20.0), "rear strike", SKYBLUE, 1.0);
                label(labels, at(met_front) + vec2(12.0, 0.0), "sees front flash", RED, 0.0);
                label(labels, at(met_rear) + vec2(12.0, 0.0), "sees rear flash", SKYBLUE, 0.0);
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
        self.tau += dt * timeline.speed_at(self.tau);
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
        lines.extend(self.caption());
        lines
    }

    fn describe(&self) -> String {
        "Special relativity, c = 1. Lengths are in metres and times in metres of light travel (1 m = 3.34 ns).\n\
         Frame S is the platform (or barn); frame S' is the train (or pole), moving along +x at speed beta\n\
         relative to S. Events are stored in S and shown in the viewing frame through the Lorentz boost\n\
         t' = gamma (t - beta x), x' = gamma (x - beta t). The top of the screen is a movie of the scene, the\n\
         bottom a Minkowski (spacetime) diagram with light lines at 45 degrees, the S axes and the tilted S'\n\
         axes, and the viewing frame's 'now' line (horizontal in S, tilted in S').\n\
         Scene 1, Lightning on a train: lightning hits both ends of a 200 m train (in S) at t = 0 in S. The\n\
         flashes spread at c. The observer in the middle of the train meets the front flash first, because\n\
         the train is moving toward it. On the platform the strikes are simultaneous; in the train frame the\n\
         front strike happens first, by 2 gamma beta 100 m of light travel, and the observer, who is at\n\
         rest there and in the middle, sees the front flash first because it really was earlier.\n\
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
                event("front flash reaches the middle of the train", front_meeting(beta));
                event("rear flash reaches the middle of the train", rear_meeting(beta));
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
