use macroquad::prelude::*;

use crate::simulation::Simulation;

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

/// Screen layout, in world units (y up). The top half is the "movie", the bottom half the
/// Minkowski diagram. The HUD covers the top-left corner, so scenes stay below y = 170.
const BOUNDS: Rect = Rect { x: -500.0, y: -450.0, w: 1400.0, h: 900.0 };
const MOVIE_CX: f64 = 200.0;
const DIAGRAM_CX: f64 = 200.0;
const DIAGRAM_CY: f64 = -240.0;
const DIAGRAM_W: f64 = 1300.0;
const DIAGRAM_H: f64 = 380.0;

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

const GROUND_Y: f32 = 55.0;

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

/// The bottom half of the screen: x horizontal, t vertical, same scale on both so light is at 45 degrees.
struct Diagram {
    scale: f64,
    x_mid: f64,
    t_mid: f64,
}

const FAR: f64 = 1.0e4;

impl Diagram {
    /// A view that contains the given ranges.
    fn new(x_min: f64, x_max: f64, t_min: f64, t_max: f64) -> Self {
        Diagram {
            scale: (DIAGRAM_W / (x_max - x_min)).min(DIAGRAM_H / (t_max - t_min)),
            x_mid: 0.5 * (x_min + x_max),
            t_mid: 0.5 * (t_min + t_max),
        }
    }

    fn half_x(&self) -> f64 {
        DIAGRAM_W / self.scale / 2.0
    }

    fn half_t(&self) -> f64 {
        DIAGRAM_H / self.scale / 2.0
    }

    fn point(&self, e: Ev) -> Vec2 {
        vec2(
            (DIAGRAM_CX + self.scale * (e.x - self.x_mid)) as f32,
            (DIAGRAM_CY + self.scale * (e.t - self.t_mid)) as f32,
        )
    }

    /// Clips the segment `a`-`b` to the visible region (Liang-Barsky).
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

    fn segment(&self, a: Ev, b: Ev, width: f32, color: Color) {
        if let Some((a, b)) = self.clip(a, b) {
            let (a, b) = (self.point(a), self.point(b));
            draw_line(a.x, a.y, b.x, b.y, width, color);
        }
    }

    /// The worldline x = e.x + v (t - e.t) between S times `from` and `to`.
    fn worldline(&self, e: Ev, v: f64, from: f64, to: f64, width: f32, color: Color) {
        let at = |t: f64| Ev { t, x: e.x + v * (t - e.t) };
        self.segment(at(from), at(to), width, color);
    }

    /// The whole line t = beta x + c: a line of simultaneity of the frame moving at beta.
    fn simultaneity(&self, beta: f64, c: f64, width: f32, color: Color) {
        let at = |x: f64| Ev { t: beta * x + c, x };
        self.segment(at(-FAR), at(FAR), width, color);
    }

    fn dot(&self, e: Ev, radius: f32, color: Color) {
        let inside = (e.x - self.x_mid).abs() <= self.half_x() && (e.t - self.t_mid).abs() <= self.half_t();
        if inside {
            let p = self.point(e);
            draw_poly(p.x, p.y, 20, radius, 0.0, color);
        }
    }

    /// Frame, S axes, light lines, the tilted S' axes and their calibration ticks
    /// (on the hyperbolas t^2 - x^2 = (k unit)^2), all in S coordinates.
    fn draw_axes(&self, beta: f64, unit: f64) {
        let frame = Frame::new(beta);
        let (x0, x1) = (self.x_mid - self.half_x(), self.x_mid + self.half_x());
        let (y0, y1) = (self.t_mid - self.half_t(), self.t_mid + self.half_t());
        let corner = |x: f64, t: f64| self.point(Ev { t, x });
        let (a, b) = (corner(x0, y0), corner(x1, y1));
        draw_rectangle(a.x, a.y, b.x - a.x, b.y - a.y, Color::new(0.04, 0.04, 0.06, 1.0));
        draw_rectangle_lines(a.x, a.y, b.x - a.x, b.y - a.y, 2.0, DARKGRAY);

        let origin = Ev { t: 0.0, x: 0.0 };
        let light = Color::new(0.45, 0.45, 0.1, 1.0);
        self.worldline(origin, 1.0, -FAR, FAR, 1.0, light);
        self.worldline(origin, -1.0, -FAR, FAR, 1.0, light);
        // S axes (grey) and S' axes (orange).
        let grey = Color::new(0.5, 0.5, 0.5, 1.0);
        self.worldline(origin, 0.0, -FAR, FAR, 1.5, grey);
        self.simultaneity(0.0, 0.0, 1.5, grey);
        let orange = Color::new(0.8, 0.45, 0.1, 1.0);
        self.worldline(origin, beta, -FAR, FAR, 1.5, orange);
        self.simultaneity(beta, 0.0, 1.5, orange);
        for k in 1..=60 {
            let s = k as f64 * unit;
            for sign in [1.0, -1.0] {
                let s = sign * s;
                self.dot(Ev { t: 0.0, x: s }, 2.5, grey);
                self.dot(Ev { t: s, x: 0.0 }, 2.5, grey);
                self.dot(Ev { t: frame.gamma * s, x: frame.gamma * beta * s }, 3.5, orange);
                self.dot(Ev { t: frame.gamma * beta * s, x: frame.gamma * s }, 3.5, orange);
            }
        }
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
                Timeline { start: lo - pad, end: hi + pad, rate: (hi - lo + 2.0 * pad) / 10.0, slow: None }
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
        match self.scene {
            Scene::Lightning => {
                let t_rear = rear_meeting(beta).t;
                Diagram::new(-150.0, 150.0f64.max(1.15 * beta * t_rear), -0.15 * t_rear, 1.1 * t_rear)
            }
            Scene::Barn => Diagram::new(-6.0, 16.0, -10.0, 10.0),
            Scene::Clocks => Diagram::new(-1.5, 1.5f64.max(1.1 * beta * CLOCK_SPAN), -0.5, CLOCK_SPAN + 0.5),
        }
    }

    // ---- Movie drawing --------------------------------------------------------------

    fn draw_lightning(&self) {
        let beta = self.beta();
        let view = self.view();
        let tau = self.tau;
        let wx = |x: f64| (MOVIE_CX + x) as f32;
        let (front_color, rear_color) = (RED, SKYBLUE);

        // Ground with tick marks every 50 m of platform; they move in the train frame.
        draw_line(wx(-700.0), GROUND_Y, wx(700.0), GROUND_Y, 3.0, GRAY);
        for k in -40..=40 {
            let x = k as f64 * 50.0 / view.gamma - view.beta * tau;
            draw_line(wx(x), GROUND_Y - 6.0, wx(x), GROUND_Y, 2.0, GRAY);
        }

        // Light from each strike: a lit region growing at the speed of light.
        for (strike, color) in [(front_strike(), front_color), (rear_strike(), rear_color)] {
            let at = view.boost(strike);
            if tau >= at.t {
                let r = tau - at.t;
                draw_rectangle(wx(at.x - r), GROUND_Y, (2.0 * r) as f32, 70.0, Color::new(color.r, color.g, color.b, 0.15));
                for side in [-1.0, 1.0] {
                    let x = wx(at.x + side * r);
                    draw_line(x, GROUND_Y, x, GROUND_Y + 70.0, 2.0, color);
                }
                draw_poly(wx(at.x), GROUND_Y + 8.0, 12, 9.0, 0.0, color);
            }
            // The strike site on the ground, marked even before it is hit.
            let site = view.position(Ev { t: 0.0, x: strike.x }, 0.0, tau);
            draw_line(wx(site), GROUND_Y, wx(site), GROUND_Y + 14.0, 3.0, color);
        }

        // The train: its middle passes x = 0 at t = 0 in S, and it is 200 gamma m long at rest.
        let u = view.velocity(beta);
        let middle = view.position(Ev { t: 0.0, x: 0.0 }, beta, tau);
        let half = STRIKE_X * gamma(beta) / gamma(u);
        let (top, bottom) = (GROUND_Y + 50.0, GROUND_Y + 6.0);
        draw_rectangle_lines(wx(middle - half), bottom, (2.0 * half) as f32, top - bottom, 3.0, ORANGE);
        // Arrow at the front: the train moves toward +x.
        let nose = wx(middle + half);
        draw_triangle(vec2(nose, top), vec2(nose, bottom), vec2(nose + 14.0, 0.5 * (top + bottom)), ORANGE);

        // The observer in the middle, with a lamp for each flash that has reached them.
        let eye = vec2(wx(middle), GROUND_Y + 22.0);
        draw_poly(eye.x, eye.y, 16, 6.0, 0.0, WHITE);
        for (meeting, side, color) in [(front_meeting(beta), 1.0f32, front_color), (rear_meeting(beta), -1.0, rear_color)] {
            let seen = tau >= view.boost(meeting).t;
            let lamp = vec2(eye.x + side * 12.0 - 5.0, GROUND_Y + 34.0);
            if seen {
                draw_rectangle(lamp.x, lamp.y, 10.0, 10.0, color);
            } else {
                draw_rectangle_lines(lamp.x, lamp.y, 10.0, 10.0, 2.0, DARKGRAY);
            }
        }
    }

    fn draw_barn(&self) {
        let beta = self.beta();
        let view = self.view();
        let tau = self.tau;
        let reference = view.boost(BARN_CENTER).x;
        let wx = |x: f64| (MOVIE_CX + BARN_SCALE * (x - reference)) as f32;
        let (floor, roof) = (45.0f32, 135.0f32);

        let barn_middle = view.position(BARN_CENTER, 0.0, tau);
        let barn_half = 0.5 * BARN_LEN / gamma(view.velocity(0.0));
        let pole_middle = view.position(BARN_CENTER, beta, tau);
        let pole_half = 0.5 * POLE_LEN / gamma(view.velocity(beta));

        draw_line(wx(barn_middle - barn_half), floor, wx(barn_middle + barn_half), floor, 3.0, GRAY);
        draw_line(wx(barn_middle - barn_half), roof, wx(barn_middle + barn_half), roof, 3.0, GRAY);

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

    fn draw_clocks(&self) {
        let tau = self.tau;
        let arm = (2.0 * CLOCK_L * CLOCK_SCALE / 2.0) as f32;
        let clocks = [(self.clock_velocities()[0], 100.0f32, SKYBLUE), (self.clock_velocities()[1], 20.0, ORANGE)];
        for (u, bottom, color) in clocks {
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
        }
    }

    // ---- Diagram drawing ------------------------------------------------------------

    fn draw_diagram(&self) {
        let beta = self.beta();
        let view = self.view();
        let tau = self.tau;
        let diagram = self.diagram();
        let unit = match self.scene {
            Scene::Lightning => 100.0,
            Scene::Barn => 5.0,
            Scene::Clocks => 1.0,
        };
        diagram.draw_axes(beta, unit);
        let dim = |color: Color| Color::new(color.r, color.g, color.b, 0.35);

        match self.scene {
            Scene::Lightning => {
                let (front, rear) = (front_strike(), rear_strike());
                let (met_front, met_rear) = (front_meeting(beta), rear_meeting(beta));
                // Simultaneity lines through the strikes: horizontal in S, tilted in S'.
                diagram.simultaneity(0.0, 0.0, 1.0, dim(WHITE));
                for strike in [front, rear] {
                    diagram.simultaneity(beta, strike.t - beta * strike.x, 1.0, dim(ORANGE));
                }
                // The train's two ends and middle.
                for x in [-STRIKE_X, STRIKE_X] {
                    diagram.worldline(Ev { t: 0.0, x }, beta, -FAR, FAR, 1.0, dim(ORANGE));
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
        match self.scene {
            Scene::Lightning => self.draw_lightning(),
            Scene::Barn => self.draw_barn(),
            Scene::Clocks => self.draw_clocks(),
        }
        self.draw_diagram();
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
        let train = Frame::new(beta);
        let mut lines = vec![
            format!("{}   beta {:.2}  gamma {:.2}", self.scene.name(), beta, train.gamma),
            format!("view: {}   t = {:.0} ns", self.view_name(), ns(self.tau)),
        ];
        match self.scene {
            Scene::Lightning => {
                for (name, strike) in [("front", front_strike()), ("rear", rear_strike())] {
                    lines.push(format!(
                        "{name} strike: t {:.0} ns, t' {:+.0} ns",
                        ns(strike.t),
                        ns(train.boost(strike).t)
                    ));
                }
                lines.push(format!(
                    "observer meets front flash at {:.0} ns,",
                    ns(front_meeting(beta).t)
                ));
                lines.push(format!("rear flash at {:.0} ns (platform time)", ns(rear_meeting(beta).t)));
            }
            Scene::Barn => {
                let (exit_shut, _) = door_events(beta, BARN_LEN);
                let (entrance_shut, _) = door_events(beta, 0.0);
                lines.push(format!(
                    "pole 20 m, in barn frame {:.1} m (barn 10 m)",
                    POLE_LEN / train.gamma
                ));
                lines.push(format!("barn 10 m, in pole frame {:.1} m", BARN_LEN / train.gamma));
                let state = |x: f64| if self.door_shut(x) { "SHUT" } else { "open" };
                lines.push(format!(
                    "doors: entrance {}, exit {}",
                    state(0.0),
                    state(BARN_LEN)
                ));
                lines.push(format!(
                    "pole frame: exit shuts {:.0} ns before entrance",
                    ns(train.boost(entrance_shut).t - train.boost(exit_shut).t)
                ));
            }
            Scene::Clocks => {
                let [u_platform, u_train] = self.clock_velocities();
                lines.push(format!(
                    "blue clock (platform): {} ticks",
                    clock_ticks(u_platform, self.tau)
                ));
                lines.push(format!(
                    "orange clock (train): {} ticks",
                    clock_ticks(u_train, self.tau)
                ));
                let moving = if self.train_frame { "blue" } else { "orange" };
                lines.push(format!(
                    "{moving} clock moves: its ticks take {:.2}x longer",
                    gamma(if self.train_frame { u_platform } else { u_train })
                ));
            }
        }
        lines.push("1-3 scene  UP/DOWN beta  F frame".to_string());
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
