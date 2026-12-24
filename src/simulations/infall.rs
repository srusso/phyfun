use std::f64::consts::PI;

use macroquad::prelude::*;

use crate::simulation::Simulation;

use super::text::{label_size, wrap};

// Units: geometric, G = c = 1 and the black hole's mass M = 1 (as in `blackhole`). Lengths are in
// GM/c^2, times in GM/c^3. The horizon is at r = 2 and the physics is the same for every mass; the
// mass only sets what an M is in kilometres and seconds (see `Scene`).
//
// A probe is dropped from rest at r0 on a radial geodesic of the Schwarzschild metric
// (f = 1 - 2/r). With E = sqrt(1 - 2/r0) the conserved energy per unit mass:
//   dr/dtau = -s,  s = sqrt(2/r - 2/r0),  dt/dtau = E / f,  and f = E^2 - s^2.
// The fall is a cycloid, r = r0/2 (1 + cos eta), tau = a (eta + sin eta), a = sqrt(r0^3/8), which
// reaches r = 0 at eta = pi after a finite proper time pi a.
//
// Light sent outwards from the probe reaches a far observer after the delay r*(r_obs) - r*(r), with
// the tortoise coordinate r* = r + 2 ln(r/2 - 1). The observer's clock T below is the time at which
// light arrives, counted from the arrival of the light emitted at tau = 0:
//   T = t + r*(r0) - r*(r).
// It uses the ingoing Eddington-Finkelstein time v = t + r*, which is smooth through the horizon:
//   dv/dtau = (E - s) / f = 1 / (E + s),   so   T = v(tau) - v(0) + 2 r*(r0) - 2 r*(r).
// Differentiating gives the redshift of the received light, dT/dtau = (E + s) / f = 1 / (E - s) = 1 + z.
// It diverges at the horizon (s = E) as 1 + z ~ exp(T / 4M): the image fades exponentially.

/// Sun's GM (km^3/s^2) and the speed of light (km/s), as in `blackhole`.
const GM_SUN: f64 = 132_712_440_041.939_38;
const C: f64 = 299_792.458;

/// Where the probe is dropped from rest (M).
const DROP_RADIUS: f64 = 10.0;
/// The probe sends a light pulse every time this much proper time has passed (M).
const PULSE_INTERVAL: f64 = 1.0;
/// Playback speed in M per second of real time, and its limits.
const START_SPEED: f64 = 4.0;
const MIN_SPEED: f64 = 0.25;
const MAX_SPEED: f64 = 32.0;
/// The animation restarts by itself this many real seconds after reaching its end.
const HOLD: f64 = 3.0;
/// The animation stops for this many real seconds when the probe crosses the horizon, so the caption
/// can be read.
const DWELL: f64 = 4.0;
/// Both clocks run up to this time (M). The probe is gone by 35 M; by now the observer's image of it
/// is frozen just above the horizon.
const CLOCK_END: f64 = 80.0;
/// Lower limit of the search for the observer's clock, in eta radians from the horizon.
const MIN_X: f64 = 1e-200;

/// The radial fall from rest, as closed forms in `x = eta_h - eta`, the cycloid angle measured
/// back from the horizon crossing. `x` is positive outside the horizon, so quantities that blow up
/// at the horizon stay accurate as `x` goes to 0.
struct Fall {
    r0: f64,
    /// Energy per unit mass.
    e: f64,
    /// Cycloid scale: tau = a (eta + sin eta).
    a: f64,
    /// Cycloid angle at the horizon.
    eta_h: f64,
}

impl Fall {
    fn new(r0: f64) -> Self {
        Fall {
            r0,
            e: (1.0 - 2.0 / r0).sqrt(),
            a: (r0 * r0 * r0 / 8.0).sqrt(),
            // r = 2 at cos(eta) = 4 / r0 - 1
            eta_h: (4.0 / r0 - 1.0).acos(),
        }
    }

    fn eta(&self, x: f64) -> f64 {
        (self.eta_h - x).clamp(0.0, PI)
    }

    fn r(&self, x: f64) -> f64 {
        self.r0 / 2.0 * (1.0 + self.eta(x).cos())
    }

    /// r - 2, computed without cancellation near the horizon (cos A - cos B = -2 sin sin).
    fn gap(&self, x: f64) -> f64 {
        self.r0 * ((2.0 * self.eta_h - x) / 2.0).sin() * (x / 2.0).sin()
    }

    /// s = -dr/dtau.
    fn s(&self, x: f64) -> f64 {
        (2.0 / self.r0).sqrt() * (self.eta(x) / 2.0).tan()
    }

    fn proper_time(&self, x: f64) -> f64 {
        let eta = self.eta(x);
        self.a * (eta + eta.sin())
    }

    /// Speed measured by a static observer at the probe's radius: s / E (reaches 1 at the horizon).
    fn local_speed(&self, x: f64) -> f64 {
        self.s(x) / self.e
    }

    /// 1 + z of the light reaching the far observer: 1 / (E - s) = (E + s) r / (r - 2).
    fn redshift(&self, x: f64) -> f64 {
        (self.e + self.s(x)) * self.r(x) / self.gap(x)
    }

    /// Tortoise coordinate r* = r + 2 ln(r/2 - 1).
    fn tortoise(&self, x: f64) -> f64 {
        self.r(x) + 2.0 * (self.gap(x) / 2.0).ln()
    }

    /// Integral of dtau / (E + s) from the start to cycloid angle `eta` (Simpson's rule), which is
    /// the increase of the Eddington-Finkelstein time v. The integrand is smooth up to the horizon.
    fn v_gain(&self, eta: f64) -> f64 {
        const N: usize = 200;
        let k = (2.0 / self.r0).sqrt();
        let integrand = |eta: f64| {
            let (sin, cos) = (eta / 2.0).sin_cos();
            // dtau/deta = 2 a cos^2(eta/2), s = k tan(eta/2)
            2.0 * self.a * cos * cos * cos / (self.e * cos + k * sin)
        };
        let h = eta / N as f64;
        let mut sum = integrand(0.0) + integrand(eta);
        for i in 1..N {
            sum += integrand(h * i as f64) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        sum * h / 3.0
    }

    /// The observer's clock T when the light sent at this point arrives (x > 0).
    fn observer_time(&self, x: f64) -> f64 {
        let start = self.r0 + 2.0 * (self.r0 / 2.0 - 1.0).ln();
        self.v_gain(self.eta(x)) + 2.0 * start - 2.0 * self.tortoise(x)
    }

    /// The point where proper time is `tau`; negative `x` once the probe is inside the horizon.
    fn x_of_proper_time(&self, tau: f64) -> f64 {
        // tau is increasing in eta
        let (mut low, mut high) = (0.0, PI);
        for _ in 0..80 {
            let mid = (low + high) / 2.0;
            if self.a * (mid + f64::sin(mid)) < tau {
                low = mid;
            } else {
                high = mid;
            }
        }
        self.eta_h - (low + high) / 2.0
    }

    /// The point whose light arrives at observer time `t_obs`. Bisection in ln x, since x shrinks
    /// exponentially with the observer's clock (about exp(-T/4)).
    fn x_of_observer_time(&self, t_obs: f64) -> f64 {
        if t_obs <= 0.0 {
            return self.eta_h;
        }
        let (mut low, mut high) = (MIN_X.ln(), self.eta_h.ln());
        for _ in 0..90 {
            let mid = (low + high) / 2.0;
            // observer_time grows as x shrinks
            if self.observer_time(mid.exp()) > t_obs {
                low = mid;
            } else {
                high = mid;
            }
        }
        ((low + high) / 2.0).exp()
    }

    fn horizon_proper_time(&self) -> f64 {
        self.proper_time(0.0)
    }

    fn singularity_proper_time(&self) -> f64 {
        PI * self.a
    }
}

/// Which black hole the numbers refer to.
struct Scene {
    name: &'static str,
    solar_masses: f64,
}

const SCENES: [Scene; 2] = [
    Scene { name: "stellar black hole, 10 Msun", solar_masses: 10.0 },
    // Mass from GRAVITY Collaboration, A&A 2022 (arXiv:2112.07478), as in `blackhole`.
    Scene { name: "Sgr A*, 4.297e6 Msun", solar_masses: 4.297e6 },
];

impl Scene {
    /// Seconds in one M = GM/c^3.
    fn seconds_per_m(&self) -> f64 {
        GM_SUN / (C * C * C) * self.solar_masses
    }

    /// Kilometres in one M = GM/c^2.
    fn km_per_m(&self) -> f64 {
        GM_SUN / (C * C) * self.solar_masses
    }

    /// A duration in M as real time.
    fn time_text(&self, m: f64) -> String {
        let seconds = m * self.seconds_per_m();
        if seconds < 1e-3 {
            format!("{:.0} us", seconds * 1e6)
        } else if seconds < 1.0 {
            format!("{:.1} ms", seconds * 1e3)
        } else if seconds < 120.0 {
            format!("{seconds:.1} s")
        } else if seconds < 7200.0 {
            format!("{:.1} min", seconds / 60.0)
        } else {
            format!("{:.1} h", seconds / 3600.0)
        }
    }
}

pub struct Infall {
    fall: Fall,
    scene: usize,
    /// The time (M) on both clocks: the probe's own, and the far observer's, which starts when the
    /// light from the drop arrives. Each panel shows its own side at this reading, so the observer's
    /// view lags behind the probe.
    clock: f64,
    speed: f64,
    /// Real seconds left of the stop at the horizon crossing.
    dwell: f64,
    /// Real seconds spent at the end of the animation.
    hold: f64,
}

impl Infall {
    pub fn new() -> Self {
        Infall { fall: Fall::new(DROP_RADIUS), scene: 0, clock: 0.0, speed: START_SPEED, dwell: 0.0, hold: 0.0 }
    }

    fn restart(&mut self) {
        self.clock = 0.0;
        self.dwell = 0.0;
        self.hold = 0.0;
    }

    fn scene(&self) -> &Scene {
        &SCENES[self.scene]
    }

    /// The probe's own time, which ends at the singularity.
    fn probe_time(&self) -> f64 {
        self.clock.min(self.fall.singularity_proper_time())
    }

    fn crossed_horizon(&self) -> bool {
        self.clock >= self.fall.horizon_proper_time()
    }

    fn destroyed(&self) -> bool {
        self.clock >= self.fall.singularity_proper_time()
    }

    /// The point of the fall the observer sees now: always outside the horizon.
    fn image_x(&self) -> f64 {
        self.fall.x_of_observer_time(self.clock)
    }

    /// Number of pulses sent by proper time `tau` (the one at tau = 0 included).
    fn pulses_by(tau: f64) -> usize {
        (tau / PULSE_INTERVAL + 1e-9).floor() as usize + 1
    }

    fn pulses_sent(&self) -> usize {
        Self::pulses_by(self.probe_time())
    }

    /// Number of pulses the observer has received so far.
    fn pulses_received(&self) -> usize {
        Self::pulses_by(self.fall.proper_time(self.image_x()))
    }

    /// Number of pulses that will ever reach the observer: those sent before the horizon.
    fn pulses_escaping(&self) -> usize {
        Self::pulses_by(self.fall.horizon_proper_time())
    }

    /// Observer's clock at which pulse number `k` arrives.
    fn arrival(&self, k: usize) -> f64 {
        let tau = k as f64 * PULSE_INTERVAL;
        self.fall.observer_time(self.fall.x_of_proper_time(tau))
    }

    /// What is happening, in words.
    fn caption(&self) -> String {
        let scene = self.scene();
        let fall = &self.fall;
        let seen_r = fall.r(self.image_x());
        if self.clock == 0.0 {
            format!(
                "A probe is dropped into a black hole, flashing every {} of its own time. Left: where it is \
                 by its own clock. Right: where a far-away observer sees it when their clock shows the same time.",
                scene.time_text(PULSE_INTERVAL)
            )
        } else if !self.crossed_horizon() {
            "Both clocks show the same time, but the observer's view lags behind: the probe falls ever \
             faster and deeper, so its flashes arrive further and further apart."
                .to_string()
        } else if !self.destroyed() {
            format!(
                "The probe has just crossed the horizon, and felt nothing special there. The observer still \
                 sees it far outside, at {seen_r:.1}M: they are watching old light, and light from inside never gets out."
            )
        } else if seen_r > 2.5 {
            format!(
                "The probe is gone: it hit the singularity at {} on its own clock. The observer still sees \
                 it falling, in light it sent before crossing the horizon.",
                scene.time_text(fall.singularity_proper_time())
            )
        } else {
            format!(
                "The observer never sees it cross. Light sent just above the horizon takes ever longer to \
                 climb out, so the image freezes there, reddens and fades. Only {} flashes ever arrive.",
                self.pulses_escaping()
            )
        }
    }

    fn at_end(&self) -> bool {
        self.clock >= CLOCK_END
    }
}

/// Colour of the image of the probe: redder and dimmer with 1 + z. The drawing exaggerates the
/// real fading (flux falls as (1 + z)^-2 or faster) so the image stays visible long enough to watch.
fn image_color(one_plus_z: f64) -> Color {
    let brightness = one_plus_z.powf(-0.5);
    let channel = |exponent: f64| (brightness * one_plus_z.powf(exponent)) as f32;
    Color::new(channel(-0.1), channel(-0.7), channel(-1.5), 1.0)
}

fn dashed_line(from: Vec2, to: Vec2, color: Color) {
    let length = (to - from).length();
    let dashes = (length / 8.0) as usize;
    for i in (0..dashes).step_by(2) {
        let a = from + (to - from) * (i as f32 / dashes as f32);
        let b = from + (to - from) * ((i + 1) as f32 / dashes as f32);
        draw_line(a.x, a.y, b.x, b.y, 1.0, color);
    }
}

impl Simulation for Infall {
    fn step(&mut self, dt: f64) {
        if self.at_end() {
            self.hold += dt;
            if self.hold >= HOLD {
                self.restart();
            }
            return;
        }
        if self.dwell > 0.0 {
            self.dwell -= dt;
            return;
        }
        let next = (self.clock + self.speed * dt).min(CLOCK_END);
        // Stop exactly at the horizon crossing.
        let crossing = self.fall.horizon_proper_time();
        if self.clock < crossing && next >= crossing {
            self.clock = crossing;
            self.dwell = DWELL;
        } else {
            self.clock = next;
        }
    }

    // Never "over": the animation loops by itself, so SPACE only pauses.
    fn is_over(&self) -> bool {
        false
    }

    fn world_bounds(&self) -> Rect {
        // Everything is drawn in screen coordinates (see `draw`).
        Rect::new(0.0, 0.0, 1.0, 1.0)
    }

    fn handle_input(&mut self) {
        let keys = [KeyCode::Key1, KeyCode::Key2];
        for (scene, key) in keys.into_iter().enumerate() {
            if is_key_pressed(key) {
                self.scene = scene;
                self.restart();
            }
        }
        if is_key_pressed(KeyCode::R) {
            self.restart();
        }
        if is_key_pressed(KeyCode::Up) {
            self.speed = (self.speed * 2.0).min(MAX_SPEED);
        }
        if is_key_pressed(KeyCode::Down) {
            self.speed = (self.speed / 2.0).max(MIN_SPEED);
        }
    }

    fn draw(&self) {
        // Screen coordinates (y down) so that text and layout follow the window size.
        set_default_camera();
        let (w, h) = (screen_width(), screen_height());
        let fall = &self.fall;
        let scene = self.scene();
        let font = label_size();
        // Widths that follow the window: the horizon band and the tick marks.
        let band = 0.03 * h;
        let tick = 0.012 * h;

        // Both panels show the radial line: r = DROP_RADIUS + margin at the top, r = 0 at the bottom.
        let top = 0.2 * h;
        let bottom = 0.57 * h;
        let r_top = DROP_RADIUS * 1.05;
        let y_of = |r: f64| bottom - (r / r_top) as f32 * (bottom - top);
        let probe_x = 0.38 * w;
        let observer_x = 0.62 * w;
        let grey = Color::new(0.5, 0.5, 0.55, 1.0);
        let faint = Color::new(0.35, 0.35, 0.4, 1.0);
        let lost = Color::new(0.9, 0.25, 0.2, 1.0);
        let centred = |text: &str, x: f32, y: f32, color: Color| {
            let width = measure_text(text, None, font as u16, 1.0).width;
            draw_text(text, x - width / 2.0, y, font, color);
        };

        // Panel titles.
        centred("WHERE THE PROBE IS", probe_x, top - 1.6 * font, LIGHTGRAY);
        centred("WHERE THE FAR OBSERVER SEES IT", observer_x, top - 1.6 * font, LIGHTGRAY);

        for x in [probe_x, observer_x] {
            // Inside the horizon, shaded.
            draw_rectangle(x - band, y_of(2.0), 2.0 * band, y_of(0.0) - y_of(2.0), Color::new(0.35, 0.0, 0.0, 0.5));
            draw_line(x, y_of(r_top), x, y_of(0.0), 1.5, grey);
            draw_line(x - band, y_of(2.0), x + band, y_of(2.0), 2.0, lost);
            dashed_line(vec2(x - 0.75 * band, y_of(3.0)), vec2(x + 0.75 * band, y_of(3.0)), faint);
            draw_line(x - band, y_of(0.0), x + band, y_of(0.0), 3.0, RED);
        }
        // Labels between the two panels, so they serve both.
        let middle = (probe_x + observer_x) / 2.0;
        centred("start, r = 10M", middle, y_of(DROP_RADIUS) + 0.3 * font, faint);
        centred("photon sphere, r = 3M", middle, y_of(3.0) + 0.3 * font, faint);
        centred("horizon, r = 2M", middle, y_of(2.0) + 0.3 * font, lost);
        centred("singularity", middle, y_of(0.0) + 0.3 * font, RED);

        // Ticks at the radius where each pulse was sent: on the left as they are sent, on the right as
        // they arrive. Those sent inside the horizon (red) never do.
        for (x, pulses) in [(probe_x, self.pulses_sent()), (observer_x, self.pulses_received())] {
            for k in 0..pulses {
                let y = y_of(fall.r(fall.x_of_proper_time(k as f64 * PULSE_INTERVAL)));
                let color = if k < self.pulses_escaping() { WHITE } else { lost };
                draw_line(x - 2.0 * tick, y, x - 0.5 * tick, y, 2.0, color);
            }
        }

        // The probe, with a ring that spreads when a pulse is sent.
        let tau = self.probe_time();
        let probe = fall.x_of_proper_time(tau);
        let probe_y = y_of(fall.r(probe));
        let dot = 0.008 * h;
        let ring = |x: f64, y: f32, at: f32| {
            let turn = (fall.proper_time(x) / PULSE_INTERVAL).fract() as f32;
            if turn < 0.25 {
                draw_circle_lines(at, y, dot + 8.0 * dot * turn, 2.0, YELLOW);
            }
        };
        if self.destroyed() {
            draw_circle_lines(probe_x, probe_y, dot, 2.0, lost);
        } else {
            draw_circle(probe_x, probe_y, dot, YELLOW);
            ring(probe, probe_y, probe_x);
        }

        // Readouts beside each panel, kept above the graph.
        let right_aligned = |text: &str, x: f32, y: f32, color: Color| {
            let width = measure_text(text, None, font as u16, 1.0).width;
            draw_text(text, x - width, y, font, color);
        };
        let lowest = bottom - 3.0 * font;
        let probe_lines = [
            (format!("probe's clock: {}", scene.time_text(tau)), WHITE),
            if self.destroyed() {
                ("destroyed at the singularity".to_string(), lost)
            } else if self.dwell > 0.0 {
                ("crossing the horizon, r = 2M".to_string(), lost)
            } else if self.crossed_horizon() {
                (format!("at r = {:.2}M, inside the horizon", fall.r(probe)), lost)
            } else {
                (format!("at r = {:.2}M, falling at {:.2}c", fall.r(probe), fall.local_speed(probe)), YELLOW)
            },
            (format!("flashes sent: {}", self.pulses_sent()), GRAY),
        ];
        for (i, (text, color)) in probe_lines.iter().enumerate() {
            right_aligned(text, probe_x - 2.0 * band, probe_y.min(lowest) + 1.3 * font * i as f32, *color);
        }

        // The image the observer sees, with a faint outline that stays when it has faded away.
        let image = self.image_x();
        let image_y = y_of(fall.r(image));
        let one_plus_z = fall.redshift(image);
        draw_circle(observer_x, image_y, dot, image_color(one_plus_z));
        draw_circle_lines(observer_x, image_y, dot, 1.0, SKYBLUE);
        let received = self.pulses_received();
        let flashes = if received < self.pulses_escaping() {
            let wait = scene.time_text((self.arrival(received) - self.clock).max(0.0));
            format!("flashes seen: {received}, the next in {wait}")
        } else {
            format!("flashes seen: {received}, and no more will come")
        };
        // Two decimals would round it onto the horizon, which it never reaches.
        let seen_at = if fall.gap(image) < 0.01 {
            "seen just above r = 2M".to_string()
        } else {
            format!("seen at r = {:.2}M", fall.r(image))
        };
        let observer_lines = [
            (format!("observer's clock: {}", scene.time_text(self.clock)), WHITE),
            (seen_at, SKYBLUE),
            (flashes, GRAY),
            (format!("light stretched (reddened) {}x", z_text(one_plus_z)), GRAY),
        ];
        for (i, (text, color)) in observer_lines.iter().enumerate() {
            let y = image_y.min(lowest) + 1.3 * font * i as f32;
            draw_text(text, observer_x + 2.0 * band, y, font, *color);
        }

        // Graph: height against the time on both clocks. The probe drops through the horizon; what the
        // observer sees levels off at it.
        let (left, right) = (0.10 * w, 0.90 * w);
        let (graph_top, graph_bottom) = (0.68 * h, 0.89 * h);
        let to_screen = |t: f64, r: f64| {
            vec2(
                left + (t / CLOCK_END) as f32 * (right - left),
                graph_bottom - (r / DROP_RADIUS) as f32 * (graph_bottom - graph_top),
            )
        };
        let horizon_y = to_screen(0.0, 2.0).y;
        draw_rectangle(left, horizon_y, right - left, graph_bottom - horizon_y, Color::new(0.35, 0.0, 0.0, 0.5));
        draw_line(left, horizon_y, right, horizon_y, 1.0, lost);
        draw_text("horizon", right + 6.0, horizon_y + 0.3 * font, font, lost);
        draw_line(left, graph_bottom, right, graph_bottom, 1.0, grey);
        draw_line(left, graph_top, left, graph_bottom, 1.0, grey);
        draw_text("distance from the centre, as time passes on both clocks", left, graph_top - 0.6 * font, font, grey);
        right_aligned(&format!("both clocks, up to {}", scene.time_text(CLOCK_END)), right, graph_bottom + 1.2 * font, grey);
        draw_text("0", left - 4.0, graph_bottom + 1.2 * font, font, grey);
        // Both curves, drawn up to now.
        let probe_r = |t: f64| fall.r(fall.x_of_proper_time(t));
        let image_r = |t: f64| fall.r(fall.x_of_observer_time(t));
        let curves: [(&dyn Fn(f64) -> f64, f64, Color, &str); 2] =
            [(&image_r, self.clock, SKYBLUE, "seen by the observer"), (&probe_r, tau, YELLOW, "the probe")];
        for (r_at, t_now, color, name) in curves {
            let samples = 150;
            let points: Vec<Vec2> = (0..=samples)
                .map(|i| t_now * i as f64 / samples as f64)
                .map(|t| to_screen(t, r_at(t)))
                .collect();
            for pair in points.windows(2) {
                draw_line(pair[0].x, pair[0].y, pair[1].x, pair[1].y, 2.0, color);
            }
            let end = points[samples];
            draw_circle(end.x, end.y, 5.0, color);
            // Named once they have separated: the image above its curve, the probe below its own.
            if self.clock > 20.0 {
                if name == "the probe" {
                    right_aligned(name, end.x - 10.0, end.y.min(graph_bottom - 0.6 * font) + 0.3 * font, color);
                } else {
                    let width = measure_text(name, None, font as u16, 1.0).width;
                    draw_text(name, (end.x + 10.0).min(right - width), end.y - 0.4 * font, font, color);
                }
            }
        }

        let keys = "1 stellar black hole  2 Sgr A*   UP/DOWN speed   R restart";
        draw_text(keys, 20.0, h - 52.0, font, GRAY);
    }

    fn dt(&self) -> f64 {
        1.0 / 60.0
    }

    /// One whole run at the default speed, with its stop, plus 2 s at the end.
    fn demo(&mut self) -> f32 {
        (CLOCK_END / self.speed + DWELL + 2.0) as f32
    }

    fn hud(&self) -> Vec<String> {
        let scene = self.scene();
        let mut lines = vec![format!(
            "{}/2 {}   M = {:.0} km = {} of light travel   playback {}M/s",
            self.scene + 1,
            scene.name,
            scene.km_per_m(),
            scene.time_text(1.0),
            self.speed
        )];
        lines.extend(wrap(&self.caption()));
        lines
    }

    fn describe(&self) -> String {
        "A probe dropped from rest at r = 10 M falls straight into a non-rotating (Schwarzschild) black\n\
         hole, seen two ways side by side. Units: G = c = M = 1 (lengths GM/c^2, times GM/c^3); the\n\
         horizon is at r = 2 M. The physics is the same for every mass; the scene only sets what M is in\n\
         km and seconds (scene 1: a 10 solar mass black hole, M = 14.8 km = 49 us; scene 2: Sgr A*,\n\
         4.3 million suns, M = 6.3 million km = 21 s).\n\
         Everything is exact and closed-form, no numerical integration. The fall is a cycloid,\n\
         r = r0/2 (1 + cos eta), tau = a (eta + sin eta), a = sqrt(r0^3 / 8): the probe crosses the\n\
         horizon and reaches the singularity r = 0 after a finite proper time (pi a, about 35 M from 10 M).\n\
         Both panels run on one shared clock reading. Left: where the probe is when its own clock shows it.\n\
         Right: where a far-away observer sees the probe when the observer's clock shows it; that clock\n\
         starts when the light from the drop arrives, so the constant travel delay is left out.\n\
         Left: nothing special happens at the horizon; the probe crosses it at 33.7 M and is destroyed at\n\
         35.1 M. Right: the image lags behind, still at about r = 6.5 M when the probe crosses.\n\
         The probe sends a pulse (flash) every 1 M of its own time; the pulses arrive ever more spread out,\n\
         and the light is redshifted by 1 + z = dT/dtau, which grows as exp(T / 4M) near the horizon: the\n\
         image freezes, reddens and fades, and the pulses sent after crossing never arrive.\n\
         So both are right: the probe falls in, in finite time on its clock, while outside it is never\n\
         seen to cross. The graph shows both distances from the centre against the shared clock reading:\n\
         yellow the probe, blue what the observer sees, which levels off at the horizon.\n\
         The two clocks are only compared by their readings: events at the same reading are not\n\
         simultaneous in any deeper sense. The animation stops for 4 s when the probe crosses.\n\
         Not modelled: spin, tidal stretching (survivable at the horizon of Sgr A*, fatal for the stellar\n\
         one), light bending in the picture. The animation restarts by itself 3 s after the end.\n\
         Keys: 1-2 choose the black hole, R restarts, UP/DOWN change the\n\
         playback speed (M per second, 0.25 to 32)."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let fall = &self.fall;
        vec![
            format!("scene = {}", self.scene().name),
            format!("both clocks = {:.4} M", self.clock),
            format!("probe: r = {:.6} M", fall.r(fall.x_of_proper_time(self.probe_time()))),
            format!(
                "probe crosses the horizon at tau = {:.3} M and reaches r = 0 at tau = {:.3} M",
                fall.horizon_proper_time(),
                fall.singularity_proper_time()
            ),
            format!(
                "probe is {}",
                if self.destroyed() {
                    "destroyed at the singularity"
                } else if self.crossed_horizon() {
                    "inside the horizon"
                } else {
                    "outside the horizon"
                }
            ),
            format!(
                "observer sees it at r = {:.6} M, redshift 1 + z = {}",
                fall.r(self.image_x()),
                z_text(fall.redshift(self.image_x()))
            ),
            format!(
                "pulses sent = {}, received by the observer = {}, that will ever be received = {}",
                self.pulses_sent(),
                self.pulses_received(),
                self.pulses_escaping()
            ),
        ]
    }
}

/// 1 + z, readable whether it is 1.2 or 1e30.
fn z_text(one_plus_z: f64) -> String {
    if one_plus_z < 1000.0 { format!("{one_plus_z:.2}") } else { format!("{one_plus_z:.1e}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fall() -> Fall {
        Fall::new(DROP_RADIUS)
    }

    #[test]
    fn proper_time_to_singularity() {
        // From r0 = 10: pi sqrt(r0^3 / 8) = 35.1
        let expected = PI * (1000.0f64 / 8.0).sqrt();
        let fall = fall();
        assert!((fall.singularity_proper_time() - expected).abs() < 1e-12);
        assert!((expected - 35.1).abs() < 0.05);
        // And the horizon is crossed before that, at tau = 33.7.
        assert!(fall.horizon_proper_time() < expected);
        assert!((fall.horizon_proper_time() - 33.7).abs() < 0.05);
    }

    #[test]
    fn cycloid_obeys_the_geodesic_equation() {
        // dr/dtau = -s, from finite differences of the closed form
        let fall = fall();
        for tau in [1.0, 10.0, 25.0, 33.0] {
            let h = 1e-5;
            let r_before = fall.r(fall.x_of_proper_time(tau - h));
            let r_after = fall.r(fall.x_of_proper_time(tau + h));
            let x = fall.x_of_proper_time(tau);
            assert!(((r_after - r_before) / (2.0 * h) + fall.s(x)).abs() < 1e-6, "tau {tau}");
            // and f = E^2 - s^2
            let f = 1.0 - 2.0 / fall.r(x);
            assert!((f - (fall.e * fall.e - fall.s(x).powi(2))).abs() < 1e-12);
        }
        // proper time round trip
        let x = fall.x_of_proper_time(20.0);
        assert!((fall.proper_time(x) - 20.0).abs() < 1e-9);
    }

    #[test]
    fn observer_time_matches_direct_integration_of_the_geodesic() {
        // Integrate dt/dtau = E / f along the fall (midpoint rule) and compare T = t + r*(r0) - r*(r).
        let fall = fall();
        let target_tau = 25.0;
        let steps = 200_000;
        let h = target_tau / steps as f64;
        let mut t = 0.0;
        for i in 0..steps {
            let x = fall.x_of_proper_time((i as f64 + 0.5) * h);
            t += fall.e / (1.0 - 2.0 / fall.r(x)) * h;
        }
        let x = fall.x_of_proper_time(target_tau);
        let start = fall.r0 + 2.0 * (fall.r0 / 2.0 - 1.0).ln();
        let expected = t + start - fall.tortoise(x);
        assert!((fall.observer_time(x) - expected).abs() < 1e-4);
    }

    #[test]
    fn pulse_arrival_times_increase_and_diverge() {
        let fall = fall();
        assert!(fall.observer_time(fall.eta_h).abs() < 1e-12);
        let horizon = fall.horizon_proper_time();
        let mut last = -1.0;
        for k in 0..=(horizon as usize) {
            let x = fall.x_of_proper_time(k as f64);
            let arrival = fall.observer_time(x);
            assert!(arrival > last, "pulse {k}");
            last = arrival;
        }
        // Approaching the horizon the arrival time grows without bound.
        let mut previous = last;
        for x in [1e-3, 1e-6, 1e-9, 1e-12] {
            let arrival = fall.observer_time(x);
            assert!(arrival > previous);
            previous = arrival;
        }
        assert!(previous > 80.0);
    }

    #[test]
    fn redshift_equals_pulse_spacing_ratio() {
        // 1 + z = dT / dtau, checked by finite differences, at several points of the fall.
        let fall = fall();
        for tau in [5.0, 20.0, 30.0, 33.0] {
            let h = 1e-5;
            let t_before = fall.observer_time(fall.x_of_proper_time(tau - h));
            let t_after = fall.observer_time(fall.x_of_proper_time(tau + h));
            let rate = (t_after - t_before) / (2.0 * h);
            let expected = fall.redshift(fall.x_of_proper_time(tau));
            assert!((rate / expected - 1.0).abs() < 1e-4, "tau {tau}: {rate} vs {expected}");
        }
        // Also 1 / (E - s)
        let x = fall.x_of_proper_time(30.0);
        assert!((fall.redshift(x) - 1.0 / (fall.e - fall.s(x))).abs() < 1e-9);
        // At the start the probe is at rest: no shift at all (E - s = E, 1 + z = 1 / E from gravity).
        assert!((fall.redshift(fall.eta_h) - 1.0 / fall.e).abs() < 1e-12);
    }

    #[test]
    fn late_time_redshift_grows_with_e_folding_time_4m() {
        let fall = fall();
        let (x_a, x_b) = (1e-8, 1e-11);
        let rate = (fall.redshift(x_b).ln() - fall.redshift(x_a).ln())
            / (fall.observer_time(x_b) - fall.observer_time(x_a));
        assert!((rate - 0.25).abs() < 1e-4, "growth rate {rate}");
    }

    #[test]
    fn observer_time_inverts() {
        let fall = fall();
        for t in [1.0, 20.0, 50.0, 90.0] {
            let x = fall.x_of_observer_time(t);
            assert!(x > 0.0);
            assert!((fall.observer_time(x) - t).abs() < 1e-6, "T {t}");
        }
    }

    #[test]
    fn local_speed_reaches_light_at_the_horizon() {
        let fall = fall();
        assert!(fall.local_speed(fall.eta_h).abs() < 1e-12);
        assert!((fall.local_speed(1e-9) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn sgr_a_scale() {
        // M = GM/c^3 = 21 s for Sgr A*, so the fall from 10M lasts 35 M = 12 min.
        let seconds = SCENES[1].seconds_per_m();
        assert!((seconds - 21.17).abs() < 0.1, "{seconds}");
    }

    #[test]
    fn observer_sees_the_probe_lag_and_never_cross() {
        let mut sim = Infall::new();
        let mut stopped = false;
        while !sim.at_end() {
            sim.step(sim.dt());
            let probe_r = sim.fall.r(sim.fall.x_of_proper_time(sim.probe_time()));
            let seen = sim.image_x();
            // The image is always behind the probe and outside the horizon.
            assert!(sim.fall.r(seen) > probe_r && sim.fall.gap(seen) > 0.0, "clock {}", sim.clock);
            assert!(sim.pulses_received() <= sim.pulses_sent().min(sim.pulses_escaping()));
            assert!(!sim.caption().is_empty());
            if sim.dwell == DWELL {
                stopped = true;
                // At the crossing the observer still sees the probe well outside, near 6.5M.
                assert!(sim.crossed_horizon() && !sim.destroyed());
                assert!((sim.fall.r(seen) - 6.4).abs() < 0.2);
            }
        }
        assert!(stopped && sim.destroyed());
        // By the end the image is frozen just above the horizon and every pulse that escapes is in.
        assert!(sim.fall.gap(sim.image_x()) < 0.01);
        assert_eq!(sim.pulses_received(), sim.pulses_escaping());
        assert_eq!(sim.pulses_escaping(), 34);
    }
}
