use std::f64::consts::TAU;

use macroquad::prelude::*;

use crate::simulation::Simulation;

use super::text::{label_size, wrap};

// Units: SI (metres, seconds). A static clock at radius r in the Schwarzschild exterior ticks at
// d tau / dt = sqrt(1 - r_s / r) against a far-away clock, with r_s = 2 G M / c^2.

/// Speed of light (m/s), exact.
const C: f64 = 299_792_458.0;
/// Earth's GM (m^3/s^2), IERS/WGS84 value.
const GM_EARTH: f64 = 3.986_004_418e14;
/// Earth's equatorial radius (m), WGS84.
const EARTH_RADIUS: f64 = 6.378_137e6;
/// The Sun's GM (m^3/s^2), IAU nominal value.
const GM_SUN: f64 = 1.327_124_4e20;
/// The Sun's radius (m), IAU nominal value.
const SUN_RADIUS: f64 = 6.957e8;
/// Astronomical unit (m), exact.
const AU: f64 = 1.495_978_707e11;
/// Standard gravity (m/s^2), exact.
const G0: f64 = 9.806_65;

/// One turn of a dial takes this many seconds of proper time.
const TURN: f64 = 1.0;
/// A clock sends a light pulse every time this much proper time has passed.
const PULSE_INTERVAL: f64 = 0.25;
/// Far-away seconds that pass per second of real time at playback speed 1.
const FAR_SECONDS_PER_SECOND: f64 = 1.0 / 3.0;
/// In the drawing, a pulse takes this many far-away seconds to cross the whole ladder.
/// Real light would be far too fast (or slow) to watch, so the speed is rescaled. All clocks are
/// static, so a constant rescaling only delays the pulses and keeps the arrival rate exact.
const CROSSING_TIME: f64 = 1.0;
/// Playback speed limits (powers of 2).
const MIN_SPEED: f64 = 0.25;
const MAX_SPEED: f64 = 32.0;

/// A clock hovering at a fixed radius.
struct Rung {
    label: &'static str,
    /// Distance from the centre of the mass (m).
    radius: f64,
}

struct Scene {
    name: &'static str,
    /// G M of the central mass (m^3/s^2).
    gm: f64,
    /// Radius of the body, for the drawing (m). Equals r_s for the black hole.
    body_radius: f64,
    color: Color,
    black_hole: bool,
    /// Lowest first.
    rungs: Vec<Rung>,
}

fn rung(label: &'static str, radius: f64) -> Rung {
    Rung { label, radius }
}

fn scenes() -> Vec<Scene> {
    // Black hole: 10 solar masses, so r_s is about 29.5 km.
    let black_hole_gm = 10.0 * GM_SUN;
    let black_hole_rs = 2.0 * black_hole_gm / (C * C);
    // Sirius B: 1.02 solar masses, 5 900 km (Barstow et al. 2005: 1.02 M_sun, 0.0084 R_sun).
    let white_dwarf_radius = 5.9e6;
    vec![
        Scene {
            name: "Earth",
            gm: GM_EARTH,
            body_radius: EARTH_RADIUS,
            color: Color::new(0.1, 0.3, 0.6, 1.0),
            black_hole: false,
            rungs: vec![
                rung("ground", EARTH_RADIUS),
                rung("1 km up", EARTH_RADIUS + 1e3),
                rung("10 km up", EARTH_RADIUS + 10e3),
                rung("400 km up (ISS)", EARTH_RADIUS + 400e3),
                rung("20 000 km (GPS)", EARTH_RADIUS + 20_000e3),
            ],
        },
        Scene {
            name: "Sun",
            gm: GM_SUN,
            body_radius: SUN_RADIUS,
            color: Color::new(1.0, 0.75, 0.15, 1.0),
            black_hole: false,
            rungs: vec![
                rung("Sun's surface", SUN_RADIUS),
                rung("Mercury's orbit", 0.387 * AU),
                rung("Earth's orbit", AU),
            ],
        },
        Scene {
            name: "White dwarf (Sirius B)",
            gm: 1.02 * GM_SUN,
            body_radius: white_dwarf_radius,
            color: Color::new(0.8, 0.88, 1.0, 1.0),
            black_hole: false,
            rungs: vec![
                rung("surface", white_dwarf_radius),
                rung("1.5 radii", 1.5 * white_dwarf_radius),
                rung("3 radii", 3.0 * white_dwarf_radius),
                rung("10 radii", 10.0 * white_dwarf_radius),
                rung("50 radii", 50.0 * white_dwarf_radius),
            ],
        },
        Scene {
            name: "Neutron star",
            gm: 1.4 * GM_SUN,
            body_radius: 12e3,
            color: Color::new(0.45, 0.8, 1.0, 1.0),
            black_hole: false,
            rungs: vec![
                rung("surface (12 km)", 12e3),
                rung("15 km", 15e3),
                rung("25 km", 25e3),
                rung("60 km", 60e3),
                rung("300 km", 300e3),
            ],
        },
        Scene {
            name: "Black hole (10 suns)",
            gm: black_hole_gm,
            body_radius: black_hole_rs,
            color: BLACK,
            black_hole: true,
            rungs: vec![
                rung("1.01 r_s", 1.01 * black_hole_rs),
                rung("1.1 r_s", 1.1 * black_hole_rs),
                rung("1.5 r_s", 1.5 * black_hole_rs),
                rung("3 r_s", 3.0 * black_hole_rs),
                rung("10 r_s", 10.0 * black_hole_rs),
            ],
        },
    ]
}

/// 1 - d tau / dt of a static clock at radius `r` (the fraction by which it runs slow), with
/// u = r_s / r. Written as u / (1 + sqrt(1 - u)) so that it stays accurate when u ~ 1e-10.
fn deficit(rs: f64, r: f64) -> f64 {
    let u = rs / r;
    u / (1.0 + (1.0 - u).sqrt())
}

/// Tortoise coordinate r* = r + r_s ln(r / r_s - 1): light moves at dr*/dt = +-c.
fn tortoise(rs: f64, r: f64) -> f64 {
    r + rs * (r / rs - 1.0).ln()
}

/// Radius whose tortoise coordinate is `target`, searched between `low` and `high` (r* grows with r).
fn radius_from_tortoise(rs: f64, target: f64, mut low: f64, mut high: f64) -> f64 {
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        if tortoise(rs, middle) < target {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// Frequency drop 1 - f_received / f_emitted of light sent from `r_emit` and measured by a static
/// observer at `r`: f_received / f_emitted = sqrt((1 - r_s / r_emit) / (1 - r_s / r)).
fn redshift(rs: f64, r_emit: f64, r: f64) -> f64 {
    1.0 - ((1.0 - rs / r_emit) / (1.0 - rs / r)).sqrt()
}

/// Position on the ladder (0 at the lowest rung, 1 at the next one, ...), interpolating the
/// logarithm of the radius between rungs. `radii` must be increasing.
fn ladder_position(radii: &[f64], r: f64) -> f64 {
    let last = radii.len() - 2;
    let segment = radii.windows(2).position(|pair| r <= pair[1]).unwrap_or(last);
    let (low, high) = (radii[segment], radii[segment + 1]);
    segment as f64 + (r / low).ln() / (high / low).ln()
}

/// Dim yellow-white pulses turn deep red as `shift` goes from 0 to 1.
fn shift_color(shift: f64) -> Color {
    let s = shift.clamp(0.0, 1.0) as f32;
    let dim = 1.0 - 0.5 * s;
    Color::new((1.0 - 0.25 * s) * dim, (0.95 - 0.87 * s) * dim, (0.55 - 0.50 * s) * dim, 1.0)
}

impl Scene {
    fn rs(&self) -> f64 {
        2.0 * self.gm / (C * C)
    }

    fn clock_count(&self) -> usize {
        self.rungs.len()
    }

    /// Radius where the far-away observer is drawn: past the top rung. Its clock is taken to run at
    /// rate 1, which is the exact value at infinity.
    fn far_radius(&self) -> f64 {
        4.0 * self.rungs.last().unwrap().radius
    }

    /// All rung radii and the far one, for the ladder drawing.
    fn radii(&self) -> Vec<f64> {
        let mut radii: Vec<f64> = self.rungs.iter().map(|rung| rung.radius).collect();
        radii.push(self.far_radius());
        radii
    }

    fn deficit(&self, i: usize) -> f64 {
        deficit(self.rs(), self.rungs[i].radius)
    }

    fn rate(&self, i: usize) -> f64 {
        1.0 - self.deficit(i)
    }

    /// Proper acceleration needed to hover at rung `i` (m/s^2): G M / (r^2 sqrt(1 - r_s / r)).
    fn hover_acceleration(&self, i: usize) -> f64 {
        let r = self.rungs[i].radius;
        self.gm / (r * r * self.rate(i))
    }

    /// Exaggeration (a power of 10) of the dial lag and of the pulse colour shift, chosen so the
    /// slowest clock lags by about a third of a turn per turn of the far-away clock.
    fn exaggeration(&self) -> f64 {
        let largest = (0..self.clock_count()).map(|i| self.deficit(i)).fold(0.0, f64::max);
        10f64.powf((0.3 / largest).log10().floor()).max(1.0)
    }

    /// Drawn light speed in the tortoise coordinate (m/s): the whole ladder takes `CROSSING_TIME`.
    fn drawn_light_speed(&self) -> f64 {
        let rs = self.rs();
        (tortoise(rs, self.far_radius()) - tortoise(rs, self.rungs[0].radius)) / CROSSING_TIME
    }

    /// Far-away time a pulse from rung `i` takes to reach the far observer, as drawn.
    fn crossing_time(&self, i: usize) -> f64 {
        let rs = self.rs();
        (tortoise(rs, self.far_radius()) - tortoise(rs, self.rungs[i].radius)) / self.drawn_light_speed()
    }

    /// Pulses sent by rung `i` by far-away time `t`, counting the one at t = 0.
    fn sent(&self, i: usize, t: f64) -> u64 {
        (t * self.rate(i) / PULSE_INTERVAL).floor() as u64 + 1
    }

    /// Pulses from rung `i` that have reached the far observer by far-away time `t`.
    fn received(&self, i: usize, t: f64) -> u64 {
        let ready = t - self.crossing_time(i);
        if ready < 0.0 {
            0
        } else {
            (ready * self.rate(i) / PULSE_INTERVAL).floor() as u64 + 1
        }
    }

    /// Radius of pulse number `k` from rung `i` at far-away time `t`, if it is in flight.
    /// Pulse k leaves when the clock reads k * PULSE_INTERVAL, i.e. at far-away time
    /// k * PULSE_INTERVAL / rate.
    fn pulse_radius(&self, i: usize, k: u64, t: f64) -> Option<f64> {
        let age = t - k as f64 * PULSE_INTERVAL / self.rate(i);
        if age < 0.0 || age > self.crossing_time(i) {
            return None;
        }
        let rs = self.rs();
        let target = tortoise(rs, self.rungs[i].radius) + self.drawn_light_speed() * age;
        Some(radius_from_tortoise(rs, target, self.rungs[i].radius, self.far_radius()))
    }

    /// First and last pulse numbers of rung `i` that are in flight at time `t`.
    fn pulses_in_flight(&self, i: usize, t: f64) -> std::ops::RangeInclusive<u64> {
        (self.received(i, t))..=(self.sent(i, t) - 1)
    }
}

pub struct GravityClocks {
    scenes: Vec<Scene>,
    scene: usize,
    /// Far-away (coordinate) time since the start (s).
    t: f64,
    speed: f64,
    show_acceleration: bool,
}

impl GravityClocks {
    pub fn new() -> Self {
        Self { scenes: scenes(), scene: 0, t: 0.0, speed: 1.0, show_acceleration: false }
    }

    fn scene(&self) -> &Scene {
        &self.scenes[self.scene]
    }

    /// What the scene shows, in words.
    fn caption(&self) -> String {
        let scene = self.scene();
        let lowest = scene.deficit(0);
        let per_day = time_text(lowest * 86_400.0).trim_start_matches('+').to_string();
        let general = "Clocks hover at different heights. The deeper a clock sits in gravity, the slower it \
                       ticks compared with the clock far away (top). Each clock sends a light pulse 4 times \
                       per tick of its own; the pulses climb out, and the far observer receives them \
                       spread out and redder.";
        let specific = match self.scene {
            0 => format!(
                "On Earth the effect is tiny: a clock on the ground loses {per_day} per day against \
                 one far away. The dials exaggerate it {:.0e} times. GPS has to correct for it.",
                scene.exaggeration()
            ),
            1 => format!(
                "On the Sun's surface clocks lose {per_day} per day. The redshift of sunlight from this \
                 effect (z = {:.1e}) has been measured in the solar spectrum.",
                lowest / scene.rate(0)
            ),
            2 => format!(
                "Sirius B packs the Sun's mass into an Earth-sized ball. Light from its surface is \
                 redshifted by z = {:.1e}, like a recession at {:.0} km/s: measured by Hubble.",
                lowest / scene.rate(0),
                C * lowest / scene.rate(0) / 1e3
            ),
            3 => format!(
                "A neutron star's surface clock runs {:.0}% slow: no exaggeration is needed any more.",
                100.0 * lowest
            ),
            _ => format!(
                "Near a black hole's horizon clocks almost stop: at 1.01 r_s a clock ticks only {:.3} times \
                 as fast as the far one, and its pulses arrive ever further apart. At the horizon the \
                 rate would be zero.",
                scene.rate(0)
            ),
        };
        let start = if self.t == 0.0 { " Press SPACE to start." } else { "" };
        format!("{general} {specific}{start}")
    }
}

/// A time in readable units with sign, from ps to s.
fn time_text(seconds: f64) -> String {
    let magnitude = seconds.abs();
    if magnitude < 1e-9 {
        format!("{:+.1} ps", seconds * 1e12)
    } else if magnitude < 1e-6 {
        format!("{:+.2} ns", seconds * 1e9)
    } else if magnitude < 1e-3 {
        format!("{:+.2} us", seconds * 1e6)
    } else if magnitude < 1.0 {
        format!("{:+.2} ms", seconds * 1e3)
    } else {
        format!("{seconds:+.2} s")
    }
}

/// Small numbers in scientific notation, the rest with three decimals.
fn number_text(value: f64) -> String {
    if value < 0.01 {
        format!("{value:.2e}")
    } else {
        format!("{value:.3}")
    }
}

/// The clock rate, written as 1 - deficit when it is close to 1 so the difference shows.
fn rate_text(deficit: f64) -> String {
    if deficit < 0.01 {
        format!("1-{deficit:.2e}")
    } else {
        format!("{:.4}", 1.0 - deficit)
    }
}

fn exaggeration_text(exaggeration: f64) -> String {
    if exaggeration == 1.0 {
        "x1 (true rates)".to_string()
    } else {
        format!("x{exaggeration:.0e} (exaggerated)")
    }
}

/// Hand direction on screen (y down) for a fraction of a turn, clockwise from 12 o'clock.
fn hand_direction(turns: f64) -> Vec2 {
    let angle = (turns.rem_euclid(1.0) * TAU) as f32;
    vec2(angle.sin(), -angle.cos())
}

fn draw_dial(center: Vec2, radius: f32, far_turns: f64, shown_turns: f64, color: Color) {
    draw_circle(center.x, center.y, radius, Color::new(0.07, 0.07, 0.1, 1.0));
    draw_circle_lines(center.x, center.y, radius, 2.0, GRAY);
    for hour in 0..12 {
        let direction = hand_direction(hour as f64 / 12.0);
        let start = center + direction * radius * 0.85;
        let end = center + direction * radius * 0.95;
        draw_line(start.x, start.y, end.x, end.y, 1.0, GRAY);
    }
    // Grey: where the far-away clock's hand is. Coloured: this clock's hand.
    let ghost = center + hand_direction(far_turns) * radius * 0.8;
    draw_line(center.x, center.y, ghost.x, ghost.y, 1.5, DARKGRAY);
    let hand = center + hand_direction(shown_turns) * radius * 0.8;
    draw_line(center.x, center.y, hand.x, hand.y, 3.0, color);
    draw_circle(center.x, center.y, 3.0, color);
}

impl Simulation for GravityClocks {
    fn step(&mut self, dt: f64) {
        self.t += dt * self.speed * FAR_SECONDS_PER_SECOND;
    }

    // Time just keeps running, so the scene keys stay usable.
    fn is_over(&self) -> bool {
        false
    }

    fn world_bounds(&self) -> Rect {
        // Everything is drawn in screen coordinates (see `draw`).
        Rect::new(0.0, 0.0, 1.0, 1.0)
    }

    fn draw(&self) {
        // Screen coordinates (y down) so that text and layout follow the window size.
        set_default_camera();
        let (w, h) = (screen_width(), screen_height());
        let scene = self.scene();
        let rs = scene.rs();
        let radii = scene.radii();
        let n = scene.clock_count();
        let exaggeration = scene.exaggeration();
        let font = label_size();

        // The ladder: rung i (0 = lowest) at y_low - i * gap, the far observer at the top.
        // The top is kept clear for the HUD.
        let (axis_x, dial_x) = (0.52 * w, 0.44 * w);
        let (y_low, y_top) = (0.80 * h, 0.22 * h);
        let gap = (y_low - y_top) / n as f32;
        let y_of = |position: f64| y_low - position as f32 * gap;
        let dial_radius = (0.04 * h).min(0.4 * gap);

        // The mass: a big disc at the bottom (the black hole is a ring around nothing).
        let body = vec2(axis_x, 1.02 * h);
        let body_radius = 0.12 * h;
        draw_circle(body.x, body.y, body_radius, scene.color);
        let (ring, label_color) = if scene.black_hole { (WHITE, WHITE) } else { (scene.color, GRAY) };
        draw_circle_lines(body.x, body.y, body_radius, 2.0, ring);
        let body_label = if scene.black_hole {
            format!("horizon, r_s = {:.1} km", rs / 1e3)
        } else {
            format!("{}, radius {:.3e} m", scene.name, scene.body_radius)
        };
        draw_text(&body_label, axis_x + body_radius + 20.0, 0.97 * h, font, label_color);

        draw_line(axis_x, y_low, axis_x, y_top, 1.0, DARKGRAY);

        // Pulses, one lane per clock so they can be told apart.
        for i in 0..n {
            let lane = axis_x + (i as f32 - (n as f32 - 1.0) / 2.0) * 0.012 * h;
            for k in scene.pulses_in_flight(i, self.t) {
                let Some(r) = scene.pulse_radius(i, k, self.t) else { continue };
                let y = y_of(ladder_position(&radii, r));
                let shift = redshift(rs, scene.rungs[i].radius, r) * exaggeration * 1.5;
                draw_line(lane - 6.0, y, lane + 6.0, y, 3.0, shift_color(shift));
            }
        }

        // The clocks and their readouts.
        for i in 0..=n {
            let y = y_of(i as f64);
            let center = vec2(dial_x, y);
            let far_turns = self.t / TURN;
            draw_line(dial_x + dial_radius, y, axis_x - 0.04 * h, y, 1.0, DARKGRAY);
            let text_x = axis_x + 0.04 * w;
            if i == n {
                draw_dial(center, dial_radius, far_turns, far_turns, WHITE);
                draw_text("far away (the reference clock)", text_x, y - 0.4 * font, font, WHITE);
                draw_text("receives everyone's pulses", text_x, y + 0.9 * font, font, GRAY);
                continue;
            }
            let deficit = scene.deficit(i);
            // Real turns: far_turns * rate. Drawn: the lag behind the far-away hand is exaggerated.
            let shown_turns = far_turns * (1.0 - exaggeration * deficit);
            let color = shift_color(1.5 * exaggeration * deficit);
            draw_dial(center, dial_radius, far_turns, shown_turns, color);
            let lag = self.t * deficit;
            let slow = if deficit < 0.01 {
                format!("loses {} per day", time_text(deficit * 86_400.0).trim_start_matches('+'))
            } else {
                format!("runs {:.1}% slow", 100.0 * deficit)
            };
            // Deep red is hard to read as text: mix some grey in.
            let text_color = Color::new(0.5 * color.r + 0.35, 0.5 * color.g + 0.3, 0.5 * color.b + 0.3, 1.0);
            let mut lines = vec![
                (format!("{}   ticks at {}", scene.rungs[i].label, rate_text(deficit)), WHITE),
                (format!("{slow}; behind by {} now", time_text(lag).trim_start_matches('+')), text_color),
                (
                    format!(
                        "pulses: sent {}, received {}, redshift z = {}",
                        scene.sent(i, self.t),
                        scene.received(i, self.t),
                        number_text(deficit / scene.rate(i))
                    ),
                    GRAY,
                ),
            ];
            if self.show_acceleration {
                lines.push((format!("rockets needed to hover: {} g", acceleration_text(scene.hover_acceleration(i) / G0)), ORANGE));
            }
            for (line, (text, text_color)) in lines.into_iter().enumerate() {
                draw_text(&text, text_x, y - 0.4 * font + 1.3 * font * line as f32, font, text_color);
            }
        }

        // How to read the picture: what is exaggerated and what is real.
        let notes = [
            "HOW TO READ IT".to_string(),
            "coloured hand: this clock".to_string(),
            "grey hand: where the far clock is".to_string(),
            format!("hand lag and pulse redness: {}", exaggeration_text(exaggeration)),
            "the numbers are the true values".to_string(),
            format!("light in the drawing: x{:.1e} real speed", scene.drawn_light_speed() / C),
        ];
        for (line, note) in notes.iter().enumerate() {
            let color = if line == 0 { LIGHTGRAY } else { GRAY };
            draw_text(note, 20.0, 0.4 * h + 1.4 * font * line as f32, font, color);
        }
        let keys = "1-5 Earth / Sun / white dwarf / neutron star / black hole   UP/DOWN speed   H hover force   R restart";
        draw_text(keys, 20.0, h - 52.0, font, GRAY);
    }

    fn handle_input(&mut self) {
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5];
        for (scene, key) in keys.into_iter().enumerate() {
            if is_key_pressed(key) {
                self.scene = scene;
                self.t = 0.0;
            }
        }
        if is_key_pressed(KeyCode::Up) {
            self.speed = (self.speed * 2.0).min(MAX_SPEED);
        }
        if is_key_pressed(KeyCode::Down) {
            self.speed = (self.speed / 2.0).max(MIN_SPEED);
        }
        if is_key_pressed(KeyCode::H) {
            self.show_acceleration = !self.show_acceleration;
        }
        if is_key_pressed(KeyCode::R) {
            self.t = 0.0;
        }
    }

    fn hud(&self) -> Vec<String> {
        let scene = self.scene();
        let mut lines = vec![format!(
            "{}/5 {}   far clock: {:.1} s, playback {}x",
            self.scene + 1,
            scene.name,
            self.t,
            self.speed
        )];
        lines.extend(wrap(&self.caption()));
        lines
    }

    fn describe(&self) -> String {
        "Gravitational time dilation: a ladder of static clocks hovering at different heights above a\n\
         mass, compared with a far-away clock. SI units. Exact Schwarzschild result: a static clock at\n\
         radius r ticks at d tau / dt = sqrt(1 - r_s / r) relative to a clock far away, r_s = 2 G M / c^2.\n\
         Lower clocks run slower. This is not an illusion of signalling: each clock sends a light pulse\n\
         every 0.25 s of its own time, and the pulses reach the top fewer per second (gravitational\n\
         redshift), drawn turning red as they climb. Light speed in the drawing is rescaled to be\n\
         watchable (as a function of the tortoise coordinate), which only delays the pulses.\n\
         Each dial shows its clock's hand with the far clock's hand in grey. Tiny effects are\n\
         exaggerated by a power of 10, shown on screen, so the lag is visible; the numbers are exact.\n\
         H toggles the acceleration needed to hover at each rung, G M / (r^2 sqrt(1 - r_s / r)), which\n\
         grows without limit near a black hole's horizon.\n\
         Scenes: 1 Earth (ground, 1 km, 10 km, ISS, GPS heights; 1 m of height is about 1.1e-16, as in\n\
         the Pound-Rebka experiment); 2 the Sun (surface, Mercury's and Earth's orbits); 3 the white dwarf\n\
         Sirius B (its surface redshift is about 77 km/s as a velocity, measured); 4 a neutron star\n\
         (1.4 suns, 12 km; surface clocks about 20% slow); 5 a 10 solar mass black hole (r_s = 29.5 km;\n\
         at 1.01 r_s clocks run at 0.0995).\n\
         The 'how to read it' panel and the HUD text explain the current scene.\n\
         Keys: 1-5 choose the scene, H toggles hover accelerations, R restarts, UP/DOWN change the playback\n\
         speed (0.25x to 32x). It never ends."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let scene = self.scene();
        let mut lines = vec![
            format!("scene = {} (r_s = {:.4e} m)", scene.name, scene.rs()),
            format!("far-away time = {:.2} s", self.t),
            format!("display exaggeration = x{:.0e}", scene.exaggeration()),
            format!("hover accelerations shown = {}", self.show_acceleration),
        ];
        for i in 0..scene.clock_count() {
            lines.push(format!(
                "clock '{}': rate = 1 - {:.4e}, loses {:.4e} s per day, hover acceleration {:.4e} m/s^2",
                scene.rungs[i].label,
                scene.deficit(i),
                scene.deficit(i) * 86_400.0,
                scene.hover_acceleration(i)
            ));
        }
        lines
    }
}

/// Acceleration in g: plain for modest values, scientific for huge ones.
fn acceleration_text(g: f64) -> String {
    if g < 1000.0 {
        format!("{g:.2}")
    } else {
        format!("{g:.1e}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(index: usize) -> Scene {
        scenes().remove(index)
    }

    #[test]
    fn weak_field_matches_one_minus_gm_over_r_c2_to_second_order() {
        let earth = scene(0);
        let rs = earth.rs();
        for i in 0..earth.clock_count() {
            let r = earth.rungs[i].radius;
            let x = earth.gm / (r * C * C);
            // sqrt(1 - 2x) = 1 - x - x^2/2 - ..., so the deficit is x + x^2/2.
            let second_order = x + x * x / 2.0;
            assert!((deficit(rs, r) - second_order).abs() < (x * x * x).max(1e-15 * x), "rung {i}");
        }
        // Even the Sun's surface agrees to ~1e-18.
        let sun = scene(1);
        let x = GM_SUN / (SUN_RADIUS * C * C);
        assert!((sun.deficit(0) - x - x * x / 2.0).abs() < 1e-17);
    }

    #[test]
    fn pound_rebka_tower_gives_2_46e_minus_15() {
        let earth = scene(0);
        let rs = earth.rs();
        let shift = deficit(rs, EARTH_RADIUS) - deficit(rs, EARTH_RADIUS + 22.5);
        assert!((shift / 2.46e-15 - 1.0).abs() < 0.01, "shift {shift}");
    }

    #[test]
    fn sirius_b_redshift_is_about_77_km_per_s() {
        let dwarf = scene(2);
        // Redshift of light leaving the surface, seen from far away: z = 1/rate - 1.
        let z = dwarf.deficit(0) / dwarf.rate(0);
        assert!((z * C / 1e3 - 77.0).abs() < 2.0, "{} km/s", z * C / 1e3);
    }

    #[test]
    fn neutron_star_surface_clock_is_about_20_percent_slow() {
        let star = scene(3);
        assert!((star.rate(0) - 0.81).abs() < 0.005, "rate {}", star.rate(0));
    }

    #[test]
    fn rate_at_1_01_schwarzschild_radii_is_0_0995() {
        let hole = scene(4);
        assert!((hole.rate(0) - 0.0995).abs() < 1e-4, "rate {}", hole.rate(0));
        // The hover acceleration grows towards the horizon.
        assert!(hole.hover_acceleration(0) > 50.0 * hole.hover_acceleration(3));
    }

    #[test]
    fn earth_ground_hover_acceleration_is_one_g() {
        let earth = scene(0);
        assert!((earth.hover_acceleration(0) / G0 - 1.0).abs() < 0.01);
    }

    #[test]
    fn pulses_arrive_at_the_far_observer_at_the_redshifted_rate() {
        for index in 0..5 {
            let scene = scene(index);
            let t = 400.0;
            for i in 0..scene.clock_count() {
                // Emission rate is 1 / PULSE_INTERVAL per proper second; the far observer counts
                // rate / PULSE_INTERVAL per second, to within the pulse in flight.
                let got = scene.received(i, t) as f64;
                let expected = (t - scene.crossing_time(i)) * scene.rate(i) / PULSE_INTERVAL;
                assert!((got - expected).abs() <= 1.0, "scene {index} rung {i}: {got} vs {expected}");
            }
        }
    }

    #[test]
    fn frequency_ratio_between_two_clocks_matches_the_rates() {
        let hole = scene(4);
        let rs = hole.rs();
        let (low, high) = (hole.rungs[1].radius, hole.rungs[4].radius);
        let ratio = 1.0 - redshift(rs, low, high);
        assert!((ratio - hole.rate(1) / hole.rate(4)).abs() < 1e-12);
        // Light going down is blueshifted.
        assert!(redshift(rs, high, low) < 0.0);
    }

    #[test]
    fn pulses_move_up_and_slow_down_near_the_mass() {
        let hole = scene(4);
        let rs = hole.rs();
        let radii = hole.radii();
        let mut previous = hole.rungs[0].radius;
        for step in 1..20 {
            let t = hole.crossing_time(0) * step as f64 / 20.0;
            let r = hole.pulse_radius(0, 0, t).unwrap();
            assert!(r > previous);
            previous = r;
        }
        // Near the horizon the coordinate speed (1 - r_s/r) c is tiny: 0.01 c at 1.01 r_s.
        let (r1, r2) = (1.01 * rs, 1.02 * rs);
        let tortoise_step = tortoise(rs, r2) - tortoise(rs, r1);
        assert!(tortoise_step > 10.0 * (r2 - r1), "r* stretches near the horizon");
        // The tortoise inversion round-trips.
        let r = 3.7 * rs;
        let back = radius_from_tortoise(rs, tortoise(rs, r), radii[0], *radii.last().unwrap());
        assert!((back / r - 1.0).abs() < 1e-9);
    }

    #[test]
    fn ladder_position_hits_rungs_and_increases() {
        let radii = [1.0, 2.0, 10.0, 40.0];
        for (i, &r) in radii.iter().enumerate() {
            assert!((ladder_position(&radii, r) - i as f64).abs() < 1e-12);
        }
        assert!((ladder_position(&radii, 20.0_f64.sqrt()) - 1.5).abs() < 1e-12);
        assert!(ladder_position(&radii, 5.0) < ladder_position(&radii, 6.0));
    }

    #[test]
    fn exaggeration_is_one_when_the_lag_is_already_big() {
        assert_eq!(scene(3).exaggeration(), 1.0);
        assert_eq!(scene(4).exaggeration(), 1.0);
        let earth = scene(0).exaggeration();
        assert!(earth > 1e7 && earth < 1e9, "{earth}");
    }

    #[test]
    fn pulses_in_flight_stay_few_at_any_time() {
        for index in 0..5 {
            let scene = scene(index);
            for i in 0..scene.clock_count() {
                for t in [0.0, 0.3, 5.0, 1234.5] {
                    let count = scene.pulses_in_flight(i, t).count();
                    assert!(count <= 6, "scene {index} rung {i} t {t}: {count}");
                }
            }
        }
    }
}
