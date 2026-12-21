use macroquad::prelude::*;

use crate::simulation::Simulation;

use super::text::{label_size, wrap};

// Units: SI (metres, seconds). Clock rates are fractions, offsets are seconds.

/// Speed of light (m/s), exact.
const C: f64 = 299_792_458.0;
/// Earth's GM (m^3/s^2), IERS/WGS84 value.
const GM: f64 = 3.986_004_418e14;
/// Earth's equatorial radius (m), WGS84.
const EARTH_RADIUS: f64 = 6.378_137e6;
/// Earth's rotation rate (rad/s), WGS84 (sidereal day).
const EARTH_SPIN: f64 = 7.292_115e-5;
const DAY: f64 = 86_400.0;

/// An orbiting clock to compare with the one on the ground.
#[derive(Clone, Copy)]
struct Orbit {
    name: &'static str,
    /// Orbit radius from Earth's centre (m).
    radius: f64,
    /// Eccentricity: only the GPS one is non-zero (the periodic relativistic term).
    eccentricity: f64,
    /// Orbit radius on screen in Earth radii. Only GPS is to scale; the others are squeezed
    /// (the Moon is 60 Earth radii away) or stretched (the ISS would skim the surface).
    drawn_radius: f32,
}

const ORBITS: [Orbit; 4] = [
    // GPS: semi-major axis 26 561.75 km (half a sidereal day), e up to ~0.02, 0.01 typical.
    Orbit { name: "GPS satellite", radius: 26_561.75e3, eccentricity: 0.01, drawn_radius: 3.9 },
    // ISS at 400 km altitude.
    Orbit { name: "ISS", radius: EARTH_RADIUS + 400e3, eccentricity: 0.0, drawn_radius: 1.6 },
    // Geostationary: radius 42 164 km.
    Orbit { name: "Geostationary satellite", radius: 42_164e3, eccentricity: 0.0, drawn_radius: 3.4 },
    // The Moon, 384 400 km away, treated as a test clock on a circular orbit.
    Orbit { name: "Moon clock", radius: 384_400e3, eccentricity: 0.0, drawn_radius: 3.9 },
];

/// One orbit takes this many real seconds at playback speed 1.
const ORBIT_SECONDS: f64 = 8.0;

/// Fractional rate of an orbiting clock against a ground clock (positive: the orbiting one runs
/// fast), to first order in 1/c^2: d tau / dt = 1 - GM / (r c^2) - v^2 / (2 c^2) for each clock.
/// Returns (gravity part, speed part); `ground_speed` is the ground clock's speed (m/s).
fn rate_difference(ground_radius: f64, ground_speed: f64, radius: f64) -> (f64, f64) {
    let gravity = GM / (C * C) * (1.0 / ground_radius - 1.0 / radius);
    // Circular orbit: v^2 = GM / r.
    let speed = (ground_speed * ground_speed - GM / radius) / (2.0 * C * C);
    (gravity, speed)
}

/// Eccentric anomaly E from the mean anomaly: Kepler's equation E - e sin E = M (Newton's method).
fn eccentric_anomaly(mean_anomaly: f64, e: f64) -> f64 {
    let mut anomaly = mean_anomaly;
    for _ in 0..8 {
        anomaly -= (anomaly - e * anomaly.sin() - mean_anomaly) / (1.0 - e * anomaly.cos());
    }
    anomaly
}

impl Orbit {
    fn period(&self) -> f64 {
        std::f64::consts::TAU * (self.radius.powi(3) / GM).sqrt()
    }

    /// Ground clock at the equator, which also spins with the Earth.
    fn rates(&self) -> (f64, f64) {
        rate_difference(EARTH_RADIUS, EARTH_SPIN * EARTH_RADIUS, self.radius)
    }

    /// Net fractional rate of the orbiting clock against the ground one.
    fn net_rate(&self) -> f64 {
        let (gravity, speed) = self.rates();
        gravity + speed
    }

    /// Periodic part of the orbiting clock's error (s) from its eccentric orbit:
    /// -2 sqrt(GM a) e sin E / c^2. It is slowest at perigee, so the offset dips after it.
    fn eccentricity_term(&self, t: f64) -> f64 {
        if self.eccentricity == 0.0 {
            return 0.0;
        }
        let mean_anomaly = std::f64::consts::TAU * t / self.period();
        let anomaly = eccentric_anomaly(mean_anomaly, self.eccentricity);
        -2.0 * (GM * self.radius).sqrt() * self.eccentricity * anomaly.sin() / (C * C)
    }

    /// The orbiting clock minus the ground clock after time `t` (s). The factory correction
    /// slows the satellite clock by exactly the net rate, which leaves only the periodic part.
    fn offset(&self, t: f64, factory_corrected: bool) -> f64 {
        let drift = if factory_corrected { 0.0 } else { self.net_rate() * t };
        drift + self.eccentricity_term(t)
    }
}

pub struct GpsClocks {
    orbit: usize,
    /// Time since the start (s).
    t: f64,
    /// Playback speed multiplier.
    speed: f64,
    /// Whether the receiver uses the factory-corrected satellite clock.
    corrected: bool,
}

impl GpsClocks {
    pub fn new() -> Self {
        Self { orbit: 0, t: 0.0, speed: 1.0, corrected: false }
    }

    fn orbit(&self) -> Orbit {
        ORBITS[self.orbit]
    }

    /// What is going on, in words.
    fn caption(&self) -> String {
        let orbit = self.orbit();
        let (gravity, speed) = orbit.rates();
        let per_day = |rate: f64| rate * DAY * 1e6;
        let net = per_day(gravity + speed);
        let why = format!(
            "Up there gravity is weaker, so the clock runs fast (general relativity, {:+.1} us/day), \
             but it also moves at {:.1} km/s, so it runs slow (special relativity, {:+.1} us/day).",
            per_day(gravity),
            (GM / orbit.radius).sqrt() / 1e3,
            per_day(speed)
        );
        let what = match self.orbit {
            0 if self.corrected => format!(
                "The factory tunes GPS clocks to tick slow by exactly the {net:.1} us/day they would \
                 gain, so in orbit they agree with the ground. What is left is a small wobble \
                 (tens of ns) from the slightly elliptical orbit, which receivers correct in software."
            ),
            0 => format!(
                "Net: {net:+.1} us/day. Signals travel 300 m per microsecond, so without correction the \
                 position would drift about 11 km per day. Press C to apply the factory correction."
            ),
            1 => format!(
                "The ISS is low and fast: speed wins, and its clocks fall behind by {:.0} us per day.",
                -net
            ),
            2 => "Geostationary satellites are high and slow: gravity wins.".to_string(),
            _ => "On the Moon's orbit the speed effect is tiny and gravity wins easily.".to_string(),
        };
        let start = if self.t == 0.0 { " Press SPACE to start the clocks." } else { "" };
        format!("{why} {what}{start}")
    }

    /// Distance error of the position fix (m): the signals' travel times are off by the clock error.
    fn position_error(&self) -> f64 {
        C * self.orbit().offset(self.t, self.corrected)
    }

    /// Only GPS is used for navigation, so only it has a factory correction and a position fix.
    fn is_gps(&self) -> bool {
        self.orbit == 0
    }
}

/// A time in readable units: ns, us or ms, with sign.
fn time_text(seconds: f64) -> String {
    let magnitude = seconds.abs();
    if magnitude < 1e-6 {
        format!("{:+.1} ns", seconds * 1e9)
    } else if magnitude < 1e-3 {
        format!("{:+.2} us", seconds * 1e6)
    } else {
        format!("{:+.3} ms", seconds * 1e3)
    }
}

/// A distance in m or km.
fn distance_text(metres: f64) -> String {
    if metres.abs() < 1000.0 {
        format!("{metres:.1} m")
    } else {
        format!("{:.2} km", metres / 1000.0)
    }
}

/// Rounds up to 1, 2 or 5 times a power of ten, for the position inset's scale.
fn nice_scale(value: f64) -> f64 {
    let power = 10f64.powf(value.max(1e-9).log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|step| step * power)
        .find(|&scale| scale >= value)
        .unwrap_or(10.0 * power)
}

impl Simulation for GpsClocks {
    fn step(&mut self, dt: f64) {
        self.t += dt * self.orbit().period() / ORBIT_SECONDS * self.speed;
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
        // The same size as the labels in the other simulations.
        let font = label_size();
        let orbit = self.orbit();
        let (gravity, speed) = orbit.rates();

        // Left: Earth, the orbit, the satellite and the ground station (y down on screen).
        let center = vec2(0.28 * w, 0.6 * h);
        let earth_radius = 0.07 * h;
        draw_circle(center.x, center.y, earth_radius, Color::new(0.1, 0.25, 0.5, 1.0));
        draw_circle_lines(center.x, center.y, earth_radius, 2.0, SKYBLUE);
        let orbit_radius = earth_radius * orbit.drawn_radius;
        draw_circle_lines(center.x, center.y, orbit_radius, 1.0, DARKGRAY);
        let spin_angle = (EARTH_SPIN * self.t) as f32;
        let station = center + earth_radius * vec2(spin_angle.cos(), -spin_angle.sin());
        let angle = (std::f64::consts::TAU * self.t / orbit.period()) as f32;
        let satellite = center + orbit_radius * vec2(angle.cos(), -angle.sin());
        // Signal from the satellite to the ground station.
        draw_line(satellite.x, satellite.y, station.x, station.y, 1.0, Color::new(1.0, 1.0, 0.4, 0.25));
        draw_circle(station.x, station.y, 4.0, GREEN);
        let (body_color, body_radius) = if self.orbit == 3 { (LIGHTGRAY, 0.4 * earth_radius) } else { (ORANGE, 5.0) };
        draw_circle(satellite.x, satellite.y, body_radius, body_color);
        draw_text("ground clock", station.x + 8.0, station.y - 8.0, font, GREEN);
        draw_text(orbit.name, satellite.x + 8.0, satellite.y - 8.0, font, body_color);

        // Right top: the three clocks, as offsets from the ground clock.
        let x = 0.60 * w;
        let uncorrected = orbit.offset(self.t, false);
        let corrected = orbit.offset(self.t, true);
        let gps = self.is_gps();
        let clocks = [
            ("ground clock", 0.0, GREEN, false),
            ("orbiting clock, as is", uncorrected, ORANGE, gps && !self.corrected),
            ("orbiting clock, slowed at the factory", corrected, SKYBLUE, gps && self.corrected),
        ];
        let top = 0.17 * h;
        draw_text("how far each clock is ahead of the ground clock", x, top, font, GRAY);
        for (i, (label, offset, color, used)) in clocks.into_iter().take(if gps { 3 } else { 2 }).enumerate() {
            let y = top + (1.8 + 1.6 * i as f32) * font;
            draw_text(label, x, y, font, LIGHTGRAY);
            let text = if i == 0 { "reference".to_string() } else { time_text(offset) };
            draw_text(&text, x + 0.2 * w, y, 1.3 * font, color);
            if used {
                draw_text("< used by receiver", x + 0.28 * w, y, font, YELLOW);
            }
        }

        // Right middle: bars for the gravity, speed and net rate difference, in us per day.
        let bars = [
            ("weaker gravity (GR)", gravity * DAY * 1e6, SKYBLUE),
            ("orbital speed (SR)", speed * DAY * 1e6, ORANGE),
            ("total", (gravity + speed) * DAY * 1e6, WHITE),
        ];
        let (bar_x, bar_w, bar_y, bar_h) = (x, 0.35 * w, 0.17 * h + 7.5 * font, 0.25 * h);
        let zero = bar_y + bar_h / 2.0;
        let largest = bars.iter().map(|bar| bar.1.abs()).fold(1e-9, f64::max);
        draw_text("how fast the orbiting clock gains (+) or loses (-), us per day", bar_x, bar_y - 6.0, font, GRAY);
        draw_rectangle_lines(bar_x, bar_y, bar_w, bar_h, 1.0, DARKGRAY);
        draw_line(bar_x, zero, bar_x + bar_w, zero, 1.0, GRAY);
        for (i, (label, value, color)) in bars.into_iter().enumerate() {
            let left = bar_x + bar_w * (0.1 + 0.3 * i as f32);
            let height = (0.40 * bar_h as f64 * value / largest) as f32;
            draw_rectangle(left, zero.min(zero - height), 0.2 * bar_w, height.abs(), color);
            let text_y = if value >= 0.0 { zero - height - 5.0 } else { zero - height + font };
            draw_text(format!("{value:+.1}"), left, text_y, font, color);
            draw_text(label, left, bar_y + bar_h + 1.2 * font, font, color);
        }

        let keys = "1-4 GPS / ISS / geostationary / Moon   C factory correction   UP/DOWN speed   R restart";
        draw_text(keys, 20.0, h - 52.0, font, GRAY);
        if !gps {
            return;
        }

        // Right bottom: where the receiver thinks it is. The scale zooms to fit the error.
        let error = self.position_error();
        let scale = nice_scale(error.abs() * 1.2);
        let inset = 0.22 * h;
        let (inset_x, inset_y) = (x + 0.02 * w, 0.99 * h - inset);
        let middle = vec2(inset_x + inset / 2.0, inset_y + inset / 2.0);
        draw_rectangle_lines(inset_x, inset_y, inset, inset, 1.0, DARKGRAY);
        draw_circle_lines(middle.x, middle.y, inset / 2.0, 1.0, DARKGRAY);
        draw_line(inset_x, middle.y, inset_x + inset, middle.y, 1.0, DARKGRAY);
        draw_line(middle.x, inset_y, middle.x, inset_y + inset, 1.0, DARKGRAY);
        // The error points in one fixed direction (up and to the right), 35 degrees above east.
        let direction = vec2(0.82, -0.57);
        let fix = middle + direction * (error / scale) as f32 * (inset / 2.0);
        draw_line(middle.x, middle.y, fix.x, fix.y, 1.0, RED);
        draw_circle(middle.x, middle.y, 5.0, GREEN);
        draw_circle(fix.x, fix.y, 5.0, RED);
        let text_x = inset_x + inset + 10.0;
        draw_text("where the receiver is (green)", text_x, inset_y + font, font, GREEN);
        draw_text("and where GPS says it is (red)", text_x, inset_y + 2.2 * font, font, RED);
        draw_text(format!("off by {}", distance_text(error.abs())), text_x, middle.y + font, 1.3 * font, RED);
        draw_text(format!("circle radius: {}", distance_text(scale)), text_x, inset_y + inset, font, GRAY);
    }

    fn handle_input(&mut self) {
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4];
        for (orbit, key) in keys.into_iter().enumerate() {
            if is_key_pressed(key) {
                self.orbit = orbit;
                self.t = 0.0;
            }
        }
        if is_key_pressed(KeyCode::C) {
            self.corrected = !self.corrected;
        }
        if is_key_pressed(KeyCode::R) {
            self.t = 0.0;
        }
        if is_key_pressed(KeyCode::Up) {
            self.speed = (self.speed * 2.0).min(8.0);
        }
        if is_key_pressed(KeyCode::Down) {
            self.speed = (self.speed / 2.0).max(0.125);
        }
    }

    fn hud(&self) -> Vec<String> {
        let orbit = self.orbit();
        let note = if self.orbit == 0 { "" } else { " (orbit drawn not to scale)" };
        let mut lines = vec![format!(
            "{}, {:.0} km up{}   {:.3} days elapsed, {}x",
            orbit.name,
            (orbit.radius - EARTH_RADIUS) / 1e3,
            note,
            self.t / DAY,
            self.speed
        )];
        lines.extend(wrap(&self.caption()));
        lines
    }

    fn describe(&self) -> String {
        "Why GPS needs relativity: an orbiting atomic clock compared with one on the ground at the\n\
         equator. SI units. Weak-field relativity to first order in 1/c^2: each clock ticks at\n\
         d tau / dt = 1 - GM / (r c^2) - v^2 / (2 c^2) against a far-away clock.\n\
         Two effects compete: higher up, gravity's slowing is weaker, so the satellite clock runs fast\n\
         (general relativity); but it moves fast in orbit, so it runs slow (special relativity, time\n\
         dilation). The ground clock also moves with Earth's spin (465 m/s at the equator).\n\
         GPS (26 562 km from Earth's centre, period half a sidereal day): +45.7 us/day from gravity,\n\
         -7.2 us/day from speed, net +38.5 us/day. Since a receiver turns time into distance at c,\n\
         an uncorrected clock would put positions off by about 11 km per day, growing all the time.\n\
         The real fix: satellite clocks are set slow in the factory by 4.465e-10 (C toggles this\n\
         correction here). What remains is a small periodic term from the slightly eccentric orbit\n\
         (e = 0.01 here; -2 sqrt(GM a) e sin E / c^2, about 23 ns peak), which receivers correct in\n\
         software.\n\
         Other orbits for comparison: the ISS (400 km up) runs slow, because speed wins; a geostationary\n\
         satellite and a clock on the Moon's orbit run fast. The two effects cancel at an orbit radius\n\
         of about 1.5 Earth radii. Only the GPS orbit is drawn to scale.\n\
         Display: both clocks, the accumulated offset, rate bars for the gravity and speed parts, and for\n\
         GPS the position error a receiver would make. One orbit takes 8 s of real time at 1x.\n\
         Keys: 1-4 choose the orbit (GPS, ISS, geostationary, Moon), C toggles the factory correction,\n\
         R restarts, UP/DOWN change the playback speed (0.125x to 8x). It never ends."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let orbit = self.orbit();
        let (gravity, speed) = orbit.rates();
        let per_day = |rate: f64| rate * DAY * 1e6;
        let mut lines = vec![
            format!("orbit = {}, radius {:.0} km, period {:.2} h", orbit.name, orbit.radius / 1e3, orbit.period() / 3600.0),
            format!("elapsed = {:.4} days", self.t / DAY),
            format!(
                "orbiting clock rate vs ground: gravity {:+.2} us/day, speed {:+.2} us/day, net {:+.2} us/day",
                per_day(gravity),
                per_day(speed),
                per_day(gravity + speed)
            ),
            format!("factory correction = {}", if self.corrected { "on" } else { "off" }),
            format!("current clock offset = {:+.3} us", orbit.offset(self.t, self.corrected) * 1e6),
        ];
        if self.is_gps() {
            lines.push(format!("GPS position error from the offset = {:.3} km", self.position_error() / 1e3));
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GPS: Orbit = ORBITS[0];
    const ISS: Orbit = ORBITS[1];

    fn us_per_day(rate: f64) -> f64 {
        rate * DAY * 1e6
    }

    #[test]
    fn gps_net_drift_is_38_5_us_per_day() {
        let (gravity, speed) = GPS.rates();
        assert!((us_per_day(gravity) - 45.7).abs() < 0.2, "gravity {}", us_per_day(gravity));
        assert!((us_per_day(speed) + 7.2).abs() < 0.3, "speed {}", us_per_day(speed));
        assert!((us_per_day(GPS.net_rate()) - 38.5).abs() < 0.5);
        // The factory offset: 4.465e-10, i.e. 10.23 MHz becomes 10.22999999543 MHz.
        assert!((GPS.net_rate() - 4.465e-10).abs() < 0.02e-10);
    }

    #[test]
    fn gps_orbit_is_half_a_sidereal_day() {
        assert!((GPS.period() - 43_082.0).abs() < 10.0, "period {}", GPS.period());
    }

    #[test]
    fn uncorrected_position_error_is_about_11_km_per_day() {
        let error = C * GPS.offset(DAY, false);
        assert!((error / 1000.0 - 11.4).abs() < 0.4, "error {error}");
    }

    #[test]
    fn effects_cancel_at_one_and_a_half_earth_radii() {
        let ground = EARTH_RADIUS;
        let net = |radius: f64| {
            let (gravity, speed) = rate_difference(ground, 0.0, radius);
            gravity + speed
        };
        assert!(net(1.5 * ground).abs() < 1e-20);
        assert!(net(1.4 * ground) < 0.0);
        assert!(net(1.6 * ground) > 0.0);
        // About 3200 km altitude.
        assert!((0.5 * ground / 1e3 - 3200.0).abs() < 50.0);
    }

    #[test]
    fn iss_clock_runs_slow() {
        let (gravity, speed) = ISS.rates();
        assert!((us_per_day(gravity) - 3.5).abs() < 0.2, "gravity {}", us_per_day(gravity));
        assert!((us_per_day(speed) + 28.3).abs() < 0.3, "speed {}", us_per_day(speed));
        assert!((us_per_day(ISS.net_rate()) + 25.0).abs() < 1.0);
    }

    #[test]
    fn geostationary_and_moon_clocks_run_fast() {
        assert!(ORBITS[2].net_rate() > 0.0);
        assert!(ORBITS[3].net_rate() > 0.0);
    }

    #[test]
    fn eccentricity_term_is_about_23_ns_and_stays_bounded() {
        let largest = (0..1000)
            .map(|i| GPS.eccentricity_term(GPS.period() * i as f64 / 1000.0).abs())
            .fold(0.0, f64::max);
        assert!((largest * 1e9 - 22.9).abs() < 0.5, "largest {}", largest * 1e9);
        // Corrected clock: no secular drift left.
        assert!(GPS.offset(10.0 * DAY, true).abs() < 25e-9);
    }

    #[test]
    fn kepler_equation_is_solved() {
        let (mean, e) = (1.2, 0.3);
        let anomaly = eccentric_anomaly(mean, e);
        assert!((anomaly - e * anomaly.sin() - mean).abs() < 1e-12);
    }

    #[test]
    fn nice_scale_rounds_up_to_1_2_5() {
        assert_eq!(nice_scale(0.8), 1.0);
        assert_eq!(nice_scale(1.3), 2.0);
        assert_eq!(nice_scale(3.0), 5.0);
        assert_eq!(nice_scale(7.0), 10.0);
    }
}
