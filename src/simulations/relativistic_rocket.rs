use macroquad::prelude::*;

use crate::simulation::Simulation;

use super::text::wrap;

// Units: c = 1, time in years, distance in light-years.

/// 1 g in ly/yr^2: 9.80665 m/s^2 * (1 yr)^2 / (1 ly), with 1 yr = 365.25 d and 1 ly = 9.4607e15 m.
const G: f64 = 1.0323;

/// Real seconds the whole trip takes at playback speed 1.
const TRIP_SECONDS: f64 = 30.0;

/// Distance scale of the log bar (ly): the bar position is log10(1 + d / BAR_ORIGIN).
/// It is small so that the ship starts moving on the bar right away.
const BAR_ORIGIN: f64 = 1e-3;

/// A place to fly to.
#[derive(Clone, Copy)]
struct Destination {
    name: &'static str,
    /// Distance from Earth in light-years.
    distance: f64,
}

const DESTINATIONS: [Destination; 5] = [
    // Distances: Alpha Centauri 4.37 ly, Vega 25 ly, galactic centre ~26 000 ly,
    // Andromeda ~2.5 million ly.
    Destination { name: "Alpha Centauri", distance: 4.37 },
    Destination { name: "Vega", distance: 25.0 },
    Destination { name: "Galactic centre", distance: 26_000.0 },
    Destination { name: "Andromeda", distance: 2.5e6 },
    // Comoving radius of the observable universe, ~46.5 billion ly. The expansion of the
    // universe is ignored: this is just flat-space hyperbolic motion over that distance.
    Destination { name: "Edge of the universe", distance: 4.65e10 },
];

/// Proper accelerations to cycle through, in units of g.
const ACCELERATIONS: [f64; 3] = [1.0, 2.0, 0.1];

/// Where the ship is at a given moment of the trip.
#[derive(Clone, Copy)]
struct State {
    /// Earth time since departure, years.
    t: f64,
    /// Distance from Earth, light-years.
    x: f64,
    /// Rapidity: beta = tanh(phi), gamma = cosh(phi).
    phi: f64,
}

/// Accelerate at constant proper acceleration `a` for half the distance, flip, decelerate
/// at the same rate and arrive at rest. Everything is exact (hyperbolic motion).
struct Trip {
    /// Proper acceleration in ly/yr^2.
    a: f64,
    distance: f64,
}

impl Trip {
    /// Rapidity reached at the flip. From x = (cosh(phi) - 1) / a at x = d / 2.
    fn phi_max(&self) -> f64 {
        (1.0 + self.a * self.distance / 2.0).acosh()
    }

    /// Time on board for the whole trip: phi = a tau, twice phi_max.
    fn tau_total(&self) -> f64 {
        2.0 * self.phi_max() / self.a
    }

    /// Earth time for the whole trip: t = sinh(a tau) / a for each half.
    fn t_total(&self) -> f64 {
        2.0 * self.phi_max().sinh() / self.a
    }

    /// The state after ship time `tau`. The second half mirrors the first one in time.
    fn at(&self, tau: f64) -> State {
        let tau = tau.clamp(0.0, self.tau_total());
        if tau <= self.tau_total() / 2.0 {
            let phi = self.a * tau;
            State { t: phi.sinh() / self.a, x: (phi.cosh() - 1.0) / self.a, phi }
        } else {
            let phi = self.a * (self.tau_total() - tau); // decelerating: rapidity falls back to 0
            State {
                t: self.t_total() - phi.sinh() / self.a,
                x: self.distance - (phi.cosh() - 1.0) / self.a,
                phi,
            }
        }
    }
}

pub struct RelativisticRocket {
    destination: usize,
    acceleration: usize,
    trip: Trip,
    /// Ship (proper) time since departure, years.
    tau: f64,
    /// Playback speed multiplier.
    speed: f64,
}

impl RelativisticRocket {
    pub fn new() -> Self {
        Self::scene(0, 0, 1.0)
    }

    fn scene(destination: usize, acceleration: usize, speed: f64) -> Self {
        let trip = Trip {
            a: G * ACCELERATIONS[acceleration],
            distance: DESTINATIONS[destination].distance,
        };
        Self { destination, acceleration, trip, tau: 0.0, speed }
    }

    fn arrived(&self) -> bool {
        self.tau >= self.trip.tau_total()
    }

    fn now(&self) -> State {
        self.trip.at(self.tau)
    }

    /// Position (0 to 1) along the log distance bar.
    /// What is happening on the trip, in words.
    fn caption(&self) -> String {
        let now = self.now();
        let g = ACCELERATIONS[self.acceleration];
        let half = self.trip.tau_total() / 2.0;
        if self.tau == 0.0 {
            format!(
                "The ship accelerates at a steady {g} g, as comfortable as standing on Earth, for \
                 the first half of the trip, then turns around and brakes for the second half. \
                 Press SPACE to launch."
            )
        } else if self.arrived() {
            format!(
                "Arrived, at rest, after {} years on board, while {} years passed on Earth. Nobody \
                 who waved goodbye would be there to meet the crew.",
                big(self.trip.tau_total()),
                big(self.trip.t_total())
            )
        } else if self.tau < half {
            format!(
                "Accelerating at {g} g. The speed creeps toward c but never reaches it. Yet the \
                 trip keeps getting shorter for the crew: their clocks now run {}x slow, so each \
                 year on board covers {} light-years.",
                big(now.phi.cosh()),
                big(now.phi.sinh())
            )
        } else {
            format!(
                "Past halfway the ship has turned around and brakes at {g} g, mirroring the first \
                 half. Speed now {:.6}c.",
                now.phi.tanh()
            )
        }
    }

    fn bar_position(&self, distance: f64) -> f32 {
        let scale = |d: f64| (1.0 + d / BAR_ORIGIN).log10();
        (scale(distance) / scale(self.trip.distance)) as f32
    }
}

/// 1 - tanh(phi) without the cancellation: 2 / (e^(2 phi) + 1).
fn one_minus_beta(phi: f64) -> f64 {
    2.0 / ((2.0 * phi).exp() + 1.0)
}

/// A number of years or light-years in readable form.
fn big(value: f64) -> String {
    if value < 1e4 {
        format!("{value:.2}")
    } else if value < 1e6 {
        format!("{value:.0}")
    } else if value < 1e9 {
        format!("{:.2} million", value / 1e6)
    } else if value < 1e12 {
        format!("{:.2} billion", value / 1e9)
    } else {
        format!("{value:.2e}")
    }
}

/// Mass ratio m0/m1 of a perfect photon rocket whose burns give rapidity `phi` each (twice).
/// Each burn needs m0/m1 = e^phi, because a photon rocket has exhaust speed c.
fn mass_ratio(phi_max: f64) -> String {
    let log10 = 2.0 * phi_max / std::f64::consts::LN_10;
    if log10 < 4.0 {
        format!("{:.0}", 10f64.powf(log10))
    } else {
        format!("10^{log10:.1}")
    }
}

/// Draws a line plot of `value(u)` for u in 0..1 inside the box, brighter up to `now`.
fn plot(x: f32, y: f32, w: f32, h: f32, now: f64, color: Color, value: impl Fn(f64) -> f64) {
    draw_rectangle_lines(x, y, w, h, 1.0, DARKGRAY);
    let samples = 160;
    let point = |u: f64| vec2(x + w * u as f32, y + h * (1.0 - value(u).clamp(0.0, 1.0) as f32));
    for i in 0..samples {
        let (u0, u1) = (i as f64 / samples as f64, (i + 1) as f64 / samples as f64);
        let (a, b) = (point(u0), point(u1));
        let shade = if u1 <= now { color } else { Color::new(color.r, color.g, color.b, 0.25) };
        draw_line(a.x, a.y, b.x, b.y, 2.0, shade);
    }
    let p = point(now);
    draw_circle(p.x, p.y, 5.0, WHITE);
}

impl Simulation for RelativisticRocket {
    fn step(&mut self, dt: f64) {
        // The whole trip takes TRIP_SECONDS of real time at speed 1, whatever its length in years.
        let rate = self.trip.tau_total() / TRIP_SECONDS * self.speed;
        self.tau = (self.tau + rate * dt).min(self.trip.tau_total());
    }

    // The trip ends by holding the final state, not by locking the sim, so the scene keys keep working.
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
        // Grows with the window, but not without limit on a big screen.
        let font = (18.0 * h / 600.0).min(28.0);
        let now = self.now();
        let u = self.tau / self.trip.tau_total();
        let flip = self.tau > self.trip.tau_total() / 2.0;
        let ship_color = if flip { SKYBLUE } else { ORANGE };

        // Two big clocks, top right.
        let clocks = [
            ("SHIP", self.tau, ORANGE),
            ("EARTH", now.t, SKYBLUE),
        ];
        // Below the HUD (about 130 px), stacked by font size so they follow the window.
        let mut top = 130.0 + font;
        for (label, years, color) in clocks {
            draw_text(label, w * 0.64, top, 1.2 * font, GRAY);
            let text = format!("{} yr", big(years));
            let size = measure_text(&text, None, (2.2 * font) as u16, 1.0);
            draw_text(&text, w - 20.0 - size.width, top + 2.2 * font, 2.2 * font, color);
            top += 3.8 * font;
        }
        // Live numbers under the clocks.
        let stats = [
            format!("speed {:.6}c   (1 - v/c = {:.1e})", now.phi.tanh(), one_minus_beta(now.phi)),
            format!("gamma {}: one ship year = {} Earth years", big(now.phi.cosh()), big(now.phi.cosh())),
            format!("covered {} of {} ly", big(now.x), big(self.trip.distance)),
            format!("photon-rocket fuel: {} kg per kg of ship", mass_ratio(self.trip.phi_max())),
        ];
        for line in &stats {
            draw_text(line, w * 0.64, top, 0.9 * font, GRAY);
            top += 1.2 * font;
        }

        // Log distance bar from Earth to the destination.
        let (x0, x1, y) = (0.07 * w, 0.93 * w, 0.57 * h);
        let at = |position: f32| x0 + (x1 - x0) * position;
        draw_line(x0, y, x1, y, 2.0, DARKGRAY);
        let ship_x = at(self.bar_position(now.x));
        let flip_x = at(self.bar_position(self.trip.distance / 2.0));
        draw_line(x0, y, ship_x.min(flip_x), y, 5.0, ORANGE);
        if ship_x > flip_x {
            draw_line(flip_x, y, ship_x, y, 5.0, SKYBLUE);
        }
        draw_circle(x0, y, 7.0, GREEN);
        draw_text("Earth", x0 - 0.5 * font, y + 2.6 * font, font, GREEN);
        // Powers of ten in light-years.
        let mut k = 0;
        while 10f64.powi(k) <= self.trip.distance {
            let x = at(self.bar_position(10f64.powi(k)));
            draw_line(x, y - 4.0, x, y + 4.0, 1.0, GRAY);
            let label = if k < 3 { format!("{}", 10i32.pow(k as u32)) } else { format!("1e{k}") };
            draw_text(&label, x - 0.4 * font, y + 1.6 * font, 0.9 * font, GRAY);
            k += 1;
        }
        draw_text("ly", x1 + 0.5 * font, y + 1.6 * font, 0.9 * font, GRAY);
        draw_line(flip_x, y - 8.0, flip_x, y + 8.0, 2.0, WHITE);
        draw_text("halfway: flip and brake", flip_x - 0.8 * font, y + 3.4 * font, 0.9 * font, WHITE);
        // Landmarks, staggered on two levels so neighbouring names don't overlap.
        let mut level = 0;
        for place in DESTINATIONS.iter().filter(|place| place.distance <= self.trip.distance * 1.0001) {
            let x = at(self.bar_position(place.distance));
            let label_y = y - (1.4 + 1.6 * level as f32) * font;
            draw_line(x, y, x, label_y + 4.0, 1.0, GRAY);
            let width = measure_text(place.name, None, font as u16, 1.0).width;
            let left = if x + width / 2.0 > w - 10.0 { w - 10.0 - width } else { x - width / 2.0 };
            draw_text(place.name, left, label_y, font, WHITE);
            level = 1 - level;
        }
        // The ship: a triangle pointing along the bar.
        let r = 0.6 * font;
        draw_triangle(vec2(ship_x + r, y), vec2(ship_x - r, y - r), vec2(ship_x - r, y + r), ship_color);

        // Plots: gamma on a log scale, and Earth time against ship time on a log scale.
        let (plot_y, plot_h, plot_w) = (0.72 * h, 0.18 * h, 0.40 * w);
        let tau_total = self.trip.tau_total();
        let gamma_max_log = self.trip.phi_max().cosh().log10().max(1e-9);
        let t_scale = (1.0 + self.trip.t_total()).log10();
        draw_text("time dilation factor gamma (log scale) against ship years", 0.07 * w, plot_y - 6.0, font, GRAY);
        plot(0.07 * w, plot_y, plot_w, plot_h, u, ORANGE, |u| {
            self.trip.at(u * tau_total).phi.cosh().log10() / gamma_max_log
        });
        draw_text("Earth years (blue, log scale) against ship years", 0.55 * w, plot_y - 6.0, font, GRAY);
        plot(0.55 * w, plot_y, plot_w, plot_h, u, GRAY, |u| (1.0 + u * tau_total).log10() / t_scale);
        plot(0.55 * w, plot_y, plot_w, plot_h, u, SKYBLUE, |u| {
            (1.0 + self.trip.at(u * tau_total).t).log10() / t_scale
        });
        // Axis ends.
        let small = 0.8 * font;
        let below = plot_y + plot_h + 1.1 * small;
        for x in [0.07 * w, 0.55 * w] {
            draw_text("0", x, below, small, GRAY);
            let end = format!("{} ship years", big(tau_total));
            let width = measure_text(&end, None, small as u16, 1.0).width;
            draw_text(&end, x + plot_w - width, below, small, GRAY);
        }
        draw_text(big(self.trip.phi_max().cosh()), 0.07 * w + 6.0, plot_y + small, small, ORANGE);
        draw_text(format!("{} yr", big(self.trip.t_total())), 0.55 * w + 6.0, plot_y + small, small, SKYBLUE);
        draw_text("grey: if Earth's clock ran like the ship's", 0.55 * w + 6.0, plot_y + plot_h - 6.0, small, GRAY);
        draw_text(
            "1-5 destination   A acceleration   UP/DOWN playback speed   R restart",
            20.0,
            h - 52.0,
            0.9 * font,
            GRAY,
        );
    }

    fn handle_input(&mut self) {
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5];
        for (destination, key) in keys.into_iter().enumerate() {
            if is_key_pressed(key) {
                *self = Self::scene(destination, self.acceleration, self.speed);
            }
        }
        if is_key_pressed(KeyCode::A) {
            let next = (self.acceleration + 1) % ACCELERATIONS.len();
            *self = Self::scene(self.destination, next, self.speed);
        }
        if is_key_pressed(KeyCode::R) {
            *self = Self::scene(self.destination, self.acceleration, self.speed);
        }
        if is_key_pressed(KeyCode::Up) {
            self.speed = (self.speed * 2.0).min(16.0);
        }
        if is_key_pressed(KeyCode::Down) {
            self.speed = (self.speed / 2.0).max(0.125);
        }
    }

    fn hud(&self) -> Vec<String> {
        let destination = DESTINATIONS[self.destination];
        let note = if self.destination == DESTINATIONS.len() - 1 { " (ignoring the expansion of space)" } else { "" };
        let mut lines = vec![format!(
            "To {}, {} ly away{}, at {} g   playback {}x",
            destination.name,
            big(destination.distance),
            note,
            ACCELERATIONS[self.acceleration],
            self.speed
        )];
        lines.extend(wrap(&self.caption()));
        lines
    }

    fn describe(&self) -> String {
        "A rocket that accelerates at constant proper acceleration (what the crew feels, 1 g by default)\n\
         for half the way, flips, and decelerates for the other half, arriving at rest. Special\n\
         relativity, c = 1, years and light-years; 1 g = 1.03 ly/yr^2. Everything is exact (hyperbolic\n\
         motion): rapidity phi = a tau, beta = tanh phi, gamma = cosh phi, Earth time t = sinh(phi) / a,\n\
         distance x = (cosh(phi) - 1) / a.\n\
         The point: the speed never reaches c, but the crew's own time grows only logarithmically with\n\
         distance. At 1 g: Alpha Centauri (4.37 ly) takes about 3.6 years on board and 6 on Earth;\n\
         the galactic centre (26 000 ly) about 20 years on board; Andromeda (2.5 million ly) about 28;\n\
         the edge of the observable universe (46.5 billion ly comoving, ignoring cosmic expansion) only\n\
         about 48 years on board, while tens of billions of years pass on Earth.\n\
         Display: the ship's clock and Earth's clock, speed and gamma, and a logarithmic distance bar\n\
         from Earth to the destination. The playback runs in ship time, about 30 s per trip at 1x.\n\
         Not modelled: fuel (the rocket equation makes this wildly impractical), cosmic expansion,\n\
         interstellar dust, the crew's survival.\n\
         Keys: 1-5 choose the destination (Alpha Centauri, Vega, galactic centre, Andromeda, edge of the\n\
         universe); A cycles the acceleration (1 g, 2 g, 0.1 g); R restarts; UP/DOWN change the playback\n\
         speed (0.125x to 16x). The final state stays on screen after arrival."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let now = self.now();
        let destination = DESTINATIONS[self.destination];
        vec![
            format!("destination = {} at {} ly", destination.name, destination.distance),
            format!("proper acceleration = {} g", ACCELERATIONS[self.acceleration]),
            format!("ship time = {:.3} years of {:.3}", self.tau, self.trip.tau_total()),
            format!("Earth time = {:.4e} years (trip total {:.4e})", now.t, self.trip.t_total()),
            format!("distance from Earth = {:.4e} ly", now.x),
            format!("rapidity = {:.3}, gamma = {:.4e}, 1 - beta = {:.3e}", now.phi, now.phi.cosh(), one_minus_beta(now.phi)),
            format!("phase = {}", if self.arrived() { "arrived" } else if self.tau < self.trip.tau_total() / 2.0 { "accelerating" } else { "decelerating" }),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trip(distance: f64) -> Trip {
        Trip { a: G, distance }
    }

    #[test]
    fn small_tau_is_newtonian() {
        let state = trip(1e6).at(1e-3);
        assert!((state.x - G * 1e-6 / 2.0).abs() < 1e-9 * G);
        assert!((state.t - 1e-3).abs() < 1e-9);
    }

    #[test]
    fn alpha_centauri_at_one_g() {
        let trip = trip(4.37);
        assert!((trip.tau_total() - 3.58).abs() < 0.02, "tau = {}", trip.tau_total());
        assert!((trip.t_total() - 6.0).abs() < 0.05, "t = {}", trip.t_total());
    }

    #[test]
    fn far_destinations_at_one_g() {
        // Galactic centre ~20 yr, Andromeda ~28.6 yr aboard.
        assert!((trip(26_000.0).tau_total() - 19.8).abs() < 0.2);
        assert!((trip(2.5e6).tau_total() - 28.6).abs() < 0.2);
        // Earth time is a bit more than the distance (the ship cruises at nearly c).
        assert!((trip(2.5e6).t_total() / 2.5e6 - 1.0).abs() < 1e-3);
    }

    #[test]
    fn trip_ends_at_the_destination_at_rest() {
        let trip = trip(25.0);
        let end = trip.at(trip.tau_total());
        assert!((end.x - 25.0).abs() < 1e-9);
        assert!((end.t - trip.t_total()).abs() < 1e-9);
        assert!(end.phi.abs() < 1e-12);
        let flip = trip.at(trip.tau_total() / 2.0);
        assert!((flip.x - 12.5).abs() < 1e-9);
    }

    #[test]
    fn integrating_constant_rapidity_growth_matches_closed_form() {
        // d phi / d tau = a; dt/dtau = cosh(phi), dx/dtau = sinh(phi). Midpoint rule.
        let a = G;
        let tau_end = 5.0;
        let n = 100_000;
        let dtau = tau_end / n as f64;
        let (mut t, mut x, mut phi) = (0.0, 0.0, 0.0);
        for _ in 0..n {
            let mid = phi + a * dtau / 2.0;
            t += mid.cosh() * dtau;
            x += mid.sinh() * dtau;
            phi += a * dtau;
        }
        let exact = Trip { a, distance: 1e9 }.at(tau_end);
        assert!((t - exact.t).abs() < 1e-6 * exact.t);
        assert!((x - exact.x).abs() < 1e-6 * exact.x);
        assert!((phi - exact.phi).abs() < 1e-9);
    }

    #[test]
    fn one_minus_beta_matches_direct_value() {
        let phi: f64 = 2.0;
        assert!((one_minus_beta(phi) - (1.0 - phi.tanh())).abs() < 1e-12);
    }
}
