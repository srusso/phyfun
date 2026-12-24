use macroquad::prelude::*;

use crate::simulation::Simulation;

use super::text::{draw_label_px, draw_labels, label, label_size, wrap};

// Units: c = 1, time in years, distance in light-years.

/// 1 g in ly/yr^2: 9.80665 m/s^2 * (1 yr)^2 / (1 ly), with 1 yr = 365.25 d and 1 ly = 9.4607e15 m.
const G: f64 = 1.0323;

/// Real seconds the whole trip takes at the default speed.
const TRIP_SECONDS: f64 = 30.0;
/// Real seconds the trip stops at the turnaround and when home sees it, so the caption can be read.
const DWELL: f64 = 3.0;

/// One piece of the traveller's worldline with constant proper acceleration `accel`
/// (the rate of change of rapidity per unit of proper time; 0 means coasting).
/// Everything is exact: no numerical integration is needed.
#[derive(Clone, Copy)]
struct Segment {
    tau0: f64,
    t0: f64,
    x0: f64,
    phi0: f64,
    accel: f64,
    dtau: f64,
}

/// A point on the traveller's worldline.
#[derive(Clone, Copy)]
struct Event {
    tau: f64,
    t: f64,
    x: f64,
    /// Rapidity, so velocity = tanh(phi) and gamma = cosh(phi).
    phi: f64,
}

impl Event {
    fn beta(&self) -> f64 {
        self.phi.tanh()
    }

    fn gamma(&self) -> f64 {
        self.phi.cosh()
    }
}

impl Segment {
    /// The event a proper time `s` into this segment.
    /// dt/dtau = cosh(phi), dx/dtau = sinh(phi), phi = phi0 + accel * s.
    fn at(&self, s: f64) -> Event {
        let phi = self.phi0 + self.accel * s;
        let (t, x) = if self.accel == 0.0 {
            (self.t0 + s * phi.cosh(), self.x0 + s * phi.sinh())
        } else {
            (
                self.t0 + (phi.sinh() - self.phi0.sinh()) / self.accel,
                self.x0 + (phi.cosh() - self.phi0.cosh()) / self.accel,
            )
        };
        Event { tau: self.tau0 + s, t, x, phi }
    }

    fn end(&self) -> Event {
        self.at(self.dtau)
    }
}

/// The traveller's whole journey, as a chain of segments starting at the origin.
struct Trip {
    segments: Vec<Segment>,
}

impl Trip {
    /// Appends a segment that starts where the trip so far ends, with rapidity `phi0`.
    /// Rapidity jumps are allowed: that is an instantaneous change of velocity.
    fn push(&mut self, phi0: f64, accel: f64, dtau: f64) {
        let start = self.segments.last().map_or(
            Event { tau: 0.0, t: 0.0, x: 0.0, phi: 0.0 },
            |segment| segment.end(),
        );
        self.segments.push(Segment { tau0: start.tau, t0: start.t, x0: start.x, phi0, accel, dtau });
    }

    /// Out and back at constant speed `beta` to a star `distance` away, turning around instantly.
    fn instant(distance: f64, beta: f64) -> Self {
        let phi = beta.atanh();
        let leg = distance / phi.sinh(); // proper time per leg
        let mut trip = Trip { segments: Vec::new() };
        trip.push(phi, 0.0, leg);
        trip.push(-phi, 0.0, leg);
        trip
    }

    /// Out and back with proper acceleration `a`: accelerate, coast at `beta`, decelerate and
    /// reverse at the star, coast home, brake. The star is where the traveller stops moving away.
    fn accelerated(distance: f64, a: f64, beta: f64) -> Self {
        let phi = beta.atanh();
        let burn = phi / a;
        // Distance covered while getting up to speed (hyperbolic motion).
        let burn_distance = (phi.cosh() - 1.0) / a;
        let coast = ((distance - 2.0 * burn_distance) / phi.sinh()).max(0.0);
        let mut trip = Trip { segments: Vec::new() };
        trip.push(0.0, a, burn);
        trip.push(phi, 0.0, coast);
        trip.push(phi, -a, 2.0 * burn);
        trip.push(-phi, 0.0, coast);
        trip.push(-phi, a, burn);
        trip
    }

    fn end(&self) -> Event {
        self.segments.last().expect("a trip has segments").end()
    }

    /// Total coordinate time (the stay-at-home twin's age at the reunion).
    fn t_end(&self) -> f64 {
        self.end().t
    }

    /// Total proper time (the traveller's age at the reunion).
    fn tau_end(&self) -> f64 {
        self.end().tau
    }

    /// The turnaround at the star. Every trip is symmetric in time, so it is halfway in both
    /// coordinate and proper time.
    fn turnaround(&self) -> Event {
        self.at_tau(self.tau_end() / 2.0)
    }

    /// The traveller just before and just after turning around: where the rapidity goes from +cruise
    /// to -cruise, in one jump (instant trip) or during a burn (1 g trips).
    fn turning(&self) -> (Event, Event) {
        let s = &self.segments;
        if let Some(burn) = s.iter().find(|segment| segment.phi0 > 0.0 && segment.end().phi < 0.0) {
            return (burn.at(0.0), burn.end());
        }
        let jump = s.windows(2).find(|pair| pair[0].end().phi > 0.0 && pair[1].phi0 < 0.0).expect("a trip turns around");
        (jump[0].end(), jump[1].at(0.0))
    }

    /// The traveller at proper time `tau`.
    fn at_tau(&self, tau: f64) -> Event {
        let segment = self
            .segments
            .iter()
            .rev()
            .find(|segment| segment.tau0 <= tau)
            .unwrap_or(&self.segments[0]);
        segment.at((tau - segment.tau0).clamp(0.0, segment.dtau))
    }

    /// The traveller at coordinate time `t`. Time increases monotonically along a worldline,
    /// so bisect on proper time inside the right segment.
    fn at_t(&self, t: f64) -> Event {
        let segment = self
            .segments
            .iter()
            .rev()
            .find(|segment| segment.t0 <= t)
            .unwrap_or(&self.segments[0]);
        let (mut lo, mut hi) = (0.0, segment.dtau);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if segment.at(mid).t < t {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        segment.at(0.5 * (lo + hi))
    }
}

/// A light pulse: emitted at (`t_emit`, `x_emit`), received by the other twin at `t_recv`.
/// `direction` is +1 for a pulse leaving home and -1 for one heading back to it.
struct Pulse {
    t_emit: f64,
    x_emit: f64,
    t_recv: f64,
    direction: f64,
}

/// A line of simultaneity of the traveller: the set of events that are simultaneous with
/// the traveller at `event` in the frame it is moving in at that moment.
struct SimultaneityLine {
    event: Event,
}

impl SimultaneityLine {
    /// Home's coordinate time on this line, where it crosses x = 0:
    /// (t - t0) = beta (x - x0) with x = 0.
    fn home_time(&self) -> f64 {
        self.event.t - self.event.beta() * self.event.x
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Preset {
    /// Textbook trip: 0.6c to a star 3 ly away, turning around instantly (10 yr vs 8 yr).
    Classic,
    /// 1 g to a star 4 ly away (about Alpha Centauri).
    Star4,
    /// 1 g to a star 25 ly away.
    Star25,
}

impl Preset {
    fn name(self) -> &'static str {
        match self {
            Preset::Classic => "instant turnaround",
            Preset::Star4 => "1 g trip",
            Preset::Star25 => "1 g trip",
        }
    }

    fn distance(self) -> f64 {
        match self {
            Preset::Classic => 3.0,
            Preset::Star4 => 4.0,
            Preset::Star25 => 25.0,
        }
    }

    fn default_beta(self) -> f64 {
        match self {
            Preset::Classic => 0.6,
            Preset::Star4 => 0.8,
            Preset::Star25 => 0.95,
        }
    }

    /// Fastest cruise speed that still fits: the burn alone must not pass the star.
    /// Burning out and back in uses distance 2 (cosh(phi) - 1) / a <= distance.
    fn max_beta(self) -> f64 {
        match self {
            Preset::Classic => 0.99,
            _ => {
                let cosh_max = 1.0 + G * self.distance() / 2.0;
                (1.0 - 1.0 / (cosh_max * cosh_max)).sqrt().min(0.99)
            }
        }
    }

    fn trip(self, beta: f64) -> Trip {
        match self {
            Preset::Classic => Trip::instant(self.distance(), beta),
            _ => Trip::accelerated(self.distance(), G, beta),
        }
    }
}

/// Finds when a light pulse from home (x = 0, time `t_emit`) catches the traveller.
/// The traveller is always slower than light, so x_traveller(t) - (t - t_emit) only decreases.
fn home_pulse_reception(trip: &Trip, t_emit: f64) -> f64 {
    let (mut lo, mut hi) = (t_emit, trip.t_end());
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if trip.at_t(mid).x > mid - t_emit {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub struct TwinParadox {
    preset: Preset,
    beta: f64,
    trip: Trip,
    /// Coordinate time (home twin's age).
    t: f64,
    home_pulses: Vec<Pulse>,
    traveller_pulses: Vec<Pulse>,
    lines: Vec<SimultaneityLine>,
    show_lines: bool,
    /// Playback speed: 1 normally, faster in the demo.
    playback: f64,
    /// Real seconds left of a stop at an event.
    dwell: f64,
}

impl TwinParadox {
    pub fn new() -> Self {
        Self::scene(Preset::Classic, Preset::Classic.default_beta(), false)
    }

    fn scene(preset: Preset, beta: f64, show_lines: bool) -> Self {
        let trip = preset.trip(beta);

        // Each twin sends a pulse every year of their own proper time.
        let home_pulses = (1..=trip.t_end().floor() as u32)
            .map(|k| {
                let t_emit = k as f64;
                Pulse { t_emit, x_emit: 0.0, t_recv: home_pulse_reception(&trip, t_emit), direction: 1.0 }
            })
            .collect();
        let traveller_pulses = (1..=trip.tau_end().floor() as u32)
            .map(|k| {
                let emitted = trip.at_tau(k as f64);
                // Heading home at the speed of light, it arrives after a time x.
                Pulse { t_emit: emitted.t, x_emit: emitted.x, t_recv: emitted.t + emitted.x, direction: -1.0 }
            })
            .collect();

        // Lines of simultaneity: on a regular grid of the traveller's proper time, plus both
        // sides of every change of segment (that is where the home time jumps).
        let tick = Self::tick(trip.t_end());
        let mut lines = Vec::new();
        let mut tau = 0.0;
        while tau <= trip.tau_end() {
            lines.push(SimultaneityLine { event: trip.at_tau(tau) });
            tau += tick / 2.0;
        }
        for pair in trip.segments.windows(2) {
            lines.push(SimultaneityLine { event: pair[0].end() });
            lines.push(SimultaneityLine { event: pair[1].at(0.0) });
        }

        Self { preset, beta, trip, t: 0.0, home_pulses, traveller_pulses, lines, show_lines, playback: 1.0, dwell: 0.0 }
    }

    /// Grid spacing in years, so the diagram stays readable for short and long trips.
    fn tick(t_end: f64) -> f64 {
        if t_end < 15.0 {
            1.0
        } else if t_end < 60.0 {
            5.0
        } else {
            10.0
        }
    }

    /// The diagram (t from -0.05 to 1.08 of the trip) fills the window's height between the HUD
    /// at the top (about 170 px) and the status line at the bottom (about 70 px). Home sits at 45%
    /// of the width; the panel with both ages covers the left.
    fn bounds(&self) -> Rect {
        let t_end = self.trip.t_end();
        let (top, bottom) = (170.0 / screen_height() as f64, 70.0 / screen_height() as f64);
        let height = 1.13 * t_end / (1.0 - top - bottom);
        let width = height * (screen_width() / screen_height()) as f64;
        Rect::new((-0.45 * width) as f32, (-0.05 * t_end - bottom * height) as f32, width as f32, height as f32)
    }

    /// The piece of the trip the traveller is on at home time `t`.
    fn segment_at(&self, t: f64) -> &Segment {
        self.trip.segments.iter().rev().find(|segment| segment.t0 <= t).unwrap_or(&self.trip.segments[0])
    }

    /// Home time when the light from the turnaround reaches home: until then home only has the
    /// traveller's pulses from the way out.
    fn home_sees_turnaround(&self) -> f64 {
        let turn = self.trip.turnaround();
        turn.t + turn.x
    }

    /// Home times the trip stops at for DWELL seconds.
    fn stops(&self) -> [f64; 2] {
        [self.trip.turnaround().t, self.home_sees_turnaround()]
    }

    /// What is happening on the trip right now, and why it matters.
    fn caption(&self) -> String {
        let now = self.traveller();
        let d = self.preset.distance();
        let accelerated = self.preset != Preset::Classic;
        let accel = self.segment_at(self.t).accel;
        // Doppler factor at cruise: pulses from a twin moving away arrive this many times slower,
        // and from one coming closer this many times faster (sqrt((1 + beta) / (1 - beta))).
        let fast = ((1.0 + self.beta) / (1.0 - self.beta)).sqrt();
        let (t_end, tau_end) = (self.trip.t_end(), self.trip.tau_end());
        let seen = self.home_sees_turnaround();
        let turning = if accelerated { "Turning around at 1 g" } else { "Turnaround" };
        let green = if self.show_lines { " Green: the moment at home the traveller calls \"now\"." } else { "" };
        if self.is_over() {
            format!(
                "Reunited: home aged {t_end:.1} years, the traveller {tau_end:.1}, and both agree: home \
                 received {} pulses, the traveller {}. Only the traveller changed frames, so they saw \
                 home's pulses speed up halfway through, while home saw theirs speed up only near the end.",
                self.traveller_pulses.len(),
                self.home_pulses.len()
            )
        } else if self.t == 0.0 {
            "The paradox: while they coast, each twin is moving relative to the other, so each finds the \
             other's clock running slow. Yet when they meet again only one can be younger. Each sends a \
             light pulse every year of their own life (thin diagonal lines): watch what each receives."
                .to_string()
        } else if (now.x - d).abs() < 0.04 * d || (accelerated && accel < 0.0) {
            if self.show_lines {
                let (before, after) = self.trip.turning();
                let swing = SimultaneityLine { event: after }.home_time() - SimultaneityLine { event: before }.home_time();
                format!(
                    "{turning}: only the traveller changes direction, and home's pulses start arriving \
                     faster. Their \"now\" at home (green) swings forward {swing:.1} years: a new frame slices \
                     spacetime differently, nothing happens at home. Home sees the turnaround {d} years later."
                )
            } else {
                let faster = if accelerated { format!("start arriving faster, up to {fast:.1}x") } else { format!("now arrive {fast:.1}x faster") };
                format!(
                    "{turning}: only the traveller changes direction, and they notice at once: home's pulses \
                     {faster}. The home twin can't notice yet: the light showing the turnaround needs {d} \
                     years to get home."
                )
            }
        } else if self.t >= seen {
            format!(
                "Only now does the light from the turnaround reach home. So home got the traveller's pulses \
                 slowly for {seen:.1} of its {t_end:.1} years and quickly for just {:.1}, while the traveller \
                 got home's slowly for half the trip and quickly for the other half.",
                t_end - seen
            )
        } else if now.phi > 0.0 && accel > 0.0 {
            format!("Accelerating away from home at 1 g. Only the traveller feels it, pressed into the seat.{green}")
        } else if now.phi > 0.0 {
            format!(
                "Flying away at {:.2}c. Each twin receives the other's yearly pulses only once every {fast:.1} \
                 of their own years. So far it's perfectly symmetric: neither can say who is really moving.{green}",
                now.beta()
            )
        } else if accel > 0.0 {
            format!("Braking at 1 g to land back home. Home is still receiving the slow pulses sent on the way out.{green}")
        } else {
            format!(
                "Flying home. The traveller gets home's pulses {fast:.1}x faster, catching up on the years they \
                 missed. At home the traveller's pulses still arrive slowly: they were sent on the way out.{green}"
            )
        }
    }

    fn traveller(&self) -> Event {
        self.trip.at_t(self.t)
    }

    /// Both twins' ages, big, with their pulse counts, in a panel on the left (in pixels).
    fn draw_panel(&self) {
        let now = self.traveller();
        let sent_home = self.home_pulses.iter().filter(|p| p.t_emit <= self.t).count();
        let sent_traveller = self.traveller_pulses.iter().filter(|p| p.t_emit <= self.t).count();
        // Small slack so a pulse arriving exactly at the reunion counts.
        let heard_traveller = self.home_pulses.iter().filter(|p| p.t_recv <= self.t + 1e-9).count();
        let heard_home = self.traveller_pulses.iter().filter(|p| p.t_recv <= self.t + 1e-9).count();

        let size = label_size();
        let (x, mut y) = (20.0, 0.36 * screen_height());
        draw_rectangle(x - 10.0, y - 1.6 * size, 15.0 * size, 12.5 * size, Color::new(0.0, 0.0, 0.0, 0.75));
        for (name, age, color, sent, heard) in [
            ("HOME TWIN", self.t, SKYBLUE, sent_home, heard_home),
            ("TRAVELLER", now.tau, ORANGE, sent_traveller, heard_traveller),
        ] {
            draw_text(name, x, y, size, color);
            draw_text(format!("{age:.2} years old"), x, y + 1.8 * size, 1.8 * size, color);
            draw_text(format!("pulses sent {sent}, received {heard}"), x, y + 3.0 * size, size, GRAY);
            y += 5.0 * size;
        }
        if !self.is_over() && self.t > 0.0 {
            let speed = format!("traveller's speed {:.2}c, gamma {:.2}", now.beta().abs(), now.gamma());
            draw_text(speed, x, y - 0.4 * size, size, GRAY);
        }
        let keys = "1-3 trip   UP/DOWN cruise speed   S lines of simultaneity";
        draw_label_px(vec2(screen_width() - 20.0, screen_height() - 52.0), keys, GRAY, 1.0);
    }
}

fn faded(color: Color, alpha: f32) -> Color {
    Color::new(color.r, color.g, color.b, alpha)
}

impl Simulation for TwinParadox {
    fn step(&mut self, dt: f64) {
        if self.dwell > 0.0 {
            self.dwell -= dt / self.time_scale(); // dt is in years
            return;
        }
        let next = (self.t + dt).min(self.trip.t_end());
        // Stop exactly at the first event this step would pass, so it counts as having happened.
        if let Some(&stop) = self.stops().iter().find(|&&stop| stop > self.t && stop <= next) {
            self.t = stop;
            self.dwell = DWELL;
            return;
        }
        self.t = next;
    }

    fn is_over(&self) -> bool {
        self.t >= self.trip.t_end()
    }

    fn world_bounds(&self) -> Rect {
        self.bounds()
    }

    fn draw(&self) {
        let bounds = self.bounds();
        let t_end = self.trip.t_end();
        let unit = bounds.h / 700.0; // about one pixel at a typical window size
        let home_color = SKYBLUE;
        let traveller_color = ORANGE;
        let line = |x0: f64, t0: f64, x1: f64, t1: f64, width: f32, color: Color| {
            draw_line(x0 as f32, t0 as f32, x1 as f32, t1 as f32, width * unit, color);
        };
        let dot = |x: f64, t: f64, radius: f32, color: Color| {
            draw_poly(x as f32, t as f32, 24, radius * unit, 0.0, color);
        };

        // Grid in years and light-years.
        let tick = Self::tick(t_end);
        let x_max = (bounds.x + bounds.w) as f64;
        let mut k = 1.0;
        while k * tick <= t_end * 1.05 {
            line(bounds.x as f64, k * tick, x_max, k * tick, 1.0, Color::new(0.2, 0.2, 0.2, 1.0));
            k += 1.0;
        }
        let mut k = -((-bounds.x as f64) / tick).floor();
        while k * tick <= x_max {
            line(k * tick, 0.0, k * tick, t_end * 1.05, 1.0, Color::new(0.2, 0.2, 0.2, 1.0));
            k += 1.0;
        }

        // Light cone of the departure event.
        let reach = t_end * 1.05;
        line(0.0, 0.0, reach, reach, 1.0, Color::new(0.35, 0.35, 0.1, 1.0));
        line(0.0, 0.0, -reach, reach, 1.0, Color::new(0.35, 0.35, 0.1, 1.0));

        // The whole planned worldline, dim, then the part travelled so far on top.
        let samples = 400;
        let point = |i: usize| self.trip.at_tau(self.trip.tau_end() * i as f64 / samples as f64);
        for i in 0..samples {
            let (a, b) = (point(i), point(i + 1));
            let color = if b.t <= self.t { traveller_color } else { faded(traveller_color, 0.25) };
            line(a.x, a.t, b.x, b.t, 2.0, color);
        }
        line(0.0, 0.0, 0.0, t_end, 2.0, faded(home_color, 0.25));
        line(0.0, 0.0, 0.0, self.t, 2.0, home_color);

        // The light from the turnaround on its way home: home can't know of it before it arrives.
        // Wide and under the pulses, because in trip 1 the traveller sends a pulse right then.
        let turn = self.trip.turnaround();
        let seen = self.home_sees_turnaround();
        if self.t >= turn.t {
            let t_now = self.t.min(seen);
            line(turn.x, turn.t, turn.x - (t_now - turn.t), t_now, 6.0, faded(WHITE, 0.6));
        }

        // Light pulses, drawn up to now, with a dot at the front of those still in flight.
        // They travel at 45 degrees.
        for (pulses, color) in [(&self.home_pulses, home_color), (&self.traveller_pulses, traveller_color)] {
            for pulse in pulses.iter().filter(|pulse| pulse.t_emit <= self.t) {
                let t_now = self.t.min(pulse.t_recv);
                let x_now = pulse.x_emit + pulse.direction * (t_now - pulse.t_emit);
                line(pulse.x_emit, pulse.t_emit, x_now, t_now, 2.0, faded(color, 0.85));
                if self.t < pulse.t_recv {
                    dot(x_now, t_now, 3.5, color);
                }
            }
        }

        // Yearly ticks on each worldline: the moments a pulse is sent.
        for pulse in self.home_pulses.iter().filter(|pulse| pulse.t_emit <= self.t) {
            dot(0.0, pulse.t_emit, 3.0, home_color);
        }
        for pulse in self.traveller_pulses.iter().filter(|pulse| pulse.t_emit <= self.t) {
            dot(pulse.x_emit, pulse.t_emit, 3.0, traveller_color);
        }
        if self.t >= seen {
            dot(0.0, seen, 4.5, WHITE);
        }

        // The traveller's lines of simultaneity, to home's worldline.
        let now = self.traveller();
        if self.show_lines {
            for simultaneity in self.lines.iter().filter(|l| l.event.t <= self.t) {
                let e = simultaneity.event;
                line(e.x, e.t, 0.0, simultaneity.home_time(), 1.0, Color::new(0.2, 0.8, 0.3, 0.25));
            }
            let current = SimultaneityLine { event: now };
            line(now.x, now.t, 0.0, current.home_time(), 2.0, GREEN);
            dot(0.0, current.home_time(), 4.0, GREEN);
        }

        // The star, which stays put.
        let d = self.preset.distance();
        let mut t = 0.0;
        while t < t_end * 1.05 {
            line(d, t, d, (t + 0.012 * t_end).min(t_end * 1.05), 1.5, Color::new(0.8, 0.8, 0.5, 0.6));
            t += 0.025 * t_end;
        }

        // Present moment (a slice of constant coordinate time) and the two twins.
        line(bounds.x as f64, self.t, x_max, self.t, 1.0, Color::new(0.5, 0.5, 0.5, 0.5));
        dot(0.0, self.t, 6.0, home_color);
        dot(now.x, now.t, 6.0, traveller_color);

        // Labels: who is who, the star, and the scales.
        let mut labels = Vec::new();
        let p = |x: f64, t: f64| vec2(x as f32, t as f32);
        let px = 1.0 / 700.0 * bounds.h; // about a pixel, in world units
        let top = t_end * 1.07;
        label(&mut labels, p(0.0, top), "home twin", home_color, 0.5);
        label(&mut labels, p(d, top), format!("star, {d} ly away"), Color::new(0.8, 0.8, 0.5, 1.0), 0.5);
        if self.t > 0.0 {
            label(&mut labels, p(now.x, now.t) + vec2(14.0 * px, 0.0), "traveller", traveller_color, 0.0);
        }
        let mut k = 1.0;
        while k * tick <= t_end * 1.02 {
            label(&mut labels, p(-6.0 * px as f64, k * tick), format!("{} yr", k * tick), GRAY, 1.0);
            k += 1.0;
        }
        let mut k = 1.0;
        while k * tick <= d + 0.5 * tick {
            label(&mut labels, p(k * tick, -0.03 * t_end), format!("{} ly", k * tick), GRAY, 0.5);
            k += 1.0;
        }
        if self.show_lines {
            let current = SimultaneityLine { event: now };
            label(&mut labels, p(0.0, current.home_time()) + vec2(-8.0 * px, 0.0), "traveller's \"now\"", GREEN, 1.0);
        }
        // Left of home, past the year labels: on the right it would cover the traveller, who is
        // heading home by then.
        if self.t >= seen {
            label(&mut labels, p(0.0, seen) + vec2(-55.0 * px, 0.0), "home sees the turnaround", WHITE, 1.0);
        }
        draw_labels(bounds, &labels);
        self.draw_panel();
    }

    fn dt(&self) -> f64 {
        1.0 / 120.0
    }

    fn time_scale(&self) -> f64 {
        self.playback * self.trip.t_end() / TRIP_SECONDS
    }

    /// The classic trip with lines of simultaneity, at double speed, with its two stops, plus 3 s
    /// at the reunion.
    fn demo(&mut self) -> f32 {
        *self = Self::scene(Preset::Classic, Preset::Classic.default_beta(), true);
        self.playback = 2.0;
        (TRIP_SECONDS / self.playback + 2.0 * DWELL) as f32 + 3.0
    }

    fn handle_input(&mut self) {
        for (key, preset) in [
            (KeyCode::Key1, Preset::Classic),
            (KeyCode::Key2, Preset::Star4),
            (KeyCode::Key3, Preset::Star25),
        ] {
            if is_key_pressed(key) {
                *self = Self::scene(preset, preset.default_beta(), self.show_lines);
            }
        }
        if is_key_pressed(KeyCode::S) {
            self.show_lines = !self.show_lines;
        }
        // Cruise speed, in steps of 0.05c.
        let mut beta = self.beta;
        if is_key_pressed(KeyCode::Up) {
            beta += 0.05;
        }
        if is_key_pressed(KeyCode::Down) {
            beta -= 0.05;
        }
        let beta = beta.clamp(0.1, self.preset.max_beta());
        if (beta - self.beta).abs() > 1e-9 {
            *self = Self::scene(self.preset, beta, self.show_lines);
        }
    }

    fn hud(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "Trip {}: {} to {} ly at {:.2}c",
            match self.preset {
                Preset::Classic => 1,
                Preset::Star4 => 2,
                Preset::Star25 => 3,
            },
            self.preset.name(),
            self.preset.distance(),
            self.beta
        )];
        lines.extend(wrap(&self.caption()));
        lines
    }

    fn describe(&self) -> String {
        "The twin paradox on a Minkowski spacetime diagram. Special relativity, c = 1, time in years,\n\
         distance in light-years. Time goes up, distance to the right; light moves at 45 degrees.\n\
         The home twin (sky blue) stays at x = 0. The traveller (orange) flies to a star and back, and at\n\
         the reunion is younger: the traveller's proper time is the length of a bent worldline, which\n\
         is shorter than the straight one at home. The trip is computed exactly (closed-form segments\n\
         of constant proper acceleration), with no numerical integration.\n\
         The paradox: while coasting, each twin is moving relative to the other, so each finds the other's\n\
         clock running slow by gamma; yet only one can be younger at the reunion. The asymmetry: only the\n\
         traveller changes inertial frame (turns around), so the two are not equivalent. Both twins send a\n\
         light pulse every year of their own life; each counts the pulses received, and at the reunion\n\
         both agree on the ages. On the outbound leg the situation is symmetric: each receives the other's\n\
         pulses slowly (Doppler factor sqrt((1-beta)/(1+beta))). The traveller turns around halfway through\n\
         their own trip and at once starts receiving home's pulses fast. Home learns of the turnaround only\n\
         when its light arrives, at home time t_turn + distance (8 of 10 years in trip 1), so home receives\n\
         slow pulses for most of the trip and fast ones only near the end; a white line on the diagram\n\
         shows that light. The playback stops for 3 s at the turnaround and when home sees it.\n\
         Lines of simultaneity (S key) show the traveller's 'now' at home: at turnaround it swings and\n\
         home's time on it jumps forward. This is a change of coordinates, not anything happening at home.\n\
         Trip 1: instant turnaround, 3 ly at 0.6c by default (home ages 10 years, traveller 8).\n\
         Trip 2: a 4 ly trip at 1 g acceleration (speed up, coast, slow down, back), default cruise 0.8c.\n\
         Trip 3: a 25 ly trip at 1 g, default cruise 0.95c.\n\
         The left panel shows both ages and pulse counts. It finishes at the reunion.\n\
         Keys: 1-3 choose the trip; UP/DOWN change the cruise speed by 0.05c (restarts; the 1 g trips\n\
         are limited by the distance needed to reach it); S toggles lines of simultaneity."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let now = self.traveller();
        let received = |pulses: &[Pulse]| pulses.iter().filter(|pulse| pulse.t_recv <= self.t).count();
        vec![
            format!("home twin's time = {:.2} years (trip ends at {:.2})", self.t, self.trip.t_end()),
            format!("traveller's own time = {:.2} years (at the end {:.2})", now.tau, self.trip.tau_end()),
            format!("traveller position = {:.3} ly, velocity = {:+.3}c, gamma = {:.3}", now.x, now.beta(), now.gamma()),
            format!("proper acceleration now = {:.3} ly/yr^2 (1 g = {G})", self.segment_at(self.t).accel),
            format!("pulses received: by home {} of {}, by the traveller {} of {}", received(&self.traveller_pulses), self.traveller_pulses.len(), received(&self.home_pulses), self.home_pulses.len()),
            format!("lines of simultaneity shown = {}", self.show_lines),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instant_turnaround_ages() {
        // 0.6c, 4 ly each way: 13.33 yr at home, 10.67 yr for the traveller.
        let trip = Trip::instant(4.0, 0.6);
        assert!((trip.t_end() - 40.0 / 3.0).abs() < 1e-9);
        assert!((trip.tau_end() - 32.0 / 3.0).abs() < 1e-9);
        // The classic preset: 3 ly each way is 10 yr against 8 yr.
        let trip = Preset::Classic.trip(0.6);
        assert!((trip.t_end() - 10.0).abs() < 1e-9);
        assert!((trip.tau_end() - 8.0).abs() < 1e-9);
    }

    #[test]
    fn hyperbolic_phase_matches_closed_form() {
        // Starting from rest: t = sinh(a tau) / a, so tau = asinh(a t) / a.
        let a = G;
        let trip = Trip::accelerated(4.0, a, 0.8);
        for t in [0.1, 0.5, 1.0] {
            let tau = (a * t).asinh() / a;
            assert!((trip.at_t(t).tau - tau).abs() < 1e-9);
            assert!((trip.at_tau(tau).t - t).abs() < 1e-9);
        }
    }

    #[test]
    fn accelerated_trip_reaches_the_star_and_returns_home() {
        for preset in [Preset::Star4, Preset::Star25] {
            let trip = preset.trip(preset.default_beta());
            let end = trip.end();
            assert!(end.x.abs() < 1e-9);
            assert!(end.phi.abs() < 1e-9);
            // The turnaround happens at the star.
            let turn = trip.segments[2].at(trip.segments[2].dtau / 2.0);
            assert!(turn.phi.abs() < 1e-9);
            assert!((turn.x - preset.distance()).abs() < 1e-9);
            // The traveller ends up younger.
            assert!(end.tau < end.t);
        }
    }

    #[test]
    fn fastest_cruise_has_no_coasting() {
        let preset = Preset::Star4;
        let trip = preset.trip(preset.max_beta());
        assert!(trip.segments[1].dtau < 1e-6);
        assert!((trip.segments[2].at(trip.segments[2].dtau / 2.0).x - 4.0).abs() < 1e-9);
    }

    #[test]
    fn each_twin_receives_every_pulse_the_other_sent() {
        for preset in [Preset::Classic, Preset::Star4, Preset::Star25] {
            let sim = TwinParadox::scene(preset, preset.default_beta(), false);
            let t_end = sim.trip.t_end();
            assert_eq!(sim.home_pulses.len(), t_end.floor() as usize);
            assert_eq!(sim.traveller_pulses.len(), sim.trip.tau_end().floor() as usize);
            for pulse in sim.home_pulses.iter().chain(&sim.traveller_pulses) {
                assert!(pulse.t_recv <= t_end + 1e-9);
                assert!(pulse.t_recv >= pulse.t_emit);
            }
            // A home pulse really meets the traveller, on the light ray.
            for pulse in &sim.home_pulses {
                let met = sim.trip.at_t(pulse.t_recv.min(t_end));
                assert!((met.x - (pulse.t_recv - pulse.t_emit)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn doppler_counting_in_the_classic_trip() {
        // Out and back at 0.6c: home hears the traveller's pulses at 0.5x while the traveller
        // moves away, 2x while it comes back; the traveller hears home the same way.
        let sim = TwinParadox::scene(Preset::Classic, 0.6, false);
        // The traveller turns at t = 5 (tau = 4). Home receives the outbound pulses over
        // 3 ly / 0.6c + 3 ly = 8 yr, so 4 pulses in 8 yr = 0.5 per yr.
        let outbound: Vec<_> = sim.traveller_pulses.iter().take(4).collect();
        let span = outbound[3].t_recv - outbound[0].t_recv;
        assert!((span - 3.0 * 2.0).abs() < 1e-9); // 3 intervals, each 2 yr
        // Home pulses 1 and 2 reach the traveller (t = 2.5 and 5) on the way out: the traveller's
        // clock advances 2 yr between them, so it sees home at half rate.
        let tau_of = |t: f64| sim.trip.at_t(t).tau;
        let proper_span = tau_of(sim.home_pulses[1].t_recv) - tau_of(sim.home_pulses[0].t_recv);
        assert!((proper_span - 2.0).abs() < 1e-6);
    }

    #[test]
    fn home_sees_the_turnaround_late_and_the_trip_stops_there() {
        // Trip 1: the turnaround is at t = 5 (tau = 4) at the star, and its light gets home at t = 8.
        let mut sim = TwinParadox::scene(Preset::Classic, 0.6, false);
        let turn = sim.trip.turnaround();
        assert!((turn.t - 5.0).abs() < 1e-9 && (turn.tau - 4.0).abs() < 1e-9 && (turn.x - 3.0).abs() < 1e-9);
        assert!((sim.home_sees_turnaround() - 8.0).abs() < 1e-9);
        // Home receives the 4 pulses sent on the way out before then, the 4 sent on the way back after.
        let (outbound, inbound) = sim.traveller_pulses.split_at(4);
        assert!(outbound.iter().all(|pulse| pulse.t_recv <= 8.0 + 1e-9));
        assert!(inbound.iter().all(|pulse| pulse.t_recv > 8.0));
        // The playback stops at both moments.
        let mut stopped_at = Vec::new();
        while !sim.is_over() {
            sim.step(sim.dt());
            if sim.dwell == DWELL {
                stopped_at.push(sim.t);
            }
        }
        assert_eq!(stopped_at, vec![5.0, 8.0]);
        // The 1 g trips turn around at the star too.
        for preset in [Preset::Star4, Preset::Star25] {
            let trip = preset.trip(preset.default_beta());
            let turn = trip.turnaround();
            assert!(turn.phi.abs() < 1e-9 && (turn.x - preset.distance()).abs() < 1e-9);
            let (before, after) = trip.turning();
            assert!((before.phi - preset.default_beta().atanh()).abs() < 1e-9);
            assert!((after.phi + before.phi).abs() < 1e-9);
        }
    }

    #[test]
    fn captions_fit_in_three_hud_lines() {
        // About 110 characters fit on a HUD line in the default 1400-pixel window.
        for preset in [Preset::Classic, Preset::Star4, Preset::Star25] {
            for show_lines in [false, true] {
                let mut sim = TwinParadox::scene(preset, preset.default_beta(), show_lines);
                loop {
                    let caption = sim.caption();
                    assert!(caption.len() <= 320, "{} characters: {caption}", caption.len());
                    if sim.is_over() {
                        break;
                    }
                    sim.step(0.01 * sim.trip.t_end());
                    sim.dwell = 0.0;
                }
            }
        }
    }

    #[test]
    fn simultaneity_jump_at_the_turnaround() {
        // Home time on the traveller's line of simultaneity jumps from t - beta x to t + beta x:
        // for 3 ly at 0.6c, from 5 - 1.8 = 3.2 yr to 5 + 1.8 = 6.8 yr.
        let sim = TwinParadox::scene(Preset::Classic, 0.6, true);
        let before = SimultaneityLine { event: sim.trip.segments[0].end() };
        let after = SimultaneityLine { event: sim.trip.segments[1].at(0.0) };
        assert!((before.home_time() - 3.2).abs() < 1e-9);
        assert!((after.home_time() - 6.8).abs() < 1e-9);
    }
}
