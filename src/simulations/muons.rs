use macroquad::prelude::*;
use macroquad::rand::RandGenerator;

use crate::simulation::Simulation;

use super::text::{draw_label_px, draw_labels, label, wrap, Label};

// Units: SI (metres, seconds). Drawing is in kilometres.

/// Speed of light, m/s (exact).
const C: f64 = 299_792_458.0;

/// Muon mean proper lifetime, s (PDG).
const TAU0: f64 = 2.1969811e-6;

/// Muon rest energy m c^2, GeV (PDG: 105.658 MeV).
const MUON_REST_ENERGY: f64 = 0.105_658;

/// Muons are produced uniformly between these altitudes, m (cosmic-ray showers peak around 15 km).
const BIRTH_MIN: f64 = 10_000.0;
const BIRTH_MAX: f64 = 20_000.0;

/// Mountain-top altitude of the Frisch-Smith (1963) experiment (Mount Washington), m.
const MOUNTAIN: f64 = 1910.0;

/// Total muon energy choices, GeV.
const ENERGIES: [f64; 5] = [1.0, 2.0, 4.0, 10.0, 100.0];

const MUON_COUNT: usize = 2000;

/// Muons are released at random times in this window, s, so they form a stream.
const RELEASE_WINDOW: f64 = 20e-6;

/// How long a decay flash stays visible, s of simulation clock.
const FLASH: f64 = 2e-6;

/// Histogram bins between the ground and the top of the atmosphere.
const BINS: usize = 40;

/// Width of the histogram on screen, km.
const HIST_WIDTH: f32 = 12.0;
const HIST_X: f32 = 9.0;

/// How a muon's story ends.
#[derive(Clone, Copy)]
struct Fate {
    /// True if it reaches the ground before decaying.
    reached: bool,
    /// Simulation clock time of the event (arrival or decay), s.
    end: f64,
    /// Lab view: altitude of the event, m. Muon view: height of the muon above the ground's start, m.
    alt: f64,
}

/// Which physics is used and how fast the muons go.
#[derive(Clone, Copy)]
struct Setup {
    relativistic: bool,
    /// Total energy, GeV.
    energy: f64,
    /// Altitude of the ground (the detector), m.
    ground: f64,
}

impl Setup {
    /// Lorentz factor of the muons. E = gamma m c^2. Ionisation losses in the air are ignored.
    fn gamma(&self) -> f64 {
        self.energy / MUON_REST_ENERGY
    }

    fn beta(&self) -> f64 {
        (1.0 - 1.0 / (self.gamma() * self.gamma())).sqrt()
    }

    /// The factor that stretches lifetimes and shrinks lengths: gamma, or 1 without relativity.
    fn factor(&self) -> f64 {
        if self.relativistic { self.gamma() } else { 1.0 }
    }

    /// Mean distance a muon travels before decaying, m: factor * beta * c * tau0.
    fn decay_length(&self) -> f64 {
        self.factor() * self.beta() * C * TAU0
    }

    /// Fraction of muons (born uniformly in BIRTH_MIN..BIRTH_MAX) that get down to altitude `z`
    /// (counting those born below `z` as having "passed" it trivially). G(ground) is the
    /// fraction that reaches the ground, and G(z2) - G(z1) the fraction that decays between z1 and z2.
    fn passing(&self, z: f64) -> f64 {
        let length = self.decay_length();
        let span = BIRTH_MAX - BIRTH_MIN;
        if z <= BIRTH_MIN {
            length / span * ((-(BIRTH_MIN - z) / length).exp() - (-(BIRTH_MAX - z) / length).exp())
        } else if z < BIRTH_MAX {
            ((z - BIRTH_MIN) + length * (1.0 - (-(BIRTH_MAX - z) / length).exp())) / span
        } else {
            1.0
        }
    }

    /// Lab frame: the atmosphere is at rest and the muon's clock runs slow.
    /// It decays after lab time factor * tau, having fallen beta * c * factor * tau.
    fn lab_fate(&self, h: f64, tau: f64, birth: f64) -> Fate {
        let life = self.factor() * tau;
        let fall = self.beta() * C * life;
        if h - fall <= self.ground {
            Fate { reached: true, end: birth + (h - self.ground) / (self.beta() * C), alt: self.ground }
        } else {
            Fate { reached: false, end: birth + life, alt: h - fall }
        }
    }

    /// Muon frame: the muon is at rest with its own clock, and the ground rushes up at beta c
    /// from a distance (h - ground) / factor (length contraction). The clock reads gamma * proper time,
    /// so events line up with the lab clock. All muons start together here (a different, equally
    /// valid setup of the same experiment: simultaneity differs between frames).
    fn frame_fate(&self, h: f64, tau: f64) -> Fate {
        let distance = (h - self.ground) / self.factor();
        let hit = distance / (self.beta() * C);
        if hit < tau {
            Fate { reached: true, end: self.factor() * hit, alt: distance }
        } else {
            Fate { reached: false, end: self.factor() * tau, alt: distance }
        }
    }
}

struct Muon {
    /// Horizontal position, km (only for drawing).
    x: f64,
    /// Altitude where it is born, m.
    h: f64,
    /// Lab time at which it is born, s.
    birth: f64,
    lab: Fate,
    frame: Fate,
}

fn uniform(rng: &RandGenerator, low: f64, high: f64) -> f64 {
    low + (high - low) * rng.gen_range(0.0_f64, 1.0)
}

/// Draws `n` muons with a seeded RNG, so the same seed gives the same muons for any setup.
fn sample(n: usize, seed: u64, setup: &Setup) -> Vec<Muon> {
    let rng = RandGenerator::new();
    rng.srand(seed);
    (0..n)
        .map(|_| {
            let x = uniform(&rng, -4.0, 4.0);
            let h = uniform(&rng, BIRTH_MIN, BIRTH_MAX);
            let tau = -TAU0 * (1.0 - uniform(&rng, 0.0, 1.0)).ln();
            let birth = uniform(&rng, 0.0, RELEASE_WINDOW);
            Muon { x, h, birth, lab: setup.lab_fate(h, tau, birth), frame: setup.frame_fate(h, tau) }
        })
        .collect()
}

pub struct Muons {
    setup: Setup,
    energy_index: usize,
    seed: u64,
    muons: Vec<Muon>,
    /// Simulation clock (lab time), s.
    t: f64,
    /// Show the muon's point of view instead of the lab's.
    muon_view: bool,
}

impl Muons {
    pub fn new() -> Self {
        let setup = Setup { relativistic: true, energy: ENERGIES[2], ground: 0.0 };
        Muons { setup, energy_index: 2, seed: 1, muons: sample(MUON_COUNT, 1, &setup), t: 0.0, muon_view: false }
    }

    /// Restarts the run with the current setup.
    fn rebuild(&mut self) {
        self.muons = sample(MUON_COUNT, self.seed, &self.setup);
        self.t = 0.0;
    }

    fn fate<'a>(&self, muon: &'a Muon) -> &'a Fate {
        if self.muon_view { &muon.frame } else { &muon.lab }
    }

    fn born(&self, muon: &Muon) -> bool {
        self.muon_view || self.t >= muon.birth
    }

    /// Time when everything has happened, including the last flash.
    fn end_time(&self) -> f64 {
        self.muons.iter().map(|muon| self.fate(muon).end).fold(0.0, f64::max) + FLASH
    }

    /// Size of the muon view relative to the lab view: the atmosphere is contracted by this factor.
    fn zoom(&self) -> f64 {
        if self.muon_view { 1.0 / self.setup.factor() } else { 1.0 }
    }

    /// (produced, reached the ground, decayed) so far.
    fn counts(&self) -> (usize, usize, usize) {
        let (mut produced, mut reached, mut decayed) = (0, 0, 0);
        for muon in &self.muons {
            if !self.born(muon) {
                continue;
            }
            produced += 1;
            let fate = self.fate(muon);
            if self.t >= fate.end {
                if fate.reached { reached += 1 } else { decayed += 1 }
            }
        }
        (produced, reached, decayed)
    }

    /// Decay counts per altitude bin (lab view), from the ground to BIRTH_MAX.
    fn histogram(&self) -> [usize; BINS] {
        let mut bins = [0; BINS];
        let width = (BIRTH_MAX - self.setup.ground) / BINS as f64;
        for muon in &self.muons {
            if !muon.lab.reached && self.t >= muon.lab.end {
                let bin = ((muon.lab.alt - self.setup.ground) / width) as usize;
                bins[bin.min(BINS - 1)] += 1;
            }
        }
        bins
    }

    /// Expected decays per bin for the whole sample.
    fn expected_histogram(&self) -> [f64; BINS] {
        let width = (BIRTH_MAX - self.setup.ground) / BINS as f64;
        let mut bins = [0.0; BINS];
        for (i, bin) in bins.iter_mut().enumerate() {
            let low = self.setup.ground + i as f64 * width;
            *bin = self.muons.len() as f64 * (self.setup.passing(low + width) - self.setup.passing(low));
        }
        bins
    }

    /// Draws the flash of a decay: the electron (bright) and two neutrinos (faint), in random-looking directions.
    fn draw_flash(&self, index: usize, at: Vec2, age: f64) {
        let fade = (1.0 - age / FLASH) as f32;
        let k = self.zoom() as f32;
        let angle = index as f32 * 2.399;
        let directions = [(angle, 0.6, YELLOW), (angle + 2.1, 0.45, SKYBLUE), (angle + 4.2, 0.45, SKYBLUE)];
        for (direction, length, color) in directions {
            let tip = at + vec2(direction.cos(), direction.sin()) * (length * k * (1.0 + 2.0 * (1.0 - fade)));
            draw_line(at.x, at.y, tip.x, tip.y, 0.06 * k, Color { a: fade, ..color });
        }
    }

    fn draw_histogram(&self, labels: &mut Vec<Label>) {
        let ground = self.setup.ground as f32 / 1000.0;
        let width = (BIRTH_MAX as f32 / 1000.0 - ground) / BINS as f32;
        let counts = self.histogram();
        let expected = self.expected_histogram();
        let scale = HIST_WIDTH / (1.4 * expected.iter().cloned().fold(1.0, f64::max) as f32);
        draw_line(HIST_X, ground, HIST_X, BIRTH_MAX as f32 / 1000.0, 0.05, GRAY);
        for (i, &count) in counts.iter().enumerate() {
            let y = ground + i as f32 * width;
            draw_rectangle(HIST_X, y + 0.05, count as f32 * scale, width - 0.1, ORANGE);
        }
        // Expected counts as a line through the bin centres.
        for i in 1..BINS {
            let y = |bin: usize| ground + (bin as f32 + 0.5) * width;
            let x = |bin: usize| HIST_X + expected[bin] as f32 * scale;
            draw_line(x(i - 1), y(i - 1), x(i), y(i), 0.07, WHITE);
        }
        // Survivors, as a fraction of all muons (full width is 100%), with the predicted fraction as a tick.
        let reached = self.muons.iter().filter(|muon| muon.lab.reached && self.t >= muon.lab.end).count();
        let y = ground - 1.6;
        let fraction = reached as f32 / self.muons.len() as f32;
        draw_rectangle(HIST_X, y, fraction * HIST_WIDTH, 0.8, GREEN);
        let predicted = self.setup.passing(self.setup.ground) as f32;
        draw_line(HIST_X + predicted * HIST_WIDTH, y - 0.2, HIST_X + predicted * HIST_WIDTH, y + 1.0, 0.08, WHITE);
        draw_rectangle_lines(HIST_X, y, HIST_WIDTH, 0.8, 0.04, GRAY);

        let top = BIRTH_MAX as f32 / 1000.0;
        label(labels, vec2(HIST_X, top + 0.9), "where the muons decayed (orange), and the prediction (white)", LIGHTGRAY, 0.0);
        label(
            labels,
            vec2(HIST_X, y - 0.9),
            format!(
                "reached the ground: {:.0}% so far (green), {:.0}% predicted (white tick)",
                100.0 * fraction,
                100.0 * predicted
            ),
            LIGHTGRAY,
            0.0,
        );
    }

    /// What is going on, in words, with the live numbers.
    fn caption(&self) -> String {
        let setup = &self.setup;
        let (produced, reached, _) = self.counts();
        let percent = 100.0 * reached as f64 / produced.max(1) as f64;
        let predicted = 100.0 * setup.passing(setup.ground);
        let life_us = setup.factor() * TAU0 * 1e6;
        let done = self.t >= self.end_time() - FLASH;
        let mut text = if self.t == 0.0 {
            "Cosmic rays hitting the upper atmosphere make muons 10 to 20 km up. A muon lives 2.2 \
             microseconds on average: even at the speed of light that is only 0.66 km. \
             Press SPACE to let 2000 of them fall."
                .to_string()
        } else if self.muon_view && setup.relativistic {
            format!(
                "The muon's own view: its clock runs normally (2.2 us on average), but the \
                 atmosphere rushing up at it is contracted {:.0}x, so 15 km of air is only {:.2} km \
                 thick. Same survivors, different explanation.",
                setup.factor(),
                15.0 / setup.factor()
            )
        } else if self.muon_view {
            "The muon's own view without relativity: no contraction, the ground is still 10 to \
             20 km away and rushes up far too slowly. Almost every muon decays first."
                .to_string()
        } else if setup.relativistic {
            format!(
                "Falling at {:.5}c, each muon's clock runs {:.0}x slow: it lives {:.0} us on average \
                 in our frame and gets {:.1} km before decaying. {:.0}% have reached the ground so far \
                 ({:.0}% predicted).",
                setup.beta(),
                setup.factor(),
                life_us,
                setup.decay_length() / 1000.0,
                percent,
                predicted
            )
        } else {
            "Without time dilation (R) a muon lives 2.2 us and covers only 0.66 km on average: \
             almost all decay high up (orange bars), and practically none reach the ground."
                .to_string()
        };
        if done {
            text.push_str(&format!(
                " Done: {percent:.1}% reached the ground. Try R (time dilation on/off), F (the muon's \
                 view) or UP/DOWN (energy)."
            ));
        }
        if setup.ground > 0.0 && !self.muon_view {
            let sea_level = Setup { ground: 0.0, ..*setup };
            text.push_str(&format!(
                " Mountain top, 1910 m, like Frisch and Smith (1963): they compared the rate here \
                 with sea level ({:.0}% predicted there).",
                100.0 * sea_level.passing(0.0)
            ));
        }
        text
    }
}

impl Simulation for Muons {
    fn step(&mut self, dt: f64) {
        // Stay on the final picture once everything has happened.
        if self.t < self.end_time() {
            self.t += dt;
        }
    }

    fn is_over(&self) -> bool {
        false // settings can still be changed afterwards, which restarts the run
    }

    fn world_bounds(&self) -> Rect {
        let k = self.zoom() as f32;
        // Room above 20 km for the HUD, and below the ground for the survivors' bar.
        Rect::new(-10.0 * k, -3.0 * k, 36.0 * k, 28.0 * k)
    }

    fn dt(&self) -> f64 {
        1e-7
    }

    /// About 10 s of real time for the 50 us a muon takes to fall 15 km.
    fn time_scale(&self) -> f64 {
        5e-6
    }

    fn handle_input(&mut self) {
        let before = (self.setup.relativistic, self.setup.energy, self.setup.ground, self.seed);
        if is_key_pressed(KeyCode::R) {
            self.setup.relativistic = !self.setup.relativistic;
        }
        if is_key_pressed(KeyCode::Up) && self.energy_index + 1 < ENERGIES.len() {
            self.energy_index += 1;
        }
        if is_key_pressed(KeyCode::Down) && self.energy_index > 0 {
            self.energy_index -= 1;
        }
        self.setup.energy = ENERGIES[self.energy_index];
        if is_key_pressed(KeyCode::Key1) {
            self.setup.ground = 0.0;
        }
        if is_key_pressed(KeyCode::Key2) {
            self.setup.ground = MOUNTAIN;
        }
        if is_key_pressed(KeyCode::N) {
            self.seed += 1;
        }
        if is_key_pressed(KeyCode::F) {
            self.muon_view = !self.muon_view;
        }
        if before != (self.setup.relativistic, self.setup.energy, self.setup.ground, self.seed) {
            self.rebuild();
        }
    }

    fn draw(&self) {
        let k = self.zoom() as f32;
        let ground = self.setup.ground;
        let bounds = self.world_bounds();
        // Muon view heights are measured from the ground's starting position and contracted.
        let reference = if self.muon_view { ground } else { 0.0 };
        let to_y = |altitude: f64| ((altitude - reference) / 1000.0 * k as f64) as f32;
        // A wide window shows more than `bounds`: draw the ground across all of it.
        let (left, right) = (bounds.x - bounds.w, bounds.x + 2.0 * bounds.w);

        // Ground: in the lab it stays put; in the muon frame it rises at beta c.
        let ground_y = if self.muon_view {
            (self.setup.beta() * C * self.t / self.setup.factor() / 1000.0) as f32
        } else {
            to_y(ground)
        };
        let earth = Color::new(0.35, 0.25, 0.15, 1.0);
        draw_rectangle(left, bounds.y, right - left, ground_y - bounds.y, earth);
        if !self.muon_view && ground > 0.0 {
            // A mountain peak on which the detector sits, over sea level.
            let top = to_y(ground);
            draw_triangle(vec2(-9.0, 0.0), vec2(-4.5, top), vec2(-4.5, 0.0), earth);
            draw_rectangle(-4.5, 0.0, 9.0, top, earth);
            draw_triangle(vec2(4.5, 0.0), vec2(4.5, top), vec2(9.0, 0.0), earth);
            draw_rectangle(left, bounds.y, right - left, -bounds.y, earth);
        }
        draw_line(left, ground_y, right, ground_y, 0.08 * k, GREEN);

        // Altitude ruler every km (every 5 km longer and labelled). In the muon view it is contracted.
        let mut labels = Vec::new();
        let first = (ground / 1000.0).ceil() as i32;
        for km in first..=20 {
            let y = to_y(km as f64 * 1000.0);
            let length = if km % 5 == 0 { 1.2 } else { 0.6 };
            draw_line(-5.0 * k, y, (-5.0 + length) * k, y, 0.04 * k, GRAY);
            if km % 5 == 0 {
                // In the muon's view the heights are contracted: label them as it measures them.
                let text = if self.muon_view {
                    format!("{:.2} km", km as f64 / self.setup.factor())
                } else {
                    format!("{km} km")
                };
                label(&mut labels, vec2(-5.3 * k, y), text, GRAY, 1.0);
            }
        }
        draw_line(-5.0 * k, to_y(ground), -5.0 * k, to_y(BIRTH_MAX), 0.04 * k, GRAY);
        // The band where muons are born.
        let (low, high) = (to_y(BIRTH_MIN), to_y(BIRTH_MAX));
        draw_rectangle(-4.6 * k, low, 9.2 * k, high - low, Color::new(0.3, 0.3, 0.6, 0.12));
        let band = if self.muon_view {
            format!("the muons start here: 10 to 20 km of air, contracted {:.0}x", self.setup.factor())
        } else {
            "muons are born in this band, 10 to 20 km up".to_string()
        };
        label(&mut labels, vec2(0.0, high + 0.5 * k), band, LIGHTGRAY, 0.5);

        // Muons.
        for (i, muon) in self.muons.iter().enumerate() {
            if !self.born(muon) {
                continue;
            }
            let fate = self.fate(muon);
            let x = muon.x as f32 * k;
            if self.t < fate.end {
                let y = if self.muon_view {
                    to_y(ground + fate.alt * self.setup.factor())
                } else {
                    to_y(muon.h - self.setup.beta() * C * (self.t - muon.birth))
                };
                draw_circle(x, y, 0.07 * k, WHITE);
            } else if fate.reached {
                // Lies on the ground (carried up with it in the muon view).
                draw_circle(x, ground_y, 0.07 * k, GREEN);
            } else if self.t < fate.end + FLASH {
                let y = to_y(if self.muon_view { ground + fate.alt * self.setup.factor() } else { fate.alt });
                self.draw_flash(i, vec2(x, y), self.t - fate.end);
            }
        }

        if !self.muon_view {
            self.draw_histogram(&mut labels);
        }
        draw_labels(bounds, &labels);
        let keys = "R time dilation on/off   UP/DOWN energy   F muon's view   1 sea level  2 mountain   N new muons";
        draw_label_px(vec2(20.0, screen_height() - 52.0), keys, GRAY, 0.0);
    }

    fn hud(&self) -> Vec<String> {
        let setup = &self.setup;
        let mut lines = vec![format!(
            "{} GeV muons, {}, {}   gamma {:.1}   t = {:.1} us",
            setup.energy,
            if setup.relativistic { "with time dilation" } else { "WITHOUT time dilation" },
            if self.muon_view { "muon's view" } else { "our view" },
            setup.gamma(),
            self.t * 1e6
        )];
        lines.extend(wrap(&self.caption()));
        lines
    }

    fn describe(&self) -> String {
        "Cosmic-ray muons and time dilation, the classic evidence for special relativity. SI units,\n\
         drawn in km. Muons are made in the upper atmosphere (here uniformly between 10 and 20 km) and\n\
         fly straight down at nearly c. At rest they decay with a mean lifetime of 2.197 us, in which light\n\
         goes only 659 m, so without relativity almost none would reach the ground. With gamma = E / (m c^2)\n\
         (m c^2 = 105.7 MeV) their clocks run gamma times slower in our frame, so the mean decay length is\n\
         gamma beta c tau0: about 25 km at 4 GeV, and many reach the ground.\n\
         2000 muons are drawn from a seeded random generator (birth height, a random proper lifetime from\n\
         the exponential distribution, birth time within a 20 us window); each decays where its own\n\
         clock says so. Flashes mark decays; the histogram on the right counts decays by altitude\n\
         against the exact expectation. Energy losses in the air are ignored.\n\
         R toggles relativity off: lifetimes are then not dilated, and the muons die within a km or two.\n\
         F switches to the muon's point of view: in its frame its clock runs normally, but the atmosphere\n\
         rushes up at it and is length-contracted by gamma, so the ground is close. The km ticks are\n\
         shown contracted. Both frames give the same count reaching the ground, which is the point.\n\
         Ground choice: 1 sea level, 2 a mountain top at 1910 m (Mount Washington, as in the Frisch-Smith\n\
         1963 experiment, which compared muon rates there and at sea level).\n\
         Keys: UP/DOWN choose the energy (1, 2, 4, 10, 100 GeV), R toggles time dilation, 1/2 choose the\n\
         ground, F toggles the muon's view, N draws new muons. Changes restart the run."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let setup = &self.setup;
        let (produced, reached, decayed) = self.counts();
        vec![
            format!("energy = {} GeV, gamma = {:.2}, beta = {:.6}", setup.energy, setup.gamma(), setup.beta()),
            format!("time dilation = {}", if setup.relativistic { "on" } else { "off" }),
            format!("ground altitude = {:.0} m", setup.ground),
            format!("mean decay length = {:.2} km", setup.decay_length() / 1000.0),
            format!("view = {}", if self.muon_view { "muon's frame" } else { "ground frame" }),
            format!("muons so far: {produced} produced, {reached} reached the ground, {decayed} decayed in the air (of {MUON_COUNT})"),
            format!("lab time = {:.2} us, seed = {}", self.t * 1e6, self.seed),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(relativistic: bool, energy: f64, ground: f64) -> Setup {
        Setup { relativistic, energy, ground }
    }

    /// Fraction of muons born at altitude `h` that reach the ground: exp(-(h - ground) / L).
    fn survival_from(setup: &Setup, h: f64) -> f64 {
        (-(h - setup.ground) / setup.decay_length()).exp()
    }

    fn reached_fraction(setup: &Setup, n: usize) -> f64 {
        let muons = sample(n, 7, setup);
        muons.iter().filter(|muon| muon.lab.reached).count() as f64 / n as f64
    }

    #[test]
    fn sampled_survival_matches_prediction() {
        let n = 100_000;
        let setup = setup(true, 4.0, 0.0);
        let predicted = setup.passing(0.0);
        let measured = reached_fraction(&setup, n);
        let sigma = (predicted * (1.0 - predicted) / n as f64).sqrt();
        assert!((measured - predicted).abs() < 4.0 * sigma, "measured {measured}, predicted {predicted}");
    }

    #[test]
    fn mountain_sampling_matches_prediction() {
        let n = 100_000;
        let setup = setup(true, 2.0, MOUNTAIN);
        let predicted = setup.passing(MOUNTAIN);
        let measured = reached_fraction(&setup, n);
        let sigma = (predicted * (1.0 - predicted) / n as f64).sqrt();
        assert!((measured - predicted).abs() < 4.0 * sigma, "measured {measured}, predicted {predicted}");
    }

    #[test]
    fn classical_muons_never_reach_the_ground() {
        let measured = reached_fraction(&setup(false, 4.0, 0.0), 100_000);
        assert!(measured < 1e-4, "{measured}");
    }

    #[test]
    fn fifteen_km_numbers() {
        // gamma ~ 38 at 4 GeV: relativistic ~0.55, classical ~1e-10.
        let relativistic = survival_from(&setup(true, 4.0, 0.0), 15_000.0);
        let classical = survival_from(&setup(false, 4.0, 0.0), 15_000.0);
        assert!((relativistic - 0.55).abs() < 0.02, "{relativistic}");
        assert!(classical > 1e-11 && classical < 1e-9, "{classical}");
    }

    #[test]
    fn both_frames_agree() {
        for relativistic in [true, false] {
            let setup = setup(relativistic, 4.0, MOUNTAIN);
            for muon in sample(20_000, 3, &setup) {
                assert_eq!(muon.lab.reached, muon.frame.reached);
                if !muon.lab.reached {
                    // Remaining contracted distance at decay, stretched back by gamma, is the lab altitude.
                    let tau = (muon.lab.end - muon.birth) / setup.factor();
                    let left = muon.frame.alt - setup.beta() * C * tau;
                    let lab_altitude = setup.ground + setup.factor() * left;
                    assert!((lab_altitude - muon.lab.alt).abs() < 1e-3 * muon.lab.alt.max(1.0));
                }
            }
        }
    }

    #[test]
    fn histogram_prediction_accounts_for_every_muon() {
        let setup = setup(true, 4.0, 0.0);
        let decayed = setup.passing(BIRTH_MAX) - setup.passing(0.0);
        assert!((decayed + setup.passing(0.0) - 1.0).abs() < 1e-12);
    }
}
