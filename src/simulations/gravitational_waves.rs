use std::collections::VecDeque;
use std::f64::consts::PI;

use macroquad::prelude::*;

use crate::simulation::Simulation;

use super::text::{draw_label_px, label_size, wrap};

// Units: SI inside `Binary`; the scenes are given in solar masses, Mpc, Hz.
//
// Two point masses on a circular orbit lose energy to gravitational waves (quadrupole formula,
// Peters 1964). With M = m1 + m2 and the chirp mass Mc = (m1 m2)^(3/5) / M^(1/5):
//   da/dt = -(64/5) G^3 m1 m2 M / (c^5 a^3) = -beta / (a^3),  so  a(t)^4 = a0^4 - 4 beta t.
// The binary coalesces (a = 0) after t_c = a0^4 / (4 beta); we call tau = a^4 / (4 beta) the
// "time to coalescence". Kepler gives the orbital frequency, and the wave has f = 2 f_orb:
//   f(tau) ~ tau^(-3/8),   df/dt = (96/5) pi^(8/3) (G Mc/c^3)^(5/3) f^(11/3).
// The strain amplitude at distance D (face-on) and the two polarisations at inclination i are
//   h = (4/D) (G Mc/c^2)^(5/3) (pi f/c)^(2/3),
//   h+ = h (1 + cos^2 i)/2 cos(Phi),   hx = h cos(i) sin(Phi),   Phi = 2 x orbital phase.
// The point-mass formulas stop being valid at the innermost stable circular orbit (ISCO),
// a = 6 G M/c^2, which is where we call it a merger.
//
// Playback: the real inspiral is far too fast (and, for neutron stars, too long) to watch, so
// the animation runs on a log scale of the time to merger and the drawn orbit turns at a
// calm, visual rate (0.5 to 2 turns per second) that rises with the true frequency. Amplitudes
// and frequencies in the HUD are the real ones; the plot, the wave field and the ring are all
// driven by the same stored history of (phase, amplitude), so they stay in step.

const G: f64 = 6.674_30e-11;
const C: f64 = 299_792_458.0;
const M_SUN: f64 = 1.988_47e30;
const MPC: f64 = 3.085_677_581e22;
/// Light-years in a megaparsec.
const LY_PER_MPC: f64 = 3.261_564e6;
/// Proton diameter (m), roughly: the yardstick for the detector's arm-length change.
const PROTON: f64 = 1.7e-15;
/// LIGO arm length (m).
const LIGO_ARM: f64 = 4000.0;

/// The animation is sampled at this rate (steps per second of playback).
const STEPS_PER_SECOND: f64 = 120.0;
/// How much history the h(t) plot shows (s of playback).
const PLOT_SECONDS: f64 = 5.0;
/// Visual orbit rate (turns per second) at the start and at the ISCO.
const REV_START: f64 = 0.5;
const REV_END: f64 = 2.0;
/// Ringdown cartoon: orbit-equivalent rate (turns/s) and amplitude decay time (s).
const REV_RINGDOWN: f64 = 2.5;
const RINGDOWN_DECAY: f64 = 0.6;
/// After the merger the scene holds this long (s) before it restarts by itself.
const HOLD: f64 = 4.0;
/// Number of test particles in the ring.
const RING_PARTICLES: usize = 24;
/// Exaggeration multipliers that E cycles through, and inclinations (degrees) that I cycles through.
const EXAGGERATIONS: [f64; 4] = [1.0, 2.0, 4.0, 0.5];
const INCLINATIONS: [f64; 4] = [0.0, 30.0, 60.0, 90.0];

/// Hulse-Taylor pulsar PSR B1913+16 (orbital elements from Weisberg & Huang 2016).
const HT_PERIOD: f64 = 27_906.98; // s
const HT_ECCENTRICITY: f64 = 0.617_13;
const HT_M1: f64 = 1.4398; // M_sun
const HT_M2: f64 = 1.3886; // M_sun
const HT_SPAN_YEARS: f64 = 60.0;
const HT_YEARS_PER_SECOND: f64 = 3.0;
/// Seconds per year (Julian).
const YEAR: f64 = 365.25 * 86_400.0;
/// The drawn orbit takes this many seconds per revolution (not to scale: the real one is 7.75 h).
const HT_VISUAL_PERIOD: f64 = 6.0;

/// A circular binary, in SI units.
struct Binary {
    m1: f64,
    m2: f64,
    /// Distance to the observer (m).
    distance: f64,
}

impl Binary {
    fn new(m1_sun: f64, m2_sun: f64, distance_mpc: f64) -> Self {
        Binary { m1: m1_sun * M_SUN, m2: m2_sun * M_SUN, distance: distance_mpc * MPC }
    }

    fn total_mass(&self) -> f64 {
        self.m1 + self.m2
    }

    fn chirp_mass(&self) -> f64 {
        (self.m1 * self.m2).powf(0.6) / self.total_mass().powf(0.2)
    }

    /// beta in da/dt = -beta / a^3 (m^4/s).
    fn beta(&self) -> f64 {
        64.0 / 5.0 * G.powi(3) * self.m1 * self.m2 * self.total_mass() / C.powi(5)
    }

    /// Innermost stable circular orbit, 6 G M / c^2 (m).
    fn isco(&self) -> f64 {
        6.0 * G * self.total_mass() / (C * C)
    }

    /// Time to coalescence of a circular orbit of separation `a` (s).
    fn coalescence_time(&self, a: f64) -> f64 {
        a.powi(4) / (4.0 * self.beta())
    }

    /// Separation (m) from the time to coalescence (s): the closed form a = (4 beta tau)^(1/4).
    #[cfg(test)]
    fn separation(&self, tau: f64) -> f64 {
        (4.0 * self.beta() * tau).powf(0.25)
    }

    /// Gravitational-wave frequency (Hz) at separation `a`, from Kepler's third law.
    fn wave_frequency(&self, a: f64) -> f64 {
        let omega = (G * self.total_mass() / a.powi(3)).sqrt();
        omega / PI // f_gw = 2 f_orb = omega / pi
    }

    /// Separation (m) at which the wave frequency is `f`.
    fn separation_at_frequency(&self, f: f64) -> f64 {
        (G * self.total_mass() / (PI * f).powi(2)).powf(1.0 / 3.0)
    }

    /// Face-on strain amplitude at wave frequency `f`.
    fn strain(&self, f: f64) -> f64 {
        let r_chirp = G * self.chirp_mass() / (C * C);
        4.0 / self.distance * r_chirp.powf(5.0 / 3.0) * (PI * f / C).powf(2.0 / 3.0)
    }

    /// Chirp rate df/dt (Hz/s) at wave frequency `f`.
    fn chirp_rate(&self, f: f64) -> f64 {
        let t_chirp = G * self.chirp_mass() / (C * C * C);
        96.0 / 5.0 * PI.powf(8.0 / 3.0) * t_chirp.powf(5.0 / 3.0) * f.powf(11.0 / 3.0)
    }

    /// Relative orbital speed over c.
    fn speed_over_c(&self, a: f64) -> f64 {
        (G * self.total_mass() / a).sqrt() / C
    }
}

/// dP/dt (s/s) of an eccentric binary of period `period` (s), eccentricity `e` and masses in kg
/// (Peters 1964): the circular result times the enhancement factor F(e).
fn period_derivative(m1: f64, m2: f64, period: f64, e: f64) -> f64 {
    let e2 = e * e;
    let enhancement = (1.0 + 73.0 / 24.0 * e2 + 37.0 / 96.0 * e2 * e2) / (1.0 - e2).powf(3.5);
    let x = 2.0 * PI * G / (period * C.powi(3));
    -192.0 * PI / 5.0 * x.powf(5.0 / 3.0) * m1 * m2 / (m1 + m2).powf(1.0 / 3.0) * enhancement
}

/// A scene with a circular inspiral.
struct Inspiral {
    name: &'static str,
    note: &'static str,
    binary: Binary,
    /// Wave frequency where the animation starts (Hz).
    start_frequency: f64,
    /// Playback seconds from start to merger at speed x1.
    duration: f64,
    /// Colour of the two stars.
    star_color: Color,
    /// Star radius on screen is this times (m / M_sun)^(1/3).
    star_size: f32,
}

fn inspirals() -> [Inspiral; 2] {
    [
        Inspiral {
            name: "GW150914-like: 36 + 29 M_sun BHs, 410 Mpc",
            note: "real: ~0.2 s from 35 Hz",
            binary: Binary::new(36.0, 29.0, 410.0),
            start_frequency: 35.0,
            duration: 14.0,
            star_color: Color::new(0.05, 0.05, 0.08, 1.0),
            star_size: 5.0,
        },
        Inspiral {
            name: "GW170817-like: 1.46 + 1.27 M_sun NSs, 40 Mpc",
            note: "real: ~100 s from 24 Hz",
            binary: Binary::new(1.46, 1.27, 40.0),
            start_frequency: 24.0,
            duration: 22.0,
            star_color: Color::new(0.55, 0.75, 1.0, 1.0),
            star_size: 11.0,
        },
    ]
}

/// One stored instant of the signal at the source (face-on amplitude and gravitational-wave phase).
#[derive(Clone, Copy)]
struct Sample {
    phase: f64,
    amplitude: f64,
}

pub struct GravitationalWaves {
    /// 0 and 1: circular inspirals; 2: the Hulse-Taylor pulsar.
    scene: usize,
    inspirals: [Inspiral; 2],
    /// ln(tau / tau_merger): the log time to merger, from `w_start` down to 0 at the ISCO.
    w: f64,
    w_start: f64,
    /// Orbital phase of the drawn orbit (rad).
    orbit_phase: f64,
    /// Seconds since the merger, if it has happened.
    since_merger: Option<f64>,
    history: VecDeque<Sample>,
    /// Playback speed is 2^speed_exp.
    speed_exp: i32,
    inclination: usize,
    exaggeration: usize,
    // Hulse-Taylor scene.
    years: f64,
    mean_anomaly: f64,
    ht_hold: f64,
}

impl GravitationalWaves {
    pub fn new() -> Self {
        let mut sim = GravitationalWaves {
            scene: 0,
            inspirals: inspirals(),
            w: 0.0,
            w_start: 0.0,
            orbit_phase: 0.0,
            since_merger: None,
            history: VecDeque::new(),
            speed_exp: 0,
            inclination: 0,
            exaggeration: 0,
            years: 0.0,
            mean_anomaly: 0.0,
            ht_hold: 0.0,
        };
        sim.restart();
        sim
    }

    fn inspiral(&self) -> &Inspiral {
        &self.inspirals[self.scene.min(1)]
    }

    fn restart(&mut self) {
        let inspiral = self.inspiral();
        let binary = &inspiral.binary;
        let a_start = binary.separation_at_frequency(inspiral.start_frequency);
        self.w_start = 4.0 * (a_start / binary.isco()).ln();
        self.w = self.w_start;
        self.orbit_phase = 0.0;
        self.since_merger = None;
        self.history.clear();
        self.years = 0.0;
        self.mean_anomaly = 0.0;
        self.ht_hold = 0.0;
        self.record();
    }

    fn speed(&self) -> f64 {
        2f64.powi(self.speed_exp)
    }

    /// Separation (m) now, from the log time to merger.
    fn separation(&self) -> f64 {
        self.inspiral().binary.isco() * (self.w / 4.0).exp()
    }

    /// Face-on strain amplitude right now (the ringdown is a decaying cartoon).
    fn amplitude(&self) -> f64 {
        let binary = &self.inspiral().binary;
        let h_merger = binary.strain(binary.wave_frequency(binary.isco()));
        match self.since_merger {
            None => binary.strain(binary.wave_frequency(self.separation())),
            Some(t) => h_merger * (-t / RINGDOWN_DECAY).exp(),
        }
    }

    /// Strain at the ISCO, which sets the vertical scale of the plot and the ring.
    fn reference_strain(&self) -> f64 {
        let binary = &self.inspiral().binary;
        binary.strain(binary.wave_frequency(binary.isco()))
    }

    fn record(&mut self) {
        if self.scene > 1 {
            return;
        }
        let sample = Sample { phase: 2.0 * self.orbit_phase, amplitude: self.amplitude() };
        self.history.push_back(sample);
        let capacity = (PLOT_SECONDS * STEPS_PER_SECOND) as usize;
        while self.history.len() > capacity {
            self.history.pop_front();
        }
    }

    /// Visual turns per second of the drawn orbit: rises from REV_START to REV_END with f.
    fn visual_revolutions(&self) -> f64 {
        if self.since_merger.is_some() {
            return REV_RINGDOWN;
        }
        let inspiral = self.inspiral();
        let binary = &inspiral.binary;
        let f = binary.wave_frequency(self.separation());
        let f_end = binary.wave_frequency(binary.isco());
        let growth = (REV_END / REV_START).ln() / (f_end / inspiral.start_frequency).ln();
        REV_START * (f / inspiral.start_frequency).powf(growth)
    }

    /// The real orbital frequency (Hz) over the drawn one: how much the animation is slowed down.
    fn slow_motion(&self) -> f64 {
        let binary = &self.inspiral().binary;
        let f_orbit = binary.wave_frequency(self.separation()) / 2.0;
        f_orbit / self.visual_revolutions()
    }

    fn step_inspiral(&mut self, dt: f64) {
        match self.since_merger {
            None => {
                // e-folds of time to merger per second of playback, so the whole run lasts `duration`.
                let rate = self.w_start / self.inspiral().duration * self.speed();
                self.w -= rate * dt;
                if self.w <= 0.0 {
                    self.w = 0.0;
                    self.since_merger = Some(0.0);
                }
            }
            Some(t) => {
                self.since_merger = Some(t + dt);
                if t + dt > HOLD {
                    self.restart();
                    return;
                }
            }
        }
        self.orbit_phase += 2.0 * PI * self.visual_revolutions() * dt;
        self.record();
    }

    fn step_hulse_taylor(&mut self, dt: f64) {
        if self.ht_hold > 0.0 {
            self.ht_hold += dt;
            if self.ht_hold > 2.0 {
                self.years = 0.0;
                self.ht_hold = 0.0;
            }
        } else {
            self.years += HT_YEARS_PER_SECOND * self.speed() * dt;
            if self.years >= HT_SPAN_YEARS {
                self.years = HT_SPAN_YEARS;
                self.ht_hold = dt;
            }
        }
        self.mean_anomaly += 2.0 * PI * dt / HT_VISUAL_PERIOD;
    }

    /// Hulse-Taylor: dP/dt (s/s).
    fn ht_period_derivative() -> f64 {
        period_derivative(HT_M1 * M_SUN, HT_M2 * M_SUN, HT_PERIOD, HT_ECCENTRICITY)
    }

    /// Hulse-Taylor: how much later (s) periastron arrives after `years`, compared with a
    /// constant period. Each orbit is dP/dt x P shorter, so the shift is a parabola:
    /// t^2 / (2 P) dP/dt.
    fn ht_shift(years: f64) -> f64 {
        let t = years * YEAR;
        0.5 * Self::ht_period_derivative() / HT_PERIOD * t * t
    }

    fn format_time(t: f64) -> String {
        if t >= 1.0 {
            format!("{t:.2} s")
        } else if t >= 1e-3 {
            format!("{:.2} ms", t * 1e3)
        } else {
            format!("{:.1} us", t * 1e6)
        }
    }

    /// Inspiral: status line and what is happening, in words.
    fn hud_inspiral(&self) -> Vec<String> {
        let inspiral = self.inspiral();
        let binary = &inspiral.binary;
        let a = self.separation();
        let f = binary.wave_frequency(a);
        let cos_i = INCLINATIONS[self.inclination].to_radians().cos();
        let h = self.amplitude() * (1.0 + cos_i * cos_i) / 2.0;
        let black_holes = self.scene == 0;
        let status = match self.since_merger {
            None => {
                let tau = binary.coalescence_time(a) - binary.coalescence_time(binary.isco());
                format!(
                    "{}   merger in {} ({}), slowed {:.0}x   playback x{}",
                    inspiral.name,
                    Self::format_time(tau),
                    inspiral.note,
                    self.slow_motion(),
                    self.speed()
                )
            }
            Some(_) => format!("{}   MERGED", inspiral.name),
        };
        let pair = if black_holes { "black holes" } else { "neutron stars" };
        let light_years = binary.distance / MPC * LY_PER_MPC;
        let mut caption = match self.since_merger {
            None if self.history.len() <= 1 => format!(
                "Two {pair} orbit each other {:.0} km apart at {:.2}c. The orbit stirs space-time and \
                 sends out gravitational waves, which carry energy away: the {pair} spiral in, faster \
                 and faster. Press SPACE.",
                a / 1e3,
                binary.speed_over_c(a)
            ),
            None => format!(
                "Separation {:.0} km, speed {:.2}c. The waves (left) spiral out at the speed of light at \
                 twice the orbital frequency: now {f:.0} Hz, rising {:.0} Hz every second, the 'chirp' a \
                 detector hears (top right). {:.1} billion light-years away the strain is {h:.1e}: a {:.0} \
                 km detector arm changes length by 1/{:.0} of a proton (bottom right, hugely exaggerated).",
                a / 1e3,
                binary.speed_over_c(a),
                binary.chirp_rate(f),
                light_years / 1e9,
                LIGO_ARM / 1e3,
                PROTON / (h * LIGO_ARM)
            ),
            Some(_) if black_holes => "Merged into one black hole, which rings down in milliseconds (a cartoon \
                                       here). In the real GW150914 about 3 suns' worth of mass became wave \
                                       energy, more power than all the stars in the visible universe, for an instant."
                .to_string(),
            Some(_) => "The neutron stars collided. GW170817 was also seen in light: a gamma-ray burst 1.7 s \
                        later and a kilonova that forged heavy elements such as gold."
                .to_string(),
        };
        if self.inclination != 0 {
            caption.push_str(&format!(
                " Seen tilted at {} degrees, the waves are weaker and the x polarisation (blue) fades; \
                 edge-on it vanishes.",
                INCLINATIONS[self.inclination]
            ));
        }
        let mut lines = vec![status];
        lines.extend(wrap(&caption));
        lines
    }

    /// Hulse-Taylor: status line and the story, with live numbers.
    fn hud_hulse_taylor(&self) -> Vec<String> {
        let m = (HT_M1 + HT_M2) * M_SUN;
        let p_dot = Self::ht_period_derivative();
        // Kepler: a^3 = G M P^2 / (4 pi^2), and a ~ P^(2/3), so da/dt = (2/3) a (dP/dt) / P.
        let a = (G * m * HT_PERIOD * HT_PERIOD / (4.0 * PI * PI)).powf(1.0 / 3.0);
        let a_dot = 2.0 / 3.0 * a * p_dot / HT_PERIOD;
        let caption = format!(
            "Two neutron stars orbit each other every 7.75 hours; one is a pulsar, whose radio ticks \
             make a superb clock. General relativity says the orbit must shrink as it radiates \
             gravitational waves: by {:.1} m a year, so the orbit speeds up and the closest approach \
             (periastron) comes earlier and earlier, growing like a parabola. Year {:.0}: {:.1} s early, \
             orbit {:.0} m smaller. Observations match GR to 0.2%: the first evidence for gravitational \
             waves (Nobel prize 1993).",
            -a_dot * YEAR,
            1975.0 + self.years,
            -Self::ht_shift(self.years),
            -a_dot * YEAR * self.years
        );
        let mut lines = vec![format!(
            "Hulse-Taylor pulsar: 1.44 + 1.39 suns, period 7.75 h, period shrinking {:.0} us per year   playback x{}",
            -p_dot * YEAR * 1e6,
            self.speed()
        )];
        lines.extend(wrap(&caption));
        lines
    }

    /// Ring displacement factor: strain x factor = fractional stretch (before soft saturation).
    /// At x1 the strain at the ISCO stretches the ring by half of its radius.
    fn ring_factor(&self) -> f64 {
        0.5 / self.reference_strain() * EXAGGERATIONS[self.exaggeration]
    }

    /// Draws the wave field, the binary and the merger remnant in the square around `centre`.
    fn draw_orbit_panel(&self, centre: Vec2, half: f32) {
        let inspiral = self.inspiral();
        let binary = &inspiral.binary;

        // Colour field: h+ of the retarded signal, cos(2 theta - Phi(t - r/c)), fading like 1/r.
        // Sample k of the history is k steps old, so the wave at radius r left the source
        // r / WAVE_SPEED seconds ago; the pattern therefore spirals outwards.
        let wave_speed = 0.6 * half as f64;
        let cell = half / 34.0;
        let core = 0.12 * half;
        let h_ref = self.reference_strain();
        let n = (2.0 * half / cell) as i32;
        for i in 0..n {
            for j in 0..n {
                let dx = (i as f32 + 0.5) * cell - half;
                let dy = half - (j as f32 + 0.5) * cell; // y up
                let r = (dx * dx + dy * dy).sqrt();
                if r > half {
                    continue;
                }
                let age = (r as f64 / wave_speed * STEPS_PER_SECOND) as usize;
                let Some(index) = self.history.len().checked_sub(1 + age) else { continue };
                let sample = self.history[index];
                // Brightness uses h^0.4 so the weak early signal of the neutron stars is visible.
                let brightness = (sample.amplitude / h_ref).powf(0.4) * (core / r.max(core)).powf(0.8) as f64;
                let value = (2.0 * dy.atan2(dx) as f64 - sample.phase).cos() * brightness.min(1.0);
                let color = if value > 0.0 {
                    Color::new(1.0 * value as f32, 0.55 * value as f32, 0.1 * value as f32, 1.0)
                } else {
                    Color::new(0.1 * -value as f32, 0.45 * -value as f32, 1.0 * -value as f32, 1.0)
                };
                draw_rectangle(centre.x + dx, centre.y - dy, cell + 0.5, cell + 0.5, color);
            }
        }
        draw_rectangle_lines(centre.x - half, centre.y - half, 2.0 * half, 2.0 * half, 1.0, DARKGRAY);

        // The binary, seen from above its orbital plane. The separation is drawn compressed
        // (power law) so that the whole inspiral fits: touching at the ISCO, `max_a` at the start.
        let radius = |m: f64| inspiral.star_size * (m / M_SUN).cbrt() as f32;
        let (radius1, radius2) = (radius(binary.m1), radius(binary.m2));
        let max_a = 0.8 * half;
        let a_isco = binary.isco();
        let a_start = binary.separation_at_frequency(inspiral.start_frequency);
        let a_draw = |a: f64| {
            let fraction = ((a - a_isco) / (a_start - a_isco)).clamp(0.0, 1.0).powf(0.35) as f32;
            radius1 + radius2 + (max_a - radius1 - radius2) * fraction
        };

        if self.since_merger.is_some() {
            // The remnant: one black hole (or a neutron-star remnant), with a ringing outline.
            let t = self.since_merger.unwrap_or(0.0);
            let size = (radius1.powi(3) + radius2.powi(3)).cbrt();
            let ring = size * (1.0 + 0.15 * (self.amplitude() / h_ref) as f32 * (2.0 * PI * REV_RINGDOWN * t).sin() as f32);
            draw_circle(centre.x, centre.y, ring, inspiral.star_color);
            draw_circle_lines(centre.x, centre.y, ring, 2.0, WHITE);
            draw_text("merged", centre.x - 28.0, centre.y + half - 8.0, label_size(), YELLOW);
            return;
        }
        let a = a_draw(self.separation());
        let fraction1 = (binary.m2 / binary.total_mass()) as f32; // the heavier star sits closer to the centre
        let fraction2 = (binary.m1 / binary.total_mass()) as f32;
        let direction = vec2(self.orbit_phase.cos() as f32, -(self.orbit_phase.sin() as f32));
        draw_circle(centre.x + direction.x * a * fraction1, centre.y + direction.y * a * fraction1, radius1, inspiral.star_color);
        draw_circle_lines(centre.x + direction.x * a * fraction1, centre.y + direction.y * a * fraction1, radius1, 2.0, WHITE);
        draw_circle(centre.x - direction.x * a * fraction2, centre.y - direction.y * a * fraction2, radius2, inspiral.star_color);
        draw_circle_lines(centre.x - direction.x * a * fraction2, centre.y - direction.y * a * fraction2, radius2, 2.0, WHITE);
    }

    /// Scrolling h+(t) and hx(t) as the detector would record them.
    fn draw_plot(&self, left: f32, top: f32, width: f32, height: f32) {
        let mid = top + height / 2.0;
        draw_rectangle_lines(left, top, width, height, 1.0, DARKGRAY);
        draw_line(left, mid, left + width, mid, 1.0, Color::new(0.3, 0.3, 0.35, 1.0));
        let font = label_size();
        draw_text("what a detector records: the strain, stretched in time", left, top - 0.5 * font, font, GRAY);
        let h_ref = self.reference_strain();
        draw_text(format!("+-{:.1e}", h_ref), left + 4.0, top + font, font, GRAY);

        let incl = INCLINATIONS[self.inclination].to_radians();
        let plus = (1.0 + incl.cos().powi(2)) / 2.0;
        let cross = incl.cos();
        let capacity = (PLOT_SECONDS * STEPS_PER_SECOND) as f32;
        let scale = 0.45 * height as f64 / h_ref;
        let point = |k: usize, value: f64| vec2(left + width * (k as f32 + 0.5) / capacity, mid - (value * scale) as f32);
        let mut previous: Option<(Vec2, Vec2)> = None;
        for (k, sample) in self.history.iter().enumerate() {
            let h = sample.amplitude;
            let now = (point(k, h * plus * sample.phase.cos()), point(k, h * cross * sample.phase.sin()));
            if let Some((p_plus, p_cross)) = previous {
                draw_line(p_cross.x, p_cross.y, now.1.x, now.1.y, 1.5, Color::new(0.3, 0.6, 1.0, 1.0));
                draw_line(p_plus.x, p_plus.y, now.0.x, now.0.y, 2.0, Color::new(1.0, 0.6, 0.15, 1.0));
            }
            previous = Some(now);
        }
        // On a dark backing, as the curves run underneath.
        let right = vec2(left + width - 6.0, top + 0.9 * font);
        draw_label_px(right, "+ polarisation", Color::new(1.0, 0.6, 0.15, 1.0), 1.0);
        draw_label_px(right + vec2(0.0, 1.3 * font), "x polarisation", Color::new(0.3, 0.6, 1.0, 1.0), 1.0);
        draw_text("older", left + 4.0, top + height + 1.2 * font, font, GRAY);
        draw_text("now", left + width - 2.0 * font, top + height + 1.2 * font, font, GRAY);
    }

    /// A ring of free test particles in the plane of the sky, stretched and squeezed by the wave.
    fn draw_ring(&self, centre: Vec2, radius: f32) {
        let Some(sample) = self.history.back() else { return };
        let incl = INCLINATIONS[self.inclination].to_radians();
        // The strain times the exaggeration, softly limited so the ring never turns inside out.
        let stretch = self.ring_factor() * sample.amplitude;
        let stretch = 0.9 * (stretch / 0.9).tanh();
        let h_plus = stretch * (1.0 + incl.cos().powi(2)) / 2.0 * sample.phase.cos();
        let h_cross = stretch * incl.cos() * sample.phase.sin();

        draw_circle_lines(centre.x, centre.y, radius, 1.0, Color::new(0.3, 0.3, 0.35, 1.0));
        let mut points = Vec::with_capacity(RING_PARTICLES);
        for k in 0..RING_PARTICLES {
            let angle = 2.0 * PI * k as f64 / RING_PARTICLES as f64;
            let (x, y) = (angle.cos(), angle.sin());
            // Displacement of a free particle at (x, y): (h+ x + hx y, hx x - h+ y) / 2, in units of the radius.
            let dx = 0.5 * (h_plus * x + h_cross * y);
            let dy = 0.5 * (h_cross * x - h_plus * y);
            points.push(vec2(centre.x + radius * (x + dx) as f32, centre.y - radius * (y + dy) as f32));
        }
        for k in 0..RING_PARTICLES {
            let next = points[(k + 1) % RING_PARTICLES];
            draw_line(points[k].x, points[k].y, next.x, next.y, 1.0, Color::new(0.5, 0.5, 0.6, 1.0));
        }
        for (k, p) in points.iter().enumerate() {
            let color = if k % (RING_PARTICLES / 4) == 0 { YELLOW } else { WHITE };
            draw_circle(p.x, p.y, 3.0, color);
        }
        draw_circle(centre.x, centre.y, 2.0, GRAY);
        let font = label_size();
        let lines = [
            "a ring of floating particles".to_string(),
            "as the wave passes through it".to_string(),
            // Strain times the ring factor is the drawn stretch, so the factor is the exaggeration.
            format!("(stretch exaggerated {:.0e} times,", self.ring_factor()),
            "E changes it)".to_string(),
        ];
        for (i, line) in lines.iter().enumerate() {
            draw_text(line, centre.x + radius + 1.5 * font, centre.y - radius + 1.3 * font * (i as f32 + 0.5), font, GRAY);
        }
    }

    /// Hulse-Taylor: the eccentric orbit of the two stars about their centre of mass.
    fn draw_hulse_taylor_orbit(&self, centre: Vec2, half: f32) {
        draw_rectangle_lines(centre.x - half, centre.y - half, 2.0 * half, 2.0 * half, 1.0, DARKGRAY);
        let e = HT_ECCENTRICITY;
        let a = 0.85 * half as f64;
        let b = a * (1.0 - e * e).sqrt();
        let total = HT_M1 + HT_M2;
        // Relative position measured from the focus (the centre of mass); the ellipse is centred
        // on the panel. Screen y is down, so flip the sign of y.
        let focus = vec2(centre.x + (a * e) as f32, centre.y);
        let place = |eccentric_anomaly: f64, fraction: f64| {
            let x = a * (eccentric_anomaly.cos() - e) * fraction;
            let y = b * eccentric_anomaly.sin() * fraction;
            vec2(focus.x + x as f32, focus.y - y as f32)
        };
        let fraction1 = HT_M2 / total;
        let fraction2 = -HT_M1 / total;
        for (fraction, color) in [(fraction1, Color::new(0.4, 0.5, 0.7, 1.0)), (fraction2, Color::new(0.5, 0.4, 0.4, 1.0))] {
            let steps = 120;
            for k in 0..steps {
                let (u, v) = (2.0 * PI * k as f64 / steps as f64, 2.0 * PI * (k + 1) as f64 / steps as f64);
                let (p, q) = (place(u, fraction), place(v, fraction));
                draw_line(p.x, p.y, q.x, q.y, 1.0, color);
            }
        }
        // Kepler's equation M = E - e sin E, by Newton iteration.
        let mean = self.mean_anomaly.rem_euclid(2.0 * PI);
        let mut eccentric = mean;
        for _ in 0..12 {
            eccentric -= (eccentric - e * eccentric.sin() - mean) / (1.0 - e * eccentric.cos());
        }
        let pulsar = place(eccentric, fraction1);
        let companion = place(eccentric, fraction2);
        draw_circle(focus.x, focus.y, 2.5, GRAY);
        draw_circle(pulsar.x, pulsar.y, 9.0, Color::new(0.6, 0.8, 1.0, 1.0));
        draw_circle(companion.x, companion.y, 9.0, Color::new(1.0, 0.7, 0.5, 1.0));
        let font = label_size();
        draw_text("pulsar", pulsar.x + 12.0, pulsar.y - 8.0, font, WHITE);
        draw_text("companion", companion.x + 12.0, companion.y - 8.0, font, GRAY);
        draw_text("orbit not to scale, speed only for show", centre.x - half + 6.0, centre.y + half - 8.0, font, GRAY);
    }

    /// Hulse-Taylor: the cumulative periastron shift against years, a parabola.
    fn draw_shift_plot(&self, left: f32, top: f32, width: f32, height: f32) {
        draw_rectangle_lines(left, top, width, height, 1.0, DARKGRAY);
        let font = label_size();
        draw_text("how early periastron arrives, in seconds, as General Relativity predicts", left, top - 0.5 * font, font, GRAY);
        let max_shift = -Self::ht_shift(HT_SPAN_YEARS);
        let to_screen = |years: f64| {
            let shift = -Self::ht_shift(years);
            vec2(left + width * (years / HT_SPAN_YEARS) as f32, top + 0.05 * height + 0.9 * height * (shift / max_shift) as f32)
        };
        draw_line(left, top + 0.05 * height, left + width, top + 0.05 * height, 1.0, Color::new(0.4, 0.4, 0.45, 1.0));
        draw_text("0 s: what it would be with no waves", left + 1.5 * font, top + 0.05 * height + 1.3 * font, font, GRAY);
        draw_text(format!("{:.0} s", max_shift), left + width - 3.0 * font, top + height - 6.0, font, GRAY);
        draw_text("1975", left, top + height + 1.2 * font, font, GRAY);
        draw_text("2035", left + width - 2.5 * font, top + height + 1.2 * font, font, GRAY);
        let steps = 120;
        let mut previous = to_screen(0.0);
        for k in 1..=steps {
            let years = HT_SPAN_YEARS * k as f64 / steps as f64;
            let point = to_screen(years);
            let color = if years <= self.years { ORANGE } else { Color::new(0.35, 0.3, 0.2, 1.0) };
            draw_line(previous.x, previous.y, point.x, point.y, 2.5, color);
            previous = point;
        }
        let dot = to_screen(self.years);
        draw_circle(dot.x, dot.y, 6.0, YELLOW);
    }
}

impl Simulation for GravitationalWaves {
    fn step(&mut self, dt: f64) {
        if self.scene == 2 {
            self.step_hulse_taylor(dt);
        } else {
            self.step_inspiral(dt);
        }
    }

    fn is_over(&self) -> bool {
        false
    }

    fn world_bounds(&self) -> Rect {
        // Everything is drawn in screen coordinates (see `draw`).
        Rect::new(0.0, 0.0, 1.0, 1.0)
    }

    fn dt(&self) -> f64 {
        1.0 / STEPS_PER_SECOND
    }

    fn handle_input(&mut self) {
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3];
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
            self.speed_exp = (self.speed_exp + 1).min(3);
        }
        if is_key_pressed(KeyCode::Down) {
            self.speed_exp = (self.speed_exp - 1).max(-2);
        }
        if is_key_pressed(KeyCode::I) {
            self.inclination = (self.inclination + 1) % INCLINATIONS.len();
        }
        if is_key_pressed(KeyCode::E) {
            self.exaggeration = (self.exaggeration + 1) % EXAGGERATIONS.len();
        }
    }

    fn hud(&self) -> Vec<String> {
        if self.scene == 2 {
            self.hud_hulse_taylor()
        } else {
            self.hud_inspiral()
        }
    }

    fn describe(&self) -> String {
        "Gravitational waves from binary stars. SI units inside, scenes in solar masses, Mpc and Hz.\n\
         Two point masses on a circular orbit lose energy to gravitational waves (quadrupole formula,\n\
         Peters 1964), so they spiral together: a(t)^4 = a0^4 - 4 beta t. The wave frequency is twice\n\
         the orbital frequency and rises as f ~ tau^(-3/8) (tau = time to coalescence), with\n\
         df/dt = (96/5) pi^(8/3) (G Mc / c^3)^(5/3) f^(11/3), Mc the chirp mass: the 'chirp'.\n\
         Strain at distance D (face-on): h = (4/D) (G Mc / c^2)^(5/3) (pi f / c)^(2/3). At inclination i the\n\
         two polarisations are h+ = h (1 + cos^2 i)/2 cos(Phi) and hx = h cos(i) sin(Phi).\n\
         The point-mass formulas stop at the innermost stable circular orbit (a = 6 G M / c^2), called\n\
         the merger here; the ringdown after it is a decaying cartoon, not computed.\n\
         Scene 1: GW150914-like, black holes of 36 and 29 suns at 410 Mpc (the first detection; really\n\
         about 0.2 s from 35 Hz to merger). Scene 2: GW170817-like, neutron stars of 1.46 and 1.27 suns at\n\
         40 Mpc (really about 100 s from 24 Hz).\n\
         Playback runs on a log scale of the time to merger and the drawn orbit turns at a calm 0.5-2\n\
         turns per second; the numbers in the HUD (frequency, strain, separation, speed, how much a\n\
         LIGO arm (4 km) changes, compared with a proton) are the real ones.\n\
         Panels: the orbit from above with the waves spiralling out (orange and blue: space stretched one\n\
         way or the other), the strain h(t) plot, and a ring of free particles squeezed and stretched\n\
         by the + and x polarisations (amplitude enormously exaggerated).\n\
         Scene 3: the Hulse-Taylor binary pulsar (1.44 + 1.39 suns, 7.75 h orbit, e = 0.617). Its orbit\n\
         shrinks so the period drops by about 76 us per year; the cumulative shift of periastron time\n\
         over 60 years is plotted, which matches general relativity (Nobel prize 1993).\n\
         Keys: 1-3 choose the scene, R restarts, UP/DOWN change the playback speed (x1/4 to x8),\n\
         I cycles the inclination (0, 30, 60, 90 deg), E cycles the ring exaggeration. It never ends;\n\
         the inspirals restart after the merger."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        if self.scene == 2 {
            return vec![
                "scene = 3 Hulse-Taylor binary pulsar".to_string(),
                format!("years since the start = {:.2} (of {HT_SPAN_YEARS})", self.years),
                format!("cumulative periastron time shift = {:.3} s", Self::ht_shift(self.years)),
                format!("orbital period derivative = {:.4e} s/s", Self::ht_period_derivative()),
            ];
        }
        let inspiral = self.inspiral();
        let binary = &inspiral.binary;
        let a = self.separation();
        let mut lines = vec![
            format!("scene = {} ({})", self.scene + 1, inspiral.name),
            format!("inclination = {} deg, playback x{}", INCLINATIONS[self.inclination], self.speed()),
            format!("chirp mass = {:.3} Msun, total mass = {:.2} Msun", binary.chirp_mass() / M_SUN, binary.total_mass() / M_SUN),
        ];
        match self.since_merger {
            None => {
                let f = binary.wave_frequency(a);
                lines.push(format!("separation = {:.1} km (ISCO {:.1} km)", a / 1e3, binary.isco() / 1e3));
                lines.push(format!("wave frequency = {f:.2} Hz, chirp rate = {:.3e} Hz/s", binary.chirp_rate(f)));
                lines.push(format!("orbital speed = {:.3} c", binary.speed_over_c(a)));
                lines.push(format!("real time to merger = {:.4e} s", binary.coalescence_time(a) - binary.coalescence_time(binary.isco())));
            }
            Some(t) => lines.push(format!("merged {t:.2} s of playback ago (ringdown cartoon)")),
        }
        lines.push(format!("face-on strain h = {:.3e}", self.amplitude()));
        lines
    }

    fn draw(&self) {
        // Screen coordinates (y down) so that text and layout follow the window size.
        set_default_camera();
        let (w, h) = (screen_width(), screen_height());
        let font = label_size();
        // The top fifth is kept for the HUD.
        let half = (0.3 * h).min(0.2 * w);
        let orbit_centre = vec2(0.04 * w + half, 0.56 * h);
        let title = if self.scene == 2 {
            "the two neutron stars, seen from above"
        } else {
            "seen from above: the waves spiral out (orange and blue: space stretched one way or the other)"
        };
        draw_text(title, orbit_centre.x - half, orbit_centre.y - half - 0.5 * font, font, GRAY);

        if self.scene == 2 {
            self.draw_hulse_taylor_orbit(orbit_centre, half);
            self.draw_shift_plot(0.5 * w, 0.32 * h, 0.46 * w, 0.45 * h);
        } else {
            self.draw_orbit_panel(orbit_centre, half);
            self.draw_plot(0.5 * w, 0.32 * h, 0.46 * w, 0.2 * h);
            self.draw_ring(vec2(0.6 * w, 0.72 * h), 0.11 * h);
        }
        draw_text(
            "1 black holes  2 neutron stars  3 Hulse-Taylor pulsar   UP/DOWN speed   I tilt   E exaggeration   R restart",
            20.0,
            h - 52.0,
            font,
            GRAY,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gw150914() -> Binary {
        Binary::new(36.0, 29.0, 410.0)
    }

    fn gw170817() -> Binary {
        Binary::new(1.46, 1.27, 40.0)
    }

    #[test]
    fn chirp_mass_of_gw150914_is_about_28_solar_masses() {
        let chirp = gw150914().chirp_mass() / M_SUN;
        assert!((chirp - 28.1).abs() < 0.3, "chirp mass {chirp}");
    }

    #[test]
    fn coalescence_time_matches_numerical_integration_of_the_decay() {
        let binary = gw150914();
        let a0 = binary.separation_at_frequency(35.0);
        let (mut a, mut t) = (a0, 0.0);
        let beta = binary.beta();
        let dt = 1e-6;
        // RK4 on da/dt = -beta / a^3 until the separation reaches the ISCO.
        let rate = |a: f64| -beta / a.powi(3);
        while a > binary.isco() {
            let k1 = rate(a);
            let k2 = rate(a + 0.5 * dt * k1);
            let k3 = rate(a + 0.5 * dt * k2);
            let k4 = rate(a + dt * k3);
            a += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            t += dt;
        }
        let expected = binary.coalescence_time(a0) - binary.coalescence_time(binary.isco());
        assert!((t - expected).abs() / expected < 1e-3, "numeric {t} vs closed form {expected}");
        // The Newtonian coalescence time from 35 Hz is about 0.2 s.
        assert!((binary.coalescence_time(a0) - 0.19).abs() < 0.02);
    }

    #[test]
    fn frequency_follows_time_to_coalescence_to_the_minus_three_eighths() {
        let binary = gw150914();
        let (tau1, tau2) = (1.0, 0.01);
        let f1 = binary.wave_frequency(binary.separation(tau1));
        let f2 = binary.wave_frequency(binary.separation(tau2));
        let expected = (tau1 / tau2).powf(3.0 / 8.0);
        assert!(((f2 / f1) / expected - 1.0).abs() < 1e-9);
    }

    #[test]
    fn chirp_rate_matches_the_frequency_evolution() {
        let binary = gw150914();
        let tau = 0.1;
        let dt = 1e-6;
        let f = |tau: f64| binary.wave_frequency(binary.separation(tau));
        let numeric = (f(tau - dt) - f(tau + dt)) / (2.0 * dt);
        let formula = binary.chirp_rate(f(tau));
        assert!((numeric / formula - 1.0).abs() < 1e-4, "{numeric} vs {formula}");
    }

    #[test]
    fn gw150914_strain_peaks_near_1e_minus_21() {
        let binary = gw150914();
        let h = binary.strain(binary.wave_frequency(binary.isco()));
        assert!(h > 0.5e-21 && h < 3e-21, "h {h}");
    }

    #[test]
    fn gw170817_spends_about_100_seconds_in_band() {
        let binary = gw170817();
        let tau = binary.coalescence_time(binary.separation_at_frequency(24.0));
        assert!(tau > 80.0 && tau < 120.0, "time in band {tau}");
        // The wave reaches about a kilohertz at the ISCO.
        let f_end = binary.wave_frequency(binary.isco());
        assert!(f_end > 1000.0 && f_end < 2000.0, "f at ISCO {f_end}");
    }

    #[test]
    fn hulse_taylor_period_derivative_is_minus_2_4e_minus_12() {
        let p_dot = period_derivative(HT_M1 * M_SUN, HT_M2 * M_SUN, HT_PERIOD, HT_ECCENTRICITY);
        assert!((p_dot / -2.40e-12 - 1.0).abs() < 0.03, "dP/dt {p_dot}");
    }

    #[test]
    fn every_scene_changes_when_stepped() {
        for scene in 0..3 {
            let mut sim = GravitationalWaves::new();
            sim.scene = scene;
            sim.restart();
            let before = (sim.w, sim.orbit_phase, sim.years, sim.mean_anomaly);
            for _ in 0..120 {
                sim.step(sim.dt());
            }
            assert!(before != (sim.w, sim.orbit_phase, sim.years, sim.mean_anomaly));
        }
    }

    #[test]
    fn inspirals_reach_the_merger_and_restart() {
        for scene in 0..2 {
            let mut sim = GravitationalWaves::new();
            sim.scene = scene;
            sim.restart();
            let mut merged = false;
            for _ in 0..(40.0 * STEPS_PER_SECOND) as usize {
                sim.step(sim.dt());
                merged |= sim.since_merger.is_some();
            }
            assert!(merged, "scene {scene} never merged");
        }
    }
}
