use std::collections::VecDeque;

use macroquad::prelude::*;

use crate::simulation::Simulation;

// Units: SI (metres, kilograms, seconds, radians).
// Three identical pendulums hang from a ceiling in a row, and a spring joins each bob to the next.
// The springs' natural length is the distance between the pivots, so with every pendulum hanging
// straight down nothing is stretched. Each angle phi is measured from there, positive to the right.

const G: f64 = 9.81;
const M: f64 = 1.0;
/// Length of a pendulum: a rigid, massless rod.
const L: f64 = 1.0;
/// Distance between neighbouring pivots, and natural length of the springs.
const SPACING: f64 = 1.0;

const START_K: f64 = 2.0; // N/m
const K_STEP: f64 = 1.0;
const K_RANGE: (f64, f64) = (0.0, 10.0);
/// Largest angle at the start, in degrees. Up to 30 the bobs never hit each other
/// or a neighbour's rod.
const START_AMPLITUDE: f64 = 25.0;
const AMPLITUDE_STEP: f64 = 5.0;
const AMPLITUDE_RANGE: (f64, f64) = (5.0, 30.0);

/// The fastest possible mode has omega = 6.3 rad/s, so this is over 900 steps per cycle.
const DT: f64 = 1.0 / 960.0;

// Drawing, in metres with the ceiling at y = 0 and the first pivot at x = 0.
const BOB_RADIUS: f32 = 0.06;
const CEILING_OVERHANG: f32 = 0.3;
const VERTICAL_LENGTH: f32 = 0.6;
const ARC_RADIUS: f32 = 0.5;
const SPRING_LOOPS: usize = 8;
const SPRING_RADIUS: f32 = 0.045;
/// Strain (change of length / natural length) at which a spring has its full color.
const FULL_COLOR_STRAIN: f64 = 0.3;
/// One plot point every this many steps, keeping the last `PLOT_SECONDS`.
const PLOT_EVERY: u64 = 32;
const PLOT_SECONDS: f64 = 20.0;
const PLOT_LEN: usize = (PLOT_SECONDS / (DT * PLOT_EVERY as f64)) as usize;
const PLOT: Rect = Rect::new(-2.2, -2.6, 6.4, 1.2);
/// Angle at the top of the plot, in units of the largest angle at the start.
const PLOT_PHI_MAX: f64 = 1.5;

const COLORS: [Color; 3] = [ORANGE, Color::new(0.35, 0.75, 1.0, 1.0), Color::new(0.5, 0.9, 0.4, 1.0)];

fn pivot(i: usize) -> f64 {
    i as f64 * SPACING
}

fn bob(i: usize, phi: f64) -> [f64; 2] {
    [pivot(i) + L * phi.sin(), -L * phi.cos()]
}

/// Vector from bob `i` to bob `i + 1`, and its length.
fn spring(phi: [f64; 3], i: usize) -> ([f64; 2], f64) {
    let (a, b) = (bob(i, phi[i]), bob(i + 1, phi[i + 1]));
    let d = [b[0] - a[0], b[1] - a[1]];
    (d, d[0].hypot(d[1]))
}

/// Exact angular accelerations, for angles of any size.
fn accelerations(k: f64, phi: [f64; 3]) -> [f64; 3] {
    let mut a = phi.map(|phi| -G / L * phi.sin());
    for i in 0..2 {
        let (d, length) = spring(phi, i);
        // A stretched spring pulls bob i along d and bob i + 1 against it. Only the part of the
        // force along a bob's path, whose direction is (cos phi, sin phi), turns the pendulum.
        let tension_per_length = k * (length - SPACING) / length;
        for (j, sign) in [(i, 1.0), (i + 1, -1.0)] {
            let along_path = d[0] * phi[j].cos() + d[1] * phi[j].sin();
            a[j] += sign * tension_per_length * along_path / (M * L);
        }
    }
    a
}

/// Zero at rest with all pendulums hanging down.
fn energy(k: f64, phi: [f64; 3], omega: [f64; 3]) -> f64 {
    let pendulums: f64 = (0..3)
        .map(|i| 0.5 * M * (L * omega[i]).powi(2) + M * G * L * (1.0 - phi[i].cos()))
        .sum();
    let springs: f64 = (0..2).map(|i| 0.5 * k * (spring(phi, i).1 - SPACING).powi(2)).sum();
    pendulums + springs
}

/// One velocity Verlet step: second order and symplectic, so the energy error doesn't grow.
fn verlet_step(k: f64, phi: &mut [f64; 3], omega: &mut [f64; 3], dt: f64) {
    let a = accelerations(k, *phi);
    for i in 0..3 {
        omega[i] += 0.5 * a[i] * dt;
        phi[i] += omega[i] * dt;
    }
    let a = accelerations(k, *phi);
    for i in 0..3 {
        omega[i] += 0.5 * a[i] * dt;
    }
}

/// Angles of the pendulums in each small-angle normal mode, the slowest first. These are mutually
/// orthogonal, and the same for every `k`.
const MODE_SHAPES: [[f64; 3]; 3] = [[1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [1.0, -2.0, 1.0]];

/// Angular frequencies of the modes for small angles, where a spring's stretch is
/// L (phi_{i+1} - phi_i): omega^2 = g/L + (0, 1, 3) k/m.
fn mode_frequencies(k: f64) -> [f64; 3] {
    [0.0, 1.0, 3.0].map(|c| (G / L + c * k / M).sqrt())
}

/// Small-angle energy in each mode. Constant for small angles; large ones mix the modes.
fn mode_energies(k: f64, phi: [f64; 3], omega: [f64; 3]) -> [f64; 3] {
    let frequencies = mode_frequencies(k);
    std::array::from_fn(|mode| {
        let shape = MODE_SHAPES[mode];
        let norm = shape.iter().map(|s| s * s).sum::<f64>().sqrt();
        let amount = |u: [f64; 3]| (0..3).map(|i| shape[i] * u[i]).sum::<f64>() / norm;
        0.5 * M * L * L * (amount(omega).powi(2) + (frequencies[mode] * amount(phi)).powi(2))
    })
}

/// How the pendulums are placed before being let go, at rest.
#[derive(Clone, Copy)]
enum Start {
    /// All to the right, the middle one furthest.
    AllRight,
    /// Only this pendulum is pulled to the right.
    Pull(usize),
    Mode(usize),
}

/// The starts, in the order of the number keys.
const STARTS: [(KeyCode, Start); 6] = [
    (KeyCode::Key1, Start::AllRight),
    (KeyCode::Key2, Start::Pull(0)),
    (KeyCode::Key3, Start::Pull(1)),
    (KeyCode::Key4, Start::Mode(0)),
    (KeyCode::Key5, Start::Mode(1)),
    (KeyCode::Key6, Start::Mode(2)),
];

impl Start {
    /// Starting angles, the largest one being `amplitude`.
    fn angles(self, amplitude: f64) -> [f64; 3] {
        let shape = match self {
            Start::AllRight => [0.6, 1.0, 0.6],
            Start::Pull(i) => std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }),
            Start::Mode(i) => MODE_SHAPES[i],
        };
        let largest = shape.iter().fold(0.0, |max: f64, s| max.max(s.abs()));
        shape.map(|s| amplitude * s / largest)
    }

    fn name(self) -> &'static str {
        match self {
            Start::AllRight => "all to the right",
            Start::Pull(0) => "outer one pulled",
            Start::Pull(_) => "middle one pulled",
            Start::Mode(0) => "slow mode",
            Start::Mode(1) => "middle mode",
            Start::Mode(_) => "fast mode",
        }
    }
}

/// Three identical pendulums in a row, with springs joining the first bob to the second and the
/// second to the third. Small swings are a sum of three normal modes: all together, the outer two
/// in opposition with the middle one still, and the middle one against the outer two. The motion
/// itself is computed without the small-angle approximation.
/// Keys 1-6 pick the start, UP/DOWN change the spring constant, LEFT/RIGHT the starting angle,
/// R restarts.
/// Not modelled: the mass and weight of the rods and springs, and friction.
pub struct CoupledPendulums {
    /// Spring constant of both springs.
    k: f64,
    /// Largest starting angle, in degrees.
    amplitude: f64,
    start: Start,
    phi: [f64; 3],
    /// Angular velocities.
    omega: [f64; 3],
    t: f64,
    steps: u64,
    initial_energy: f64,
    /// Recent angles, oldest first.
    plot: VecDeque<[f64; 3]>,
}

impl CoupledPendulums {
    pub fn new() -> Self {
        Self::with(START_K, START_AMPLITUDE, Start::AllRight)
    }

    fn with(k: f64, amplitude: f64, start: Start) -> Self {
        let phi = start.angles(amplitude.to_radians());
        let omega = [0.0; 3];
        let initial_energy = energy(k, phi, omega);
        Self { k, amplitude, start, phi, omega, t: 0.0, steps: 0, initial_energy, plot: VecDeque::from([phi]) }
    }

    fn restart(&mut self) {
        *self = Self::with(self.k, self.amplitude, self.start);
    }

    fn bob_position(&self, i: usize) -> Vec2 {
        let [x, y] = bob(i, self.phi[i]);
        vec2(x as f32, y as f32)
    }

    /// The rod and bob, with the vertical and an arc showing the angle from it.
    fn draw_pendulum(&self, i: usize) {
        let pivot = vec2(pivot(i) as f32, 0.0);
        let bob = self.bob_position(i);
        draw_line(pivot.x, 0.0, pivot.x, -VERTICAL_LENGTH, 0.01, DARKGRAY);
        let arc_point = |j: usize| {
            let angle = self.phi[i] as f32 * j as f32 / 16.0;
            pivot + ARC_RADIUS * vec2(angle.sin(), -angle.cos())
        };
        for j in 0..16 {
            let (a, b) = (arc_point(j), arc_point(j + 1));
            draw_line(a.x, a.y, b.x, b.y, 0.012, COLORS[i]);
        }
        draw_line(pivot.x, pivot.y, bob.x, bob.y, 0.02, LIGHTGRAY);
        draw_circle(bob.x, bob.y, BOB_RADIUS, COLORS[i]);
    }

    /// A coil hanging below the line between the bobs; red when stretched, blue when compressed.
    fn draw_spring(&self, i: usize) {
        let (a, b) = (self.bob_position(i), self.bob_position(i + 1));
        let strain = spring(self.phi, i).1 / SPACING - 1.0;
        let tint = 1.0 - (strain.abs() / FULL_COLOR_STRAIN).min(1.0) as f32 * 0.75;
        let color = if strain > 0.0 { Color::new(1.0, tint, tint, 1.0) } else { Color::new(tint, tint, 1.0, 1.0) };

        let along = (b - a).normalize();
        let down = vec2(along.y, -along.x);
        let segments = SPRING_LOOPS * 24;
        let point = |j: usize| {
            let fraction = j as f32 / segments as f32;
            let turn = fraction * SPRING_LOOPS as f32 * std::f32::consts::TAU;
            // A circle moving from one bob to the other, starting and ending on the line.
            a + (b - a) * fraction + SPRING_RADIUS * (along * turn.sin() + down * (1.0 - turn.cos()))
        };
        for j in 0..segments {
            let (p, q) = (point(j), point(j + 1));
            draw_line(p.x, p.y, q.x, q.y, 0.012, color);
        }
    }

    /// Angle of each pendulum against time, the latest at the right edge once it has filled.
    fn draw_plot(&self) {
        draw_rectangle_lines(PLOT.x, PLOT.y, PLOT.w, PLOT.h, 0.02, DARKGRAY);
        let middle = PLOT.y + PLOT.h / 2.0;
        draw_line(PLOT.x, middle, PLOT.x + PLOT.w, middle, 0.01, DARKGRAY);
        let top = PLOT_PHI_MAX * self.amplitude.to_radians();
        let point = |j: usize, phi: f64| {
            vec2(
                PLOT.x + PLOT.w * j as f32 / (PLOT_LEN - 1) as f32,
                middle + PLOT.h / 2.0 * (phi / top) as f32,
            )
        };
        for i in 0..3 {
            for (j, (phi0, phi1)) in self.plot.iter().zip(self.plot.iter().skip(1)).enumerate() {
                let (a, b) = (point(j, phi0[i]), point(j + 1, phi1[i]));
                draw_line(a.x, a.y, b.x, b.y, 0.015, COLORS[i]);
            }
        }
    }
}

impl Simulation for CoupledPendulums {
    fn step(&mut self, dt: f64) {
        verlet_step(self.k, &mut self.phi, &mut self.omega, dt);
        self.t += dt;
        self.steps += 1;
        if self.steps % PLOT_EVERY == 0 {
            if self.plot.len() == PLOT_LEN {
                self.plot.pop_front();
            }
            self.plot.push_back(self.phi);
        }
    }

    fn is_over(&self) -> bool {
        false // no friction: it never stops
    }

    fn world_bounds(&self) -> Rect {
        // Aspect 1.5 like the default window, with room above for the HUD and below for the status.
        Rect::new(SPACING as f32 - 3.6, -3.0, 7.2, 4.8)
    }

    fn draw(&self) {
        for i in 0..3 {
            self.draw_pendulum(i);
        }
        for i in 0..2 {
            self.draw_spring(i);
        }
        draw_line(-CEILING_OVERHANG, 0.0, pivot(2) as f32 + CEILING_OVERHANG, 0.0, 0.03, GRAY);
        self.draw_plot();
    }

    fn dt(&self) -> f64 {
        DT
    }

    fn handle_input(&mut self) {
        for (key, start) in STARTS {
            if is_key_pressed(key) {
                self.start = start;
                self.restart();
            }
        }
        // A changed spring or angle starts the motion over.
        for (key, steps) in [(KeyCode::Up, 1.0), (KeyCode::Down, -1.0)] {
            if is_key_pressed(key) {
                self.k = (self.k + steps * K_STEP).clamp(K_RANGE.0, K_RANGE.1);
                self.restart();
            }
        }
        for (key, steps) in [(KeyCode::Right, 1.0), (KeyCode::Left, -1.0)] {
            if is_key_pressed(key) {
                self.amplitude =
                    (self.amplitude + steps * AMPLITUDE_STEP).clamp(AMPLITUDE_RANGE.0, AMPLITUDE_RANGE.1);
                self.restart();
            }
        }
        if is_key_pressed(KeyCode::R) {
            self.restart();
        }
    }

    fn hud(&self) -> Vec<String> {
        let [phi1, phi2, phi3] = self.phi.map(f64::to_degrees);
        let energy = energy(self.k, self.phi, self.omega);
        let drift = energy / self.initial_energy - 1.0;
        let frequencies = mode_frequencies(self.k);
        let in_modes = mode_energies(self.k, self.phi, self.omega);
        let total: f64 = in_modes.iter().sum();
        let mode = |i: usize| {
            format!("{:.2} Hz, {:.0}%", frequencies[i] / std::f64::consts::TAU, 100.0 * in_modes[i] / total)
        };
        vec![
            format!("t = {:.1} s   {} (1-6)   R: restart", self.t, self.start.name()),
            format!("k = {:.0} N/m (up/down)   angle {:.0} deg (left/right)", self.k, self.amplitude),
            format!("phi = {phi1:+.1} | {phi2:+.1} | {phi3:+.1} deg"),
            format!("modes: {}  |  {}  |  {}", mode(0), mode(1), mode(2)),
            format!("energy {energy:.3} J   drift {drift:+.0e}"),
        ]
    }

    fn describe(&self) -> String {
        "Three identical pendulums in a row (1 kg bobs on 1 m massless rods, 1 m apart, g = 9.81 m/s^2), with\n\
         springs joining bob 1 to bob 2 and bob 2 to bob 3 (both of spring constant k). SI units.\n\
         For small swings the motion is a sum of three normal modes:\n\
         slow mode, shape (1, 1, 1): all swing together, the springs never stretch, omega^2 = g/L;\n\
         middle mode, (1, 0, -1): the outer two in opposition, the middle one still, omega^2 = g/L + k/m;\n\
         fast mode, (1, -2, 1): the middle one against the outer two, omega^2 = g/L + 3k/m.\n\
         Starting with one bob pulled excites several modes, so the energy wanders from pendulum to\n\
         pendulum (beats), more slowly the weaker the springs. The HUD shows each mode's frequency and\n\
         share of the energy; the plot shows recent angles. Spring colours show stretch.\n\
         The motion itself is computed without the small-angle approximation (full sin(phi) and the real\n\
         spring geometry), so at large angles the mode shares drift a little.\n\
         Integrator: velocity Verlet, step 1/960 s; the energy drift is a check.\n\
         Starts: 1 all to the right, 2 an outer one pulled, 3 the middle one pulled, 4-6 a single mode.\n\
         Not modelled: the mass of the rods and springs, friction.\n\
         Keys: 1-6 pick the start; UP/DOWN change k (0-10 N/m); LEFT/RIGHT change the starting angle\n\
         (5-30 deg); both restart; R restarts. It never ends."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let [w1, w2, w3] = self.omega.map(f64::to_degrees);
        vec![
            format!("angular velocities = {w1:+.1} | {w2:+.1} | {w3:+.1} deg/s"),
            format!("spring constant = {} N/m, starting angle = {} deg", self.k, self.amplitude),
            format!("start = {}", self.start.name()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn accelerations_follow_from_the_energy() {
        let phi = [0.3, -0.4, 0.5];
        let h = 1e-6;
        let a = accelerations(7.0, phi);
        for i in 0..3 {
            let (mut plus, mut minus) = (phi, phi);
            plus[i] += h;
            minus[i] -= h;
            let slope = (energy(7.0, plus, [0.0; 3]) - energy(7.0, minus, [0.0; 3])) / (2.0 * h);
            assert!((a[i] + slope / (M * L * L)).abs() < 1e-7);
        }
    }

    #[test]
    fn small_modes_satisfy_the_equations_of_motion() {
        for k in [0.0, 2.0, 20.0] {
            for (shape, frequency) in MODE_SHAPES.iter().zip(mode_frequencies(k)) {
                let phi = shape.map(|s| 1e-6 * s);
                let a = accelerations(k, phi);
                for i in 0..3 {
                    assert!((a[i] + frequency * frequency * phi[i]).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn a_small_mode_comes_back_after_its_period() {
        let amplitude = 1e-4;
        for mode in 0..3 {
            let start = Start::Mode(mode).angles(amplitude);
            let period = TAU / mode_frequencies(START_K)[mode];
            let steps = (period / DT).round();
            let (mut phi, mut omega) = (start, [0.0; 3]);
            for _ in 0..steps as usize {
                verlet_step(START_K, &mut phi, &mut omega, period / steps);
            }
            for i in 0..3 {
                assert!((phi[i] - start[i]).abs() < 1e-4 * amplitude, "mode {mode}: {phi:?}");
            }
        }
    }

    #[test]
    fn small_swings_follow_the_exact_sum_of_modes() {
        let start = Start::Pull(0).angles(1e-4);
        let (mut phi, mut omega) = (start, [0.0; 3]);
        let frequencies = mode_frequencies(START_K);
        for step in 1..=(20.0 / DT) as usize {
            verlet_step(START_K, &mut phi, &mut omega, DT);
            let t = step as f64 * DT;
            for i in 0..3 {
                // (1, 0, 0) = (1, 1, 1) / 3 + (1, 0, -1) / 2 + (1, -2, 1) / 6
                let exact: f64 = (0..3)
                    .map(|m| 1e-4 / [3.0, 2.0, 6.0][m] * MODE_SHAPES[m][i] * (frequencies[m] * t).cos())
                    .sum();
                assert!((phi[i] - exact).abs() < 1e-3 * 1e-4);
            }
        }
    }

    #[test]
    fn mode_energies_add_up_and_stay_constant_for_small_swings() {
        let (k, mut phi, mut omega) = (5.0, Start::Pull(0).angles(1e-3), [0.0; 3]);
        let e0 = energy(k, phi, omega);
        let before = mode_energies(k, phi, omega);
        assert!((before.iter().sum::<f64>() / e0 - 1.0).abs() < 1e-2);
        for _ in 0..(20.0 / DT) as usize {
            verlet_step(k, &mut phi, &mut omega, DT);
            for (now, then) in mode_energies(k, phi, omega).iter().zip(before) {
                assert!((now - then).abs() < 1e-2 * e0);
            }
        }
    }

    #[test]
    fn conserves_energy_and_the_bobs_never_touch_or_leave_the_plot() {
        for k in 0..=K_RANGE.1 as usize {
            for amplitude in [5.0, 10.0, 15.0, 20.0, 25.0, AMPLITUDE_RANGE.1] {
                for (_, start) in STARTS {
                    let mut pendulums = CoupledPendulums::with(k as f64, amplitude, start);
                    for _ in 0..(60.0 / DT) as usize {
                        pendulums.step(DT);
                        let e = energy(pendulums.k, pendulums.phi, pendulums.omega);
                        assert!((e / pendulums.initial_energy - 1.0).abs() < 1e-4);
                        for i in 0..2 {
                            assert!(spring(pendulums.phi, i).1 > 2.0 * BOB_RADIUS as f64);
                            // Neither bob reaches the line of the other's rod.
                            let [left, right] = [pendulums.phi[i], pendulums.phi[i + 1]];
                            for rod in [left, right] {
                                let gap = SPACING * rod.cos() - L * (left - right).sin();
                                assert!(gap > BOB_RADIUS as f64, "k {k}, {amplitude} deg, gap {gap}");
                            }
                        }
                        let top = PLOT_PHI_MAX * amplitude.to_radians();
                        assert!(
                            pendulums.phi.iter().all(|phi| phi.abs() < top),
                            "k {k}, {amplitude} deg, {}: {:?}", start.name(), pendulums.phi
                        );
                    }
                }
            }
        }
    }
}
