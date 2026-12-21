use std::collections::VecDeque;

use macroquad::prelude::*;

use crate::simulation::Simulation;

// Units: SI (metres, kilograms, seconds).
// WALL - spring 1 - cart 1 - spring 2 - cart 2 - spring 3 - WALL. With every cart in its rest
// position all three springs have their natural length, so each cart's displacement x1, x2 from
// there (positive to the right) is all that matters.

/// Natural length of every spring.
const SPRING_LENGTH: f64 = 1.4;
const CART_WIDTH: f64 = 0.7;
/// Distance between the walls.
const TRACK_LENGTH: f64 = 3.0 * SPRING_LENGTH + 2.0 * CART_WIDTH;

/// How far the carts are pulled at the start. With the limits on `k` below, energy conservation
/// keeps every spring longer than zero, so the carts never hit each other or the walls: a spring
/// can't be compressed by more than START_PULL sqrt((40 + 40) / 5) = 1.2 m.
const START_PULL: f64 = 0.3;
const START_MASSES: [f64; 2] = [1.0, 2.0]; // kg
const START_STIFFNESSES: [f64; 3] = [20.0, 10.0, 30.0]; // N/m
const M_STEP: f64 = 0.5;
const M_RANGE: (f64, f64) = (0.5, 4.0);
const K_STEP: f64 = 5.0;
const K_RANGE: (f64, f64) = (5.0, 40.0);

/// The fastest possible mode has omega = 15 rad/s, so this is over 400 steps per cycle.
const DT: f64 = 1.0 / 960.0;

// Drawing, in metres with the floor at y = 0 and the left wall's face at x = 0.
const WALL_WIDTH: f32 = 0.25;
const WALL_HEIGHT: f32 = 0.9;
const WHEEL_RADIUS: f32 = 0.05;
/// Height of a cart per kg, so that its area shows its mass.
const CART_HEIGHT_PER_KG: f32 = 0.2;
const SPRING_Y: f32 = 0.16;
const SPRING_RADIUS: f32 = 0.07;
const SPRING_ZIGZAGS: usize = 12;
/// Strain (change of length / natural length) at which a spring has its full color.
const FULL_COLOR_STRAIN: f64 = 0.3;
/// One plot point every this many steps, keeping the last `PLOT_SECONDS`.
const PLOT_EVERY: u64 = 16;
const PLOT_SECONDS: f64 = 12.0;
const PLOT_LEN: usize = (PLOT_SECONDS / (DT * PLOT_EVERY as f64)) as usize;
const PLOT: Rect = Rect::new(0.0, -2.0, TRACK_LENGTH as f32, 1.7);
/// Displacement at the top of the plot. No allowed masses and springs go past it.
const PLOT_X_MAX: f64 = 0.7;

const CART_COLORS: [Color; 2] = [ORANGE, Color::new(0.35, 0.75, 1.0, 1.0)];
const SELECTED_COLOR: Color = YELLOW;

/// Cart masses `m` and spring constants `k`, left to right.
#[derive(Clone, Copy)]
struct Params {
    m: [f64; 2],
    k: [f64; 3],
}

/// A motion in which both carts oscillate at the same frequency.
#[derive(Clone, Copy)]
struct Mode {
    omega: f64,
    /// Displacements of the carts relative to each other, normalized to sum_i m_i shape_i^2 = 1.
    shape: [f64; 2],
}

/// How much longer each spring is than its natural length.
fn extensions(x: [f64; 2]) -> [f64; 3] {
    [x[0], x[1] - x[0], -x[1]]
}

impl Params {
    /// Hooke's law: a stretched spring pulls the carts at its ends towards each other.
    fn accelerations(&self, x: [f64; 2]) -> [f64; 2] {
        let e = extensions(x);
        let tension = [self.k[0] * e[0], self.k[1] * e[1], self.k[2] * e[2]];
        [(tension[1] - tension[0]) / self.m[0], (tension[2] - tension[1]) / self.m[1]]
    }

    fn energy(&self, x: [f64; 2], v: [f64; 2]) -> f64 {
        let kinetic: f64 = (0..2).map(|i| 0.5 * self.m[i] * v[i] * v[i]).sum();
        let elastic: f64 = self.k.iter().zip(extensions(x)).map(|(k, e)| 0.5 * k * e * e).sum();
        kinetic + elastic
    }

    /// The two normal modes, the slow one first. In the coordinates y_i = sqrt(m_i) x_i the
    /// equations of motion are y'' = -[[a, b], [b, d]] y, a symmetric matrix whose eigenvalues are
    /// omega^2 and whose eigenvectors are the modes.
    fn modes(&self) -> [Mode; 2] {
        let [m1, m2] = self.m;
        let [k1, k2, k3] = self.k;
        let a = (k1 + k2) / m1;
        let d = (k2 + k3) / m2;
        let b = -k2 / (m1 * m2).sqrt(); // never 0, so the modes are always distinct
        let half_gap = ((a - d) / 2.0).hypot(b);
        [-half_gap, half_gap].map(|offset| {
            let omega2 = (a + d) / 2.0 + offset;
            // First row of (matrix - omega^2) y = 0.
            let y = [-b, a - omega2];
            let norm = y[0].hypot(y[1]);
            Mode { omega: omega2.sqrt(), shape: [y[0] / norm / m1.sqrt(), y[1] / norm / m2.sqrt()] }
        })
    }

    /// How much of the energy is in `mode`. The modes don't exchange energy, so it stays constant.
    fn mode_energy(&self, mode: &Mode, x: [f64; 2], v: [f64; 2]) -> f64 {
        let amount = |u: [f64; 2]| (0..2).map(|i| self.m[i] * mode.shape[i] * u[i]).sum::<f64>();
        let (q, q_rate) = (amount(x), amount(v));
        0.5 * (q_rate * q_rate + mode.omega * mode.omega * q * q)
    }
}

/// One velocity Verlet step: second order and symplectic, so the energy error doesn't grow.
fn verlet_step(p: &Params, x: &mut [f64; 2], v: &mut [f64; 2], dt: f64) {
    let a = p.accelerations(*x);
    for i in 0..2 {
        v[i] += 0.5 * a[i] * dt;
        x[i] += v[i] * dt;
    }
    let a = p.accelerations(*x);
    for i in 0..2 {
        v[i] += 0.5 * a[i] * dt;
    }
}

/// How the carts are placed before being let go, at rest.
#[derive(Clone, Copy, PartialEq)]
enum Start {
    /// Only this cart (0 or 1) is pulled to the right; the other is at its rest position.
    Pull(usize),
    /// Both carts are placed in the shape of this mode (0 slow, 1 fast).
    Mode(usize),
}

impl Start {
    fn displacements(self, p: &Params) -> [f64; 2] {
        match self {
            Start::Pull(0) => [START_PULL, 0.0],
            Start::Pull(_) => [0.0, START_PULL],
            Start::Mode(i) => {
                let shape = p.modes()[i].shape;
                let scale = START_PULL / shape[0].abs().max(shape[1].abs());
                shape.map(|s| s * scale)
            }
        }
    }

    fn name(self) -> &'static str {
        match self {
            Start::Pull(0) => "cart 1 pulled",
            Start::Pull(_) => "cart 2 pulled",
            Start::Mode(0) => "slow mode",
            Start::Mode(_) => "fast mode",
        }
    }
}

/// Two carts on a frictionless track, joined to each other and to the walls by three springs, with
/// different masses and spring constants. Any motion is a sum of two normal modes: a slow one with
/// the carts moving together and a fast one with them moving in opposition.
/// Keys 1-4 pick the start, LEFT/RIGHT a cart or spring, UP/DOWN change its mass or spring
/// constant, R restarts.
/// Not modelled: the springs' mass, friction, and the turning of the wheels.
pub struct CoupledCarts {
    params: Params,
    start: Start,
    /// Selected part, left to right: 0, 2, 4 are the springs and 1, 3 the carts.
    selected: usize,
    x: [f64; 2],
    v: [f64; 2],
    t: f64,
    steps: u64,
    initial_energy: f64,
    /// Recent displacements, oldest first.
    plot: VecDeque<[f64; 2]>,
}

impl CoupledCarts {
    pub fn new() -> Self {
        Self::with(Params { m: START_MASSES, k: START_STIFFNESSES }, Start::Pull(0), 1)
    }

    fn with(params: Params, start: Start, selected: usize) -> Self {
        let x = start.displacements(&params);
        let v = [0.0; 2];
        let initial_energy = params.energy(x, v);
        Self { params, start, selected, x, v, t: 0.0, steps: 0, initial_energy, plot: VecDeque::from([x]) }
    }

    fn restart(&mut self) {
        *self = Self::with(self.params, self.start, self.selected);
    }

    /// Changes the selected part by `steps` steps of its mass or spring constant.
    fn adjust_selected(&mut self, steps: f64) {
        let index = self.selected / 2;
        if self.selected % 2 == 0 {
            let k = &mut self.params.k[index];
            *k = (*k + steps * K_STEP).clamp(K_RANGE.0, K_RANGE.1);
        } else {
            let m = &mut self.params.m[index];
            *m = (*m + steps * M_STEP).clamp(M_RANGE.0, M_RANGE.1);
        }
    }

    /// The left edge of cart `i` when its displacement is `x`.
    fn cart_left(i: usize, x: f64) -> f64 {
        SPRING_LENGTH + i as f64 * (CART_WIDTH + SPRING_LENGTH) + x
    }

    /// The two ends of spring `i`.
    fn spring_ends(&self, i: usize) -> (f64, f64) {
        let left = if i == 0 { 0.0 } else { Self::cart_left(i - 1, self.x[i - 1]) + CART_WIDTH };
        let right = if i == 2 { TRACK_LENGTH } else { Self::cart_left(i, self.x[i]) };
        (left, right)
    }

    /// A zigzag, thicker for stiffer springs; red when stretched and blue when compressed.
    fn draw_spring(&self, i: usize) {
        let (left, right) = self.spring_ends(i);
        let strain = (right - left) / SPRING_LENGTH - 1.0;
        let tint = 1.0 - (strain.abs() / FULL_COLOR_STRAIN).min(1.0) as f32 * 0.75;
        let color = if strain > 0.0 { Color::new(1.0, tint, tint, 1.0) } else { Color::new(tint, tint, 1.0, 1.0) };
        let width = 0.01 + 0.001 * self.params.k[i] as f32;

        // Straight end pieces, with the zigzag in between.
        let point = |j: usize| {
            let fraction = j as f32 / (SPRING_ZIGZAGS + 2) as f32;
            let side = match j {
                _ if j <= 1 || j > SPRING_ZIGZAGS => 0.0,
                _ if j % 2 == 0 => SPRING_RADIUS,
                _ => -SPRING_RADIUS,
            };
            vec2(left as f32 + (right - left) as f32 * fraction, SPRING_Y + side)
        };
        for j in 0..SPRING_ZIGZAGS + 2 {
            let (a, b) = (point(j), point(j + 1));
            draw_line(a.x, a.y, b.x, b.y, width, color);
        }
        if self.selected == 2 * i {
            draw_line(left as f32, -0.06, right as f32, -0.06, 0.04, SELECTED_COLOR);
        }
    }

    fn draw_cart(&self, i: usize) {
        let left = Self::cart_left(i, self.x[i]) as f32;
        let width = CART_WIDTH as f32;
        let body_bottom = 2.0 * WHEEL_RADIUS;
        let height = CART_HEIGHT_PER_KG * self.params.m[i] as f32;
        draw_rectangle(left, body_bottom, width, height, CART_COLORS[i]);
        for wheel_x in [left + 0.2 * width, left + 0.8 * width] {
            draw_circle(wheel_x, WHEEL_RADIUS, WHEEL_RADIUS, LIGHTGRAY);
        }
        // A mark at the cart's center, and one on the floor at its rest position.
        let center = left + width / 2.0;
        draw_line(center, body_bottom, center, body_bottom + height, 0.015, BLACK);
        let rest = Self::cart_left(i, 0.0) as f32 + width / 2.0;
        draw_line(rest, -0.12, rest, 0.0, 0.02, CART_COLORS[i]);
        if self.selected == 2 * i + 1 {
            draw_line(left, -0.06, left + width, -0.06, 0.04, SELECTED_COLOR);
        }
    }

    /// Displacement of each cart against time, the latest at the right edge once it has filled.
    fn draw_plot(&self) {
        draw_rectangle_lines(PLOT.x, PLOT.y, PLOT.w, PLOT.h, 0.02, DARKGRAY);
        let middle = PLOT.y + PLOT.h / 2.0;
        draw_line(PLOT.x, middle, PLOT.x + PLOT.w, middle, 0.01, DARKGRAY);
        let point = |j: usize, x: f64| {
            vec2(
                PLOT.x + PLOT.w * j as f32 / (PLOT_LEN - 1) as f32,
                middle + PLOT.h / 2.0 * (x / PLOT_X_MAX) as f32,
            )
        };
        for i in 0..2 {
            for (j, (x0, x1)) in self.plot.iter().zip(self.plot.iter().skip(1)).enumerate() {
                let (a, b) = (point(j, x0[i]), point(j + 1, x1[i]));
                draw_line(a.x, a.y, b.x, b.y, 0.02, CART_COLORS[i]);
            }
        }
    }
}

impl Simulation for CoupledCarts {
    fn step(&mut self, dt: f64) {
        verlet_step(&self.params, &mut self.x, &mut self.v, dt);
        self.t += dt;
        self.steps += 1;
        if self.steps % PLOT_EVERY == 0 {
            if self.plot.len() == PLOT_LEN {
                self.plot.pop_front();
            }
            self.plot.push_back(self.x);
        }
    }

    fn is_over(&self) -> bool {
        false // no friction: it never stops
    }

    fn world_bounds(&self) -> Rect {
        // Aspect 1.5 like the default window, with room above for the HUD.
        Rect::new(TRACK_LENGTH as f32 / 2.0 - 3.6, -2.4, 7.2, 4.8)
    }

    fn draw(&self) {
        let length = TRACK_LENGTH as f32;
        draw_line(-WALL_WIDTH, -0.01, length + WALL_WIDTH, -0.01, 0.02, GRAY);
        draw_rectangle(-WALL_WIDTH, 0.0, WALL_WIDTH, WALL_HEIGHT, GRAY);
        draw_rectangle(length, 0.0, WALL_WIDTH, WALL_HEIGHT, GRAY);
        for i in 0..3 {
            self.draw_spring(i);
        }
        for i in 0..2 {
            self.draw_cart(i);
        }
        self.draw_plot();
    }

    fn dt(&self) -> f64 {
        DT
    }

    fn handle_input(&mut self) {
        let starts = [
            (KeyCode::Key1, Start::Pull(0)),
            (KeyCode::Key2, Start::Pull(1)),
            (KeyCode::Key3, Start::Mode(0)),
            (KeyCode::Key4, Start::Mode(1)),
        ];
        for (key, start) in starts {
            if is_key_pressed(key) {
                self.start = start;
                self.restart();
            }
        }
        if is_key_pressed(KeyCode::Left) {
            self.selected = self.selected.saturating_sub(1);
        }
        if is_key_pressed(KeyCode::Right) {
            self.selected = (self.selected + 1).min(4);
        }
        // A changed part starts the motion over, since the modes are different.
        for (key, steps) in [(KeyCode::Up, 1.0), (KeyCode::Down, -1.0)] {
            if is_key_pressed(key) {
                self.adjust_selected(steps);
                self.restart();
            }
        }
        if is_key_pressed(KeyCode::R) {
            self.restart();
        }
    }

    fn hud(&self) -> Vec<String> {
        let p = &self.params;
        let [m1, m2] = p.m;
        let [k1, k2, k3] = p.k;
        let energy = p.energy(self.x, self.v);
        let drift = energy / self.initial_energy - 1.0;
        let [slow, fast] = p.modes().map(|mode| {
            let share = 100.0 * p.mode_energy(&mode, self.x, self.v) / energy;
            let ratio = mode.shape[1] / mode.shape[0];
            format!("{:.2} Hz, x2/x1 = {:+.2}, {:.0}% of energy", mode.omega / std::f64::consts::TAU, ratio, share)
        });
        vec![
            format!("t = {:.1} s   {} (1-4)   R: restart", self.t, self.start.name()),
            format!("k = {k1:.0} | {k2:.0} | {k3:.0} N/m   m = {m1:.1} | {m2:.1} kg   (arrow keys)"),
            format!("slow mode: {slow}"),
            format!("fast mode: {fast}"),
            format!("energy {energy:.3} J   drift {drift:+.0e}"),
        ]
    }

    fn describe(&self) -> String {
        "Two carts on a frictionless track between two walls, joined to the walls and to each other by\n\
         three springs: wall - k1 - cart 1 - k2 - cart 2 - k3 - wall. SI units. Defaults: masses 1 and 2 kg,\n\
         springs 20, 10 and 30 N/m. The equations are linear: m1 x1'' = -k1 x1 + k2 (x2 - x1) and\n\
         m2 x2'' = -k3 x2 - k2 (x2 - x1), with x the displacement from equilibrium.\n\
         Any motion is a sum of two normal modes, found from the eigenvalues of the mass-weighted\n\
         stiffness matrix: a slow one (carts moving the same way) and a fast one (in opposition). In a\n\
         single mode both carts oscillate at one frequency with a fixed ratio x2/x1; otherwise the\n\
         energy sloshes between the carts, though the share in each mode stays constant.\n\
         The HUD shows each mode's frequency, shape ratio and share of the energy; the plot below shows\n\
         recent displacements. Spring colours show stretch and compression.\n\
         Integrator: velocity Verlet, step 1/960 s; the energy drift is a check.\n\
         Starts: 1 cart 1 pulled aside, 2 cart 2 pulled, 3 the slow mode alone, 4 the fast mode alone.\n\
         Not modelled: the springs' mass, friction, the turning of the wheels.\n\
         Keys: 1-4 pick the start; LEFT/RIGHT select a spring or cart (highlighted); UP/DOWN change its\n\
         spring constant (5-40 N/m) or mass (0.5-4 kg), which restarts; R restarts. It never ends."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let selected = match self.selected {
            0 => "spring k1",
            1 => "cart 1",
            2 => "spring k2",
            3 => "cart 2",
            _ => "spring k3",
        };
        vec![
            format!("displacements = {:+.3} m, {:+.3} m", self.x[0], self.x[1]),
            format!("velocities = {:+.3} m/s, {:+.3} m/s", self.v[0], self.v[1]),
            format!("selected part = {selected}"),
            format!("start = {}", self.start.name()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const STARTS: [Start; 4] = [Start::Pull(0), Start::Pull(1), Start::Mode(0), Start::Mode(1)];

    fn default_params() -> Params {
        Params { m: START_MASSES, k: START_STIFFNESSES }
    }

    /// Parameters at every combination of the ends of their ranges.
    fn extreme_params() -> Vec<Params> {
        let pick = |bits: usize, bit: usize, range: (f64, f64)| if bits >> bit & 1 == 0 { range.0 } else { range.1 };
        (0..32)
            .map(|bits| Params {
                m: [0, 1].map(|bit| pick(bits, bit, M_RANGE)),
                k: [2, 3, 4].map(|bit| pick(bits, bit, K_RANGE)),
            })
            .collect()
    }

    #[test]
    fn equal_carts_and_springs_have_the_textbook_modes() {
        // omega = sqrt(k/m) in phase and sqrt(3k/m) in opposition.
        let [slow, fast] = Params { m: [2.0; 2], k: [8.0; 3] }.modes();
        assert!((slow.omega - 2.0).abs() < 1e-12 && (fast.omega - 12f64.sqrt()).abs() < 1e-12);
        assert!((slow.shape[0] - slow.shape[1]).abs() < 1e-12);
        assert!((fast.shape[0] + fast.shape[1]).abs() < 1e-12);
    }

    #[test]
    fn modes_satisfy_the_equations_of_motion() {
        for p in extreme_params() {
            for mode in p.modes() {
                let a = p.accelerations(mode.shape);
                for i in 0..2 {
                    assert!((a[i] + mode.omega * mode.omega * mode.shape[i]).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn a_mode_comes_back_after_its_period() {
        let p = default_params();
        for i in 0..2 {
            let start = Start::Mode(i).displacements(&p);
            let period = TAU / p.modes()[i].omega;
            let steps = (period / DT).round();
            let (mut x, mut v) = (start, [0.0; 2]);
            for _ in 0..steps as usize {
                verlet_step(&p, &mut x, &mut v, period / steps);
            }
            for c in 0..2 {
                assert!((x[c] - start[c]).abs() < 1e-6 && v[c].abs() < 1e-3, "mode {i}: x {x:?}, v {v:?}");
            }
        }
    }

    #[test]
    fn pulled_cart_follows_the_exact_sum_of_modes() {
        let p = default_params();
        let modes = p.modes();
        let start = Start::Pull(0).displacements(&p);
        let (mut x, mut v) = (start, [0.0; 2]);
        let steps = (10.0 / DT) as usize;
        for step in 1..=steps {
            verlet_step(&p, &mut x, &mut v, DT);
            let t = step as f64 * DT;
            let mut exact = [0.0; 2];
            for mode in modes {
                let q: f64 = (0..2).map(|i| p.m[i] * mode.shape[i] * start[i]).sum();
                for i in 0..2 {
                    exact[i] += q * mode.shape[i] * (mode.omega * t).cos();
                }
            }
            for i in 0..2 {
                assert!((x[i] - exact[i]).abs() < 5e-5, "cart {} off by {} at {t} s", i + 1, x[i] - exact[i]);
            }
        }
    }

    #[test]
    fn conserves_energy_and_the_energy_in_each_mode() {
        for p in extreme_params().into_iter().chain([default_params()]) {
            let mut x = Start::Pull(0).displacements(&p);
            let mut v = [0.0; 2];
            let e0 = p.energy(x, v);
            let modes = p.modes();
            let in_modes = modes.map(|mode| p.mode_energy(&mode, x, v));
            assert!((in_modes[0] + in_modes[1] - e0).abs() < 1e-12);
            for _ in 0..(60.0 / DT) as usize {
                verlet_step(&p, &mut x, &mut v, DT);
                assert!((p.energy(x, v) / e0 - 1.0).abs() < 1e-4);
            }
            for (mode, before) in modes.iter().zip(in_modes) {
                assert!((p.mode_energy(mode, x, v) - before).abs() < 1e-4 * e0);
            }
        }
    }

    #[test]
    fn carts_never_touch_or_leave_the_plot() {
        for p in extreme_params() {
            for start in STARTS {
                let mut carts = CoupledCarts::with(p, start, 0);
                for _ in 0..(30.0 / DT) as usize {
                    carts.step(DT);
                    for e in extensions(carts.x) {
                        assert!(SPRING_LENGTH + e > 0.1, "a spring is only {} m long", SPRING_LENGTH + e);
                    }
                    assert!(carts.x.iter().all(|x| x.abs() < PLOT_X_MAX));
                }
            }
        }
    }
}
