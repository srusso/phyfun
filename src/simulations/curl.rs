use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};

use macroquad::prelude::*;

use crate::simulation::Simulation;

// No physical units: F is the velocity field of a fluid (length per unit time) and z is up.
// The fluid carries tracer particles, and a paddle wheel with a fixed axle sits in it at a probe
// point. The wheel shows what the curl means: it spins at (curl F . axle) / 2, fastest with the
// axle along curl F, not at all with it across.

/// Tracers and field arrows fill |(x, y)| <= R_MAX, |z| <= Z_MAX. Neither field depends on z, so
/// a tracer leaving through the top or bottom comes back in at the other end.
const R_MAX: f32 = 2.0;
const Z_MAX: f32 = 1.5;
/// Step of the central differences for the curl. The fields are linear, so any step is exact.
const DIFF_STEP: f32 = 1e-2;
const PROBE_SPOTS: [Vec3; 3] = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0), Vec3::new(-1.2, 0.9, 0.0)];
const RIM_RADIUS: f32 = 0.35;
const RIM_SEGMENTS: usize = 48;
const PADDLES: usize = 6;
/// Points around the rim where the flow along it is drawn.
const RIM_ARROWS: usize = 12;
const TRAIL_LEN: usize = 240; // steps

// Drawing: world length of an arrow per unit of the vector.
const FIELD_ARROW_SCALE: f32 = 0.18;
const PROBE_ARROW_SCALE: f32 = 0.5;
const RIM_ARROW_SCALE: f32 = 0.25;
const AXLE_TURN_RATE: f32 = 1.0; // rad/s
const VIEW_TURN_RATE: f32 = 1.5; // rad/s
const START_VIEW_ANGLE: f32 = -70.0 * PI / 180.0;
const ELEVATION: f32 = 25.0 * PI / 180.0;
const FOV: f32 = 30.0 * PI / 180.0;

const FIELD_COLOR: Color = Color::new(0.35, 0.45, 0.6, 1.0);
const TRACER_COLOR: Color = Color::new(0.55, 0.8, 1.0, 1.0);
const CURL_COLOR: Color = ORANGE;
const WHEEL_COLOR: Color = Color::new(0.3, 0.95, 0.85, 1.0);

#[derive(Clone, Copy, PartialEq)]
enum Scene {
    /// F = (-y, x, 0): the fluid turns rigidly about the z axis. F . curl F = 0.
    Spin,
    /// F = (-y, x, 1): the same turning plus a steady flow up the axis. F . curl F = 2.
    Corkscrew,
}

impl Scene {
    fn field(self, p: Vec3) -> Vec3 {
        let up = match self {
            Scene::Spin => 0.0,
            Scene::Corkscrew => 1.0,
        };
        vec3(-p.y, p.x, up)
    }

    fn formula(self) -> &'static str {
        match self {
            Scene::Spin => "F = (-y, x, 0)",
            Scene::Corkscrew => "F = (-y, x, 1)",
        }
    }

    fn explanation(self) -> &'static str {
        match self {
            Scene::Spin => "flow lines: circles across curl F, so F . curl F = 0",
            Scene::Corkscrew => "flow lines: helices, turning about curl F and moving along it",
        }
    }
}

/// curl F = (dFz/dy - dFy/dz, dFx/dz - dFz/dx, dFy/dx - dFx/dy), by central differences.
fn curl(field: impl Fn(Vec3) -> Vec3, p: Vec3) -> Vec3 {
    let h = DIFF_STEP;
    // Column i is dF/d(axis i).
    let d = |axis: Vec3| (field(p + axis * h) - field(p - axis * h)) / (2.0 * h);
    let (dx, dy, dz) = (d(Vec3::X), d(Vec3::Y), d(Vec3::Z));
    vec3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x)
}

/// Circulation of F around the circle of radius `radius` about `center` in the plane spanned by
/// the orthonormal `u` and `v` (counterclockwise about u x v), divided by the area inside.
/// By Stokes' theorem this tends to curl F . (u x v) as the circle shrinks; for a linear field it
/// is exact at any size, since the midpoint rule integrates F exactly along each side.
fn circulation_per_area(field: impl Fn(Vec3) -> Vec3, center: Vec3, u: Vec3, v: Vec3, radius: f32) -> f32 {
    let rim = |k: usize| {
        let s = TAU * k as f32 / RIM_SEGMENTS as f32;
        center + (u * s.cos() + v * s.sin()) * radius
    };
    let circulation: f32 = (0..RIM_SEGMENTS)
        .map(|k| {
            let (a, b) = (rim(k), rim(k + 1));
            field((a + b) / 2.0).dot(b - a)
        })
        .sum();
    // Area of the polygon the sum went around.
    let area = 0.5 * RIM_SEGMENTS as f32 * radius * radius * (TAU / RIM_SEGMENTS as f32).sin();
    circulation / area
}

/// One fourth-order Runge-Kutta step of dp/dt = F(p).
fn rk4(field: impl Fn(Vec3) -> Vec3, p: Vec3, dt: f32) -> Vec3 {
    let k1 = field(p);
    let k2 = field(p + k1 * (dt / 2.0));
    let k3 = field(p + k2 * (dt / 2.0));
    let k4 = field(p + k3 * dt);
    p + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0)
}

struct Tracer {
    p: Vec3,
    trail: VecDeque<Vec3>,
}

/// Two velocity fields with the same curl, (0, 0, 2) everywhere, one with F across its curl and
/// one without. Tracers follow the flow; a paddle wheel at a probe point measures the curl the way
/// the definition does, from the circulation around its rim. Keys 1-2 pick the field, W/S and A/D
/// tilt the wheel's axle, C lines it up with the curl, P moves the probe, LEFT/RIGHT turn the view.
pub struct Curl {
    scene: Scene,
    t: f32,
    tracers: Vec<Tracer>,
    probe: usize,
    /// Wheel axle: angle from +z, and angle of its tilt direction about z.
    tilt: f32,
    azimuth: f32,
    /// How far the wheel has turned about its axle.
    wheel_angle: f32,
    view_angle: f32,
}

impl Curl {
    pub fn new() -> Self {
        Self::with_scene(Scene::Spin)
    }

    fn with_scene(scene: Scene) -> Self {
        // Rings of tracers at three radii and three heights, each layer turned a little.
        let mut tracers = Vec::new();
        for (layer, z) in [-1.0, 0.0, 1.0].into_iter().enumerate() {
            for radius in [0.6, 1.2, 1.8] {
                for k in 0..6 {
                    let angle = TAU * (k as f32 + layer as f32 / 3.0) / 6.0;
                    let p = vec3(radius * angle.cos(), radius * angle.sin(), z);
                    tracers.push(Tracer { p, trail: VecDeque::new() });
                }
            }
        }
        Self { scene, t: 0.0, tracers, probe: 0, tilt: 0.0, azimuth: 0.0, wheel_angle: 0.0, view_angle: START_VIEW_ANGLE }
    }

    fn field(&self, p: Vec3) -> Vec3 {
        self.scene.field(p)
    }

    fn probe_point(&self) -> Vec3 {
        PROBE_SPOTS[self.probe]
    }

    /// Right-handed basis (u, v, n) with n along the axle and u, v in the wheel's plane. Built from
    /// the tilt angles, so it turns smoothly as the axle tilts.
    fn axle_basis(&self) -> (Vec3, Vec3, Vec3) {
        let (sin_tilt, cos_tilt) = self.tilt.sin_cos();
        let (sin_az, cos_az) = self.azimuth.sin_cos();
        let n = vec3(sin_tilt * cos_az, sin_tilt * sin_az, cos_tilt);
        let u = vec3(cos_tilt * cos_az, cos_tilt * sin_az, -sin_tilt);
        let v = vec3(-sin_az, cos_az, 0.0);
        (u, v, n)
    }

    /// The wheel's spin rate about its axle (positive counterclockwise seen from the tip of n). A
    /// small wheel turns with the fluid around its rim, so its rate is the mean angular velocity
    /// of the fluid there: circulation / (2 pi r^2) = (circulation / area) / 2.
    fn wheel_rate(&self) -> f32 {
        let (u, v, _) = self.axle_basis();
        circulation_per_area(|p| self.field(p), self.probe_point(), u, v, RIM_RADIUS) / 2.0
    }

    fn curl_at_probe(&self) -> Vec3 {
        curl(|p| self.field(p), self.probe_point())
    }

    fn align_axle_with_curl(&mut self) {
        let c = self.curl_at_probe().normalize_or_zero();
        if c != Vec3::ZERO {
            self.tilt = c.z.clamp(-1.0, 1.0).acos();
            self.azimuth = c.y.atan2(c.x);
        }
    }
}

/// An arrow from `from` along `vector`, with a head facing the camera at `eye`.
fn arrow(from: Vec3, vector: Vec3, color: Color, eye: Vec3) {
    let length = vector.length();
    if length < 1e-4 {
        return;
    }
    let tip = from + vector;
    let dir = vector / length;
    let side = dir.cross(eye - tip).normalize_or_zero();
    let head = (0.3 * length).min(0.12);
    draw_line_3d(from, tip, color);
    draw_line_3d(tip, tip - dir * head + side * (0.4 * head), color);
    draw_line_3d(tip, tip - dir * head - side * (0.4 * head), color);
}

fn format_vector(v: Vec3) -> String {
    // Rounds tiny values to zero so they don't print as -0.00.
    let c = |x: f32| if x.abs() < 0.005 { 0.0 } else { x };
    format!("({:.2}, {:.2}, {:.2})", c(v.x), c(v.y), c(v.z))
}

impl Simulation for Curl {
    fn step(&mut self, dt: f64) {
        let dt = dt as f32;
        let scene = self.scene;
        for tracer in &mut self.tracers {
            tracer.p = rk4(|p| scene.field(p), tracer.p, dt);
            if tracer.p.z.abs() > Z_MAX {
                tracer.p.z -= 2.0 * Z_MAX * tracer.p.z.signum();
                tracer.trail.clear();
            }
            if tracer.trail.len() == TRAIL_LEN {
                tracer.trail.pop_front();
            }
            tracer.trail.push_back(tracer.p);
        }
        self.wheel_angle += self.wheel_rate() * dt;
        self.t += dt;
    }

    fn is_over(&self) -> bool {
        false
    }

    fn world_bounds(&self) -> Rect {
        // Taller than the scene, with the camera aimed above it, so it sits below the HUD.
        Rect::new(-3.0, -2.2, 6.0, 5.6)
    }

    fn handle_input(&mut self) {
        for (key, scene) in [(KeyCode::Key1, Scene::Spin), (KeyCode::Key2, Scene::Corkscrew)] {
            if is_key_pressed(key) {
                // A fresh flow; the probe, the axle and the view stay where they are.
                let fresh = Self::with_scene(scene);
                (self.scene, self.t, self.tracers, self.wheel_angle) = (scene, 0.0, fresh.tracers, 0.0);
            }
        }
        if is_key_pressed(KeyCode::P) {
            self.probe = (self.probe + 1) % PROBE_SPOTS.len();
        }
        if is_key_pressed(KeyCode::C) {
            self.align_axle_with_curl();
        }
        let turn = AXLE_TURN_RATE * get_frame_time();
        if is_key_down(KeyCode::W) {
            self.tilt = (self.tilt - turn).max(0.0);
        }
        if is_key_down(KeyCode::S) {
            self.tilt = (self.tilt + turn).min(PI);
        }
        if is_key_down(KeyCode::A) {
            self.azimuth -= turn;
        }
        if is_key_down(KeyCode::D) {
            self.azimuth += turn;
        }
        let turn = VIEW_TURN_RATE * get_frame_time();
        if is_key_down(KeyCode::Left) {
            self.view_angle -= turn;
        }
        if is_key_down(KeyCode::Right) {
            self.view_angle += turn;
        }
    }

    fn draw(&self) {
        // A 3D camera, set here so main.rs needs no change. Fitted to the bounds like the 2D one.
        let bounds = self.world_bounds();
        let aspect = screen_width() / screen_height();
        let view_height = bounds.h.max(bounds.w / aspect);
        let distance = view_height / (2.0 * (FOV / 2.0).tan());
        let target = vec3(0.0, 0.0, bounds.y + bounds.h / 2.0);
        let direction = vec3(ELEVATION.cos() * self.view_angle.cos(), ELEVATION.cos() * self.view_angle.sin(), ELEVATION.sin());
        let eye = target + direction * distance;
        set_camera(&Camera3D {
            position: eye,
            target,
            up: Vec3::Z,
            fovy: FOV,
            z_near: distance / 10.0,
            z_far: distance * 10.0,
            ..Default::default()
        });

        // The z axis, which the fluid turns about.
        draw_line_3d(vec3(0.0, 0.0, -Z_MAX), vec3(0.0, 0.0, Z_MAX), DARKGRAY);

        // The field on a grid in three layers.
        let steps = (R_MAX / 0.5) as i32;
        for z in [-1.0, 0.0, 1.0] {
            for i in -steps..=steps {
                for j in -steps..=steps {
                    let p = vec3(0.5 * i as f32, 0.5 * j as f32, z);
                    if p.truncate().length() <= R_MAX + 1e-3 {
                        arrow(p, self.field(p) * FIELD_ARROW_SCALE, FIELD_COLOR, eye);
                    }
                }
            }
        }

        // Tracers with fading trails.
        for tracer in &self.tracers {
            let n = tracer.trail.len();
            for (i, (p0, p1)) in tracer.trail.iter().zip(tracer.trail.iter().skip(1)).enumerate() {
                let alpha = (i + 1) as f32 / n as f32;
                draw_line_3d(*p0, *p1, Color { a: alpha, ..TRACER_COLOR });
            }
            draw_sphere(tracer.p, 0.03, None, TRACER_COLOR);
        }

        // The paddle wheel: axle, rim and paddles.
        let center = self.probe_point();
        let (u, v, n) = self.axle_basis();
        let rim_point = |s: f32| center + (u * s.cos() + v * s.sin()) * RIM_RADIUS;
        draw_line_3d(center - n * 0.5, center + n * 0.5, LIGHTGRAY);
        for k in 0..RIM_SEGMENTS {
            let s = TAU * k as f32 / RIM_SEGMENTS as f32;
            draw_line_3d(rim_point(s), rim_point(s + TAU / RIM_SEGMENTS as f32), WHEEL_COLOR);
        }
        for k in 0..PADDLES {
            draw_line_3d(center, rim_point(self.wheel_angle + TAU * k as f32 / PADDLES as f32), WHEEL_COLOR);
        }

        // The flow along the rim: green where it pushes the rim counterclockwise about the axle,
        // red where it pushes it back. Their sum around the rim is the circulation.
        for k in 0..RIM_ARROWS {
            let s = TAU * k as f32 / RIM_ARROWS as f32;
            let along = -u * s.sin() + v * s.cos();
            let push = self.field(rim_point(s)).dot(along);
            let color = if push >= 0.0 { GREEN } else { RED };
            arrow(rim_point(s), along * (push * RIM_ARROW_SCALE), color, eye);
        }

        // F (white) and curl F (orange) at the probe.
        arrow(center, self.field(center) * PROBE_ARROW_SCALE, WHITE, eye);
        arrow(center, self.curl_at_probe() * PROBE_ARROW_SCALE, CURL_COLOR, eye);
    }

    fn hud(&self) -> Vec<String> {
        let p = self.probe_point();
        let f = self.field(p);
        let c = self.curl_at_probe();
        let (_, _, axle) = self.axle_basis();
        let helicity = f.dot(c);
        let angle = if f.length() > 1e-6 {
            format!("{:.0} deg", f.angle_between(c).to_degrees())
        } else {
            "- (F = 0)".to_string()
        };
        vec![
            format!("[1] spin [2] corkscrew  {}  t = {:.1}", self.scene.formula(), self.t),
            format!("at ({:.1}, {:.1}, {:.1}): F (white) = {}", p.x, p.y, p.z, format_vector(f)),
            format!("curl F (orange) = {}", format_vector(c)),
            format!("F . curl F = {:.2}   angle F to curl: {}", helicity, angle),
            format!(
                "wheel {:.0} deg off curl: {:.2} rad/s; curl.axle/2 = {:.2}",
                axle.angle_between(c).to_degrees(),
                self.wheel_rate(),
                c.dot(axle) / 2.0
            ),
            self.scene.explanation().to_string(),
            "WASD tilt axle  C align  P move probe  LEFT/RIGHT view".to_string(),
        ]
    }

    fn describe(&self) -> String {
        "A 3D vector calculus demo of the curl, not a physical system. Two velocity fields with the same\n\
         curl, (0, 0, 2) everywhere:\n\
         1 spin: F = (-y, x, 0), a rigid rotation about the z axis. Flow lines are circles that lie\n\
         across the curl, so F . curl F = 0.\n\
         2 corkscrew: F = (-y, x, 1), the same rotation plus a steady drift along z. Flow lines are\n\
         helices that turn about the curl and move along it, so F . curl F is not zero (helicity).\n\
         The point: the curl is a local rotation rate, and the same curl can come with very different\n\
         flow lines.\n\
         Tracers (light blue) follow the flow, integrated with RK4. Faint arrows show the field.\n\
         A paddle wheel sits at a probe point and measures the curl the way the definition does: it turns\n\
         at a rate equal to the circulation around its rim divided by the enclosed area, divided by 2,\n\
         which equals (curl F . axle) / 2. It spins fastest with its axle along the curl (orange arrow) and\n\
         not at all with the axle across it. The white arrow is F at the probe.\n\
         The curl at the probe is computed numerically by central differences, not from the formula.\n\
         Keys: 1-2 pick the field; hold W/S to tilt the axle, A/D to turn the tilt direction; C lines\n\
         the axle up with the curl; P moves the probe between three points; hold LEFT/RIGHT to turn the\n\
         view. It never ends."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let p = self.probe_point();
        let (_, _, axle) = self.axle_basis();
        vec![
            format!("field = {}", self.scene.formula()),
            format!("probe at ({:.2}, {:.2}, {:.2})", p.x, p.y, p.z),
            format!("axle direction = ({:.2}, {:.2}, {:.2}), {:.0} deg from +z", axle.x, axle.y, axle.z, self.tilt.to_degrees()),
            format!("wheel turn rate = {:.3} rad/s", self.wheel_rate()),
            format!("tracers = {}, t = {:.2}", self.tracers.len(), self.t),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POINTS: [Vec3; 4] = [Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO, Vec3::new(-1.2, 0.9, 0.3), Vec3::new(0.4, -1.7, -1.0)];

    #[test]
    fn both_fields_have_curl_0_0_2_everywhere() {
        for scene in [Scene::Spin, Scene::Corkscrew] {
            for p in POINTS {
                let c = curl(|q| scene.field(q), p);
                assert!((c - vec3(0.0, 0.0, 2.0)).length() < 1e-4, "curl {c} at {p}");
            }
        }
    }

    #[test]
    fn f_dot_curl_f_is_0_for_spin_and_2_for_corkscrew() {
        let p = vec3(1.0, 0.0, 0.0);
        for (scene, expected) in [(Scene::Spin, 0.0), (Scene::Corkscrew, 2.0)] {
            assert_eq!(scene.field(p), vec3(0.0, 1.0, expected / 2.0));
            let helicity = scene.field(p).dot(curl(|q| scene.field(q), p));
            assert!((helicity - expected).abs() < 1e-4, "F . curl F = {helicity}");
        }
    }

    #[test]
    fn wheel_spins_at_half_curl_along_its_axle() {
        let mut curl_sim = Curl::with_scene(Scene::Corkscrew);
        for probe in 0..PROBE_SPOTS.len() {
            for (tilt, azimuth) in [(0.0, 0.0), (0.7, 1.0), (PI / 2.0, 2.0), (2.5, -0.4), (PI, 0.0)] {
                (curl_sim.probe, curl_sim.tilt, curl_sim.azimuth) = (probe, tilt, azimuth);
                let (u, v, n) = curl_sim.axle_basis();
                assert!((u.cross(v) - n).length() < 1e-6, "basis not right-handed");
                let expected = curl_sim.curl_at_probe().dot(n) / 2.0;
                let rate = curl_sim.wheel_rate();
                assert!((rate - expected).abs() < 1e-4, "rate {rate}, expected {expected}");
            }
        }
    }

    #[test]
    fn spin_tracers_go_round_circles_and_corkscrew_tracers_rise_one_pitch_per_turn() {
        let dt = 1.0 / 120.0;
        let steps = (TAU / dt).round() as usize;
        let dt = TAU / steps as f32; // exactly one turn
        let start = vec3(1.2, 0.0, -1.0);
        for (scene, rise) in [(Scene::Spin, 0.0), (Scene::Corkscrew, TAU)] {
            let mut p = start;
            for _ in 0..steps {
                p = rk4(|q| scene.field(q), p, dt);
                assert!((p.truncate().length() - 1.2).abs() < 1e-4, "radius drifted to {}", p.truncate().length());
            }
            assert!((p - (start + vec3(0.0, 0.0, rise))).length() < 1e-3, "after one turn at {p}");
        }
    }

    #[test]
    fn aligning_the_axle_puts_it_along_the_curl() {
        let mut curl_sim = Curl::with_scene(Scene::Spin);
        (curl_sim.tilt, curl_sim.azimuth) = (1.3, 0.5);
        curl_sim.align_axle_with_curl();
        let (_, _, n) = curl_sim.axle_basis();
        assert!((n - Vec3::Z).length() < 1e-6);
        assert!((curl_sim.wheel_rate() - 1.0).abs() < 1e-4);
    }
}
