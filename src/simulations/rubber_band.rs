use std::f32::consts::{PI, TAU};

use macroquad::prelude::*;

use crate::simulation::Simulation;

// A rubber band marking the starting level of a sourdough starter on a jug with a handle, moved
// off a hitch around the handle without cutting anything, following a reddit comment: "Imagine the
// tight loop around the handle getting bigger and bigger. Then slide it down the handle and bring
// the outside around the base".
//
// The band's moves are scripted, not simulated: each step changes a few shape parameters, and the
// tests check that the band never passes through the jug, the handle or itself on the way.
// Lengths in units of the jug's radius; z up, the handle in the y = 0 plane on the +x side.

const R: f32 = 1.0; // jug radius
const JUG_HEIGHT: f32 = 2.8;
const LID_HEIGHT: f32 = 0.12;
/// Height of the mark: the starter's starting level.
const MARK: f32 = 1.15;
const DOUGH_FLOOR: f32 = 0.03;
/// The dough rises this much (as a fraction of its starting height) during the last step.
const RISE: f32 = 0.8;

// The handle: from just under the lid out to the side, down, then a diagonal back in to its foot.
const HANDLE_TOP: f32 = 2.5;
const HANDLE_OUT: f32 = 1.65; // x of the outer, vertical part
const BEND: f32 = 1.55; // z where the diagonal starts
const FOOT: f32 = 0.85; // z where the diagonal meets the jug
const HANDLE_RADIUS: f32 = 0.05;

// The band: its thickness, and how far its centre line sits from the jug's wall.
const BAND_RADIUS: f32 = 0.015;
const BAND_GAP: f32 = 0.02;
const FRONT_POINTS: usize = 240;
const BIGHT_POINTS: usize = 240;

// The loop around the handle: its centre's height before and after sliding down, its inner
// radius (towards the jug, fixed so it fits in the gap), its outer radius and half width before
// and after enlarging, and where its two ends leave the inner side.
const LOOP_START_Z: f32 = 1.2;
const LOOP_END_Z: f32 = 1.02;
const LOOP_INNER: f32 = 0.1;
const LOOP_OUTER: (f32, f32) = (0.1, 0.55);
const LOOP_HALF_WIDTH: (f32, f32) = (0.1, 0.45);
const LOOP_OPENING: f32 = 0.5; // rad, half the angle left open where the band joins the loop
/// Angle around the jug at which the band leaves the wall for the hitch, and where it turns down
/// past the foot at the end.
const HITCH_ANGLE: f32 = 0.12;
const SNUG_ANGLE: f32 = 0.1;
/// Where the finished band passes under the handle's foot.
const UNDER_FOOT: f32 = FOOT - 0.13;

// Timeline: each step moves for STEP_TIME seconds, after a pause of HOLD_TIME.
const STEPS: usize = 5;
const HOLD_TIME: f32 = 1.5;
const STEP_TIME: f32 = 3.5;

// Drawing.
const VIEW_TURN_RATE: f32 = 1.2; // rad/s
const START_VIEW_ANGLE: f32 = -40.0 * PI / 180.0;
const START_ELEVATION: f32 = 18.0 * PI / 180.0;
const FOV: f32 = 30.0 * PI / 180.0;
const LIGHT: Vec3 = Vec3::new(-0.4, -0.7, 0.6);
const BAND_COLOR: Color = Color::new(0.42, 0.3, 0.85, 1.0);
const DOUGH_COLOR: Color = Color::new(0.88, 0.82, 0.7, 1.0);
const PLASTIC_COLOR: Color = Color::new(0.85, 0.9, 0.95, 0.18);
const HANDLE_COLOR: Color = Color::new(0.85, 0.9, 0.95, 0.55);
const LID_COLOR: Color = Color::new(0.1, 0.55, 0.62, 1.0);
const PLATE_COLOR: Color = Color::new(0.8, 0.8, 0.82, 1.0);

const STEP_TEXT: [&str; STEPS + 1] = [
    "The hitch: at the mark, but looped round the handle",
    "1. Imagine the tight loop around the handle getting bigger",
    "2. Then slide it down the handle...",
    "3. ...and bring the outside around the base of the handle",
    "4. Let go: it sits on the mark, hooked under the handle",
    "Proofing: the starter rises past the mark",
];

/// Point on the handle's diagonal at height `z`.
fn bar_point(z: f32) -> Vec3 {
    vec3(R + (HANDLE_OUT - R) * (z - FOOT) / (BEND - FOOT), 0.0, z)
}

/// Unit vector across the diagonal, in its plane, pointing away from the jug.
fn bar_normal() -> Vec3 {
    vec3(BEND - FOOT, 0.0, -(HANDLE_OUT - R)).normalize()
}

/// The handle's centre line, with its corners rounded. Both ends are just inside the jug's wall.
fn handle_points() -> Vec<Vec3> {
    let below_foot = FOOT - 0.02;
    let mut points = vec![
        vec3(R - 0.02, 0.0, HANDLE_TOP),
        vec3(HANDLE_OUT, 0.0, HANDLE_TOP),
        vec3(HANDLE_OUT, 0.0, BEND),
        bar_point(below_foot),
    ];
    // Chaikin's corner cutting, keeping the ends; straight parts stay on their lines.
    for _ in 0..3 {
        let mut smooth = vec![points[0]];
        for pair in points.windows(2) {
            smooth.push(pair[0].lerp(pair[1], 0.25));
            smooth.push(pair[0].lerp(pair[1], 0.75));
        }
        smooth.push(*points.last().unwrap());
        points = smooth;
    }
    points
}

/// A point on the band's surface around the jug, at angle `phi` (0 towards the handle).
fn on_wall(phi: f32, z: f32) -> Vec3 {
    let r = R + BAND_GAP;
    vec3(r * phi.cos(), r * phi.sin(), z)
}

/// `count` points spread evenly by length along the polyline `path`, ends included.
fn resample(path: &[Vec3], count: usize) -> Vec<Vec3> {
    let mut lengths = vec![0.0];
    for pair in path.windows(2) {
        lengths.push(lengths.last().unwrap() + pair[0].distance(pair[1]));
    }
    let total = *lengths.last().unwrap();
    let mut segment = 0;
    (0..count)
        .map(|k| {
            let at = total * k as f32 / (count - 1) as f32;
            while segment + 2 < path.len() && lengths[segment + 1] < at {
                segment += 1;
            }
            let span = lengths[segment + 1] - lengths[segment];
            let f = if span > 0.0 { ((at - lengths[segment]) / span).clamp(0.0, 1.0) } else { 0.0 };
            path[segment].lerp(path[segment + 1], f)
        })
        .collect()
}

fn line(from: Vec3, to: Vec3, count: usize) -> impl Iterator<Item = Vec3> {
    (0..count).map(move |k| from.lerp(to, k as f32 / count as f32))
}

/// The shape of the loop around the handle.
#[derive(Clone, Copy)]
struct Loop {
    /// Height of its centre on the diagonal.
    z: f32,
    outer: f32,
    half_width: f32,
    /// Direction of the outside of the loop, as an angle in the handle's plane from straight down
    /// towards +x. Starts across the diagonal, ends pointing down past the handle's foot.
    swing: f32,
}

impl Loop {
    /// The loop's shape after `progress` steps (0 to 3: enlarge, slide down, swing).
    fn at(progress: f32) -> Self {
        let n = bar_normal();
        let across = n.x.atan2(-n.z);
        let f = |step: f32| (progress - step).clamp(0.0, 1.0);
        Self {
            z: LOOP_START_Z + (LOOP_END_Z - LOOP_START_Z) * f(1.0),
            outer: LOOP_OUTER.0 + (LOOP_OUTER.1 - LOOP_OUTER.0) * f(0.0),
            half_width: LOOP_HALF_WIDTH.0 + (LOOP_HALF_WIDTH.1 - LOOP_HALF_WIDTH.0) * f(0.0),
            swing: across * (1.0 - f(2.0)),
        }
    }

    /// The band from where it leaves the wall (y < 0 side) round the loop and back to the wall
    /// (y > 0 side). The loop is two half ellipses in angle `theta` around the handle: an inner
    /// half facing the jug, small enough to fit between the handle and the wall, and an outer
    /// half that grows and swings. `theta` = 0 is the outside.
    fn bight(&self) -> Vec<Vec3> {
        let center = bar_point(self.z);
        let inward = -bar_normal();
        let outward = vec3(self.swing.sin(), 0.0, -self.swing.cos());
        let point = |theta: f32| {
            let side = Vec3::Y * (self.half_width * theta.sin());
            if theta.cos() < 0.0 {
                center + inward * (LOOP_INNER * -theta.cos()) + side
            } else {
                center + outward * (self.outer * theta.cos()) + side
            }
        };
        let (start, end) = (-PI + LOOP_OPENING, PI - LOOP_OPENING);
        let mut path: Vec<Vec3> = line(on_wall(-HITCH_ANGLE, MARK), point(start), 20).collect();
        path.extend((0..400).map(|k| point(start + (end - start) * k as f32 / 399.0)));
        path.extend(line(point(end), on_wall(HITCH_ANGLE, MARK), 20).skip(1));
        path.push(on_wall(HITCH_ANGLE, MARK));
        path
    }
}

/// The finished band's back: down the wall beside the handle's foot, under it and back up.
fn snug_bight() -> Vec<Vec3> {
    let mut path: Vec<Vec3> = Vec::new();
    for k in 0..100 {
        path.push(on_wall(-SNUG_ANGLE, MARK + (UNDER_FOOT - MARK) * k as f32 / 100.0));
    }
    for k in 0..100 {
        path.push(on_wall(-SNUG_ANGLE + 2.0 * SNUG_ANGLE * k as f32 / 100.0, UNDER_FOOT));
    }
    for k in 0..=100 {
        path.push(on_wall(SNUG_ANGLE, UNDER_FOOT + (MARK - UNDER_FOOT) * k as f32 / 100.0));
    }
    path
}

/// The whole band after `progress` steps (0 to 4) as a closed polyline: the arc round the front
/// at the mark, then the back part. Steps 1-3 reshape the loop; step 4 blends the back from the
/// loop into the finished shape, point by point.
fn band(progress: f32) -> Vec<Vec3> {
    let progress = progress.clamp(0.0, 4.0);
    let blend = (progress - 3.0).max(0.0);
    let angle = HITCH_ANGLE + (SNUG_ANGLE - HITCH_ANGLE) * blend;
    // The front arc includes both of its ends, so the back part drops its own.
    let mut points: Vec<Vec3> = (0..FRONT_POINTS)
        .map(|k| on_wall(angle + (TAU - 2.0 * angle) * k as f32 / (FRONT_POINTS - 1) as f32, MARK))
        .collect();
    let looped = resample(&Loop::at(progress.min(3.0)).bight(), BIGHT_POINTS + 2);
    let back = if blend > 0.0 {
        let snug = resample(&snug_bight(), BIGHT_POINTS + 2);
        looped.iter().zip(&snug).map(|(a, b)| a.lerp(*b, blend)).collect()
    } else {
        looped
    };
    points.extend(&back[1..=BIGHT_POINTS]);
    points
}

/// The closed loop the handle makes with the jug: the handle plus a line inside the wall.
fn handle_loop() -> Vec<Vec3> {
    let mut points = handle_points();
    let (foot, top) = (*points.last().unwrap(), points[0]);
    points.extend(line(foot, top, 100).skip(1));
    points
}

/// Gauss's linking number of two closed polylines: how many times one winds through the other.
/// Midpoint rule, accurate while the segments are short next to the curves' separation.
fn linking_number(a: &[Vec3], b: &[Vec3]) -> f32 {
    let mut sum = 0.0;
    for i in 0..a.len() {
        let (a0, a1) = (a[i], a[(i + 1) % a.len()]);
        let (ma, da) = ((a0 + a1) / 2.0, a1 - a0);
        for j in 0..b.len() {
            let (b0, b1) = (b[j], b[(j + 1) % b.len()]);
            let (mb, db) = ((b0 + b1) / 2.0, b1 - b0);
            let r = ma - mb;
            sum += r.dot(da.cross(db)) / r.length().powi(3);
        }
    }
    sum / (4.0 * PI)
}

fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn shade(color: Color, normal: Vec3) -> Color {
    let light = 0.45 + 0.55 * normal.dot(LIGHT.normalize()).max(0.0);
    Color::new(color.r * light, color.g * light, color.b * light, color.a)
}

/// A tube of radius `radius` along `points`, with frames carried along by parallel transport so
/// it doesn't twist.
fn tube(points: &[Vec3], radius: f32, closed: bool, color: Color) -> Mesh {
    const SIDES: usize = 8;
    let n = points.len();
    let tangent = |i: usize| {
        let (prev, next) = if closed {
            (points[(i + n - 1) % n], points[(i + 1) % n])
        } else {
            (points[i.saturating_sub(1)], points[(i + 1).min(n - 1)])
        };
        (next - prev).normalize_or_zero()
    };
    let mut normal = tangent(0).any_orthonormal_vector();
    let mut vertices = Vec::with_capacity(n * SIDES);
    for (i, p) in points.iter().enumerate() {
        let t = tangent(i);
        normal = (normal - t * normal.dot(t)).normalize_or(normal);
        let binormal = t.cross(normal);
        for side in 0..SIDES {
            let angle = TAU * side as f32 / SIDES as f32;
            let out = normal * angle.cos() + binormal * angle.sin();
            vertices.push(Vertex::new2(*p + out * radius, Vec2::ZERO, shade(color, out)));
        }
    }
    let rings = if closed { n } else { n - 1 };
    let mut indices = Vec::with_capacity(rings * SIDES * 6);
    for i in 0..rings {
        let (a, b) = (i * SIDES, ((i + 1) % n) * SIDES);
        for side in 0..SIDES {
            let next = (side + 1) % SIDES;
            for k in [a + side, b + side, b + next, a + side, b + next, a + next] {
                indices.push(k as u16);
            }
        }
    }
    Mesh { vertices, indices, texture: None }
}

/// Draws `mesh` in pieces small enough for one macroquad draw call (5000 indices by default).
fn draw_large_mesh(mesh: &Mesh) {
    const MAX_INDICES: usize = 4998; // whole triangles
    for triangles in mesh.indices.chunks(MAX_INDICES) {
        let mut piece = Mesh { vertices: Vec::new(), indices: Vec::new(), texture: None };
        let mut remap = std::collections::HashMap::new();
        for &index in triangles {
            let new_index = *remap.entry(index).or_insert_with(|| {
                piece.vertices.push(mesh.vertices[index as usize]);
                (piece.vertices.len() - 1) as u16
            });
            piece.indices.push(new_index);
        }
        draw_mesh(&piece);
    }
}

/// A vertical cylinder about the z axis from `z0` to `z1`, with a disc on top and bottom.
fn cylinder(radius: f32, z0: f32, z1: f32, color: Color) -> Mesh {
    const SIDES: usize = 64;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for k in 0..SIDES {
        let angle = TAU * k as f32 / SIDES as f32;
        let out = vec3(angle.cos(), angle.sin(), 0.0);
        let color = shade(color, out);
        vertices.push(Vertex::new2(out * radius + Vec3::Z * z0, Vec2::ZERO, color));
        vertices.push(Vertex::new2(out * radius + Vec3::Z * z1, Vec2::ZERO, color));
    }
    for k in 0..SIDES {
        let (a, b) = (2 * k, 2 * ((k + 1) % SIDES));
        indices.extend([a, b, b + 1, a, b + 1, a + 1].map(|i| i as u16));
    }
    for (z, normal) in [(z0, -Vec3::Z), (z1, Vec3::Z)] {
        let center = vertices.len();
        let color = shade(color, normal);
        vertices.push(Vertex::new2(Vec3::Z * z, Vec2::ZERO, color));
        for k in 0..SIDES {
            let angle = TAU * k as f32 / SIDES as f32;
            vertices.push(Vertex::new2(vec3(radius * angle.cos(), radius * angle.sin(), z), Vec2::ZERO, color));
        }
        for k in 0..SIDES {
            indices.extend([center, center + 1 + k, center + 1 + (k + 1) % SIDES].map(|i| i as u16));
        }
    }
    Mesh { vertices, indices, texture: None }
}

/// Moving a rubber band off a hitch round a jug's handle onto the mark, without cutting it, in
/// five scripted steps. Keys 1-5 jump to a step, LEFT/RIGHT and UP/DOWN turn the view.
pub struct RubberBand {
    t: f32,
    view_angle: f32,
    elevation: f32,
    handle: Vec<Vec3>,
    handle_loop: Vec<Vec3>,
}

impl RubberBand {
    pub fn new() -> Self {
        Self { t: 0.0, view_angle: START_VIEW_ANGLE, elevation: START_ELEVATION, handle: handle_points(), handle_loop: handle_loop() }
    }

    /// Time at which step `step` (1 to 5) starts moving.
    fn step_start(step: usize) -> f32 {
        HOLD_TIME + (step - 1) as f32 * (STEP_TIME + HOLD_TIME)
    }

    /// Steps done so far, eased within each step: 0 to 5.
    fn progress(&self) -> f32 {
        (1..=STEPS).map(|step| smoothstep((self.t - Self::step_start(step)) / STEP_TIME)).sum()
    }

    fn dough_level(&self) -> f32 {
        let rise = (self.progress() - 4.0).max(0.0);
        MARK + (MARK - DOUGH_FLOOR) * RISE * rise
    }
}

impl Simulation for RubberBand {
    fn step(&mut self, dt: f64) {
        self.t += dt as f32;
    }

    fn is_over(&self) -> bool {
        self.t >= Self::step_start(STEPS) + STEP_TIME + HOLD_TIME
    }

    fn world_bounds(&self) -> Rect {
        // Taller than the jug, with the camera aimed above it, so it sits below the HUD.
        Rect::new(-2.0, -0.4, 4.0, 4.2)
    }

    fn handle_input(&mut self) {
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5];
        for (i, key) in keys.into_iter().enumerate() {
            if is_key_pressed(key) {
                self.t = Self::step_start(i + 1);
            }
        }
        let turn = VIEW_TURN_RATE * get_frame_time();
        if is_key_down(KeyCode::Left) {
            self.view_angle -= turn;
        }
        if is_key_down(KeyCode::Right) {
            self.view_angle += turn;
        }
        if is_key_down(KeyCode::Up) {
            self.elevation = (self.elevation + turn).min(1.4);
        }
        if is_key_down(KeyCode::Down) {
            self.elevation = (self.elevation - turn).max(-0.5);
        }
    }

    fn draw(&self) {
        // A 3D camera, set here so main.rs needs no change. Fitted to the bounds like the 2D one.
        let bounds = self.world_bounds();
        let aspect = screen_width() / screen_height();
        let view_height = bounds.h.max(bounds.w / aspect);
        let distance = view_height / (2.0 * (FOV / 2.0).tan());
        let target = vec3(0.3, 0.0, bounds.y + bounds.h / 2.0);
        let (sin_up, cos_up) = self.elevation.sin_cos();
        let direction = vec3(cos_up * self.view_angle.cos(), cos_up * self.view_angle.sin(), sin_up);
        set_camera(&Camera3D {
            position: target + direction * distance,
            target,
            up: Vec3::Z,
            fovy: FOV,
            z_near: distance / 10.0,
            z_far: distance * 10.0,
            ..Default::default()
        });

        // Opaque things first, then the see-through plastic, so they show through it.
        draw_mesh(&cylinder(1.7, -0.04, -0.01, PLATE_COLOR));
        draw_mesh(&cylinder(R - 0.03, DOUGH_FLOOR, self.dough_level(), DOUGH_COLOR));
        draw_large_mesh(&tube(&band(self.progress()), BAND_RADIUS, true, BAND_COLOR));
        draw_mesh(&cylinder(R + 0.04, JUG_HEIGHT, JUG_HEIGHT + LID_HEIGHT, LID_COLOR));
        draw_large_mesh(&tube(&self.handle, HANDLE_RADIUS, false, HANDLE_COLOR));
        draw_mesh(&cylinder(R, 0.0, JUG_HEIGHT, PLASTIC_COLOR));
    }

    fn hud(&self) -> Vec<String> {
        let progress = self.progress();
        // The step being shown: the last one that has started moving.
        let step = (1..=STEPS).filter(|&step| self.t >= Self::step_start(step)).max().unwrap_or(0);
        let mut text = STEP_TEXT[step].to_string();
        if step == STEPS {
            text += &format!(" (+{:.0}%)", 100.0 * RISE * (progress - 4.0).max(0.0));
        }
        let linking = linking_number(&band(progress), &self.handle_loop);
        vec![
            text,
            format!("times the band links the handle: {:.0} (sliding can't change it)", linking.abs()),
            "a band through the gap, clear of the handle, would link it once".to_string(),
            "1-5 jump to a step   LEFT/RIGHT/UP/DOWN view".to_string(),
        ]
    }

    fn describe(&self) -> String {
        "A topology puzzle, scripted rather than simulated (no forces or physics). A rubber band marks the\n\
         starting level of a sourdough starter on a jug with a handle. It sits at the mark but is hitched\n\
         around the handle. The question: can it be moved to sit cleanly on the mark without cutting it?\n\
         The answer, from a reddit comment, in five animated steps:\n\
         1. imagine the tight loop around the handle getting bigger;\n\
         2. slide it down the handle;\n\
         3. bring the outside around the base of the handle;\n\
         4. let go: the band sits on the mark, hooked under the handle's lower end;\n\
         5. proofing: the starter rises past the mark.\n\
         The topological point: the handle and the jug form a closed loop, and the band links it. The\n\
         HUD computes the linking number (Gauss linking integral) between the band and a loop through\n\
         the handle. Sliding and stretching can never change it, so the band ends up still linked once,\n\
         but in a neater way, tucked under the handle's foot instead of hitched round it.\n\
         The tests check that the band never passes through the jug, the handle or itself.\n\
         Lengths are in units of the jug's radius. It finishes after the last step.\n\
         Keys: 1-5 jump to a step; hold LEFT/RIGHT/UP/DOWN to turn and tilt the view."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let step = (1..=STEPS).filter(|&step| self.t >= Self::step_start(step)).max().unwrap_or(0);
        vec![
            format!("step = {step} of {STEPS}: {}", STEP_TEXT[step]),
            format!("animation time = {:.1} s", self.t),
            format!("view angle = {:.0} deg, elevation = {:.0} deg", self.view_angle.to_degrees(), self.elevation.to_degrees()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Distance from `p` to the handle's centre line.
    fn handle_distance(handle: &[Vec3], p: Vec3) -> f32 {
        handle
            .windows(2)
            .map(|pair| {
                let (a, b) = (pair[0], pair[1]);
                let f = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                p.distance(a.lerp(b, f))
            })
            .fold(f32::INFINITY, f32::min)
    }

    /// The motion, finely sampled.
    fn frames() -> impl Iterator<Item = Vec<Vec3>> {
        (0..=4000).map(|k| band(4.0 * k as f32 / 4000.0))
    }

    #[test]
    fn the_band_never_goes_through_the_jug_or_the_handle() {
        let handle = handle_points();
        for (k, points) in frames().enumerate() {
            for p in points {
                let r = p.truncate().length();
                assert!(p.z > BAND_RADIUS, "frame {k}: band under the plate at {p}");
                if p.z < JUG_HEIGHT + LID_HEIGHT + BAND_RADIUS {
                    assert!(r > R + BAND_RADIUS * 0.99, "frame {k}: band inside the jug at {p}");
                }
                let clearance = handle_distance(&handle, p) - HANDLE_RADIUS - BAND_RADIUS;
                assert!(clearance > 0.0, "frame {k}: band inside the handle at {p}");
            }
        }
    }

    #[test]
    fn the_band_moves_in_small_steps_and_never_touches_itself() {
        let mut previous: Option<Vec<Vec3>> = None;
        for (k, points) in frames().enumerate() {
            if let Some(previous) = &previous {
                // Much less than the band's or handle's thickness per frame, so it can't jump through.
                let moved = points.iter().zip(previous).map(|(a, b)| a.distance(*b)).fold(0.0, f32::max);
                assert!(moved < BAND_RADIUS, "frame {k}: moved {moved}");
            }
            let n = points.len();
            for i in 0..n {
                for j in i + 12..n {
                    if n - (j - i) < 12 {
                        continue; // neighbours along the band, across the start
                    }
                    let gap = points[i].distance(points[j]);
                    assert!(gap > 2.0 * BAND_RADIUS, "frame {k}: band touches itself at {} ({i}, {j})", points[i]);
                }
            }
            previous = Some(points);
        }
    }

    #[test]
    fn the_band_never_links_the_handle_but_one_through_the_gap_would() {
        let handle = resample(&handle_loop(), 800);
        for progress in [0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0] {
            let linking = linking_number(&resample(&band(progress), 1500), &handle);
            assert!(linking.abs() < 0.05, "linking number {linking} after {progress} steps");
        }
        // Round the jug at the mark, between the handle and the wall.
        let through_gap: Vec<Vec3> = (0..1500).map(|k| on_wall(TAU * k as f32 / 1500.0, MARK)).collect();
        let linking = linking_number(&through_gap, &handle);
        assert!((linking.abs() - 1.0).abs() < 0.05, "linking number {linking}");
    }

    #[test]
    fn the_finished_band_is_on_the_mark_except_behind_the_handle() {
        let points = band(4.0);
        for p in &points[..FRONT_POINTS] {
            assert!((p.z - MARK).abs() < 1e-6 && (p.truncate().length() - R - BAND_GAP).abs() < 1e-5);
        }
        // Every point hugs the wall, and only dips below the mark right behind the handle.
        for p in &points {
            assert!((p.truncate().length() - R - BAND_GAP).abs() < 1e-3, "off the wall at {p}");
            assert!(p.z >= UNDER_FOOT - 1e-4 && (p.z > MARK - 1e-4 || p.y.abs() < 0.11), "at {p}");
        }
    }
}
