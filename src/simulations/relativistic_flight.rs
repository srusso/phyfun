use std::f64::consts::{PI, TAU};

use macroquad::prelude::*;

use crate::simulation::Simulation;

use super::text::{draw_label_px, draw_labels, label, wrap, Label};

// Units: c = 1, lengths in light-seconds, times in seconds. The scene is static in its own
// frame S; the ship flies along +z through it with speed beta. Ship-frame axes: x right, y up,
// z forward (the direction of motion). Everything on screen is what the ship's eye sees.

// Speed is set through the rapidity phi, beta = tanh(phi): holding UP/DOWN changes phi at a steady
// rate, so the view changes smoothly all the way up to beta = 0.99999 (phi = 6.1).
const MAX_RAPIDITY: f64 = 6.1;
const RAPIDITY_RATE: f64 = 0.6; // per real second while UP/DOWN is held
// The demo (`--record`) speeds up by itself to beta = tanh(2.65) = 0.99.
const DEMO_RAPIDITY_RATE: f64 = 0.27;
const DEMO_MAX_RAPIDITY: f64 = 2.65;

/// Simulated seconds per real second, so that flying through the scenes doesn't take forever.
const TIME_SCALE: f64 = 4.0;

const STAR_COUNT: usize = 4000; // background stars, infinitely far away

// Nearby stars, at finite distance, so the ship visibly flies through them: a box of side NEAR_BOX
// around the ship, repeated endlessly along the direction of motion.
const NEAR_STAR_COUNT: usize = 1500;
const NEAR_BOX: f64 = 24.0; // light-seconds
const NEAR_CLEARANCE: f64 = 0.5; // keeps stars this far off the ship's path
const YAW_RATE: f64 = 1.2; // rad/s

// The lattice: cubes of side CUBE_SIDE at the centres of cells of size CELL. The ship flies along
// the z axis, which runs down the middle of a corridor between the cubes.
const CELL: f64 = 4.0;
const CUBE_SIDE: f64 = 1.6;
const LATTICE_RADIUS: i32 = 2; // cells to each side of the corridor (columns i, j in -2..2)
const LATTICE_BEHIND: i32 = 7; // cells of depth drawn behind and ahead of the ship
const LATTICE_AHEAD: i32 = 9;
const EDGE_SEGMENTS: usize = 6; // an edge is drawn as this many pieces so it can curve

// The passing objects: a cube and a sphere either side of the ship's path.
const PASS_OFFSET: f64 = 3.0;
const PASS_HALF_LENGTH: f64 = 20.0; // the ship flies from -this to +this along z, then restarts
const SPHERE_RADIUS: f64 = 1.0;

// Drawing.
const FOV_HALF_ANGLE: f64 = 60.0 * PI / 180.0; // maps to a screen radius of 1 world unit
const LINE_THICKNESS: f32 = 0.005;
const CUBE_TEMPERATURE: f64 = 5500.0; // K, colour of the wireframes before the Doppler shift
const FADE_DISTANCE: f64 = 12.0; // light-seconds; wireframes dim like 1/r^2 beyond this

#[derive(Clone, Copy, PartialEq)]
enum Scene {
    Starfield,
    Lattice,
    Passing,
}

impl Scene {
    fn name(self) -> &'static str {
        match self {
            Scene::Starfield => "1 Starfield",
            Scene::Lattice => "2 Cube lattice",
            Scene::Passing => "3 Passing cube and sphere",
        }
    }
}

/// A star at a fixed position in S, in the box of nearby stars.
struct NearStar {
    pos: DVec3,
    temperature: f64, // K
    luminosity: f64,  // brightness at a distance of 1 light-second, arbitrary units
}

struct Star {
    /// Unit direction from the ship in the scene frame S.
    dir: DVec3,
    temperature: f64, // K
    flux: f64,        // brightness in the scene frame, arbitrary units
}

pub struct RelativisticFlight {
    scene: Scene,
    rapidity: f64,
    relativistic: bool,
    yaw: f64,
    looking_back: bool,
    /// Ship position along z in S, and time elapsed in S and on the ship's own clock.
    ship_z: f64,
    t: f64,
    tau: f64,
    stars: Vec<Star>,
    near_stars: Vec<NearStar>,
    /// Demo only: speed up by itself, as if UP were held.
    accelerating: bool,
}

// ---- Physics -------------------------------------------------------------------------------

fn gamma(beta: f64) -> f64 {
    1.0 / (1.0 - beta * beta).sqrt()
}

/// Aberration. `n` is the unit direction from the ship to a source in S; the result is the
/// direction in which the ship sees it. The component along the motion goes
/// `cos t' = (cos t + beta) / (1 + beta cos t)` and the transverse part is just rescaled.
fn aberrate(n: DVec3, beta: f64) -> DVec3 {
    let denom = 1.0 + beta * n.z;
    let transverse = 1.0 / (gamma(beta) * denom);
    dvec3(n.x * transverse, n.y * transverse, (n.z + beta) / denom)
}

/// Doppler factor (observed / emitted frequency) of light arriving from direction `n` in S:
/// `D = gamma (1 + beta cos t)`.
fn doppler(n: DVec3, beta: f64) -> f64 {
    gamma(beta) * (1.0 + beta * n.z)
}

/// The same factor from the direction `n'` the ship sees: `D = 1 / (gamma (1 - beta cos t'))`.
/// Only checked by the tests, against `doppler`.
#[cfg(test)]
fn doppler_from_ship_direction(n_ship: DVec3, beta: f64) -> f64 {
    1.0 / (gamma(beta) * (1.0 - beta * n_ship.z))
}

/// Black-body temperature to an sRGB-ish colour (Tanner Helland's curve fit), each channel 0..1.
fn temperature_colour(temperature: f64) -> [f32; 3] {
    let t = temperature.clamp(1000.0, 40000.0) / 100.0;
    let red = if t <= 66.0 { 255.0 } else { 329.698727446 * (t - 60.0).powf(-0.1332047592) };
    let green = if t <= 66.0 {
        99.4708025861 * t.ln() - 161.1195681661
    } else {
        288.1221695283 * (t - 60.0).powf(-0.0755148492)
    };
    let blue = if t >= 66.0 {
        255.0
    } else if t <= 19.0 {
        0.0
    } else {
        138.5177312231 * (t - 10.0).ln() - 305.0447927307
    };
    [red, green, blue].map(|channel| (channel.clamp(0.0, 255.0) / 255.0) as f32)
}

/// Colour of something of base `temperature` and brightness `flux` seen with Doppler factor `d`.
/// A black body stays one, at `d` times the temperature, and a point source's power goes as `d^4`
/// (squeezed solid angle `d^2`, photon energy `d`, arrival rate `d`). Soft-clipped to 0..1.
fn shade(temperature: f64, flux: f64, d: f64) -> Option<Color> {
    let seen = flux * d.powi(4);
    let level = (1.0 - (-seen).exp()) as f32;
    if level < 0.01 {
        return None;
    }
    let [r, g, b] = temperature_colour(temperature * d);
    Some(Color::new(r * level, g * level, b * level, 1.0))
}

/// A tiny xorshift generator, so the sky is the same every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Roughly normal (sum of 4 uniforms), mean 0, standard deviation 1.
    fn normal(&mut self) -> f64 {
        ((0..4).map(|_| self.next()).sum::<f64>() - 2.0) * 3.0_f64.sqrt()
    }
}

fn make_stars() -> Vec<Star> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // The "galactic plane" is the great circle perpendicular to this axis.
    let plane_axis = dvec3(0.3, 1.0, 0.2).normalize();
    (0..STAR_COUNT)
        .map(|_| {
            let mut dir = if rng.next() < 0.4 {
                // Near the plane: a random point of the circle, nudged out of it.
                let along = rng.next() * TAU;
                let u = plane_axis.cross(dvec3(0.0, 0.0, 1.0)).normalize();
                let v = plane_axis.cross(u);
                (u * along.cos() + v * along.sin()) + plane_axis * (0.12 * rng.normal())
            } else {
                // Uniform on the sphere.
                let z = 2.0 * rng.next() - 1.0;
                let phi = rng.next() * TAU;
                let r = (1.0 - z * z).sqrt();
                dvec3(r * phi.cos(), r * phi.sin(), z)
            };
            dir = dir.normalize();
            Star {
                dir,
                temperature: 3000.0 * (4.0_f64).powf(rng.next()), // 3000..12000 K
                // Mostly faint, a few bright ones.
                flux: 0.15 / (1.0 - 0.99 * rng.next()).powf(0.8),
            }
        })
        .collect()
}

fn make_near_stars() -> Vec<NearStar> {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut stars = Vec::with_capacity(NEAR_STAR_COUNT);
    while stars.len() < NEAR_STAR_COUNT {
        let pos = dvec3(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5) * NEAR_BOX;
        if pos.x.hypot(pos.y) < NEAR_CLEARANCE {
            continue;
        }
        stars.push(NearStar {
            pos,
            temperature: 3000.0 * (4.0_f64).powf(rng.next()),
            luminosity: 3.0 / (1.0 - 0.99 * rng.next()).powf(0.6),
        });
    }
    stars
}

/// beta as text, with more digits as it gets closer to 1.
fn format_beta(beta: f64) -> String {
    if beta < 0.99 { format!("{beta:.3}") } else { format!("{beta:.6}") }
}

// ---- The simulation --------------------------------------------------------------------------

impl RelativisticFlight {
    pub fn new() -> Self {
        Self::scene(Scene::Starfield, 0.0, true)
    }

    fn scene(scene: Scene, rapidity: f64, relativistic: bool) -> Self {
        RelativisticFlight {
            scene,
            rapidity,
            relativistic,
            yaw: 0.0,
            looking_back: false,
            ship_z: if scene == Scene::Passing { -PASS_HALF_LENGTH } else { 0.0 },
            t: 0.0,
            tau: 0.0,
            stars: make_stars(),
            near_stars: make_near_stars(),
            accelerating: false,
        }
    }

    fn beta(&self) -> f64 {
        self.rapidity.tanh()
    }

    /// The direction the ship sees a source at `n` (unit, scene frame), and its Doppler factor.
    /// In classical mode nothing changes: no aberration, no colour shift, no beaming.
    fn see(&self, n: DVec3) -> (DVec3, f64) {
        if self.relativistic {
            (aberrate(n, self.beta()), doppler(n, self.beta()))
        } else {
            (n, 1.0)
        }
    }

    /// Where a direction in the ship frame lands on screen. A stereographic projection of the view
    /// sphere: it keeps circles round and reaches well past 90 degrees off axis, which a pinhole
    /// perspective cannot. `None` for directions too far behind the view to draw.
    fn to_screen(&self, n_ship: DVec3) -> Option<Vec2> {
        let look = self.yaw + if self.looking_back { PI } else { 0.0 };
        let (sin, cos) = look.sin_cos();
        // Components along the view's right, up and forward axes.
        let right = n_ship.x * cos - n_ship.z * sin;
        let forward = n_ship.x * sin + n_ship.z * cos;
        let up = n_ship.y;
        let denom = 1.0 + forward;
        if denom < 0.1 {
            return None;
        }
        // Scale so that FOV_HALF_ANGLE off axis lands at radius 1.
        let scale = 1.0 / (FOV_HALF_ANGLE / 2.0).tan();
        Some(vec2((scale * right / denom) as f32, (scale * up / denom) as f32))
    }

    fn draw_stars(&self, every: usize, dimming: f64) {
        for star in self.stars.iter().step_by(every) {
            let (n_ship, d) = self.see(star.dir);
            let Some(pos) = self.to_screen(n_ship) else { continue };
            let Some(colour) = shade(star.temperature, star.flux * dimming, d) else { continue };
            let radius = 0.003 + 0.004 * ((colour.r + colour.g + colour.b) / 3.0).sqrt();
            draw_circle(pos.x, pos.y, radius, colour);
        }
    }

    /// The nearby stars, which stream past as the ship flies. Like the lattice, they are at rest in
    /// S, so each is seen along the aberrated line of sight from where the ship is now.
    fn draw_near_stars(&self) {
        let half = NEAR_BOX / 2.0;
        for star in &self.near_stars {
            // Position relative to the ship, wrapped into the box around it along z.
            let mut rel = star.pos;
            rel.z = (star.pos.z - self.ship_z + half).rem_euclid(NEAR_BOX) - half;
            // Fade out near the box's front and back faces, so wrapping stars don't pop.
            let edge = ((half - rel.z.abs()) / (0.2 * half)).clamp(0.0, 1.0);
            let dist = rel.length();
            let (n_ship, d) = self.see(rel / dist);
            let Some(pos) = self.to_screen(n_ship) else { continue };
            let flux = star.luminosity * edge / (dist * dist).max(0.25);
            let Some(colour) = shade(star.temperature, flux, d) else { continue };
            let radius = 0.003 + 0.006 * ((colour.r + colour.g + colour.b) / 3.0).sqrt();
            draw_circle(pos.x, pos.y, radius, colour);
        }
    }

    /// Draws a curve through points given relative to the ship, in S. Each point is seen along the
    /// aberrated direction of its line of sight: the vertices are at rest in S, so the light
    /// reaching the eye now left them along exactly that line, and a straight edge comes out bent.
    fn draw_curve(&self, points: &[DVec3], flux: f64) {
        let seen: Vec<Option<(Vec2, f64, f64)>> = points
            .iter()
            .map(|&p| {
                let dist = p.length();
                if dist < 0.2 {
                    return None;
                }
                let (n_ship, d) = self.see(p / dist);
                self.to_screen(n_ship).map(|pos| (pos, d, dist))
            })
            .collect();
        for pair in seen.windows(2) {
            let (Some((a, d_a, dist_a)), Some((b, d_b, dist_b))) = (pair[0], pair[1]) else { continue };
            let dist = (dist_a + dist_b) / 2.0;
            let fade = 1.0 / (1.0 + (dist / FADE_DISTANCE).powi(2));
            if let Some(colour) = shade(CUBE_TEMPERATURE, flux * fade, (d_a + d_b) / 2.0) {
                draw_line(a.x, a.y, b.x, b.y, LINE_THICKNESS, colour);
            }
        }
    }

    /// The 12 edges of a cube of side `side` centred at `centre` (relative to the ship).
    fn draw_cube(&self, centre: DVec3, side: f64, flux: f64) {
        let half = side / 2.0;
        let corner = |i: usize| {
            let sign = |bit: usize| if i & bit != 0 { half } else { -half };
            centre + dvec3(sign(1), sign(2), sign(4))
        };
        for i in 0..8 {
            for bit in [1, 2, 4] {
                if i & bit == 0 {
                    let (a, b) = (corner(i), corner(i | bit));
                    let points: Vec<DVec3> =
                        (0..=EDGE_SEGMENTS).map(|k| a.lerp(b, k as f64 / EDGE_SEGMENTS as f64)).collect();
                    self.draw_curve(&points, flux);
                }
            }
        }
    }

    /// A wireframe sphere: latitude circles and meridians.
    fn draw_sphere(&self, centre: DVec3, radius: f64, flux: f64) {
        const POINTS: usize = 48;
        for lat in [-60.0_f64, -30.0, 0.0, 30.0, 60.0] {
            let (y, ring) = (radius * lat.to_radians().sin(), radius * lat.to_radians().cos());
            let points: Vec<DVec3> = (0..=POINTS)
                .map(|k| {
                    let phi = TAU * k as f64 / POINTS as f64;
                    centre + dvec3(ring * phi.cos(), y, ring * phi.sin())
                })
                .collect();
            self.draw_curve(&points, flux);
        }
        for meridian in 0..6 {
            let phi = PI * meridian as f64 / 6.0;
            let points: Vec<DVec3> = (0..=POINTS)
                .map(|k| {
                    let theta = TAU * k as f64 / POINTS as f64;
                    let (x, y) = (radius * theta.cos(), radius * theta.sin());
                    centre + dvec3(x * phi.cos(), y, x * phi.sin())
                })
                .collect();
            self.draw_curve(&points, flux);
        }
    }

    /// Marks the direction of motion and, in relativistic mode, the cone holding half the sky.
    fn draw_guides(&self, labels: &mut Vec<Label>) {
        let guide = Color::new(0.35, 0.35, 0.35, 1.0);
        let text = Color::new(0.6, 0.6, 0.6, 1.0);
        if let Some(pos) = self.to_screen(dvec3(0.0, 0.0, 1.0)) {
            draw_circle_lines(pos.x, pos.y, 0.03, 0.003, guide);
            draw_circle(pos.x, pos.y, 0.006, guide);
            label(labels, pos + vec2(0.0, -0.06), "direction of travel", text, 0.5);
        }
        if let Some(pos) = self.to_screen(dvec3(0.0, 0.0, -1.0)) {
            draw_circle_lines(pos.x, pos.y, 0.03, 0.003, guide);
            label(labels, pos + vec2(0.0, -0.06), "straight behind", text, 0.5);
        }
        if self.relativistic && self.beta() > 0.0 {
            // Half the sky (by solid angle) is within cos t' = beta of the direction of motion.
            let (sin, cos) = self.beta().acos().sin_cos();
            let ring: Vec<Option<Vec2>> = (0..=64)
                .map(|k| {
                    let phi = TAU * k as f64 / 64.0;
                    self.to_screen(dvec3(sin * phi.cos(), sin * phi.sin(), cos))
                })
                .collect();
            for pair in ring.windows(2) {
                if let (Some(a), Some(b)) = (pair[0], pair[1]) {
                    draw_line(a.x, a.y, b.x, b.y, 0.002, Color::new(0.25, 0.25, 0.3, 1.0));
                }
            }
            // Label the ring at its lowest visible point.
            if let Some(low) = ring.iter().flatten().min_by(|a, b| a.y.total_cmp(&b.y))
                && low.y > -0.95
            {
                label(labels, *low + vec2(0.0, -0.05), "half of all stars are inside this ring", text, 0.5);
            }
        }
    }

    /// What the view shows right now, in words.
    fn caption(&self) -> String {
        let beta = self.beta();
        let ahead = doppler(dvec3(0.0, 0.0, 1.0), beta);
        let behind = doppler(dvec3(0.0, 0.0, -1.0), beta);
        let text = if !self.relativistic {
            "Classical view (R): drawn as if light didn't care how fast you go, with no aberration, \
             Doppler shift or brightening. A real ship would never see this."
        } else {
            match self.scene {
                Scene::Starfield if self.looking_back && beta > 0.3 => {
                    return format!(
                        "Looking back: the stars have fled toward the front of the sky. The few left \
                         behind are dimmed and reddened, their light stretched {:.1}x.",
                        1.0 / behind
                    );
                }
                Scene::Starfield if beta < 0.02 => {
                    "The ordinary night sky, seen from rest. Hold UP to accelerate toward the small \
                     ring in the middle."
                }
                Scene::Starfield if beta < 0.5 => {
                    "Starlight from ahead now arrives bluer and brighter, and the stars slide toward \
                     the direction you are flying in (aberration)."
                }
                Scene::Starfield if beta < 0.9 => {
                    return format!(
                        "The stars crowd forward: half of the whole sky now fits inside the faint ring, \
                         {:.0} degrees from the centre, its light {:.1}x bluer. Press B to look back.",
                        beta.acos().to_degrees(),
                        ahead
                    );
                }
                Scene::Starfield if beta < 0.99 => {
                    "Nearly every star now appears ahead of you, blue and blinding. Behind you the sky \
                     is dark and red: light from there barely catches up."
                }
                Scene::Starfield => {
                    "The whole universe is squeezed into a small bright patch ahead. Look back (B): \
                     almost nothing is left there."
                }
                Scene::Lattice if beta < 0.02 => {
                    "A lattice of cubes at rest around you. Hold UP to fly down the corridor between them."
                }
                Scene::Lattice if beta < 0.7 => {
                    "The cubes look bent and turned, not squashed: you see light that left their far \
                     sides earlier. Straight edges curve because every direction is aberrated."
                }
                Scene::Lattice => {
                    "At this speed even cubes behind you appear in front, pulled forward by aberration, \
                     and the corridor ahead glows blue."
                }
                Scene::Passing if beta < 0.02 => {
                    "A cube and a sphere wait ahead of you, either side of your path. Hold UP to fly \
                     past them."
                }
                Scene::Passing if self.ship_z < -4.0 => {
                    "Approaching a cube (right) and a sphere (left). Watch the cube as it goes by: \
                     it will look turned rather than shortened."
                }
                Scene::Passing if self.ship_z < 4.0 => {
                    "Passing: the cube looks turned, showing a face that should be hidden, rather \
                     than shortened (Terrell rotation). The sphere still looks round."
                }
                Scene::Passing => {
                    "They are behind you now, yet aberration still shows them ahead, pulled toward \
                     the direction of travel."
                }
            }
        };
        text.to_string()
    }
}

impl Simulation for RelativisticFlight {
    fn step(&mut self, dt: f64) {
        if self.accelerating {
            // DEMO_RAPIDITY_RATE per real second, like holding UP but slower.
            self.rapidity = (self.rapidity + DEMO_RAPIDITY_RATE * dt / TIME_SCALE).min(DEMO_MAX_RAPIDITY);
        }
        self.t += dt;
        self.tau += dt / gamma(self.beta());
        self.ship_z += self.beta() * dt;
        if self.scene == Scene::Passing && self.ship_z > PASS_HALF_LENGTH {
            self.ship_z = -PASS_HALF_LENGTH;
        }
    }

    fn is_over(&self) -> bool {
        false
    }

    fn time_scale(&self) -> f64 {
        TIME_SCALE
    }

    /// Flying down the cube lattice, speeding up from 0.3c to 0.99c.
    fn demo(&mut self) -> f32 {
        *self = Self::scene(Scene::Lattice, 0.3f64.atanh(), true);
        self.accelerating = true;
        10.0
    }

    fn world_bounds(&self) -> Rect {
        Rect::new(-1.5, -1.0, 3.0, 2.0)
    }

    fn draw(&self) {
        let ship = dvec3(0.0, 0.0, self.ship_z);
        match self.scene {
            Scene::Starfield => {
                self.draw_stars(1, 1.0);
                self.draw_near_stars();
            }
            Scene::Lattice => {
                self.draw_stars(4, 0.5);
                let first_k = (self.ship_z / CELL).floor() as i32 - LATTICE_BEHIND;
                for k in first_k..first_k + LATTICE_BEHIND + LATTICE_AHEAD {
                    for i in -LATTICE_RADIUS..LATTICE_RADIUS {
                        for j in -LATTICE_RADIUS..LATTICE_RADIUS {
                            let centre = dvec3((i as f64 + 0.5) * CELL, (j as f64 + 0.5) * CELL, k as f64 * CELL);
                            self.draw_cube(centre - ship, CUBE_SIDE, 1.5);
                        }
                    }
                }
            }
            Scene::Passing => {
                self.draw_stars(4, 0.5);
                self.draw_cube(dvec3(PASS_OFFSET, 0.0, 0.0) - ship, 2.0, 2.0);
                self.draw_sphere(dvec3(-PASS_OFFSET, 0.0, 0.0) - ship, SPHERE_RADIUS, 2.0);
            }
        }
        let mut labels = Vec::new();
        self.draw_guides(&mut labels);
        if self.scene == Scene::Passing {
            // Names beside each object, on its outer side so the two don't overlap far away.
            for (name, x, side) in [("cube", PASS_OFFSET, 1.0f32), ("sphere", -PASS_OFFSET, -1.0)] {
                let rel = dvec3(x + side as f64 * 1.4, 0.0, 0.0) - ship;
                if let Some(pos) = self.to_screen(self.see(rel.normalize()).0) {
                    label(&mut labels, pos + vec2(side * 0.03, 0.0), name, GRAY, if side > 0.0 { 0.0 } else { 1.0 });
                }
            }
        }

        draw_labels(self.world_bounds(), &labels);
        let keys = "1-3 scene  UP/DOWN speed  0 stop  LEFT/RIGHT turn  B back  R classical";
        draw_label_px(vec2(20.0, screen_height() - 52.0), keys, GRAY, 0.0);
        if self.scene != Scene::Starfield {
            let clocks = format!("time outside {:.1} s   on the ship's clock {:.1} s", self.t, self.tau);
            draw_label_px(vec2(screen_width() - 20.0, screen_height() - 78.0), &clocks, GRAY, 1.0);
        }
    }

    fn handle_input(&mut self) {
        for (key, scene) in [(KeyCode::Key1, Scene::Starfield), (KeyCode::Key2, Scene::Lattice), (KeyCode::Key3, Scene::Passing)] {
            if is_key_pressed(key) {
                *self = Self::scene(scene, self.rapidity, self.relativistic);
            }
        }
        // Speed changes work while paused too, so a frozen view can be explored.
        let change = RAPIDITY_RATE * get_frame_time() as f64;
        if is_key_down(KeyCode::Up) {
            self.rapidity = (self.rapidity + change).min(MAX_RAPIDITY);
        }
        if is_key_down(KeyCode::Down) {
            self.rapidity = (self.rapidity - change).max(0.0);
        }
        if is_key_pressed(KeyCode::Key0) {
            self.rapidity = 0.0;
        }
        let turn = YAW_RATE * get_frame_time() as f64;
        if is_key_down(KeyCode::Right) {
            self.yaw += turn;
        }
        if is_key_down(KeyCode::Left) {
            self.yaw -= turn;
        }
        if is_key_pressed(KeyCode::B) {
            self.looking_back = !self.looking_back;
        }
        if is_key_pressed(KeyCode::R) {
            self.relativistic = !self.relativistic;
        }
    }

    fn hud(&self) -> Vec<String> {
        let beta = self.beta();
        let mut lines = vec![format!(
            "{}   v = {}c   gamma {:.2}{}",
            self.scene.name(),
            format_beta(beta),
            self.rapidity.cosh(),
            if self.looking_back { "   looking back" } else { "" }
        )];
        lines.extend(wrap(&self.caption()));
        lines
    }

    fn describe(&self) -> String {
        "What a ship's crew would actually see when flying near the speed of light. Special relativity,\n\
         c = 1, lengths in light-seconds, times in seconds. Simulated time runs 4x real time.\n\
         The scene is at rest in frame S; the ship flies along +z at speed beta. Speed is set via the\n\
         rapidity phi (beta = tanh phi, gamma = cosh phi), up to beta = 0.99999 (gamma about 220).\n\
         Each point is drawn where its light arrives from, as seen in the ship's frame, with three effects:\n\
         - aberration: directions transform as cos(theta') = (cos theta + beta) / (1 + beta cos theta),\n\
           so the sky crowds toward the direction of motion; half the sky fits within acos(beta) of it;\n\
         - Doppler shift: light is scaled in frequency by D = 1 / (gamma (1 - beta cos theta)), blue\n\
           ahead and red behind; star and wireframe colours come from shifted black-body temperatures;\n\
         - beaming: brightness scales with a power of D, so the front gets blinding and the back dark.\n\
         Objects are at rest in S, so the light reaching the eye now travelled along the straight line\n\
         from where they are in S (light travel time is built in); aberrating each such direction gives\n\
         the view. That bends straight edges and makes cubes look rotated rather than squashed\n\
         (Terrell-Penrose rotation): length contraction is real but hidden by these visual effects.\n\
         Scene 1, starfield: 4000 infinitely distant stars plus 1500 nearby ones the ship flies through.\n\
         Scene 2, cube lattice: a corridor of wireframe cubes the ship flies along.\n\
         Scene 3, a cube and a sphere passing close by, on a loop from -20 to +20 light-seconds.\n\
         The HUD text explains what is visible at the current speed.\n\
         Keys: 1-3 choose the scene; hold UP/DOWN to change the speed (works while paused); 0 stops;\n\
         hold LEFT/RIGHT to turn the view; B looks back; R toggles relativistic / classical drawing\n\
         (classical ignores all of the above, for comparison). It never ends."
            .to_string()
    }

    fn state(&self) -> Vec<String> {
        let beta = self.beta();
        vec![
            format!("scene = {}", self.scene.name()),
            format!("beta = {beta:.6}, gamma = {:.3}, rapidity = {:.3}", self.rapidity.cosh(), self.rapidity),
            format!("half the sky within {:.1} deg of straight ahead", beta.acos().to_degrees()),
            format!("drawing = {}", if self.relativistic { "relativistic" } else { "classical" }),
            format!("looking = {}, view turned {:.0} deg", if self.looking_back { "back" } else { "forward" }, self.yaw.to_degrees()),
            format!("time in the scene frame = {:.1} s, on the ship's clock = {:.1} s", self.t, self.tau),
            format!("ship position along z = {:.1} light-seconds", self.ship_z),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direction(theta: f64, phi: f64) -> DVec3 {
        dvec3(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos())
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn aberration_is_identity_at_rest() {
        for k in 0..20 {
            let n = direction(0.15 * k as f64, 0.7 * k as f64);
            assert!((aberrate(n, 0.0) - n).length() < 1e-12);
        }
    }

    #[test]
    fn right_angle_in_scene_maps_to_beta() {
        for beta in [0.1, 0.5, 0.9, 0.999] {
            let seen = aberrate(direction(PI / 2.0, 0.3), beta);
            assert!(close(seen.z, beta), "cos theta' = {}", seen.z);
        }
    }

    #[test]
    fn aberration_inverts_with_minus_beta() {
        for beta in [0.2, 0.7, 0.99] {
            for k in 0..30 {
                let n = direction(0.1 * k as f64 + 0.05, 1.3 * k as f64);
                let back = aberrate(aberrate(n, beta), -beta);
                assert!((back - n).length() < 1e-9, "beta {beta}: {back:?} vs {n:?}");
            }
        }
    }

    #[test]
    fn directions_stay_unit_vectors() {
        for beta in [0.0, 0.3, 0.9, 0.9999] {
            for k in 0..30 {
                let n = direction(0.1 * k as f64 + 0.05, 0.9 * k as f64);
                assert!(close(aberrate(n, beta).length(), 1.0));
            }
        }
    }

    #[test]
    fn doppler_limits() {
        let beta: f64 = 0.8;
        let ahead = doppler(dvec3(0.0, 0.0, 1.0), beta);
        let behind = doppler(dvec3(0.0, 0.0, -1.0), beta);
        assert!(close(ahead, ((1.0 + beta) / (1.0 - beta)).sqrt()));
        assert!(close(behind, ((1.0 - beta) / (1.0 + beta)).sqrt()));
        // Square across the scene frame: blue by gamma. Square across the ship's view: red by 1/gamma.
        assert!(close(doppler(direction(PI / 2.0, 0.0), beta), gamma(beta)));
        assert!(close(doppler_from_ship_direction(direction(PI / 2.0, 0.0), beta), 1.0 / gamma(beta)));
    }

    #[test]
    fn both_doppler_formulas_agree() {
        for beta in [0.1, 0.6, 0.95] {
            for k in 0..30 {
                let n = direction(0.1 * k as f64 + 0.05, 0.4 * k as f64);
                let d = doppler(n, beta);
                let d_ship = doppler_from_ship_direction(aberrate(n, beta), beta);
                assert!((d - d_ship).abs() < 1e-9 * d, "{d} vs {d_ship}");
            }
        }
    }

    #[test]
    fn forward_maps_to_screen_centre() {
        let sim = RelativisticFlight::new();
        let pos = sim.to_screen(dvec3(0.0, 0.0, 1.0)).unwrap();
        assert!(pos.length() < 1e-6);
        // A direction at the field-of-view half angle lands at radius 1.
        let edge = sim.to_screen(direction(FOV_HALF_ANGLE, 0.0)).unwrap();
        assert!((edge.length() - 1.0).abs() < 1e-5);
    }
}
