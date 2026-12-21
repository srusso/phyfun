use std::collections::VecDeque;
use std::f64::consts::TAU;

use macroquad::prelude::*;
use macroquad::rand::RandGenerator;

use crate::simulation::Simulation;

// Units: distance in AU, time in years, mass in solar masses. With G = 4 pi^2 an orbit of 1 AU
// around one solar mass takes one year (Kepler's third law).
const G: f64 = 4.0 * std::f64::consts::PI * std::f64::consts::PI;
const AU_KM: f64 = 149_597_870.7;
const EARTH_MASS: f64 = 3.003_489e-6; // Msun
const JUPITER_MASS: f64 = 9.547_919e-4; // Msun
const EARTH_RADIUS: f64 = 6371.0 / AU_KM;
const SUN_RADIUS: f64 = 695_700.0 / AU_KM;

/// The planets: masses spread evenly in log between these, semi-major axes evenly in log
/// between `A_MIN` and `A_MAX`, and nearly circular, nearly coplanar orbits (Rayleigh-distributed
/// eccentricity and inclination with these spreads). 100 planets over a factor of 20 in distance
/// are 3% apart, closer than a few Hill radii for anything heavier than Earth, so the system
/// is far from stable: planets scatter each other, collide, fall into the star and get ejected.
const PLANETS: usize = 100;
const M_MIN: f64 = 0.1 * EARTH_MASS;
const M_MAX: f64 = 3.0 * JUPITER_MASS;
const A_MIN: f64 = 1.0;
const A_MAX: f64 = 20.0;
const E_SPREAD: f64 = 0.02;
const I_SPREAD: f64 = 0.01; // rad
const SEED: u64 = 1;

/// Hermite step-size factor: each step is this fraction of the shortest pairwise time scale.
/// About 300 steps per orbit of the innermost planet; the energy error stays near 1e-7 over the
/// first 500 years, encounters included.
const ETA: f64 = 0.02;
/// Floor on the step, so that an extremely close pass can't stall the simulation.
const H_MIN: f64 = 1e-7;
/// Planets farther than this from the star and moving faster than escape speed leave the system.
const EJECT_DISTANCE: f64 = 200.0;

/// Simulated years per second of real time at the start; adjustable with UP/DOWN.
const START_SPEED: f64 = 1.0;
const MIN_SPEED: f64 = START_SPEED / 8.0;
const MAX_SPEED: f64 = START_SPEED * 32.0;

// Drawing. Distances from the star are drawn as their square root (see `to_display`).
const STAR_PIXELS: f32 = 6.0;
/// A trail point is added each time a planet has moved this far around the star (rad) or
/// changed its distance by this fraction...
const TRAIL_ANGLE: f64 = 0.05;
const TRAIL_STRETCH: f64 = 0.05;
/// ...and the trail keeps this many points, roughly one orbit.
const TRAIL_LEN: usize = 120;

/// The three regimes of Chen & Kipping's (2017) mass-radius relation, from memory: rocky up to
/// 2.04 Earth masses, Neptune-like up to 0.414 Jupiter masses (131.6 Earth masses), Jupiter-like
/// beyond (gas giants barely grow with mass). Radius is a power of mass in each, continuous across.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Rocky,
    Neptunian,
    Jovian,
}

const ROCKY_LIMIT: f64 = 2.04 * EARTH_MASS;
const NEPTUNIAN_LIMIT: f64 = 131.6 * EARTH_MASS;

fn kind(m: f64) -> Kind {
    if m < ROCKY_LIMIT {
        Kind::Rocky
    } else if m < NEPTUNIAN_LIMIT {
        Kind::Neptunian
    } else {
        Kind::Jovian
    }
}

/// Planet radius in AU from its mass (Chen & Kipping 2017): 1.008 R_earth (m / M_earth)^0.279 for
/// rocky planets, then exponents 0.589 and -0.044.
fn planet_radius(m: f64) -> f64 {
    let rocky = |m: f64| 1.008 * (m / EARTH_MASS).powf(0.279);
    let neptunian = |m: f64| rocky(ROCKY_LIMIT) * (m / ROCKY_LIMIT).powf(0.589);
    let jovian = |m: f64| neptunian(NEPTUNIAN_LIMIT) * (m / NEPTUNIAN_LIMIT).powf(-0.044);
    let r = match kind(m) {
        Kind::Rocky => rocky(m),
        Kind::Neptunian => neptunian(m),
        Kind::Jovian => jovian(m),
    };
    r * EARTH_RADIUS
}

struct Body {
    pos: DVec3,
    v: DVec3,
    a: DVec3,
    /// Time derivative of the acceleration, for the Hermite integrator.
    jerk: DVec3,
    m: f64,
    /// Physical radius (AU): bodies closer than the sum of their radii merge.
    radius: f64,
    /// Recent positions relative to the star, seen from above. Empty for the star.
    trail: VecDeque<DVec2>,
}

/// Accelerations, jerks and what the step size and collision check need, from one pass over all pairs.
struct Forces {
    a: Vec<DVec3>,
    jerk: Vec<DVec3>,
    /// Shortest pairwise time scale (yr).
    tau: f64,
    /// Pairs (i < j) that overlap.
    touching: Vec<(usize, usize)>,
}

/// Newtonian gravity between every pair of bodies, with the acceleration's time derivative.
fn forces(pos: &[DVec3], v: &[DVec3], bodies: &[Body]) -> Forces {
    let n = bodies.len();
    let mut a = vec![DVec3::ZERO; n];
    let mut jerk = vec![DVec3::ZERO; n];
    let mut tau = f64::INFINITY;
    let mut touching = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let d = pos[j] - pos[i];
            let w = v[j] - v[i];
            let r2 = d.length_squared();
            let r = r2.sqrt();
            if r < bodies[i].radius + bodies[j].radius {
                touching.push((i, j));
            }
            // a_i = G m_j d / r^3; its derivative is G m_j (w / r^3 - 3 (d.w) d / r^5).
            let k = G / (r2 * r);
            let a_pair = d * k;
            let jerk_pair = (w - d * (3.0 * d.dot(w) / r2)) * k;
            a[i] += a_pair * bodies[j].m;
            a[j] -= a_pair * bodies[i].m;
            jerk[i] += jerk_pair * bodies[j].m;
            jerk[j] -= jerk_pair * bodies[i].m;
            // Time to fly past (r / |w|) or fall together (the free-fall time, up to a constant).
            let fly_by = r / w.length();
            let fall = (r2 * r / (G * (bodies[i].m + bodies[j].m))).sqrt();
            tau = tau.min(fly_by).min(fall);
        }
    }
    Forces { a, jerk, tau, touching }
}

/// A star with 100 planets packed around it, all attracting each other (Newtonian N-body), which
/// is far from stable. Integrated with the fourth-order Hermite scheme (Makino & Aarseth 1992), the
/// standard for collisional N-body, with a shared step that shrinks during close encounters.
/// Bodies that touch merge (perfectly inelastic: mass and momentum conserved), using real radii
/// from a mass-radius relation; the star swallows planets that hit it. Motion is 3D, drawn from above.
/// Not modelled: tides, gas, relativity, fragmentation in collisions.
pub struct CrowdedSystem {
    /// The star is `bodies[0]`.
    bodies: Vec<Body>,
    /// Step for the next Hermite step (yr).
    h: f64,
    /// Touching pairs found in the last force evaluation, merged after the step.
    touching: Vec<(usize, usize)>,
    merged: usize,
    swallowed: usize,
    ejected: usize,
    /// Total energy at the start, plus the energy taken away by mergers and ejections.
    energy0: f64,
    seed: u64,
    show_trails: bool,
    speed: f64,
    t: f64,
}

/// Normally distributed number with mean 0 and standard deviation 1 (Box-Muller).
fn normal(rng: &RandGenerator) -> f64 {
    let s = (-2.0 * (1.0 - rng.gen_range(0.0_f64, 1.0)).ln()).sqrt();
    s * (TAU * rng.gen_range(0.0_f64, 1.0)).cos()
}

/// Position and velocity, relative to the star, of an orbit with these elements around a central
/// mass with G M = `mu`: semi-major axis, eccentricity, inclination, longitude of the ascending
/// node, argument of periapsis and true anomaly.
fn from_elements(mu: f64, a: f64, e: f64, i: f64, node: f64, periapsis: f64, anomaly: f64) -> (DVec3, DVec3) {
    let p = a * (1.0 - e * e); // semi-latus rectum
    let r = p / (1.0 + e * anomaly.cos());
    let pos = dvec3(r * anomaly.cos(), r * anomaly.sin(), 0.0);
    let v = dvec3(-anomaly.sin(), e + anomaly.cos(), 0.0) * (mu / p).sqrt();
    let rotation = DMat3::from_rotation_z(node) * DMat3::from_rotation_x(i) * DMat3::from_rotation_z(periapsis);
    (rotation * pos, rotation * v)
}

impl CrowdedSystem {
    pub fn new() -> Self {
        Self::with_seed(SEED)
    }

    fn with_seed(seed: u64) -> Self {
        let rng = RandGenerator::new();
        rng.srand(seed);
        let log_uniform = |min: f64, max: f64| min * (max / min).powf(rng.gen_range(0.0_f64, 1.0));
        // Rayleigh distribution: the length of a 2D vector with normal components.
        let rayleigh = |spread: f64| spread * normal(&rng).hypot(normal(&rng));

        let star = Body { pos: DVec3::ZERO, v: DVec3::ZERO, a: DVec3::ZERO, jerk: DVec3::ZERO, m: 1.0, radius: SUN_RADIUS, trail: VecDeque::new() };
        let mut bodies = vec![star];
        for _ in 0..PLANETS {
            let m = log_uniform(M_MIN, M_MAX);
            let a = log_uniform(A_MIN, A_MAX);
            let e = rayleigh(E_SPREAD).min(0.9);
            let i = rayleigh(I_SPREAD);
            let [node, periapsis, anomaly] = [(); 3].map(|_| rng.gen_range(0.0_f64, TAU));
            let (pos, v) = from_elements(G * (1.0 + m), a, e, i, node, periapsis, anomaly);
            bodies.push(Body { pos, v, a: DVec3::ZERO, jerk: DVec3::ZERO, m, radius: planet_radius(m), trail: VecDeque::new() });
        }

        // Move to the center of mass frame, so the system as a whole stays put.
        let total_m: f64 = bodies.iter().map(|body| body.m).sum();
        let center: DVec3 = bodies.iter().map(|body| body.pos * body.m).sum::<DVec3>() / total_m;
        let drift: DVec3 = bodies.iter().map(|body| body.v * body.m).sum::<DVec3>() / total_m;
        for body in &mut bodies {
            body.pos -= center;
            body.v -= drift;
        }

        Self::from_bodies(bodies, seed)
    }

    fn from_bodies(bodies: Vec<Body>, seed: u64) -> Self {
        let mut sim = Self {
            bodies,
            h: 0.0,
            touching: Vec::new(),
            merged: 0,
            swallowed: 0,
            ejected: 0,
            energy0: 0.0,
            seed,
            show_trails: true,
            speed: START_SPEED,
            t: 0.0,
        };
        sim.update_forces();
        sim.merge_touching();
        sim.energy0 = sim.energy();
        sim
    }

    /// Evaluates the forces at the current state, setting the accelerations, jerks and next step.
    fn update_forces(&mut self) {
        let pos: Vec<DVec3> = self.bodies.iter().map(|body| body.pos).collect();
        let v: Vec<DVec3> = self.bodies.iter().map(|body| body.v).collect();
        let forces = forces(&pos, &v, &self.bodies);
        self.apply(forces);
    }

    fn apply(&mut self, forces: Forces) {
        for (body, (a, jerk)) in self.bodies.iter_mut().zip(forces.a.into_iter().zip(forces.jerk)) {
            body.a = a;
            body.jerk = jerk;
        }
        self.h = (ETA * forces.tau).max(H_MIN);
        self.touching = forces.touching;
    }

    /// One fourth-order Hermite step of size `h`: predict positions and velocities from the
    /// acceleration and jerk (a Taylor series), evaluate the forces there, and correct with the
    /// new acceleration and jerk. The forces at the predicted state are kept for the next step.
    fn hermite(&mut self, h: f64) {
        let pos: Vec<DVec3> = self.bodies.iter().map(|body| body.pos + body.v * h + body.a * (h * h / 2.0) + body.jerk * (h * h * h / 6.0)).collect();
        let v: Vec<DVec3> = self.bodies.iter().map(|body| body.v + body.a * h + body.jerk * (h * h / 2.0)).collect();
        let forces = forces(&pos, &v, &self.bodies);
        for (k, body) in self.bodies.iter_mut().enumerate() {
            let (a1, jerk1) = (forces.a[k], forces.jerk[k]);
            let v1 = body.v + (body.a + a1) * (h / 2.0) + (body.jerk - jerk1) * (h * h / 12.0);
            body.pos += (body.v + v1) * (h / 2.0) + (body.a - a1) * (h * h / 12.0);
            body.v = v1;
        }
        self.apply(forces);
        self.t += h;
    }

    /// Merges every pair found touching. The merged body keeps the lower index (so the star stays
    /// first) and has the total mass, the center-of-mass position and the total momentum. The
    /// energy lost in the collision is taken out of `energy0`.
    fn merge_touching(&mut self) {
        if self.touching.is_empty() {
            return;
        }
        let before = self.energy();
        let touching = std::mem::take(&mut self.touching);
        let mut gone = vec![false; self.bodies.len()];
        for (i, j) in touching {
            // A body that already merged this step: it overlaps the new one too, nearly always.
            if gone[i] || gone[j] {
                continue;
            }
            let (low, high) = self.bodies.split_at_mut(j);
            let (survivor, other) = (&mut low[i], &high[0]);
            let m = survivor.m + other.m;
            survivor.pos = (survivor.pos * survivor.m + other.pos * other.m) / m;
            survivor.v = (survivor.v * survivor.m + other.v * other.m) / m;
            if other.m > survivor.m && i != 0 {
                survivor.trail = other.trail.clone();
            }
            survivor.m = m;
            if i == 0 {
                self.swallowed += 1;
            } else {
                survivor.radius = planet_radius(m);
                self.merged += 1;
            }
            gone[j] = true;
        }
        let mut index = 0;
        self.bodies.retain(|_| {
            index += 1;
            !gone[index - 1]
        });
        self.update_forces();
        self.energy0 += self.energy() - before;
        // A merger can leave a new pair touching; they merge on the next call.
    }

    /// Removes planets that are far away and unbound: moving faster than the escape speed from the
    /// rest of the system's mass.
    fn remove_ejected(&mut self) {
        let total_m: f64 = self.bodies.iter().map(|body| body.m).sum();
        let center: DVec3 = self.bodies.iter().map(|body| body.pos * body.m).sum::<DVec3>() / total_m;
        let drift: DVec3 = self.bodies.iter().map(|body| body.v * body.m).sum::<DVec3>() / total_m;
        let escaping = |body: &Body| {
            let r = (body.pos - center).length();
            r > EJECT_DISTANCE && (body.v - drift).length_squared() > 2.0 * G * (total_m - body.m) / r
        };
        if !self.bodies[1..].iter().any(escaping) {
            return;
        }
        let before = self.energy();
        let count = self.bodies.len();
        let mut first = true;
        self.bodies.retain(|body| std::mem::take(&mut first) || !escaping(body));
        self.ejected += count - self.bodies.len();
        self.update_forces();
        self.energy0 += self.energy() - before;
    }

    /// Kinetic plus potential energy of all bodies.
    fn energy(&self) -> f64 {
        let kinetic: f64 = self.bodies.iter().map(|body| 0.5 * body.m * body.v.length_squared()).sum();
        let mut potential = 0.0;
        for (i, body) in self.bodies.iter().enumerate() {
            for other in &self.bodies[i + 1..] {
                potential -= G * body.m * other.m / (other.pos - body.pos).length();
            }
        }
        kinetic + potential
    }

    #[cfg(test)]
    fn momentum(&self) -> DVec3 {
        self.bodies.iter().map(|body| body.v * body.m).sum()
    }

    fn update_trails(&mut self) {
        let star = self.bodies[0].pos;
        for body in &mut self.bodies[1..] {
            let rel = (body.pos - star).truncate();
            let far_enough = match body.trail.back() {
                Some(last) => last.angle_between(rel).abs() >= TRAIL_ANGLE || (rel.length() / last.length() - 1.0).abs() >= TRAIL_STRETCH,
                None => true,
            };
            if far_enough {
                body.trail.push_back(rel);
                if body.trail.len() > TRAIL_LEN {
                    body.trail.pop_front();
                }
            }
        }
    }
}

/// Screen position of a point at `rel` (AU) from the star: same direction, distance square-rooted,
/// so that planets at 1 AU and at 50 AU both fit.
fn to_display(rel: DVec2) -> Vec2 {
    (rel.normalize_or_zero() * rel.length().sqrt()).as_vec2()
}

fn color(kind: Kind) -> Color {
    match kind {
        Kind::Rocky => BEIGE,
        Kind::Neptunian => SKYBLUE,
        Kind::Jovian => ORANGE,
    }
}

impl Simulation for CrowdedSystem {
    /// Hermite steps of the size the system calls for, cut short to end exactly after `dt`.
    fn step(&mut self, dt: f64) {
        let end = self.t + dt;
        while self.t < end {
            let h = self.h.min(end - self.t);
            self.hermite(h);
            self.merge_touching();
        }
        self.t = end;
        self.remove_ejected();
        self.update_trails();
    }

    fn is_over(&self) -> bool {
        false
    }

    fn dt(&self) -> f64 {
        1.0 / 240.0
    }

    fn time_scale(&self) -> f64 {
        self.speed
    }

    fn world_bounds(&self) -> Rect {
        // Up to 50 AU from the star (sqrt(50) = 7.1 on screen).
        Rect::new(-7.1, -7.1, 14.2, 14.2)
    }

    fn handle_input(&mut self) {
        if is_key_pressed(KeyCode::Up) {
            self.speed = (self.speed * 2.0).min(MAX_SPEED);
        }
        if is_key_pressed(KeyCode::Down) {
            self.speed = (self.speed / 2.0).max(MIN_SPEED);
        }
        if is_key_pressed(KeyCode::T) {
            self.show_trails = !self.show_trails;
        }
        if is_key_pressed(KeyCode::N) {
            let (speed, show_trails) = (self.speed, self.show_trails);
            *self = Self::with_seed(self.seed + 1);
            self.speed = speed;
            self.show_trails = show_trails;
        }
    }

    fn draw(&self) {
        let bounds = self.world_bounds();
        let pixel = (bounds.w / screen_width()).max(bounds.h / screen_height());
        // Everything is drawn relative to the star, so the star itself stays in the middle.
        draw_circle(0.0, 0.0, STAR_PIXELS * pixel, YELLOW);
        let star = self.bodies[0].pos;
        for body in &self.bodies[1..] {
            let c = color(kind(body.m));
            if self.show_trails {
                // Fade from transparent to the planet's color.
                let n = body.trail.len();
                for (i, (p0, p1)) in body.trail.iter().zip(body.trail.iter().skip(1)).enumerate() {
                    let alpha = 0.5 * (i as f32 + 1.0) / n as f32;
                    let (p0, p1) = (to_display(*p0), to_display(*p1));
                    draw_line(p0.x, p0.y, p1.x, p1.y, pixel, Color::new(c.r, c.g, c.b, alpha));
                }
            }
            let p = to_display((body.pos - star).truncate());
            // Dot size grows with the planet's real radius: 1 pixel at Mars size, ~5 for Jupiter.
            let size = (2.0 + 1.2 * (body.radius / EARTH_RADIUS).ln() as f32).max(1.0);
            draw_circle(p.x, p.y, size * pixel, c);
        }
    }

    fn hud(&self) -> Vec<String> {
        let count = |k: Kind| self.bodies[1..].iter().filter(|body| kind(body.m) == k).count();
        vec![
            format!("t = {:.1} yr   speed = {} yr/s (UP/DOWN)", self.t, self.speed),
            format!(
                "{} planets: {} rocky, {} Neptunes, {} giants",
                self.bodies.len() - 1,
                count(Kind::Rocky),
                count(Kind::Neptunian),
                count(Kind::Jovian)
            ),
            format!("collisions = {}   fell into the star = {}   ejected = {}", self.merged, self.swallowed, self.ejected),
            format!("energy error = {:.1e}   step = {:.1e} yr", ((self.energy() - self.energy0) / self.energy0).abs(), self.h),
            format!("trails (T)   new system (N, seed {})", self.seed),
        ]
    }

    fn describe(&self) -> String {
        format!(
            "A Sun-like star with {PLANETS} planets packed around it, all attracting each other (Newtonian N-body,\n\
             3D, drawn from above). Units: AU, years, solar masses (G = 4 pi^2).\n\
             Planets start on nearly circular, nearly coplanar orbits (eccentricities ~{E_SPREAD}, inclinations\n\
             ~{I_SPREAD} rad) from {A_MIN} to {A_MAX} AU, with masses from 0.1 Earth to 3 Jupiter masses, drawn from a\n\
             random seed. That is far too crowded to be stable: mutual pulls pump up eccentricities, orbits\n\
             cross, and the system rearranges itself through collisions, ejections and planets falling\n\
             into the star, the way young planetary systems are thought to settle into a few survivors.\n\
             Integrator: fourth-order Hermite (Makino & Aarseth 1992), the standard for collisional N-body,\n\
             with a shared step that shrinks during close encounters (accuracy parameter eta = {ETA}).\n\
             Bodies whose real radii touch merge (perfectly inelastic: mass and momentum conserved), using a\n\
             mass-radius relation; the star swallows planets that hit it; planets beyond {EJECT_DISTANCE} AU count\n\
             as ejected. Kinds by mass: rocky below 2 Earth masses, Neptune-like below ~132 Earth masses,\n\
             giants above. The energy error accounts for the energy removed by mergers and ejections.\n\
             Not modelled: tides, gas, relativity, fragmentation in collisions.\n\
             Keys: UP/DOWN double or halve the speed (years per second), T toggles trails, N starts a new\n\
             system with the next seed. It never ends."
        )
    }

    fn state(&self) -> Vec<String> {
        let star = &self.bodies[0];
        let mut planets: Vec<&Body> = self.bodies[1..].iter().collect();
        planets.sort_by(|a, b| b.m.total_cmp(&a.m));
        let mut lines = vec![
            format!("time = {:.2} yr, seed = {}", self.t, self.seed),
            format!("planets left = {}", planets.len()),
            format!("star mass = {:.4} Msun", star.m),
        ];
        for (i, planet) in planets.iter().take(5).enumerate() {
            lines.push(format!(
                "heaviest #{}: {:.1} Earth masses at {:.2} AU from the star",
                i + 1,
                planet.m / EARTH_MASS,
                (planet.pos - star.pos).length()
            ));
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(m: f64, radius: f64, pos: DVec3, v: DVec3) -> Body {
        Body { pos, v, a: DVec3::ZERO, jerk: DVec3::ZERO, m, radius, trail: VecDeque::new() }
    }

    fn close(value: f64, expected: f64, tolerance: f64, what: &str) {
        assert!((value - expected).abs() <= tolerance, "{what}: {value}, expected {expected}");
    }

    #[test]
    fn mass_radius_relation() {
        close(planet_radius(EARTH_MASS) / EARTH_RADIUS, 1.008, 1e-12, "Earth");
        // Neptune (17.15 Earth masses) and Jupiter come out at 4.3 and 13.8 Earth radii, against
        // their real 3.88 and 11.2: the fit averages over exoplanets, many of them inflated by
        // their star's heat.
        close(planet_radius(17.15 * EARTH_MASS) / EARTH_RADIUS, 4.3, 0.1, "Neptune");
        close(planet_radius(JUPITER_MASS) / EARTH_RADIUS, 13.8, 0.1, "Jupiter");
        // Continuous across the regimes.
        for limit in [ROCKY_LIMIT, NEPTUNIAN_LIMIT] {
            close(planet_radius(limit * (1.0 - 1e-9)) / planet_radius(limit * (1.0 + 1e-9)), 1.0, 1e-8, "continuity");
        }
    }

    #[test]
    fn orbital_elements() {
        // At periapsis of an e = 0.5 orbit: r = a (1 - e), v = sqrt(mu (1 + e) / (a (1 - e))).
        let (pos, v) = from_elements(G, 2.0, 0.5, 0.3, 1.0, 2.0, 0.0);
        close(pos.length(), 1.0, 1e-12, "periapsis distance");
        close(v.length(), (G * 1.5).sqrt(), 1e-12, "periapsis speed");
        // Inclined by 0.3 rad: the angular momentum is 0.3 rad from the z axis.
        close(pos.cross(v).angle_between(DVec3::Z), 0.3, 1e-12, "inclination");
    }

    #[test]
    fn eccentric_orbit_closes() {
        // A planet on an e = 0.7 orbit around the star returns to where it started after
        // whole periods (of the two-body problem, with the planet's mass in mu).
        let m = JUPITER_MASS;
        let (pos, v) = from_elements(G * (1.0 + m), 1.0, 0.7, 0.0, 0.0, 0.0, 0.0);
        let star = body(1.0, SUN_RADIUS, -pos * m / (1.0 + m), -v * m / (1.0 + m));
        let planet = body(m, planet_radius(m), pos / (1.0 + m), v / (1.0 + m));
        let mut sim = CrowdedSystem::from_bodies(vec![star, planet], 0);
        let start = sim.bodies[1].pos - sim.bodies[0].pos;
        let period = (1.0 / (1.0 + m)).sqrt(); // years
        for _ in 0..10 {
            sim.step(period);
        }
        let end = sim.bodies[1].pos - sim.bodies[0].pos;
        assert!((end - start).length() < 1e-4, "moved {} AU", (end - start).length());
        close((sim.energy() - sim.energy0) / sim.energy0, 0.0, 1e-6, "energy");
    }

    #[test]
    fn collision_conserves_mass_and_momentum() {
        // Two planets heading straight for each other next to the star.
        let earth = |x: f64, vx: f64| body(EARTH_MASS, EARTH_RADIUS, dvec3(1.0 + x, 0.0, 0.0), dvec3(vx, TAU, 0.0));
        let star = body(1.0, SUN_RADIUS, DVec3::ZERO, DVec3::ZERO);
        let mut sim = CrowdedSystem::from_bodies(vec![star, earth(-1e-3, 1.0), earth(1e-3, -2.0)], 0);
        let (momentum, mass) = (sim.momentum(), sim.bodies.iter().map(|body| body.m).sum::<f64>());
        sim.step(0.01);
        assert_eq!(sim.bodies.len(), 2);
        assert_eq!(sim.merged, 1);
        close(sim.bodies[1].m, 2.0 * EARTH_MASS, 1e-18, "merged mass");
        close(sim.bodies.iter().map(|body| body.m).sum::<f64>(), mass, 1e-15, "total mass");
        assert!((sim.momentum() - momentum).length() < 1e-14, "momentum changed");
        close((sim.energy() - sim.energy0) / sim.energy0, 0.0, 1e-8, "energy");
    }

    #[test]
    fn star_swallows_a_falling_planet() {
        let star = body(1.0, SUN_RADIUS, DVec3::ZERO, DVec3::ZERO);
        let planet = body(EARTH_MASS, EARTH_RADIUS, dvec3(0.1, 0.0, 0.0), DVec3::ZERO);
        let mut sim = CrowdedSystem::from_bodies(vec![star, planet], 0);
        sim.step(0.1); // free fall from 0.1 AU takes 0.011 yr
        assert_eq!((sim.bodies.len(), sim.swallowed), (1, 1));
        close(sim.bodies[0].m, 1.0 + EARTH_MASS, 1e-15, "star mass");
    }

    #[test]
    fn full_system_conserves_energy_and_momentum() {
        let mut sim = CrowdedSystem::new();
        let momentum = sim.momentum();
        for _ in 0..(20.0 / sim.dt()) as usize {
            sim.step(sim.dt());
        }
        let error = ((sim.energy() - sim.energy0) / sim.energy0).abs();
        assert!(error < 1e-6, "energy error {error} after {} collisions", sim.merged);
        // Collisions conserve momentum; ejections (which don't happen this early) would not.
        assert_eq!(sim.ejected, 0);
        assert!((sim.momentum() - momentum).length() < 1e-12, "momentum {}", sim.momentum());
    }
}
