use macroquad::prelude::*;

use crate::simulation::Simulation;

const G: f32 = 9.81; // m/s^2
const ANGLE: f32 = 30.0 * std::f32::consts::PI / 180.0; // slope angle, rad
const SLOPE_LENGTH: f32 = 10.0; // m, along the surface
const BLOCK_SIZE: f32 = 0.6; // m, side of the square block

/// A block sliding down a frictionless slope, starting at rest.
pub struct Slope {
    /// Distance of the block's center from the top of the slope, along the surface.
    s: f32,
    /// Speed along the slope.
    v: f32,
    t: f32,
}

/// Where the block's center is when it reaches the bottom.
const END: f32 = SLOPE_LENGTH - BLOCK_SIZE / 2.0;

impl Slope {
    pub fn new() -> Self {
        Self { s: BLOCK_SIZE / 2.0, v: 0.0, t: 0.0 }
    }
}

impl Simulation for Slope {
    fn step(&mut self, dt: f64) {
        let dt = dt as f32;
        // Gravity's component along the slope; the normal force cancels the rest.
        let a = G * ANGLE.sin();
        // Semi-implicit Euler: update v first, then s with the new v.
        self.v += a * dt;
        self.s += self.v * dt;
        self.t += dt;
        self.s = self.s.min(END); // don't poke through the bottom
    }

    fn is_over(&self) -> bool {
        self.s >= END
    }

    fn world_bounds(&self) -> Rect {
        Rect::new(-1.0, -1.0, 11.0, 7.5)
    }

    fn draw(&self) {
        // World y points up, so the slope descends to the right.
        let down = vec2(ANGLE.cos(), -ANGLE.sin()); // unit vector along the surface
        let up = vec2(ANGLE.sin(), ANGLE.cos()); // unit normal, pointing away from the slope

        let top = vec2(0.0, SLOPE_LENGTH * ANGLE.sin());
        let bottom = top + down * SLOPE_LENGTH;
        draw_triangle(top, bottom, vec2(top.x, bottom.y), DARKGRAY);

        // Block corners: bottom edge on the surface, centered at distance `s`.
        let on_surface = top + down * self.s;
        let half = down * (BLOCK_SIZE / 2.0);
        let height = up * BLOCK_SIZE;
        let (a, b) = (on_surface - half, on_surface + half);
        let (c, d) = (b + height, a + height);
        draw_triangle(a, b, c, ORANGE);
        draw_triangle(a, c, d, ORANGE);
    }

    fn hud(&self) -> Vec<String> {
        vec![format!("t = {:.2} s", self.t), format!("v = {:.2} m/s", self.v)]
    }

    fn describe(&self) -> String {
        format!(
            "A square block slides down a frictionless 30 degree slope, starting from rest at the top.\n\
             The slope is {SLOPE_LENGTH} m long and gravity is g = {G} m/s^2 (SI units, real time).\n\
             Only the component of gravity along the slope accelerates the block: a = g sin(theta),\n\
             about 4.9 m/s^2, constant. The normal force cancels the perpendicular component, so the\n\
             block neither lifts off nor sinks in. There is no friction and no air drag.\n\
             Integrator: semi-implicit Euler (v is updated first, then the position along the slope\n\
             with the new v), step 1/120 s. Exact results: v = a t and distance = a t^2 / 2.\n\
             The HUD shows t and v. The simulation ends when the block reaches the bottom.\n\
             The mass does not matter: a heavier block would slide exactly the same way.\n\
             Keys: only the common ones (SPACE or click to pause, Q to quit).\n\
             Worth watching: the speed grows linearly with time, while the distance grows with t^2,\n\
             so the block covers most of the slope in the last part of the slide."
        )
    }

    fn state(&self) -> Vec<String> {
        let a = G * ANGLE.sin();
        vec![
            format!("distance along slope = {:.2} m (of {END:.2} m)", self.s),
            format!("acceleration = {a:.2} m/s^2"),
            format!("kinetic energy per kg = {:.2} J/kg", 0.5 * self.v * self.v),
            format!("potential energy lost per kg = {:.2} J/kg", G * (self.s - BLOCK_SIZE / 2.0) * ANGLE.sin()),
        ]
    }
}
