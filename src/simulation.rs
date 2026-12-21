use macroquad::prelude::Rect;

/// A physics simulation that main.rs can run, pause and draw.
///
/// Time is in the simulation's own units (seconds, years, ...). Only `step`, `is_over`,
/// `world_bounds` and `draw` are required; the rest have sensible defaults.
pub trait Simulation {
    /// Advances the physics by `dt`. Only called while unpaused.
    fn step(&mut self, dt: f64);

    /// True once the simulation has finished. The final state stays on screen until the user restarts.
    fn is_over(&self) -> bool;

    /// The part of the world to show, in world units with y pointing up.
    /// It is scaled to fit the window, keeping the aspect ratio, so it can be resized freely.
    fn world_bounds(&self) -> Rect;

    /// Draws the current state in world coordinates. Called every frame, even while paused.
    /// Text goes in `hud` instead, since it can't be scaled with the world.
    fn draw(&self);

    /// Physics time step. Smaller means more accurate but slower.
    fn dt(&self) -> f64 {
        1.0 / 120.0
    }

    /// Simulated time per second of real time (1.0 is real time).
    fn time_scale(&self) -> f64 {
        1.0
    }

    /// Called every frame, even while paused, for simulation-specific keys.
    fn handle_input(&mut self) {}

    /// Lines of text (readouts, controls) drawn at the top-left of the screen.
    fn hud(&self) -> Vec<String> {
        Vec::new()
    }

    /// What this simulation shows, for the agent chat: the physics, model and approximations,
    /// units, scenes and keys. Plain ASCII text. The chat still works without it (it also gets
    /// the README line, the HUD and, optionally, the source code).
    fn describe(&self) -> String {
        String::new()
    }

    /// Live values the HUD doesn't show, as "name = value unit" lines, for the agent chat. Called
    /// once per question. Must not call macroquad drawing or text functions.
    fn state(&self) -> Vec<String> {
        Vec::new()
    }

    /// Sets up a lively state for `--record`, which makes the animations in the README, and
    /// returns how many seconds to record. By default the simulation runs as it starts, for 10 s.
    fn demo(&mut self) -> f32 {
        10.0
    }
}
