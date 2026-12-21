mod chat;
mod simulation;
mod simulations;

use macroquad::prelude::*;
use chat::prompt::{Snapshot, SystemInfo};
use chat::{Chat, Ctx, PauseAction};
use simulation::Simulation;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(query) = args.first() else {
        usage("missing simulation");
    };
    let Some((number, entry)) = simulations::find(query) else {
        usage(&format!("unknown simulation '{query}'"));
    };
    // Optional `--model <id>` for the agent chat; the flag wins over PHYFUN_CHAT_MODEL.
    let mut model = None;
    let mut rest = args[1..].iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--model" => match rest.next() {
                Some(id) => model = Some(id.clone()),
                None => usage("--model needs a model id"),
            },
            other => match other.strip_prefix("--model=") {
                Some(id) => model = Some(id.to_string()),
                None => usage(&format!("unknown argument '{other}'")),
            },
        }
    }

    let title = format!("phyfun - {}", entry.name);
    let conf = Conf {
        window_title: title.clone(),
        window_width: 900,
        window_height: 600,
        ..Default::default()
    };
    macroquad::Window::from_config(conf, run(number, entry, title, model));
}

fn usage(error: &str) -> ! {
    eprintln!("error: {error}\n");
    eprintln!("usage: cargo run -- <simulation name or number> [--model <id>]\n");
    eprintln!("simulations:\n{}", simulations::list());
    std::process::exit(1);
}

/// A camera showing `bounds` (y up), grown on one axis to match the window's aspect ratio.
fn camera_for(bounds: Rect) -> Camera2D {
    let aspect = screen_width() / screen_height();
    let (mut w, mut h) = (bounds.w, bounds.h);
    if w / h < aspect {
        w = h * aspect;
    } else {
        h = w / aspect;
    }
    Camera2D {
        target: vec2(bounds.x + bounds.w / 2.0, bounds.y + bounds.h / 2.0),
        zoom: vec2(2.0 / w, -2.0 / h), // negative y so that world y points up on screen
        ..Default::default()
    }
}

/// Run state shared by the SPACE key and the click, so they can't drift apart.
struct RunState {
    paused: bool,
    finished: bool, // simulation is over; its final state stays on screen
    lag: f64,       // real time not yet simulated
    // Real seconds since start or restart, and how many of them unpaused, for the agent chat.
    wall_s: f64,
    running_s: f64,
}

impl RunState {
    /// Pauses or resumes; when finished, restarts from a fresh paused simulation instead.
    fn toggle(&mut self, sim: &mut Box<dyn Simulation>, create: fn() -> Box<dyn Simulation>) {
        if self.finished {
            *sim = create();
            self.finished = false;
            self.lag = 0.0;
            self.wall_s = 0.0;
            self.running_s = 0.0;
        } else {
            self.paused = !self.paused;
        }
    }
}

async fn run(number: usize, entry: &'static simulations::Entry, title: String, model: Option<String>) {
    let create = entry.create;
    // Full screen, so the text in the corners takes a small share of it.
    set_fullscreen(true);
    let mut sim = create();
    let mut state = RunState { paused: true, finished: false, lag: 0.0, wall_s: 0.0, running_s: 0.0 }; // start paused

    let info = SystemInfo {
        number,
        name: entry.name.to_string(),
        readme_line: simulations::readme_line(entry.name).unwrap_or("").to_string(),
        describe: sim.describe(),
        source: simulations::source_without_tests(entry.source).to_string(),
    };
    let mut chat = Chat::new(chat::config::Config::from_process(model), info);
    let mut chat_ui = chat::ui::UiState::default();
    let mut last_hud: Vec<String> = Vec::new(); // what the HUD showed, for the chat's snapshot

    // FPS shown on screen: frames counted over a window and refreshed when it ends.
    // The first window is short so a value shows up almost immediately.
    let mut fps = 0;
    let mut fps_frames = 0;
    let mut fps_elapsed = 0.0;
    let mut fps_window = 0.1; // s

    loop {
        state.wall_s += get_frame_time() as f64;
        if !state.paused {
            state.running_s += get_frame_time() as f64;
        }

        // The chat reads the keyboard first. While its panel is open it keeps every key, so
        // typing can't pause, quit or steer the simulation; clicks still pause and resume.
        let input = chat::ui::read_input(&mut chat_ui, chat.open);
        let status = chat.run_status(state.paused, state.finished);
        let result = {
            let snapshot = |question: &str| {
                chat::prompt::format_snapshot(
                    &Snapshot {
                        status,
                        time_scale: sim.time_scale(),
                        dt: sim.dt(),
                        wall_s: state.wall_s,
                        running_s: state.running_s,
                        hud: last_hud.clone(),
                        extra: sim.state(),
                    },
                    question,
                )
            };
            chat.frame(&input.frame, &Ctx { snapshot: &snapshot }, !state.paused)
        };
        match result.pause {
            Some(PauseAction::Pause) => state.paused = true,
            Some(PauseAction::Resume) => state.paused = false,
            None => {}
        }
        if !result.captured {
            if is_key_pressed(KeyCode::Q) {
                return;
            }
            if is_key_pressed(KeyCode::Space) {
                state.toggle(&mut sim, create);
                chat.manual_toggle();
            }
            sim.handle_input();
        }
        // A left click on the simulation does the same as SPACE, with the panel open or not.
        // No simulation reads the mouse; one that wants it would need a `uses_mouse()` trait method.
        if input.world_click {
            state.toggle(&mut sim, create);
            chat.manual_toggle();
        }
        chat::ui::flush_clipboard(&mut chat);

        if !state.paused {
            // Clamp so a long stall (e.g. dragging the window) doesn't cause a burst of steps.
            state.lag += get_frame_time().min(0.1) as f64 * sim.time_scale();
            let dt = sim.dt();
            while state.lag >= dt {
                sim.step(dt);
                state.lag -= dt;
                if sim.is_over() {
                    state.finished = true;
                    state.paused = true;
                    break;
                }
            }
        }

        clear_background(BLACK);
        set_camera(&camera_for(sim.world_bounds()));
        sim.draw();
        set_default_camera();

        // The panel covers the right edge, so HUD captions stop where it starts.
        let panel_left = chat.open.then(chat::ui::panel_left);
        simulations::text::set_hud_right(panel_left);
        draw_text(&title, 20.0, 30.0, 28.0, GRAY);
        last_hud = sim.hud();
        for (i, line) in last_hud.iter().enumerate() {
            draw_text(line, 20.0, 60.0 + 30.0 * i as f32, 28.0, WHITE);
        }
        // Bottom-left status, bottom-right FPS: both follow the window size.
        let bottom = screen_height() - 20.0;
        if state.finished {
            draw_text("FINISHED - press SPACE or click to restart", 20.0, bottom, 28.0, YELLOW);
        } else if state.paused {
            draw_text("PAUSED - press SPACE or click", 20.0, bottom, 28.0, YELLOW);
        }
        fps_frames += 1;
        fps_elapsed += get_frame_time();
        if fps_elapsed >= fps_window {
            fps = (fps_frames as f32 / fps_elapsed).round() as u32;
            fps_frames = 0;
            fps_elapsed = 0.0;
            fps_window = 1.0; // then once per second
        }
        let fps = format!("{fps} FPS");
        let size = measure_text(&fps, None, 24, 1.0);
        let fps_right = panel_left.unwrap_or_else(screen_width);
        draw_text(&fps, fps_right - size.width - 20.0, bottom, 24.0, GRAY);

        if chat.open {
            chat::ui::draw(&mut chat, &mut chat_ui, get_time());
        }
        next_frame().await;
    }
}
