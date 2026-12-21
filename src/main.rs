mod chat;
mod simulation;
mod simulations;

use macroquad::prelude::*;
use chat::prompt::{Snapshot, SystemInfo};
use chat::config::Backend;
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
    // Optional `--model <id>` and `--provider api|claude-code` for the agent chat; the flags win
    // over PHYFUN_CHAT_MODEL and PHYFUN_CHAT_PROVIDER.
    let mut model = None;
    let mut provider = None;
    let mut record = None;
    let mut rest = args[1..].iter();
    while let Some(arg) = rest.next() {
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) => (name, Some(value.to_string())),
            None => (arg.as_str(), None),
        };
        let mut value = || inline.clone().or_else(|| rest.next().cloned());
        match name {
            "--model" => match value() {
                Some(id) => model = Some(id),
                None => usage("--model needs a model id"),
            },
            "--provider" => match value().as_deref().and_then(Backend::parse) {
                Some(backend) => provider = Some(backend),
                None => usage("--provider needs api or claude-code"),
            },
            "--record" => match value() {
                Some(dir) => record = Some(dir),
                None => usage("--record needs a directory for the frames"),
            },
            other => usage(&format!("unknown argument '{other}'")),
        }
    }

    let title = format!("phyfun - {}", entry.name);
    let conf = Conf {
        window_title: title.clone(),
        // A big window, so the text in the corners takes a small share of it. It fits a 14"
        // laptop screen (1512 x 982 points) with room for the menu bar and the title bar.
        window_width: 1400,
        window_height: 860,
        ..Default::default()
    };
    macroquad::Window::from_config(conf, run(number, entry, title, model, provider, record));
}

fn usage(error: &str) -> ! {
    eprintln!("error: {error}\n");
    eprintln!("usage: cargo run -- <simulation name or number> [--model <id>] [--provider api|claude-code] [--record <dir>]\n");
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

/// What the chat's system prompt says about simulation `number`.
fn system_info(number: usize, entry: &simulations::Entry, sim: &dyn Simulation) -> SystemInfo {
    SystemInfo {
        number,
        name: entry.name.to_string(),
        readme_line: simulations::readme_line(entry.name).unwrap_or("").to_string(),
        describe: sim.describe(),
        source: simulations::source_without_tests(entry.source).to_string(),
        catalogue: simulations::catalogue(),
    }
}

/// A simulation starts paused, at time 0.
fn fresh_state() -> RunState {
    RunState { paused: true, finished: false, lag: 0.0, wall_s: 0.0, running_s: 0.0 }
}

/// `--record`: frames per second of the saved animation, and how many seconds to save.
const RECORD_FPS: f32 = 30.0;

async fn run(
    number: usize,
    entry: &'static simulations::Entry,
    title: String,
    model: Option<String>,
    provider: Option<Backend>,
    record: Option<String>,
) {
    let mut title = title;
    let mut create = entry.create;
    let mut sim = create();
    let mut state = fresh_state();
    // Recording: the simulation's demo, running from the start, one PNG per frame. Every frame
    // advances by exactly 1 / RECORD_FPS, however long saving it takes, so the animation
    // plays at the right speed; the window shows it at that speed too.
    let mut recorded = 0;
    let mut record_seconds = 0.0;
    let mut last_saved = std::time::Instant::now();
    if let Some(dir) = &record {
        std::fs::create_dir_all(dir).expect("can't create the --record directory");
        record_seconds = sim.demo();
        state.paused = false;
    }
    let frame_time = || if record.is_some() { 1.0 / RECORD_FPS } else { get_frame_time() };

    let info = system_info(number, entry, sim.as_ref());
    let mut chat = Chat::new(chat::config::Config::from_process(model, provider), info);
    let mut chat_ui = chat::ui::UiState::default();
    let mut last_hud: Vec<String> = Vec::new(); // what the HUD showed, for the chat's snapshot

    // FPS shown on screen: frames counted over a window and refreshed when it ends.
    // The first window is short so a value shows up almost immediately.
    let mut fps = 0;
    let mut fps_frames = 0;
    let mut fps_elapsed = 0.0;
    let mut fps_window = 0.1; // s

    loop {
        state.wall_s += frame_time() as f64;
        if !state.paused {
            state.running_s += frame_time() as f64;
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
        // The chat asked for another simulation (/sim, or Claude on the user's request).
        if let Some((number, entry)) = chat.take_switch() {
            create = entry.create;
            sim = create();
            state = fresh_state();
            title = format!("phyfun - {}", entry.name);
            last_hud.clear();
            chat.switched(system_info(number, entry, sim.as_ref()));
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
            state.lag += frame_time().min(0.1) as f64 * sim.time_scale();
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
        if record.is_some() {
            // The animation shows only the simulation.
        } else if state.finished {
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
        if record.is_none() {
            let fps = format!("{fps} FPS");
            let size = measure_text(&fps, None, 24, 1.0);
            let fps_right = panel_left.unwrap_or_else(screen_width);
            draw_text(&fps, fps_right - size.width - 20.0, bottom, 24.0, GRAY);
        }

        if chat.open {
            chat::ui::draw(&mut chat, &mut chat_ui, get_time());
        }
        if let Some(dir) = &record {
            get_screen_data().export_png(&format!("{dir}/frame{recorded:04}.png"));
            recorded += 1;
            let period = std::time::Duration::from_secs_f32(1.0 / RECORD_FPS);
            std::thread::sleep(period.saturating_sub(last_saved.elapsed()));
            last_saved = std::time::Instant::now();
            if recorded as f32 >= RECORD_FPS * record_seconds {
                return;
            }
        }
        next_frame().await;
    }
}
