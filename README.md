## Phyfun

Physics simulations, written for fun in Rust with [macroquad](https://github.com/not-fl3/macroquad).

![Flying down a lattice of cubes while speeding up from 0.3c to 0.99c: aberration pulls everything forward, straight edges bend and the light ahead turns blue](docs/relativistic-flight.gif)

*`relativistic-flight`: what you would really see flying through a lattice of cubes from 0.3c to 0.99c.*

![The twin paradox on a spacetime diagram: one twin flies to a star 3 light-years away at 0.6c and back, both send yearly light pulses, and the traveller comes home 8 years old while the twin at home is 10](docs/twin-paradox.gif)

*`twin-paradox`: a trip to a star 3 light-years away at 0.6c. Each twin sends a light pulse every year of their own life; at the reunion the traveller has aged 8 years and the twin at home 10.*

### Simulations

| # | Name | What it shows |
|---|------|---------------|
| 1 | `slope` | A block sliding down a frictionless slope. |
| 2 | `planets` | The Sun, the eight planets, Pluto and the Moon as a Newtonian N-body system, with Earth's precessing axis and the Moon's tides. |
| 3 | `double-pendulum` | Eight double pendulums released a millionth of a radian apart, fanning out through deterministic chaos. |
| 4 | `blackhole` | Particles and light on exact geodesics around a Schwarzschild black hole: orbit precession, the ISCO and the shadow. |
| 5 | `ising` | The 2D Ising ferromagnet with Metropolis updates, compared against Onsager's exact solution. |
| 6 | `chain-reaction` | A Monte Carlo neutron chain reaction in a bare sphere of uranium-235. |
| 7 | `top` | Rigid bodies turning about a fixed point: a tumbling paperback and spinning tops, in 3D. |
| 8 | `galaxies` | Two disk galaxies swinging past each other and pulling out tidal bridges and tails. |
| 9 | `argon` | Molecular dynamics of a 2D argon monolayer with a heat bath, melting from a crystal into a liquid. |
| 10 | `wavepacket` | An electron's wave function, solved with the Schrödinger equation, going through a double slit and other scenes, with electrons detected one at a time if you like. |
| 11 | `light` | A laser beam meeting glass, solved from Maxwell's equations on a grid (FDTD). |
| 12 | `vortex-street` | Water flowing past a rod at Reynolds number 100, shedding a von Kármán vortex street (lattice Boltzmann). |
| 13 | `navier-stokes` | The Navier-Stokes equations solved directly: a lid-driven cavity against a benchmark, a Kelvin-Helmholtz shear layer and convection in water heated from below. |
| 14 | `water` | Water with a free surface in a tank (FLIP): a dam break, sloshing against linear theory, and a drop into a pool. |
| 15 | `crowded-system` | A hundred planets packed around a star, far from stable: they scatter each other, collide and merge, fall into the star and get ejected (Hermite N-body). |
| 16 | `curl` | Curl made visible with a paddle wheel in a flowing fluid: a pure spin, where F is across its curl, and a corkscrew, where it isn't. |
| 17 | `rubber-band` | Moving a rubber band off a hitch round a sourdough jug's handle onto the mark without cutting it, checked to never pass through the jug, the handle or itself. |
| 18 | `coupled-carts` | Two carts of different masses between two walls, joined by three springs of different stiffness, and the two normal modes their motion is made of. |
| 19 | `coupled-pendulums` | Three identical pendulums in a row, their bobs joined by two springs, swinging at any angle, and the three normal modes of their small swings. |
| 20 | `relativistic-flight` | Flying through stars and a lattice of cubes near the speed of light: the sky crowds ahead, turns blue and bright, and nearby cubes look rotated rather than squashed. |
| 21 | `twin-paradox` | One twin flies to a star and back: a spacetime diagram, both clocks and the yearly light signals they send each other, showing why the traveller ends up younger. |
| 22 | `muons` | Cosmic-ray muons born 15 km up: without time dilation almost none would reach the ground before decaying, yet most do (Monte Carlo). |
| 23 | `simultaneity` | Lightning on a train, a pole in a barn and light clocks: the same events seen from two frames, with a spacetime diagram whose axes tilt with speed. |
| 24 | `relativistic-rocket` | A ship accelerating at 1 g to the stars, the galactic centre and Andromeda: years on board against years on Earth. |
| 25 | `gps-clocks` | Atomic clocks on the ground and on a GPS satellite: weaker gravity speeds the satellite's up, its speed slows it down, and uncorrected the position fix drifts ~10 km a day. |
| 26 | `gravity-clocks` | A ladder of clocks above Earth, a white dwarf, a neutron star and a black hole: the lower the clock, the slower it ticks and the redder its light arrives. |
| 27 | `infall` | A probe falling into a black hole: by its own clock it crosses the horizon in seconds, while to a distant observer it slows, reddens and fades without ever arriving. |
| 28 | `gravitational-waves` | Two black holes or neutron stars spiralling together as they radiate gravitational waves: the rising chirp a detector records, and a ring of particles it squeezes. |

### Running

```
cargo run -- <simulation name or number> [--model <id>] [--provider api|claude-code] [--record <dir>]
```

Run without an argument to list the simulations. A simulation starts paused; press `SPACE` or click to pause and unpause.

`--record <dir>` runs the simulation's `demo()`, saves one PNG per frame at 30 frames per second into `<dir>` for as long as the demo asks (10 seconds by default), then quits. The flight GIF above was made with:

```
cargo run --release -- relativistic-flight --record /tmp/frames
ffmpeg -framerate 30 -i /tmp/frames/frame%04d.png -vf "scale=520:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=32:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" docs/relativistic-flight.gif
```

### Adding a simulation

1. Create `src/simulations/<name>.rs` with a struct implementing `Simulation` (see `src/simulation.rs`). Draw in world coordinates (`world_bounds`) and put text in `hud`; `dt`, `time_scale` and `handle_input` are optional.
2. Register it at the end of `SIMULATIONS` in `src/simulations/mod.rs`. Its number is its position in that list.
3. Add it to the table under **Simulations** above.
4. For the agent chat, override `describe()` (what the simulation shows, the model, the keys) and `state()` (live values the HUD doesn't show). See `slope.rs` for a short example. A test checks that every simulation has both, in plain ASCII.

### Agent chat

Tap `Ctrl` (`Control` on a Mac) to open a chat panel on the right and ask Claude what is going on in the simulation. Tap `Ctrl` again to close it. Answers stream in as they are written.

It reaches Claude in one of two ways:

- **Claude Code**, on your Claude subscription: install [Claude Code](https://claude.com/claude-code) and log in by running `claude` once. Each question runs `claude --print` with no tools, so it can only answer.
- **The Anthropic API**, billed per question: set `ANTHROPIC_API_KEY` to a key from https://platform.claude.com.

With a key set the API is used, otherwise Claude Code if it is installed. `--provider api|claude-code` (or `PHYFUN_CHAT_PROVIDER`) chooses explicitly.

```
cargo run -- double-pendulum --model claude-haiku-5-5
```

- Opening the panel pauses a running simulation and closing it resumes. Click the simulation (outside the panel) at any time to pause or resume it, even while typing.
- While the panel is open it keeps the keyboard: `Enter` sends, `Shift+Enter` adds a line, `Esc` stops a reply (or closes the panel), `Up`/`Down` recall earlier messages, `PageUp`/`PageDown` or the wheel scroll, `Ctrl/Cmd+V` pastes, `Ctrl/Cmd+C` copies the last reply, `Ctrl+L` clears.
- Ask which simulations there are, or to switch to one ("show me the twin paradox"), and Claude switches. `/sims` lists them and `/sim <name or number>` switches directly. The new simulation starts paused, and the conversation with Claude starts afresh.
- Commands: `/help`, `/sims`, `/sim <name or number>`, `/model [id]`, `/models`, `/clear`, `/context` (shows what the next question would send), `/autopause [on|off]`, `/source [on|off]`.
- Settings: `--model <id>` or `PHYFUN_CHAT_MODEL` (default `claude-opus-5-5`), `PHYFUN_CHAT_AUTOPAUSE=0` (don't pause when the panel opens), `PHYFUN_CHAT_SOURCE=0` (don't send the source), `PHYFUN_CHAT_DEBUG=1` (print token counts to stderr).
- What is sent to Anthropic with each question: a snapshot (running, paused or finished, the HUD text and the simulation's extra state), the simulation's description, its README row, the list of all simulations, and, unless `/source off`, its source code without the tests. The earlier questions and answers of the session go along too; nothing is saved to disk. The API key is read from `ANTHROPIC_API_KEY` only and never printed.
- Cost with an API key: a question typically costs a few cents on Opus and much less on Haiku (the system prompt is cached after the first question). Through Claude Code it counts against your subscription's usage limits instead.
- With the API, on Opus, Sonnet and Fable models, server-side refusal fallback is on: if Claude's safety classifiers decline a question, the API retries it on a fallback model and the panel says so.
- Only Claude is supported for now; the provider code in `src/chat/provider/` is a small seam for adding other providers.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option. The copy of macroquad in `vendor/macroquad` keeps its own licenses (also MIT or Apache-2.0).
