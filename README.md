## Phyfun

Physics simulations, written for fun in Rust with [macroquad](https://github.com/not-fl3/macroquad).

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
cargo run -- <simulation name or number>
```

Run without an argument to list the simulations. A simulation starts paused; press `SPACE` to pause and unpause.

### Adding a simulation

1. Create `src/simulations/<name>.rs` with a struct implementing `Simulation` (see `src/simulation.rs`). Draw in world coordinates (`world_bounds`) and put text in `hud`; `dt`, `time_scale` and `handle_input` are optional.
2. Register it at the end of `SIMULATIONS` in `src/simulations/mod.rs`. Its number is its position in that list.
3. Add it to the table under **Simulations** above.
