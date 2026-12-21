mod argon;
mod blackhole;
mod chain_reaction;
mod coupled_carts;
mod coupled_pendulums;
mod crowded_system;
mod curl;
mod double_pendulum;
mod galaxies;
mod gps_clocks;
mod gravitational_waves;
mod gravity_clocks;
mod infall;
mod ising;
mod light;
mod muons;
mod navier_stokes;
mod planets;
mod relativistic_flight;
mod relativistic_rocket;
mod rubber_band;
mod simultaneity;
mod slope;
pub(crate) mod text;
mod wave_packet;
mod top;
mod twin_paradox;
mod vortex_street;
mod water;

use crate::simulation::Simulation;

/// A registered simulation.
pub struct Entry {
    pub name: &'static str,
    pub create: fn() -> Box<dyn Simulation>,
    /// The simulation's source file, sent to the agent chat when `/source` is on.
    pub source: &'static str,
}

/// All simulations. A simulation's number is its position here, starting at 1,
/// so append new ones at the end to keep existing numbers stable.
pub const SIMULATIONS: &[Entry] = &[
    Entry { name: "slope", create: || Box::new(slope::Slope::new()) , source: include_str!("slope.rs") },
    Entry { name: "planets", create: || Box::new(planets::Planets::new()) , source: include_str!("planets.rs") },
    Entry { name: "double-pendulum", create: || Box::new(double_pendulum::DoublePendulum::new()) , source: include_str!("double_pendulum.rs") },
    Entry { name: "blackhole", create: || Box::new(blackhole::BlackHole::new()) , source: include_str!("blackhole.rs") },
    Entry { name: "ising", create: || Box::new(ising::Ising::new()) , source: include_str!("ising.rs") },
    Entry { name: "chain-reaction", create: || Box::new(chain_reaction::ChainReaction::new()) , source: include_str!("chain_reaction.rs") },
    Entry { name: "top", create: || Box::new(top::Top::new()) , source: include_str!("top.rs") },
    Entry { name: "galaxies", create: || Box::new(galaxies::Galaxies::new()) , source: include_str!("galaxies.rs") },
    Entry { name: "argon", create: || Box::new(argon::Argon::new()) , source: include_str!("argon.rs") },
    Entry { name: "wavepacket", create: || Box::new(wave_packet::WavePacket::new()) , source: include_str!("wave_packet.rs") },
    Entry { name: "light", create: || Box::new(light::Light::new()) , source: include_str!("light.rs") },
    Entry { name: "vortex-street", create: || Box::new(vortex_street::VortexStreet::new()) , source: include_str!("vortex_street.rs") },
    Entry { name: "navier-stokes", create: || Box::new(navier_stokes::NavierStokes::new()) , source: include_str!("navier_stokes.rs") },
    Entry { name: "water", create: || Box::new(water::Water::new()) , source: include_str!("water.rs") },
    Entry { name: "crowded-system", create: || Box::new(crowded_system::CrowdedSystem::new()) , source: include_str!("crowded_system.rs") },
    Entry { name: "curl", create: || Box::new(curl::Curl::new()) , source: include_str!("curl.rs") },
    Entry { name: "rubber-band", create: || Box::new(rubber_band::RubberBand::new()) , source: include_str!("rubber_band.rs") },
    Entry { name: "coupled-carts", create: || Box::new(coupled_carts::CoupledCarts::new()) , source: include_str!("coupled_carts.rs") },
    Entry { name: "coupled-pendulums", create: || Box::new(coupled_pendulums::CoupledPendulums::new()) , source: include_str!("coupled_pendulums.rs") },
    Entry { name: "relativistic-flight", create: || Box::new(relativistic_flight::RelativisticFlight::new()) , source: include_str!("relativistic_flight.rs") },
    Entry { name: "twin-paradox", create: || Box::new(twin_paradox::TwinParadox::new()) , source: include_str!("twin_paradox.rs") },
    Entry { name: "muons", create: || Box::new(muons::Muons::new()) , source: include_str!("muons.rs") },
    Entry { name: "simultaneity", create: || Box::new(simultaneity::Simultaneity::new()) , source: include_str!("simultaneity.rs") },
    Entry { name: "relativistic-rocket", create: || Box::new(relativistic_rocket::RelativisticRocket::new()) , source: include_str!("relativistic_rocket.rs") },
    Entry { name: "gps-clocks", create: || Box::new(gps_clocks::GpsClocks::new()) , source: include_str!("gps_clocks.rs") },
    Entry { name: "gravity-clocks", create: || Box::new(gravity_clocks::GravityClocks::new()) , source: include_str!("gravity_clocks.rs") },
    Entry { name: "infall", create: || Box::new(infall::Infall::new()) , source: include_str!("infall.rs") },
    Entry { name: "gravitational-waves", create: || Box::new(gravitational_waves::GravitationalWaves::new()) , source: include_str!("gravitational_waves.rs") },
];

/// Finds a simulation by name (case-insensitive) or by number.
/// Returns its number too.
pub fn find(query: &str) -> Option<(usize, &'static Entry)> {
    let index = match query.parse::<usize>() {
        Ok(number) => number.checked_sub(1)?,
        Err(_) => SIMULATIONS
            .iter()
            .position(|entry| entry.name.eq_ignore_ascii_case(query))?,
    };
    SIMULATIONS.get(index).map(|entry| (index + 1, entry))
}

/// One "number  name" line per simulation, for usage messages.
pub fn list() -> String {
    SIMULATIONS
        .iter()
        .enumerate()
        .map(|(i, entry)| format!("  {}  {}", i + 1, entry.name))
        .collect::<Vec<_>>()
        .join("\n")
}

/// One "number. name: what it shows" line per simulation, for the agent chat.
pub fn catalogue() -> String {
    SIMULATIONS
        .iter()
        .enumerate()
        .map(|(i, entry)| format!("{}. {}: {}", i + 1, entry.name, readme_line(entry.name).unwrap_or("")))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The "What it shows" cell of this simulation's row in README.md, for the agent chat.
pub fn readme_line(name: &str) -> Option<&'static str> {
    readme_line_in(include_str!("../../README.md"), name)
}

fn readme_line_in(readme: &'static str, name: &str) -> Option<&'static str> {
    let wanted = format!("`{name}`");
    readme.lines().find_map(|line| {
        // "| 1 | `slope` | A block ... |" splits into "", "1", "`slope`", "A block ...", "".
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        (cells.len() >= 4 && cells[2] == wanted).then(|| cells[3])
    })
}

/// The source without its unit tests: cuts at the first line starting with `#[cfg(test)]`.
pub fn source_without_tests(src: &str) -> &str {
    let mut offset = 0;
    for line in src.split_inclusive('\n') {
        if line.starts_with("#[cfg(test)]") {
            return &src[..offset];
        }
        offset += line.len();
    }
    src
}

#[cfg(test)]
mod registry_tests {
    use super::*;

    #[test]
    fn every_simulation_has_a_readme_line() {
        for entry in SIMULATIONS {
            let line = readme_line(entry.name);
            assert!(line.is_some_and(|l| !l.is_empty()), "no README row for {}", entry.name);
        }
        assert_eq!(readme_line("no-such-simulation"), None);
    }

    #[test]
    fn every_simulation_has_source() {
        for entry in SIMULATIONS {
            assert!(entry.source.contains("impl Simulation for"), "{}", entry.name);
        }
    }

    #[test]
    fn every_simulation_describes_itself() {
        for entry in SIMULATIONS {
            let name = entry.name;
            let sim = (entry.create)();
            assert!(sim.describe().lines().count() >= 10, "{name} description is short");
            assert!(sim.describe().is_ascii(), "{name} description must be ASCII");
            let state = sim.state();
            assert!(!state.is_empty() && state.iter().all(|line| line.is_ascii()), "{name}");
        }
    }

    #[test]
    fn source_without_tests_cuts_at_the_test_module() {
        let src = "fn a() {}\n#[cfg(test)]\nmod tests {}\n";
        assert_eq!(source_without_tests(src), "fn a() {}\n");
        assert_eq!(source_without_tests("fn a() {}\n"), "fn a() {}\n");
    }
}
