mod annealer;
pub mod beam;
mod beam_loose_and_tighten;
mod common;
mod debug;
mod io;
mod iterative_annealing;
mod rule_based_init_solution;
mod tile_pattern;
mod tree;

use clap::{Parser as _, Subcommand};

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Iter {
            high_temp,
            low_temp,
        } => iterative_annealing::run(high_temp, low_temp),
        Commands::Rule {
            high_temp,
            low_temp,
        } => rule_based_init_solution::run(high_temp, low_temp),
        Commands::Beam {
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            generate_tile_pattern,
        } => beam_loose_and_tighten::run(
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            generate_tile_pattern,
        ),
        Commands::Debug => debug::run_debug(),
    }
}

#[derive(clap::Parser)]
#[command(name = "santa2025")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Iter {
        #[arg(short, long, default_value_t = 1e-3)]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6)]
        low_temp: f64,
    },
    Rule {
        #[arg(short, long, default_value_t = 1e-3)]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6)]
        low_temp: f64,
    },
    Beam {
        #[arg(short, long, default_value_t = 1e-3)]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6)]
        low_temp: f64,
        #[arg(short = 'w', long = "width", default_value_t = 3)]
        beam_width: usize,
        #[arg(short = 'd', long = "depth", default_value_t = 10)]
        beam_depth: usize,
        #[arg(short = 't', long = "tile", default_value_t = false)]
        generate_tile_pattern: bool,
    },
    Debug,
}
