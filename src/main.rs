mod annealer;
mod common;
mod io;
mod iterative_annealing;
mod rule_based_init_solution;
mod tree;
mod tile_pattern;

use clap::{Parser as _, Subcommand};

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Iterative {
            high_temp,
            low_temp,
        } => iterative_annealing::run(high_temp, low_temp),
        Commands::Rule {
            high_temp,
            low_temp,
        } => rule_based_init_solution::run(high_temp, low_temp),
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
    Iterative {
        #[arg(short, long, default_value_t = 1e-2)]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-5)]
        low_temp: f64,
    },
    Rule {
        #[arg(short, long, default_value_t = 1e-2)]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-5)]
        low_temp: f64,
    },
}
