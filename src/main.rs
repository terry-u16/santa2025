mod annealer;
mod common;
mod io;
mod iterative_annealing;
mod rule_based_init_solution;
mod tree;

use clap::{Parser as _, Subcommand};

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Iterative => iterative_annealing::run(),
        Commands::Rule => rule_based_init_solution::run(),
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
    Iterative,
    Rule,
}
