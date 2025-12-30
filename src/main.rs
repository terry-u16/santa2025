pub mod beam;
mod beam_loose_and_tighten;
mod common;
mod debug;
mod io;
mod iterative_annealing;
mod normal_annealer;
mod one_side;
mod random_init_beam_loose_and_tighten;
mod rule_based_init_solution;
pub mod symmetric_annealer;
mod symmetric_annealing;
mod tile_pattern;
mod tree;

use clap::{Parser as _, Subcommand};

use crate::io::SUBMISSION_PATH;

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Iter {
            high_temp,
            low_temp,
            path,
        } => iterative_annealing::run(high_temp, low_temp, &path),
        Commands::RandInit {
            high_temp,
            low_temp,
            from,
            to,
            asymmetric_prob,
            even_only,
            beam_width,
            beam_depth,
            neigh_count,
            path,
        } => random_init_beam_loose_and_tighten::run(
            from,
            to,
            high_temp,
            low_temp,
            asymmetric_prob,
            even_only,
            beam_width,
            beam_depth,
            neigh_count,
            &path,
        ),
        Commands::Rule {
            high_temp,
            low_temp,
            path,
        } => rule_based_init_solution::run(high_temp, low_temp, &path),
        Commands::Beam {
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            neigh_count,
            generate_tile_pattern,
            path,
        } => beam_loose_and_tighten::run(
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            neigh_count,
            generate_tile_pattern,
            &path,
        ),
        Commands::OneSide {
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            neigh_count,
            path,
            threshold,
        } => one_side::run(
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            neigh_count,
            threshold,
            &path,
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
        #[arg(short, long, default_value = SUBMISSION_PATH)]
        path: String,
    },
    RandInit {
        #[arg(short, long, default_value_t = 1e-3)]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6)]
        low_temp: f64,
        #[arg(short, long, default_value_t = 6, help = "最小の木の数")]
        from: usize,
        #[arg(short, long, default_value_t = 50, help = "最大の木の数")]
        to: usize,
        #[arg(
            short,
            long,
            default_value_t = 0.0,
            help = "Nが偶数でも非対称解を使う確率"
        )]
        asymmetric_prob: f64,
        #[arg(short, long, default_value_t = false, help = "Nが偶数の場合のみに絞る")]
        even_only: bool,
        #[arg(short = 'w', long = "width", default_value_t = 3)]
        beam_width: usize,
        #[arg(short = 'd', long = "depth", default_value_t = 10)]
        beam_depth: usize,
        #[arg(short = 'n', long = "neigh", default_value_t = 16)]
        neigh_count: usize,
        #[arg(short, long, default_value = SUBMISSION_PATH)]
        path: String,
    },
    Rule {
        #[arg(short, long, default_value_t = 1e-3)]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6)]
        low_temp: f64,
        #[arg(short, long, default_value = SUBMISSION_PATH)]
        path: String,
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
        #[arg(short = 'n', long = "neigh", default_value_t = 16)]
        neigh_count: usize,
        #[arg(short = 't', long = "tile", default_value_t = false)]
        generate_tile_pattern: bool,
        #[arg(short, long, default_value = SUBMISSION_PATH)]
        path: String,
    },
    OneSide {
        #[arg(short, long, default_value_t = 1e-3)]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6)]
        low_temp: f64,
        #[arg(short = 'w', long = "width", default_value_t = 3)]
        beam_width: usize,
        #[arg(short = 'd', long = "depth", default_value_t = 10)]
        beam_depth: usize,
        #[arg(short = 'n', long = "neigh", default_value_t = 16)]
        neigh_count: usize,
        #[arg(
            short = 't',
            long = "threshold",
            default_value_t = 1.01,
            help = "初期解作成後にベスト解の何倍までならビームサーチに移行するか"
        )]
        threshold: f64,
        #[arg(short, long, default_value = SUBMISSION_PATH)]
        path: String,
    },
    Debug,
}
