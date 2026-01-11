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
mod symmetric_tessellation;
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
        Commands::SymmetricTile {
            from,
            to,
            beam_width,
            beam_depth,
            neigh_count,
            path,
        } => symmetric_tessellation::run(from, to, beam_width, beam_depth, neigh_count, &path),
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
            cross_size,
            n_spec,
            path,
        } => beam_loose_and_tighten::run(
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            neigh_count,
            generate_tile_pattern,
            cross_size,
            n_spec,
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
    #[command(about = "ファイルの内容を初期解とし、シンプルな焼きなましを行う。")]
    Iter {
        #[arg(short, long, default_value_t = 1e-3, help = "焼きなましの開始温度")]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6, help = "焼きなましの終了温度")]
        low_temp: f64,
        #[arg(short, long, default_value = SUBMISSION_PATH, help = "入出力ファイルのパス")]
        path: String,
    },
    #[command(about = "ランダム初期解を生成し、部分破壊再構築ビームサーチで改善する。")]
    RandInit {
        #[arg(short, long, default_value_t = 1e-3, help = "焼きなましの開始温度")]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6, help = "焼きなましの終了温度")]
        low_temp: f64,
        #[arg(short, long, default_value_t = 6, help = "最小の木の数")]
        from: usize,
        #[arg(short, long, default_value_t = 50, help = "最大の木の数")]
        to: usize,
        #[arg(
            short,
            long,
            default_value_t = 0.0,
            help = "Nが偶数でも非対称解を使う確率（デフォルトでは点対称に絞る）"
        )]
        asymmetric_prob: f64,
        #[arg(
            short,
            long,
            default_value_t = false,
            help = "Nが偶数の場合のみに絞るかどうか"
        )]
        even_only: bool,
        #[arg(
            short = 'w',
            long = "width",
            default_value_t = 8,
            help = "ビームサーチの幅"
        )]
        beam_width: usize,
        #[arg(
            short = 'd',
            long = "depth",
            default_value_t = 10,
            help = "ビームサーチの深さ"
        )]
        beam_depth: usize,
        #[arg(
            short = 'n',
            long = "neigh",
            default_value_t = 32,
            help = "ビームサーチの近傍の数"
        )]
        neigh_count: usize,
        #[arg(short, long, default_value = SUBMISSION_PATH, help = "入出力ファイルのパス")]
        path: String,
    },
    #[command(about = "点対称なタイルパターンを構築し、部分破壊再構築ビームサーチで改善する。")]
    SymmetricTile {
        #[arg(short, long, default_value_t = 10, help = "最小の木の数")]
        from: usize,
        #[arg(short, long, default_value_t = 100, help = "最大の木の数")]
        to: usize,
        #[arg(
            short = 'w',
            long = "width",
            default_value_t = 8,
            help = "ビームサーチの幅"
        )]
        beam_width: usize,
        #[arg(
            short = 'd',
            long = "depth",
            default_value_t = 10,
            help = "ビームサーチの深さ"
        )]
        beam_depth: usize,
        #[arg(
            short = 'n',
            long = "neigh",
            default_value_t = 32,
            help = "ビームサーチの近傍の数"
        )]
        neigh_count: usize,
        #[arg(short, long, default_value = SUBMISSION_PATH, help = "入出力ファイルのパス")]
        path: String,
    },
    #[command(about = "ルールベースで初期解を生成し、シンプルな焼きなましで改善する。")]
    Rule {
        #[arg(short, long, default_value_t = 1e-3, help = "焼きなましの開始温度")]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6, help = "焼きなましの終了温度")]
        low_temp: f64,
        #[arg(short, long, default_value = SUBMISSION_PATH, help = "入出力ファイルのパス")]
        path: String,
    },
    #[command(about = "ファイルの内容を初期解とし、部分破壊再構築ビームサーチを行う。")]
    Beam {
        #[arg(short, long, default_value_t = 1e-3, help = "焼きなましの開始温度")]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6, help = "焼きなましの終了温度")]
        low_temp: f64,
        #[arg(
            short = 'w',
            long = "width",
            default_value_t = 8,
            help = "ビームサーチの幅"
        )]
        beam_width: usize,
        #[arg(
            short = 'd',
            long = "depth",
            default_value_t = 10,
            help = "ビームサーチの深さ"
        )]
        beam_depth: usize,
        #[arg(
            short = 'n',
            long = "neigh",
            default_value_t = 32,
            help = "ビームサーチの近傍の数"
        )]
        neigh_count: usize,
        #[arg(
            short = 't',
            long = "tile",
            default_value_t = false,
            help = "初期解をファイルの内容ではなくタイルパターンで生成するかどうか"
        )]
        generate_tile_pattern: bool,
        #[arg(
            long = "cross-size",
            default_value_t = false,
            help = "step 0→1 の近傍の半分を n±1 の解から生成する"
        )]
        cross_size: bool,
        #[arg(
            short = 'N',
            value_name = "SPEC",
            help = "最適化するnの集合（例: -N 10,12,20..30,40..=50）。未指定時は4..=200"
        )]
        n_spec: Option<String>,
        #[arg(short, long, default_value = SUBMISSION_PATH, help = "入出力ファイルのパス")]
        path: String,
    },
    #[command(
        about = "ビームサーチを行って1辺乱し初期解を生成し、その後部分破壊再構築ビームサーチを行う。"
    )]
    OneSide {
        #[arg(short, long, default_value_t = 1e-3, help = "焼きなましの開始温度")]
        high_temp: f64,
        #[arg(short, long, default_value_t = 1e-6, help = "焼きなましの終了温度")]
        low_temp: f64,
        #[arg(
            short = 'w',
            long = "width",
            default_value_t = 8,
            help = "ビームサーチの幅"
        )]
        beam_width: usize,
        #[arg(
            short = 'd',
            long = "depth",
            default_value_t = 10,
            help = "ビームサーチの深さ"
        )]
        beam_depth: usize,
        #[arg(
            short = 'n',
            long = "neigh",
            default_value_t = 32,
            help = "ビームサーチの近傍の数"
        )]
        neigh_count: usize,
        #[arg(
            short = 't',
            long = "threshold",
            default_value_t = 1.005,
            help = "初期解作成後にベスト解の何倍までならビームサーチに移行するか"
        )]
        threshold: f64,
        #[arg(short, long, default_value = SUBMISSION_PATH, help = "入出力ファイルのパス")]
        path: String,
    },
    #[command(about = "デバッグ一時実行用コマンド")]
    Debug,
}
