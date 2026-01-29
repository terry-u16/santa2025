pub mod beam;
mod beam_loose_and_tighten;
mod common;
mod debug;
mod ils;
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
mod warp_kick;

use anyhow::Context as _;
use clap::{Parser as _, Subcommand};
use itertools::Itertools;
use std::collections::BTreeSet;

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
            max_turns,
            neigh_count,
            generate_tile_pattern,
            cross_size,
            mode,
            n_spec,
            path,
        } => beam_loose_and_tighten::run(
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            max_turns,
            neigh_count,
            generate_tile_pattern,
            cross_size,
            mode,
            n_spec.map(|spec| spec.0),
            &path,
        ),
        Commands::OneSide {
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            max_turns,
            neigh_count,
            path,
            threshold,
        } => one_side::run(
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            max_turns,
            neigh_count,
            threshold,
            &path,
        ),
        Commands::Ils {
            n_spec,
            no_improve_limit,
            hc_duration_mul,
            path,
            mode,
            cooling,
        } => ils::iterative_local_search(
            n_spec.0,
            no_improve_limit,
            hc_duration_mul,
            cooling,
            mode,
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
            help = "最良解の更新が無い状態で打ち切るまでの回数"
        )]
        beam_depth: usize,
        #[arg(
            long = "max-turns",
            default_value_t = 20,
            help = "ビームサーチの最大ターン数"
        )]
        max_turns: usize,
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
            long,
            value_enum,
            default_value_t = BeamMode::Normal,
            help = "Beamの実行モード"
        )]
        mode: BeamMode,
        #[arg(
            short = 'N',
            value_name = "SPEC",
            value_parser = parse_n_spec,
            help = "最適化するnの集合（例: -N 10,12,20..30,40..=50）。L..Rは半開区間[L, R)を、L..=Rは閉区間[L, R]を表す。未指定時は4..=200"
        )]
        n_spec: Option<Nspec>,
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
            help = "最良解の更新が無い状態で打ち切るまでの回数"
        )]
        beam_depth: usize,
        #[arg(
            long = "max-turns",
            default_value_t = 20,
            help = "ビームサーチの最大ターン数"
        )]
        max_turns: usize,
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
    #[command(
        about = "ファイルの内容を初期解とし、反復局所探索法的な定温kick焼きなましを実行する。"
    )]
    Ils {
        #[arg(
            short = 'N',
            value_name = "SPEC",
            value_parser = parse_n_spec,
            help = "最適化するnの集合（例: -N 10,12,20..30,40..=50）。L..Rは半開区間[L, R)を、L..=Rは閉区間[L, R]を表す。max(|N|, CPUスレッド数) 個のILSジョブが走るため、CPUのスレッド数を超えないようにすること。"
        )]
        n_spec: Nspec,
        #[arg(
            short = 'l',
            long = "limit",
            default_value_t = 50,
            help = "改善しなかったときに打ち切るまでの反復回数"
        )]
        no_improve_limit: usize,
        #[arg(
            short = 'd',
            long,
            default_value_t = 0.2,
            help = "破壊再構築山登り中に行う焼きなましの実行時間倍率"
        )]
        hc_duration_mul: f64,
        #[arg(short = 'p', long, default_value = SUBMISSION_PATH, help = "入出力ファイルのパス")]
        path: String,
        #[arg(
            long,
            value_enum,
            default_value_t = IlsMode::Normal,
            help = "ILSの実行モード"
        )]
        mode: IlsMode,
        #[command(subcommand)]
        cooling: IlsCoolingOption,
    },
    #[command(about = "デバッグ一時実行用コマンド")]
    Debug,
}

#[derive(Copy, Clone, Debug, clap::ValueEnum)]
enum IlsMode {
    Normal,
    FixedHeight,
}

#[derive(Copy, Clone, Debug, clap::ValueEnum)]
pub(crate) enum BeamMode {
    Normal,
    FixedHeight,
}

#[derive(Copy, Clone, Subcommand)]
enum IlsCoolingOption {
    #[command(about = "定温でILSを実行する")]
    Constant {
        #[arg(
            short = 't',
            long = "temperature",
            help = "ILSの受理判定に用いる温度パラメータ",
            default_value = "1e-3"
        )]
        temperature: f64,
        #[arg(
            short = 'r',
            long,
            help = "解が悪化し続けている際に、ベスト解に戻る確率を決めるパラメータ。悪化量Δのとき、リセット確率は reset_prob * (Δ/ils_temperature)^2 となる。",
            default_value = "0.01"
        )]
        reset_prob: f64,
    },
    #[command(about = "冷却ありでILSを実行する")]
    Cooling {
        #[arg(
            short = 'h',
            long,
            help = "ILSの受理判定に用いる温度パラメータの初期値",
            default_value = "3e-3"
        )]
        high_temp: f64,
        #[arg(
            short = 'l',
            long,
            help = "ILSの受理判定に用いる温度パラメータの最終値",
            default_value = "1e-4"
        )]
        low_temp: f64,
        #[arg(
            short = 's',
            long,
            help = "何ステップかけて冷却するか",
            default_value = "20"
        )]
        cooling_steps: usize,
        #[arg(
            short = 'r',
            long,
            default_value_t = false,
            help = "再加熱時に毎回ベスト解に戻すかどうか"
        )]
        reset_solution: bool,
    },
}

// ClapはVec<T>を「複数回指定」と解釈するため、-Nを1回指定として扱う目的でラップしている。
#[derive(Clone)]
struct Nspec(Vec<usize>);

fn parse_n_spec(spec: &str) -> std::result::Result<Nspec, String> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err("'-N' の指定が空です".to_string());
    }

    let mut set = BTreeSet::new();

    for raw in spec.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            return Err("'-N' の指定に空要素があります".to_string());
        }

        if let Some((start_str, rest)) = token.split_once("..") {
            let start = parse_n_value(start_str)?;
            let is_inclusive = rest.starts_with('=');
            let end_str = rest.strip_prefix('=').unwrap_or(rest);
            let end = parse_n_value(end_str)?;

            if is_inclusive {
                if start > end {
                    return Err(format!(
                        "'-N' の範囲指定が不正です: {} ({} > {})",
                        token, start, end
                    ));
                }
                for n in start..=end {
                    set.insert(n);
                }
            } else {
                if start >= end {
                    return Err(format!(
                        "'-N' の範囲指定が不正です: {} ({} >= {})",
                        token, start, end
                    ));
                }
                for n in start..end {
                    set.insert(n);
                }
            }
        } else {
            let n = parse_n_value(token)?;
            set.insert(n);
        }
    }

    if set.is_empty() {
        return Err("'-N' の結果が空です".to_string());
    }

    Ok(Nspec(set.into_iter().collect_vec()))
}

fn parse_n_value(value: &str) -> std::result::Result<usize, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err("'-N' の値が空です".to_string());
    }
    let n: usize = trimmed
        .parse()
        .with_context(|| format!("'-N' の値を整数として解釈できません: {}", trimmed))
        .map_err(|err| err.to_string())?;
    if !(1..=200).contains(&n) {
        return Err(format!(
            "'-N' の値は1..=200の範囲で指定してください（指定: {}）",
            n
        ));
    }
    Ok(n)
}
