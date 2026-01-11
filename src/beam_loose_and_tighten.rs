use std::{collections::BTreeSet, time::Duration};

use crate::{
    beam,
    common::annealing::{self, SimdSelector},
    io::{self, DATETIME_FORMAT},
    normal_annealer::single::{Env, Neighbors, State},
    tile_pattern,
    tree::Tree,
};
use anyhow::{Context as _, Result, bail};
use itertools::Itertools;
use rand::{Rng, SeedableRng as _, seq::SliceRandom as _};
use rand_pcg::Pcg64Dxsm;

pub fn run(
    high_temp: f64,
    low_temp: f64,
    beam_width: usize,
    beam_depth: usize,
    neigh_count: usize,
    generate_tile_pattern: bool,
    cross_size: bool,
    n_spec: Option<String>,
    path: &str,
) -> Result<()> {
    let mut rng = Pcg64Dxsm::from_os_rng();
    let base_cases = parse_n_spec(&n_spec)?;

    loop {
        let datetime = time::OffsetDateTime::now_local()
            .unwrap()
            .format(DATETIME_FORMAT)
            .unwrap();
        println!("[{}] Start solving...", datetime);

        // loaded_treesは最新じゃないかもしれないけど許して
        let loaded_trees = io::load(path).context("Failed to load trees")?;
        let updater = io::SolutionUpdater::new(path)?;
        let sender = updater.sender();

        let mut cases = base_cases.clone();
        cases.shuffle(&mut rng);

        for n in cases {
            // 出力が被ることがあるので避けるためのワークアラウンド
            std::thread::sleep(Duration::from_millis(100));

            let trees = if generate_tile_pattern {
                println!("Generating tile pattern for n = {}", n);
                let trees = generate_initial_solution(n, &mut rng);

                let start_temp = high_temp;
                let end_temp = low_temp;
                let env = Env::new(n, start_temp, end_temp);
                let mut rng = Pcg64Dxsm::from_os_rng();
                let state = State::new(&env, trees);

                let (state, _) = annealing::run_annealing::<Neighbors, SimdSelector, 128>(
                    &env,
                    state,
                    env.start_temp,
                    env.end_temp,
                    Duration::from_millis(n as u64 * 100),
                    rng.random(),
                );

                state.trees().clone()
            } else {
                println!("Using initial solution from loaded_trees for n = {}", n);
                loaded_trees[n - 1].clone()
            };

            let cross_options = if cross_size {
                let lower_seed = if n >= 2 {
                    Some(loaded_trees[n - 2].clone())
                } else {
                    None
                };
                let upper_seed = if n < loaded_trees.len() {
                    Some(loaded_trees[n].clone())
                } else {
                    None
                };
                Some(beam::CrossSizeOptions::new(lower_seed, upper_seed))
            } else {
                None
            };

            let trees = beam::run_beam(
                vec![trees],
                high_temp,
                low_temp,
                beam_width,
                beam_depth,
                neigh_count,
                cross_options,
            );
            let cand = io::Candidate::new(n, trees);
            sender.send(io::Message::Update(cand)).unwrap();
        }
    }
}

fn parse_n_spec(spec: &Option<String>) -> Result<Vec<usize>> {
    let Some(spec) = spec else {
        return Ok((4..=200).collect());
    };

    if spec.is_empty() {
        bail!("'-N' の指定が空です");
    }

    let mut set = BTreeSet::new();

    for raw in spec.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            bail!("'-N' の指定に空要素があります");
        }

        if let Some((start_str, rest)) = token.split_once("..") {
            let start = parse_n_value(start_str)?;
            let is_inclusive = rest.starts_with('=');
            let end_str = rest.strip_prefix('=').unwrap_or(rest);
            let end = parse_n_value(end_str)?;

            if is_inclusive {
                if start > end {
                    bail!("'-N' の範囲指定が不正です: {} ({} > {})", token, start, end);
                }
                for n in start..=end {
                    set.insert(n);
                }
            } else {
                if start >= end {
                    bail!(
                        "'-N' の範囲指定が不正です: {} ({} >= {})",
                        token,
                        start,
                        end
                    );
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
        bail!("'-N' の結果が空です");
    }

    Ok(set.into_iter().collect_vec())
}

fn parse_n_value(value: &str) -> Result<usize> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        bail!("'-N' の値が空です");
    }
    let n: usize = trimmed
        .parse()
        .with_context(|| format!("'-N' の値を整数として解釈できません: {}", trimmed))?;
    if !(1..=200).contains(&n) {
        bail!("'-N' の値は1..=200の範囲で指定してください（指定: {}）", n);
    }
    Ok(n)
}

fn generate_initial_solution(n: usize, rng: &mut impl rand::Rng) -> Vec<Tree> {
    let mut candidates = tile_pattern::generate_candidates(n);
    let i = rng.random_range(0..candidates.len());
    candidates.remove(i)
}
