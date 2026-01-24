use std::time::Duration;

use crate::{
    CrossSizeMode, beam,
    common::annealing::{self, SimdSelector},
    io::{self, DATETIME_FORMAT},
    normal_annealer::single::{Env, Neighbors, State},
    tile_pattern,
    tree::Tree,
};
use anyhow::{Context as _, Result};
use rand::{Rng, SeedableRng as _, seq::SliceRandom as _};
use rand_pcg::Pcg64Dxsm;

pub fn run(
    high_temp: f64,
    low_temp: f64,
    beam_width: usize,
    beam_depth: usize,
    neigh_count: usize,
    generate_tile_pattern: bool,
    cross_size: Option<CrossSizeMode>,
    n_spec: Option<Vec<usize>>,
    path: &str,
) -> Result<()> {
    let mut rng = Pcg64Dxsm::from_os_rng();
    let base_cases = n_spec.unwrap_or_else(|| (4..=200).collect());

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

            let cross_options = cross_size.and_then(|mode| {
                let want_minus = matches!(mode, CrossSizeMode::Both | CrossSizeMode::Minus1);
                let want_plus = matches!(mode, CrossSizeMode::Both | CrossSizeMode::Plus1);

                let lower_seed = want_minus
                    .then(|| {
                        if n >= 2 {
                            Some(loaded_trees[n - 2].clone())
                        } else {
                            None
                        }
                    })
                    .flatten();
                let upper_seed = want_plus
                    .then(|| {
                        if n < loaded_trees.len() {
                            Some(loaded_trees[n].clone())
                        } else {
                            None
                        }
                    })
                    .flatten();

                if mode == CrossSizeMode::Plus1 {
                    let ok = upper_seed.as_ref().is_some_and(|seed| seed.len() == n + 1);
                    if !ok {
                        eprintln!(
                            "[beam] cross-size=+1 seed missing/invalid for n={}, skipping",
                            n
                        );
                        return None;
                    }
                }
                if mode == CrossSizeMode::Minus1 {
                    let ok = n >= 4
                        && lower_seed
                            .as_ref()
                            .is_some_and(|seed| seed.len() + 1 == n && seed.len() >= 3);
                    if !ok {
                        eprintln!(
                            "[beam] cross-size=-1 seed missing/invalid for n={}, skipping",
                            n
                        );
                        return None;
                    }
                }

                Some(beam::CrossSizeOptions::new(mode, lower_seed, upper_seed))
            });

            if cross_size.is_some()
                && cross_options.is_none()
                && matches!(
                    cross_size,
                    Some(CrossSizeMode::Plus1 | CrossSizeMode::Minus1)
                )
            {
                continue;
            }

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

fn generate_initial_solution(n: usize, rng: &mut impl rand::Rng) -> Vec<Tree> {
    let mut candidates = tile_pattern::generate_candidates(n);
    let i = rng.random_range(0..candidates.len());
    candidates.remove(i)
}
