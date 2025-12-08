use crate::annealer::{Env, Neighbors, State, calc_actual_score};
use crate::common::annealing::SimdSelector;
use crate::io::{Candidate, DATETIME_FORMAT};
use crate::tile_pattern::{Pos, Tile};
use crate::{common::annealing, tree::Tree};
use crate::{io, tile_pattern};
use itertools::Itertools as _;
use ordered_float::OrderedFloat;
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Dxsm;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn run(high_temp: f64, low_temp: f64) -> anyhow::Result<()> {
    let updater = io::SolutionUpdater::new(io::SUBMISSION_PATH)?;

    loop {
        let datetime = time::OffsetDateTime::now_local()
            .unwrap()
            .format(DATETIME_FORMAT)
            .unwrap();
        println!("[{}] Start solving...", datetime);
        run_single(&updater, high_temp, low_temp)?;
    }
}

fn run_single(updator: &io::SolutionUpdater, high_temp: f64, low_temp: f64) -> anyhow::Result<()> {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let tasks = (1..=200).collect_vec();
    let tasks = Arc::new(Mutex::new(tasks));

    let mut handles = Vec::new();

    for _ in 0..num_threads {
        let tasks = Arc::clone(&tasks);
        let tx = updator.sender();

        let handle = std::thread::spawn(move || {
            let mut rng = Pcg64Dxsm::from_os_rng();

            loop {
                // --- 共有スタックから1個 pop ---
                let task_opt = {
                    let mut stack = tasks.lock().unwrap();
                    stack.pop()
                };

                match task_opt {
                    Some(id) => {
                        let mut ts = generate_candidates(id);
                        let i = rng.random_range(0..ts.len());
                        let ts = ts.remove(i);

                        let ts = solve(
                            id,
                            std::time::Duration::from_millis(id as u64 * 100),
                            Some(ts),
                            high_temp,
                            low_temp,
                            false,
                        );

                        let cand = Candidate::new(id, ts);
                        tx.send(io::Message::Update(cand))
                            .expect("Failed to send candidate to updater");
                    }
                    None => {
                        break;
                    }
                }
            }
        });

        handles.push(handle);
    }

    // 全スレッドが終わるのを待つ
    for h in handles {
        h.join().unwrap();
    }

    Ok(())
}

fn solve(
    id: usize,
    duration: Duration,
    trees: Option<Vec<Tree>>,
    high_temp: f64,
    low_temp: f64,
    verbose: bool,
) -> Vec<Tree> {
    assert!(1 <= id && id <= 200);

    let start_temp = high_temp;
    let end_temp = low_temp;
    let env = Env::new(id, start_temp, end_temp);
    let mut rng = Pcg64Dxsm::from_os_rng();
    let state = trees
        .map(|trees| State::new(&env, trees))
        .unwrap_or_else(|| State::generate(&env, &mut rng));

    let (state, stats) = annealing::run_annealing::<Neighbors, SimdSelector, 128>(
        &env,
        state,
        env.start_temp,
        env.end_temp,
        duration,
        rng.random(),
    );

    if verbose {
        eprintln!("=== id: {} ===", id);
        eprintln!("{}", stats);
    }

    state.trees
}

fn generate_candidates(id: usize) -> Vec<Vec<Tree>> {
    let mut candidates = vec![];
    const CANDIDATE_COUNT: usize = 3;

    for side in [true, false] {
        for col_len in 1..=id {
            let trees = gen_tree_rowwise(id, col_len, side);
            let score = calc_actual_score(&trees);
            candidates.push((trees, score));
        }

        for row_len in 1..=id {
            let trees = gen_tree_colwise(id, row_len, side);
            let score = calc_actual_score(&trees);
            candidates.push((trees, score));
        }
    }

    candidates.sort_unstable_by_key(|&(_, score)| OrderedFloat(score));

    candidates
        .into_iter()
        .take(CANDIDATE_COUNT)
        .map(|(trees, _)| trees)
        .collect_vec()
}

fn gen_tree_rowwise(count: usize, col_len: usize, side: bool) -> Vec<Tree> {
    let mut remaining = count;
    let mut tiles = vec![];

    for row in 0.. {
        for col in 0..col_len {
            if row % 2 == 0 {
                tiles.push(Tile::Ordinal(Pos::new(col, row / 2)));
            } else {
                tiles.push(Tile::Rotated(Pos::new(col, row / 2)));
            }

            remaining -= 1;

            if remaining == 0 {
                let config = tile_pattern::calc_best_config(&tiles, side);
                let mut trees = tile_pattern::tile_trees(&tiles, &config);
                trees.sort_unstable_by_key(|t| {
                    (OrderedFloat(t.center().y), OrderedFloat(t.center().x))
                });
                return trees;
            }
        }
    }

    unreachable!();
}

fn gen_tree_colwise(count: usize, row_len: usize, side: bool) -> Vec<Tree> {
    let mut remaining = count;
    let mut tiles = vec![];

    for col in 0.. {
        for row in 0..row_len {
            if col % 2 == 0 {
                tiles.push(Tile::Ordinal(Pos::new(col / 2, row)));
            } else {
                tiles.push(Tile::Rotated(Pos::new(col / 2, row)));
            }

            remaining -= 1;

            if remaining == 0 {
                let config = tile_pattern::calc_best_config(&tiles, side);
                let mut trees = tile_pattern::tile_trees(&tiles, &config);
                trees.sort_unstable_by_key(|t| {
                    (OrderedFloat(t.center().x), OrderedFloat(t.center().y))
                });
                return trees;
            }
        }
    }

    unreachable!();
}
