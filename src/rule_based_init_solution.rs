use crate::annealer::{self, Env, Neighbors, State};
use crate::common::annealing::SimdSelector;
use crate::io::{Candidate, DATETIME_FORMAT};
use crate::tile_pattern::{Pos, Tile};
use crate::{common::annealing, tree::Tree};
use crate::{io, tile_pattern};
use itertools::Itertools as _;
use ordered_float::OrderedFloat;
use rand::{Rng, SeedableRng, rng};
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
            loop {
                // --- 共有スタックから1個 pop ---
                let task_opt = {
                    let mut stack = tasks.lock().unwrap();
                    stack.pop()
                };

                match task_opt {
                    Some(id) => {
                        let ts = generate_initial_solution(id, &mut rng());
                        let ts = solve(
                            id,
                            std::time::Duration::from_secs(id as u64 * 10),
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

fn generate_initial_solution(id: usize, rng: &mut impl Rng) -> Vec<Tree> {
    // ランダムにK個作って良い方を選ぶ
    const CANDIDATE_COUNT: usize = 3;
    let mut candidates = vec![];

    for _ in 0..CANDIDATE_COUNT {
        let trees = if rng.random_bool(0.5) {
            gen_tree_rowwise(id, rng)
        } else {
            gen_tree_colwise(id, rng)
        };

        candidates.push(trees);
    }

    candidates
        .into_iter()
        .min_by_key(|ts| OrderedFloat(annealer::calc_score(ts)))
        .unwrap()
}

fn gen_tree_rowwise(count: usize, rng: &mut impl Rng) -> Vec<Tree> {
    let col_lower = (((count as f64).sqrt() * 0.9).round() as usize - 1).max(1);
    let col_upper = col_lower + 2;
    let col_len_even = rng.random_range(col_lower..=col_upper);
    let col_len_odd = if rng.random_bool(0.8) {
        col_len_even
    } else {
        (col_len_even - 1).max(1)
    };

    let mut remaining = count;
    let offset = rng.random_range(0..col_len_even);

    let mut tiles = vec![];

    for row in 0.. {
        let row_cnt = if row % 2 == 0 {
            col_len_even
        } else {
            col_len_odd
        };

        for i in 0..col_len_even {
            let col = (i + offset) % col_len_even;

            if col >= row_cnt {
                continue;
            }

            if row % 2 == 0 {
                tiles.push(Tile::Ordinal(Pos::new(col, row / 2)));
            } else {
                tiles.push(Tile::Rotated(Pos::new(col, row / 2)));
            }

            remaining -= 1;

            if remaining == 0 {
                let config = tile_pattern::calc_best_config(&tiles);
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

fn gen_tree_colwise(count: usize, rng: &mut impl Rng) -> Vec<Tree> {
    let row_lower = (((count as f64).sqrt() * 0.6).round() as usize - 1).max(1);
    let row_upper = row_lower + 2;

    let row_len_even = rng.random_range(row_lower..=row_upper);
    let row_len_odd = if rng.random_bool(0.8) {
        row_len_even
    } else {
        (row_len_even - 1).max(1)
    };

    let mut remaining = count;
    let offset = rng.random_range(0..row_len_even);
    let mut tiles = vec![];

    for col in 0.. {
        let col_cnt = if col % 2 == 0 {
            row_len_even
        } else {
            row_len_odd
        };

        for i in 0..row_len_even {
            let row = (i + offset) % row_len_even;

            if row >= col_cnt {
                continue;
            }

            if col % 2 == 0 {
                tiles.push(Tile::Ordinal(Pos::new(col, row)));
            } else {
                tiles.push(Tile::Rotated(Pos::new(col, row)));
            }

            remaining -= 1;

            if remaining == 0 {
                let config = tile_pattern::calc_best_config(&tiles);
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
