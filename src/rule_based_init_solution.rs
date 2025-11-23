use crate::annealer::{self, Env, Neighbors, State};
use crate::common::annealing::SimdSelector;
use crate::common::geo2d::Vec2;
use crate::io;
use crate::{common::annealing, tree::Tree};
use anyhow::Context as _;
use itertools::Itertools as _;
use ordered_float::OrderedFloat;
use rand::{Rng, SeedableRng, rng};
use rand_pcg::Pcg64Dxsm;
use std::f64::consts::PI;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn run(high_temp: f64, low_temp: f64) -> anyhow::Result<()> {
    const PATH: &str = "data/submission.csv";
    const TEMP_PATH: &str = "data/submission_temp.csv";

    loop {
        let now = time::OffsetDateTime::now_local().unwrap();
        println!("[{}] Start solving...", now);
        let loaded_trees = io::load(PATH).context("Failed to load trees")?;
        println!("Initial score: {}", annealer::calc_score_all(&loaded_trees));

        for i in 0..200 {
            println!(
                "id: {:0>3} | {:.5}",
                i + 1,
                annealer::calc_score(&loaded_trees[i])
            );
        }

        let trees = run_single(&loaded_trees, high_temp, low_temp)?;

        println!("Final score: {}", annealer::calc_score_all(&trees));

        io::save(TEMP_PATH, &trees).context("Failed to save trees")?;

        let status = Command::new("uv")
            .args(&["run", "py/metric.py", "-f", TEMP_PATH])
            .status()?;

        if status.success() {
            std::fs::rename(TEMP_PATH, PATH).context("Failed to rename temp file")?;
        } else {
            std::fs::remove_file(TEMP_PATH).context("Failed to remove temp file")?;
            println!("Overlapping detected, not updating the submission file.");
        }
    }
}

fn run_single(
    loaded_trees: &Vec<Vec<Tree>>,
    high_temp: f64,
    low_temp: f64,
) -> anyhow::Result<Vec<Vec<Tree>>> {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let tasks = (25..=200).collect_vec();
    let tasks = Arc::new(Mutex::new(tasks));

    let mut handles = Vec::new();

    let results: Arc<Mutex<Vec<Vec<Tree>>>> = Arc::new(Mutex::new(loaded_trees.clone()));

    for _ in 0..num_threads {
        let tasks = Arc::clone(&tasks);
        let results = Arc::clone(&results);
        let loaded_trees = loaded_trees.clone();

        let handle = std::thread::spawn(move || {
            loop {
                // --- 共有スタックから1個 pop ---
                let task_opt = {
                    let mut stack = tasks.lock().unwrap();
                    stack.pop()
                };

                match task_opt {
                    Some(id) => {
                        let original_ts = &loaded_trees[id - 1];

                        let ts = generate_initial_solution(id, &mut rng());
                        let ts = solve(
                            id,
                            std::time::Duration::from_secs(id as u64 * 10),
                            Some(ts),
                            high_temp,
                            low_temp,
                            false,
                        );

                        let initial_score = annealer::calc_score(original_ts);
                        let final_score = annealer::calc_score(&ts);

                        if initial_score > final_score {
                            eprintln!(
                                "id: {:0>3} | {:.5} -> {:.5} updated!",
                                id, initial_score, final_score
                            );
                            let mut res = results.lock().unwrap();
                            res[id - 1] = ts;
                        } else {
                            eprintln!(
                                "id: {:0>3} | {:.5} -> {:.5}",
                                id, initial_score, final_score
                            );
                        }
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

    let mut trees = Arc::try_unwrap(results)
        .expect("still has Arc clones")
        .into_inner()
        .unwrap();
    trees.sort_unstable_by_key(|ts| ts.len());

    Ok(trees)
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

const X_OFFSET: f64 = 0.7;
const X_OFFSET_ODD: f64 = 0.35;
const Y_OFFSET: f64 = 1.0;
const Y_OFFSET_ODD: f64 = 0.8;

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
    let mut trees = vec![];
    let offset = rng.random_range(0..col_len_even);

    for row in 0.. {
        let (row_cnt, x_offset, y_offset, angle) = if row % 2 == 0 {
            (col_len_even, 0.0, (row / 2) as f64 * Y_OFFSET, 0.0)
        } else {
            (
                col_len_odd,
                X_OFFSET_ODD,
                (row / 2) as f64 * Y_OFFSET + Y_OFFSET_ODD,
                PI,
            )
        };

        for i in 0..col_len_even {
            let col = (i + offset) % col_len_even;

            if col >= row_cnt {
                continue;
            }

            let x = col as f64 * X_OFFSET + x_offset;
            let y = y_offset;
            trees.push(Tree::new(Vec2::new(x, y), angle));
            remaining -= 1;

            if remaining == 0 {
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
    let mut trees = vec![];
    let offset = rng.random_range(0..row_len_even);

    for col in 0.. {
        let (col_cnt, x_offset, y_offset, angle) = if col % 2 == 0 {
            (row_len_even, (col / 2) as f64 * X_OFFSET, 0.0, 0.0)
        } else {
            (
                row_len_odd,
                (col / 2) as f64 * X_OFFSET + X_OFFSET_ODD,
                Y_OFFSET_ODD,
                PI,
            )
        };

        for i in 0..row_len_even {
            let row = (i + offset) % row_len_even;

            if row >= col_cnt {
                continue;
            }

            let x = x_offset;
            let y = row as f64 * Y_OFFSET + y_offset;
            trees.push(Tree::new(Vec2::new(x, y), angle));
            remaining -= 1;

            if remaining == 0 {
                trees.sort_unstable_by_key(|t| {
                    (OrderedFloat(t.center().x), OrderedFloat(t.center().y))
                });
                return trees;
            }
        }
    }

    unreachable!();
}
