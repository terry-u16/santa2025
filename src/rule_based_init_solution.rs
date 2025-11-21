use crate::annealer::{self, Env, Neighbors, State};
use crate::common::annealing::SimdSelector;
use crate::common::geo2d::Vec2;
use crate::common::util::ChangeMinMax;
use crate::io;
use crate::{common::annealing, tree::Tree};
use anyhow::Context as _;
use itertools::Itertools as _;
use rand::seq::{IndexedRandom, SliceRandom as _};
use rand::{Rng, SeedableRng, rng};
use rand_pcg::Pcg64Dxsm;
use std::f64::consts::PI;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn run() -> anyhow::Result<()> {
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

        let trees = run_single(&loaded_trees)?;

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

fn run_single(loaded_trees: &Vec<Vec<Tree>>) -> anyhow::Result<Vec<Vec<Tree>>> {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let tasks = (1..=200).collect_vec();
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
                            std::time::Duration::from_secs(id as u64 * 2),
                            Some(ts),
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

fn solve(id: usize, duration: Duration, trees: Option<Vec<Tree>>, verbose: bool) -> Vec<Tree> {
    assert!(1 <= id && id <= 200);

    let start_temp = 1e-2;
    let end_temp = 1e-5;
    let env = Env::new(id, start_temp, end_temp);
    let mut rng = Pcg64Dxsm::from_os_rng();
    let state = trees
        .map(|trees| State::new(&env, trees))
        .unwrap_or_else(|| State::generate(&env, &mut rng));

    let (state, stats) = annealing::run_annealing::<Neighbors, SimdSelector, 16>(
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
    const TRIAL_CNT: usize = 5;
    const X_OFFSET: f64 = 0.7;
    const X_OFFSET_ODD: f64 = 0.35;
    const Y_OFFSET: f64 = 1.0;
    const Y_OFFSET_ODD: f64 = 0.8;
    let mut best_solution = vec![];
    let mut best_score = f64::INFINITY;
    let col_lower = ((id as f64).sqrt() as usize / 2).max(1);
    let col_upper = col_lower * 2;

    for _ in 0..TRIAL_CNT {
        let col_len_even = rng.random_range(col_lower..=col_upper);
        let col_len_odd_cands = [
            col_len_even,
            col_len_even,
            (col_len_even - 1).max(1),
            col_len_even + 1,
        ];
        let col_len_odd = col_len_odd_cands.choose(rng).copied().unwrap();

        let mut line_cnts = vec![];
        let mut total_count = 0;

        while total_count < id {
            let line_cnt = if line_cnts.len() % 2 == 0 {
                col_len_even
            } else {
                col_len_odd
            };
            line_cnts.push(line_cnt);
            total_count += line_cnt;
        }

        if total_count > id {
            let diff = total_count - id;
            let row = if rng.random_bool(0.5) {
                rng.random_range(0..line_cnts.len())
            } else {
                line_cnts.len() - 1
            };
            line_cnts[row] -= diff;
        }

        let mut trees = vec![];

        for row in 0..line_cnts.len() {
            let cand_cnt = if row % 2 == 0 {
                col_len_even
            } else {
                col_len_odd
            };

            let mut candidates = if rng.random_bool(0.5) {
                let mut candidates = (0..cand_cnt).collect_vec();
                candidates.shuffle(rng);
                candidates.truncate(line_cnts[row]);
                candidates
            } else {
                let offset = rng.random_range(0..cand_cnt);
                (offset..offset + line_cnts[row])
                    .map(|i| i % cand_cnt)
                    .collect_vec()
            };

            candidates.sort_unstable();

            let y = if row % 2 == 0 {
                (row / 2) as f64 * Y_OFFSET
            } else {
                (row / 2) as f64 * Y_OFFSET + Y_OFFSET_ODD
            };
            let angle = if row % 2 == 0 { 0.0 } else { PI };

            for &col in candidates.iter() {
                let x = if row % 2 == 0 {
                    col as f64 * X_OFFSET
                } else {
                    if col_len_even < col_len_odd {
                        col as f64 * X_OFFSET - X_OFFSET_ODD
                    } else {
                        col as f64 * X_OFFSET + X_OFFSET_ODD
                    }
                };
                trees.push(Tree::new(Vec2::new(x, y), angle));
            }
        }

        let mut center = Vec2::new(0.0, 0.0);

        for tree in trees.iter() {
            center += tree.center();
        }

        center = center / (trees.len() as f64);

        for tree in trees.iter_mut() {
            let c = tree.center();
            let new_c = c - center;
            *tree = Tree::new(new_c, tree.rotation());
        }

        let state = State::new(&Env::new(id, 0.0, 0.0), trees);
        let score = annealer::calc_score(&state.trees);

        if best_score.change_min(score) {
            best_solution = state.trees;
        }
    }

    best_solution
}
