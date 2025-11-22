use crate::annealer::{self, Env, Neighbors, State};
use crate::common::annealing::SimdSelector;
use crate::io;
use crate::{common::annealing, tree::Tree};
use anyhow::Context as _;
use itertools::Itertools;
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Dxsm;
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
                        let ts = loaded_trees.get(id - 1).cloned();
                        let ts = solve(
                            id,
                            std::time::Duration::from_secs(id as u64 * 10),
                            ts,
                            high_temp,
                            low_temp,
                            false,
                        );

                        {
                            let mut res = results.lock().unwrap();
                            res[id - 1] = ts;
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

    let initial_score = -stats.initial_score();
    let final_score = -stats.best_score();
    let n = env.n as f64;

    if initial_score > final_score {
        eprintln!(
            "id: {:0>3} | {:.5} -> {:.5} updated!",
            id,
            -stats.initial_score() / n,
            -stats.best_score() / n
        );
    } else {
        eprintln!(
            "id: {:0>3} | {:.5} -> {:.5}",
            id,
            -stats.initial_score() / n,
            -stats.best_score() / n
        );
    }

    state.trees
}
