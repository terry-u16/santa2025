use crate::annealer::{Env, Neighbors, State, loose_and_tighten};
use crate::common::annealing::SimdSelector;
use crate::io::{self, Candidate, DATETIME_FORMAT, SUBMISSION_PATH};
use crate::{common::annealing, tree::Tree};
use anyhow::Context as _;
use itertools::Itertools;
use owo_colors::OwoColorize;
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Dxsm;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn run(high_temp: f64, low_temp: f64) -> anyhow::Result<()> {
    loop {
        let datetime = time::OffsetDateTime::now_local()
            .unwrap()
            .format(DATETIME_FORMAT)
            .unwrap();
        println!("[{}] Start solving...", datetime);

        // loaded_treesは最新じゃないかもしれないけど許して
        let loaded_trees = io::load(SUBMISSION_PATH).context("Failed to load trees")?;
        let updater = io::SolutionUpdater::new(SUBMISSION_PATH)?;
        run_single(&updater, &loaded_trees, high_temp, low_temp)?;
    }
}

fn run_single(
    updater: &io::SolutionUpdater,
    loaded_trees: &Vec<Vec<Tree>>,
    high_temp: f64,
    low_temp: f64,
) -> anyhow::Result<()> {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let tasks = (0..10).flat_map(|_| 6..=200).collect_vec();
    let tasks = Arc::new(Mutex::new(tasks));

    let mut handles = Vec::new();

    for _ in 0..num_threads {
        let tasks = Arc::clone(&tasks);
        let loaded_trees = loaded_trees.clone();
        let sender = updater.sender();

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
                        let ts = &loaded_trees[id - 1];
                        let ts = match loose_and_tighten::run(ts, high_temp, low_temp, &mut rng) {
                            Ok(ts) => ts,
                            Err(e) => {
                                eprintln!(
                                    "{}",
                                    format!("Failed to run loose_and_tighten for id {}: {}", id, e)
                                        .dimmed()
                                );
                                continue;
                            }
                        };

                        let cand = Candidate::new(id, ts);
                        sender
                            .send(io::Message::Update(cand))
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

#[allow(dead_code)]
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
