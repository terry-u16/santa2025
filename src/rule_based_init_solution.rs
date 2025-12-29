use crate::common::annealing::SimdSelector;
use crate::io::{Candidate, DATETIME_FORMAT};
use crate::normal_annealer::single::{Env, Neighbors, State};
use crate::{common::annealing, tree::Tree};
use crate::{io, tile_pattern};
use itertools::Itertools as _;
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Dxsm;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn run(high_temp: f64, low_temp: f64, path: &str) -> anyhow::Result<()> {
    let updater = io::SolutionUpdater::new(path)?;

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
                        let mut ts = tile_pattern::generate_candidates(id);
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

    state.trees().clone()
}
