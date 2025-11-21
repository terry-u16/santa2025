use crate::{solver::solve, tree::Tree};
use anyhow::Context;
use itertools::Itertools;
use std::{
    process::Command,
    sync::{Arc, Mutex},
};

#[allow(dead_code)]
mod annealing;
#[allow(dead_code)]
mod geo2d;
mod io;
#[allow(dead_code)]
mod random;
mod solver;
mod tree;
#[allow(dead_code)]
mod util;

fn main() -> anyhow::Result<()> {
    const PATH: &str = "data/submission.csv";
    const TEMP_PATH: &str = "data/submission_temp.csv";

    loop {
        let now = time::OffsetDateTime::now_local().unwrap();
        println!("[{}] Start solving...", now);
        let loaded_trees = io::load(PATH).context("Failed to load trees")?;
        println!("Initial score: {}", solver::calc_score_all(&loaded_trees));

        for i in 0..200 {
            println!(
                "id: {:0>3} | {:.5}",
                i + 1,
                solver::calc_score(&loaded_trees[i])
            );
        }

        let trees = run_single(&loaded_trees)?;

        println!("Final score: {}", solver::calc_score_all(&trees));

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

fn run_single(loaded_trees: &Vec<Vec<tree::Tree>>) -> anyhow::Result<Vec<Vec<tree::Tree>>> {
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
                        let ts = solve(id, std::time::Duration::from_secs(id as u64 * 10), ts, false);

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
