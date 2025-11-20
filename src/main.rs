use crate::solver::solve;
use anyhow::Context;
use rayon::iter::{IntoParallelIterator, ParallelIterator as _};
use std::process::Command;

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
        let mut loaded_trees = io::load(PATH).context("Failed to load trees")?;
        println!("Initial score: {}", solver::calc_score_all(&loaded_trees));

        let mut result = (1..=200)
            .into_par_iter()
            .map(|id| {
                solve(
                    id,
                    std::time::Duration::from_secs(id as u64 * 10),
                    loaded_trees.get(id - 1).cloned(),
                    false,
                )
            })
            .collect::<Vec<_>>();

        result.sort_unstable_by_key(|result| result.len());

        for trees in result.iter() {
            let id = trees.len();
            loaded_trees[id - 1] = trees.clone();
        }

        println!("Final score: {}", solver::calc_score_all(&loaded_trees));

        io::save(TEMP_PATH, &loaded_trees).context("Failed to save trees")?;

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
