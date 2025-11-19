use crate::solver::solve;
use anyhow::Context;
use rayon::iter::{IntoParallelIterator, ParallelIterator as _};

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

    loop {
        let mut loaded_trees = io::load(PATH).context("Failed to load trees")?;
        println!("Initial score: {}", solver::calc_score_all(&loaded_trees));

        let mut result = (1..=200)
            .into_par_iter()
            .map(|id| {
                solve(
                    id,
                    std::time::Duration::from_secs(id as u64),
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

        io::save(PATH, &loaded_trees).context("Failed to save trees")?;
    }
}
