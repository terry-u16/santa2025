use std::process::Command;

use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use tempfile::NamedTempFile;

use crate::{
    annealer,
    io::{self, SUBMISSION_PATH},
};

pub fn run_debug() -> anyhow::Result<()> {
    let id = 125;
    let mut trees = io::load(SUBMISSION_PATH)?;
    let init_score = annealer::calc_score(&trees[id - 1]);
    let mut iter = 0;

    let mut rng = Pcg64Mcg::from_os_rng();
    let new_trees = loop {
        iter += 1;

        eprintln!("[Iteration {}]", iter);
        let new_trees = match annealer::loose_and_tighten::run(&trees[id - 1], &mut rng) {
            Ok(ts) => ts,
            Err(e) => {
                eprintln!("Failed to run loose_and_tighten: {}", e);
                continue;
            }
        };

        let new_score = annealer::calc_score(&new_trees);
        eprintln!("score {} -> {}", init_score, new_score);

        if new_score < init_score {
            break new_trees;
        }
    };
    trees[id - 1] = new_trees;

    let temp_file = NamedTempFile::new()?;
    io::save(temp_file.path(), &trees)?;

    Command::new("uv")
        .args(&[
            "run",
            "py/vis.py",
            "-s",
            temp_file.path().to_str().unwrap(),
            "-i",
            &id.to_string(),
        ])
        .spawn()?
        .wait()?;

    Ok(())
}
