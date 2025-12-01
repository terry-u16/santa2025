use std::process::Command;

use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use tempfile::{NamedTempFile};

use crate::{
    annealer,
    io::{self, SUBMISSION_PATH},
};

pub fn run_debug() -> anyhow::Result<()> {
    let id = 171;
    let mut trees = io::load(SUBMISSION_PATH)?;

    let mut rng = Pcg64Mcg::from_os_rng();
    let new_trees = annealer::loose_and_tighten::run(&trees[id - 1], &mut rng);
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
