mod loose;
mod place_trees;
mod preprocess;

use std::time::Duration;

use crate::{
    annealer::{self, Neighbors},
    common::{
        annealing::{self, SimdSelector},
        geo2d::Vec2,
    },
    io::{self, SUBMISSION_PATH},
    tree::Tree,
};
use anyhow::{Result, ensure};
use rand::Rng;

pub fn run(trees: &[Tree], high_temp: f64, low_temp: f64, rng: &mut impl Rng) -> Result<Vec<Tree>> {
    let n = trees.len();
    ensure!(n >= 3, "At least 3 trees are required");

    let mut saved_trees = io::load(SUBMISSION_PATH)?;
    saved_trees[n - 1] = trees.to_vec();

    let temp = tempfile::NamedTempFile::new()?;
    io::save(temp.path(), &saved_trees)?;
    std::process::Command::new("uv")
        .args(&[
            "run",
            "py/vis.py",
            "-s",
            temp.path().to_str().unwrap(),
            "-i",
            trees.len().to_string().as_str(),
        ])
        .status()?;

    let square = preprocess::gen_square(trees);
    let target_point = preprocess::select_target_point(trees, &square, rng);
    let remove_count = rng.random_range(2..=((n + 1) / 2).min(4));
    eprintln!("Removing {} trees", remove_count);
    let trees_to_remove = preprocess::choose_trees_to_remove(trees, &target_point, remove_count);
    let square = preprocess::scale_square(n, &square, rng);

    let trees = loose::run(
        &trees,
        square,
        target_point,
        trees_to_remove,
        high_temp,
        low_temp,
        rng,
    );
    let trees = place_trees::place_trees(trees.clone(), target_point, &square, remove_count, rng)?;

    saved_trees[n - 1] = trees.clone();

    let temp = tempfile::NamedTempFile::new()?;
    io::save(temp.path(), &saved_trees)?;
    std::process::Command::new("uv")
        .args(&[
            "run",
            "py/vis.py",
            "-s",
            temp.path().to_str().unwrap(),
            "-i",
            trees.len().to_string().as_str(),
        ])
        .status()?;

    let n = trees.len();
    let env = annealer::Env::new(n, high_temp, low_temp);
    let state = annealer::State::new(&env, trees);

    let (state, _stats) = annealing::run_annealing::<Neighbors, SimdSelector, 128>(
        &env,
        state,
        env.start_temp,
        env.end_temp,
        Duration::from_millis(n as u64 * 100),
        rng.random(),
    );

    //eprintln!("{}", stats);

    Ok(state.trees().clone())
}

#[derive(Debug, Clone, Copy)]
struct Square {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    center: Vec2,
    half_l: f64,
}

impl Square {
    fn new(center: Vec2, l: f64) -> Self {
        let half_l = l / 2.0;
        let min_x = center.x - half_l;
        let max_x = center.x + half_l;
        let min_y = center.y - half_l;
        let max_y = center.y + half_l;

        Self {
            min_x,
            max_x,
            min_y,
            max_y,
            center,
            half_l,
        }
    }

    fn scale(&self, scale: f64) -> Self {
        let half_l = self.half_l * scale;
        let min_x = self.center.x - half_l;
        let max_x = self.center.x + half_l;
        let min_y = self.center.y - half_l;
        let max_y = self.center.y + half_l;

        Self {
            min_x,
            max_x,
            min_y,
            max_y,
            center: self.center,
            half_l,
        }
    }

    fn contains(&self, tree: &Tree) -> bool {
        tree.min_x() >= self.min_x
            && tree.max_x() <= self.max_x
            && tree.min_y() >= self.min_y
            && tree.max_y() <= self.max_y
    }
}
