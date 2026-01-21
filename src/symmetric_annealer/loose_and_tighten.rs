mod loose;
mod place_trees;
mod preprocess;

use crate::{
    common::{
        annealing::{self, SimdSelector},
        geo2d::Vec2,
    },
    symmetric_annealer,
    tree::Tree,
};
use anyhow::{Result, ensure};
use rand::Rng;
use std::{f64::consts::PI, time::Duration};

pub fn run(
    trees: &[Tree],
    high_temp: f64,
    low_temp: f64,
    duration_mul: f64,
    rng: &mut impl Rng,
) -> Result<Vec<Tree>> {
    let n = trees.len();
    ensure!(n >= 6, "At least 6 trees are required");
    ensure!(n % 2 == 0, "Number of trees must be even");

    for i in 0..n / 2 {
        let tree0 = &trees[2 * i];
        let tree1 = &trees[2 * i + 1];
        ensure!(
            tree0.center() == -tree1.center()
                && ((tree0.rotation() - tree1.rotation()).abs() - PI).abs() < 1e-9,
            "Trees at index {} and {} are not symmetric",
            2 * i,
            2 * i + 1
        );
    }

    let square = preprocess::gen_square(trees);
    let target_point = preprocess::select_target_point(trees, &square, rng);
    let remove_count = rng.random_range(1..=((n / 2 + 1) / 2).min(4));
    let trees_to_remove =
        preprocess::choose_trees_to_remove(trees, &target_point, remove_count, rng);
    let square = preprocess::scale_square(n, &square, rng);

    let trees = loose::run(
        &trees,
        square,
        target_point,
        trees_to_remove,
        high_temp,
        low_temp,
        duration_mul,
        rng,
    );

    //io::vis(&trees)?;

    let trees = place_trees::place_trees(trees.clone(), target_point, &square, remove_count, rng)?;

    //io::vis(&trees)?;

    let n = trees.len();
    let env = symmetric_annealer::single::Env::new(n, high_temp, low_temp);
    let state = symmetric_annealer::single::State::new(&env, trees).unwrap();

    let (state, _stats) =
        annealing::run_annealing::<symmetric_annealer::single::Neighbors, SimdSelector, 128>(
            &env,
            state,
            env.start_temp,
            env.end_temp,
            Duration::from_millis((n as f64 * 100.0 * duration_mul) as u64),
            rng.random(),
        );

    //println!("{}", stats);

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
