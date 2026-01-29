mod loose;
mod place_trees;
mod preprocess;

use crate::{
    common::{
        annealing::{self, SimdSelector},
        geo2d::Vec2,
    },
    normal_annealer::{self, single::Neighbors},
    tree::{FixedAxisConstraint, Tree},
};
use anyhow::{Result, ensure};
use rand::Rng;
use std::time::Duration;

pub fn run(
    trees: &[Tree],
    high_temp: f64,
    low_temp: f64,
    duration_mul: f64,
    constraint: Option<FixedAxisConstraint>,
    rng: &mut impl Rng,
) -> Result<Vec<Tree>> {
    let n = trees.len();
    ensure!(n >= 3, "At least 3 trees are required");

    let remove_count = rng.random_range(1..=((n + 1) / 2).min(4));
    run_with_counts(
        trees,
        high_temp,
        low_temp,
        duration_mul,
        remove_count,
        remove_count,
        constraint,
        rng,
    )
}

pub fn run_with_counts(
    trees: &[Tree],
    high_temp: f64,
    low_temp: f64,
    duration_mul: f64,
    remove_count: usize,
    add_count: usize,
    constraint: Option<FixedAxisConstraint>,
    rng: &mut impl Rng,
) -> Result<Vec<Tree>> {
    let n = trees.len();
    ensure!(n >= 3, "At least 3 trees are required");
    ensure!(remove_count >= 1, "remove_count must be >= 1");
    ensure!(remove_count < n, "remove_count must be < number of trees");
    ensure!(add_count >= 1, "add_count must be >= 1");

    let target_n = n - remove_count + add_count;

    let square = preprocess::gen_square(trees);
    let target_point = preprocess::select_target_point(trees, &square, rng);
    let trees_to_remove =
        preprocess::choose_trees_to_remove(trees, &target_point, remove_count, rng);
    let square = preprocess::scale_square(n, target_n, &square, rng);

    let trees = loose::run(
        &trees,
        square,
        target_point,
        trees_to_remove,
        high_temp,
        low_temp,
        duration_mul,
        constraint,
        rng,
    );
    let trees = place_trees::place_trees(trees.clone(), target_point, &square, add_count, rng)?;
    if let Some(constraint) = constraint {
        ensure!(
            is_feasible(&trees, constraint),
            "fixed-axis constraint violated"
        );
    }

    let n = trees.len();
    let mut env = normal_annealer::single::Env::new(n, high_temp, low_temp);
    if let Some(constraint) = constraint {
        env.set_constraint(constraint);
    }
    let state = normal_annealer::single::State::new(&env, trees);

    let (state, _stats) = annealing::run_annealing::<Neighbors, SimdSelector, 128>(
        &env,
        state,
        env.start_temp,
        env.end_temp,
        Duration::from_millis((n as f64 * 100.0 * duration_mul) as u64),
        rng.random(),
    );

    //eprintln!("{}", stats);

    let trees = state.trees().clone();
    if let Some(constraint) = constraint {
        ensure!(
            is_feasible(&trees, constraint),
            "fixed-axis constraint violated"
        );
    }
    Ok(trees)
}

fn is_feasible(trees: &[Tree], constraint: FixedAxisConstraint) -> bool {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for t in trees {
        min_x = min_x.min(t.min_x());
        max_x = max_x.max(t.max_x());
        min_y = min_y.min(t.min_y());
        max_y = max_y.max(t.max_y());
    }
    let lx = max_x - min_x;
    let ly = max_y - min_y;
    constraint.is_feasible_lens(lx, ly)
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
