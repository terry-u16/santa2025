use crate::{
    annealer::loose_and_tighten::Square,
    common::{geo2d::Vec2, simd::AlignedF64},
    tree::Tree,
};
use anyhow::{Result, bail};
use rand::Rng;
use rand_distr::Distribution as _;
use std::f64::consts::PI;

const STD_DEV: f64 = 0.25;

pub(super) fn place_trees(
    trees: Vec<Tree>,
    target_point: Vec2,
    square: &Square,
    remove_count: usize,
    rng: &mut impl Rng,
) -> Result<Vec<Tree>> {
    match remove_count {
        2 => place_trees2(trees, target_point, square, rng),
        3 => place_trees3(trees, target_point, square, rng),
        _ => unreachable!("Unsupported remove_count: {}", remove_count),
    }
}

pub(super) fn place_trees2(
    mut trees: Vec<Tree>,
    target_point: Vec2,
    square: &Square,
    rng: &mut impl Rng,
) -> Result<Vec<Tree>> {
    const MAX_TRIALS: usize = 1000;
    let xy_dist = rand_distr::Normal::new(0.0, STD_DEV)?;
    let collision_checker = CollisionChecker::new(trees.clone());
    let mut candidates: Vec<Tree> = vec![];

    for _ in 0..MAX_TRIALS {
        let x0 = xy_dist.sample(rng) + target_point.x;
        let y0 = xy_dist.sample(rng) + target_point.y;
        let p0 = Vec2::new(x0, y0);
        let t0 = rng.random_range(0.0..2.0 * PI);
        let tree0 = Tree::new(p0, t0);

        if !square.contains(&tree0) || unsafe { collision_checker.check_collision(&tree0) } {
            continue;
        }

        for i in 0..candidates.len() {
            let tree1 = &candidates[i];

            if tree1.maybe_collides_scalar(
                tree0.min_x(),
                tree0.max_x(),
                tree0.min_y(),
                tree0.max_y(),
            ) && tree1.collides(&tree0)
            {
                continue;
            }

            trees.push(tree1.clone());
            trees.push(tree0.clone());

            return Ok(trees);
        }

        candidates.push(tree0);
    }

    bail!("Failed to place trees without collision");
}

pub(super) fn place_trees3(
    mut trees: Vec<Tree>,
    target_point: Vec2,
    square: &Square,
    rng: &mut impl Rng,
) -> Result<Vec<Tree>> {
    const MAX_TRIALS: usize = 100;
    let xy_dist = rand_distr::Normal::new(0.0, STD_DEV)?;
    let collision_checker = CollisionChecker::new(trees.clone());
    let mut candidates1: Vec<Tree> = vec![];
    let mut candidates2: Vec<(Tree, Tree)> = vec![];

    for _ in 0..MAX_TRIALS {
        let x0 = xy_dist.sample(rng) + target_point.x;
        let y0 = xy_dist.sample(rng) + target_point.y;
        let p0 = Vec2::new(x0, y0);
        let t0 = rng.random_range(0.0..2.0 * PI);
        let tree0 = Tree::new(p0, t0);

        if !square.contains(&tree0) || unsafe { collision_checker.check_collision(&tree0) } {
            continue;
        }

        // 3個組が作れるか？
        for (tree1, tree2) in candidates2.iter() {
            let tree1_collides = tree1.maybe_collides_scalar(
                tree0.min_x(),
                tree0.max_x(),
                tree0.min_y(),
                tree0.max_y(),
            ) && tree1.collides(&tree0);
            let tree2_collides = tree2.maybe_collides_scalar(
                tree0.min_x(),
                tree0.max_x(),
                tree0.min_y(),
                tree0.max_y(),
            ) && tree2.collides(&tree0);

            if tree1_collides || tree2_collides {
                continue;
            }

            trees.push(tree2.clone());
            trees.push(tree1.clone());
            trees.push(tree0.clone());
            return Ok(trees);
        }

        // 2個組を作れるか？
        for tree1 in candidates1.iter() {
            if tree1.maybe_collides_scalar(
                tree0.min_x(),
                tree0.max_x(),
                tree0.min_y(),
                tree0.max_y(),
            ) && tree1.collides(&tree0)
            {
                continue;
            }

            candidates2.push((tree1.clone(), tree0.clone()));
        }

        candidates1.push(tree0);
    }

    bail!("Failed to place trees without collision");
}

#[derive(Clone)]
pub struct CollisionChecker {
    trees: Vec<Tree>,
    min_x: Vec<AlignedF64>,
    max_x: Vec<AlignedF64>,
    min_y: Vec<AlignedF64>,
    max_y: Vec<AlignedF64>,
}

impl CollisionChecker {
    pub fn new(trees: Vec<Tree>) -> Self {
        let n = trees.len();

        let mut min_x = vec![AlignedF64([f64::INFINITY; 4]); (n + 3) / 4];
        let mut max_x = vec![AlignedF64([f64::NEG_INFINITY; 4]); (n + 3) / 4];
        let mut min_y = vec![AlignedF64([f64::INFINITY; 4]); (n + 3) / 4];
        let mut max_y = vec![AlignedF64([f64::NEG_INFINITY; 4]); (n + 3) / 4];

        for (i, tree) in trees.iter().enumerate() {
            let ii = i / 4;
            let jj = i % 4;
            min_x[ii].0[jj] = tree.min_x();
            max_x[ii].0[jj] = tree.max_x();
            min_y[ii].0[jj] = tree.min_y();
            max_y[ii].0[jj] = tree.max_y();
        }

        Self {
            trees,
            min_x,
            max_x,
            min_y,
            max_y,
        }
    }

    #[target_feature(enable = "avx,avx2")]
    unsafe fn check_collision(&self, new_tree: &Tree) -> bool {
        let n_chunks = self.min_x.len();

        for chunk_index in 0..n_chunks {
            let min_x_chunk = &self.min_x[chunk_index];
            let max_x_chunk = &self.max_x[chunk_index];
            let min_y_chunk = &self.min_y[chunk_index];
            let max_y_chunk = &self.max_y[chunk_index];

            let collision_mask =
                new_tree.maybe_collides(min_x_chunk, max_x_chunk, min_y_chunk, max_y_chunk);

            if collision_mask == 0 {
                continue;
            }

            for j in 0..4 {
                let tree_index = chunk_index * 4 + j;

                if (collision_mask >> j) & 1 == 0 {
                    continue;
                }

                let other_tree = &self.trees[tree_index];

                if new_tree.collides(other_tree) {
                    return true;
                }
            }
        }

        false
    }
}
