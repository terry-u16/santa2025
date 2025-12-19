use crate::{
    annealer::loose_and_tighten::Square,
    common::geo2d::Vec2,
    tree::{Tree, TreeSet},
};
use anyhow::Result;
use rand::{Rng, seq::SliceRandom as _};
use rand_distr::{Distribution as _, Normal};
use std::f64::consts::PI;

pub fn sample_candidates(
    trees: Vec<Tree>,
    target_point: Vec2,
    remove_count: usize,
    square: &Square,
    rng: &mut impl Rng,
) -> Result<(Vec<Tree>, Vec<[usize; 2]>)> {
    let collision_checker = TreeSet::new(trees.clone());
    let init_tree = place_one_tree(&collision_checker, target_point, square, rng)?;
    
    if remove_count == 1 {
        return Ok((vec![init_tree], vec![]));
    }

    eprintln!("Starting MCMC sampling...");
    let sampled_trees = sample_mcmc(&collision_checker, init_tree, square, rng);
    eprintln!("MCMC sampling done.");

    let trees = shuffle_trees(rng, sampled_trees);
    let pairs = enumerate_collision_pairs(trees.clone());

    Ok((trees, pairs))
}

fn place_one_tree(
    trees: &TreeSet,
    target_point: Vec2,
    square: &Square,
    rng: &mut impl Rng,
) -> Result<Tree> {
    const MAX_TRIALS: usize = 10000;
    const STD_DEV: f64 = 0.25;

    let xy_dist = rand_distr::Normal::new(0.0, STD_DEV)?;

    for _ in 0..MAX_TRIALS {
        let x0 = xy_dist.sample(rng) + target_point.x;
        let y0 = xy_dist.sample(rng) + target_point.y;
        let p0 = Vec2::new(x0, y0);
        let t0 = rng.random_range(0.0..2.0 * PI);
        let tree0 = Tree::new(p0, t0);

        if !square.contains(&tree0) || trees.check_collision(&tree0, None) {
            continue;
        }

        return Ok(tree0);
    }

    Err(anyhow::anyhow!("Failed to place one tree"))
}

fn sample_mcmc(trees: &TreeSet, init_tree: Tree, square: &Square, rng: &mut impl Rng) -> Vec<Tree> {
    const SAMPLE_COUNT: usize = 500;
    const INTERVAL: usize = 1000;
    const SCALE: f64 = 0.03;
    let mut tree = init_tree;
    let mut iter = 0;
    let mut samples = vec![tree];
    let xy_dist = Normal::new(0.0, SCALE).unwrap();
    let theta_dist = Normal::new(0.0, PI * SCALE).unwrap();

    loop {
        iter += 1;

        if iter % INTERVAL == 0 {
            samples.push(tree);

            if samples.len() >= SAMPLE_COUNT {
                return samples;
            }
        }

        let dx = xy_dist.sample(rng);
        let dy = xy_dist.sample(rng);
        let dtheta = theta_dist.sample(rng);
        let x = tree.center().x + dx;
        let y = tree.center().y + dy;
        let v = Vec2::new(x, y);
        let mut theta = tree.rotation() + dtheta;

        while theta > PI {
            theta -= 2.0 * PI;
        }

        while theta < -PI {
            theta += 2.0 * PI;
        }

        let new_tree = Tree::new(v, theta);

        if !square.contains(&new_tree) || trees.check_collision(&new_tree, None) {
            continue;
        }

        tree = new_tree;
    }
}

fn shuffle_trees(rng: &mut impl Rng, sampled_trees: Vec<Tree>) -> Vec<Tree> {
    let mut indices = (0..sampled_trees.len()).collect::<Vec<usize>>();
    indices.shuffle(rng);
    let trees = indices
        .iter()
        .map(|&i| sampled_trees[i].clone())
        .collect::<Vec<Tree>>();
    trees
}

fn enumerate_collision_pairs(trees: Vec<Tree>) -> Vec<[usize; 2]> {
    let trees = TreeSet::new(trees);
    let mut pairs = vec![];

    for i in 0..trees.len() {
        let tree = &trees[i];

        let indices = trees.enumerate_collision_indices(tree, Some(i));
        pairs.extend(indices.into_iter().filter(|&j| j > i).map(|j| [i, j]));
    }

    pairs
}
