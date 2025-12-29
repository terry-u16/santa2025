use crate::{
    common::geo2d::Vec2,
    symmetric_annealer::loose_and_tighten::Square,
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
) -> Result<Vec<Tree>> {
    let collision_checker = TreeSet::new(trees.clone());
    let init_tree = place_one_tree(&collision_checker, target_point, square, rng)?;

    if remove_count == 1 {
        return Ok(vec![init_tree]);
    }

    let sampled_trees = sample_mcmc(&collision_checker, init_tree, square, rng);

    let trees = shuffle_trees(rng, sampled_trees);

    Ok(trees)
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
        let tree1 = Tree::new(-p0, t0 + PI);

        if !square.contains(&tree0)
            || trees.check_collision(&tree0, None)
            || (tree0.maybe_collides_scalar(
                tree1.min_x(),
                tree1.max_x(),
                tree1.min_y(),
                tree1.max_y(),
            ) && tree0.collides(&tree1))
        {
            continue;
        }

        return Ok(tree0);
    }

    Err(anyhow::anyhow!("Failed to place one tree"))
}

fn sample_mcmc(trees: &TreeSet, init_tree: Tree, square: &Square, rng: &mut impl Rng) -> Vec<Tree> {
    const SAMPLE_COUNT: usize = 2000;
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

        let new_tree0 = Tree::new(v, theta);
        let new_tree1 = Tree::new(-v, theta + PI);

        if !square.contains(&new_tree0)
            || trees.check_collision(&new_tree0, None)
            || (new_tree0.maybe_collides_scalar(
                new_tree1.min_x(),
                new_tree1.max_x(),
                new_tree1.min_y(),
                new_tree1.max_y(),
            ) && new_tree0.collides(&new_tree1))
        {
            continue;
        }

        tree = new_tree0;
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
