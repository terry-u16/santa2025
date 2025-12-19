mod maximum_independent_set;
mod mcmc;

use crate::{annealer::loose_and_tighten::Square, common::geo2d::Vec2, tree::Tree};
use anyhow::Result;
use rand::Rng;

pub(super) fn place_trees(
    mut trees: Vec<Tree>,
    target_point: Vec2,
    square: &Square,
    remove_count: usize,
    rng: &mut impl Rng,
) -> Result<Vec<Tree>> {
    let (sampled_trees, collision_pairs) =
        mcmc::sample_candidates(trees.clone(), target_point, remove_count, square, rng)?;
    let new_trees =
        maximum_independent_set::calc_tree_placement(sampled_trees, collision_pairs, remove_count)?;
    trees.extend_from_slice(&new_trees);
    eprintln!("{} trees", trees.len());
    Ok(trees)
}
