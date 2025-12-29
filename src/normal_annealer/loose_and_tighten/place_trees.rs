mod mcmc;

use crate::{
    common::geo2d::Vec2,
    normal_annealer::loose_and_tighten::Square,
    tree::{Tree, TreeSet},
};
use anyhow::Result;
use rand::Rng;

pub(super) fn place_trees(
    mut trees: Vec<Tree>,
    target_point: Vec2,
    square: &Square,
    remove_count: usize,
    rng: &mut impl Rng,
) -> Result<Vec<Tree>> {
    let sampled_trees =
        mcmc::sample_candidates(trees.clone(), target_point, remove_count, square, rng)?;
    let tree_set = TreeSet::new(sampled_trees);
    let new_trees = tree_set.calc_placement_combination(remove_count)?;
    trees.extend_from_slice(&new_trees);
    Ok(trees)
}
