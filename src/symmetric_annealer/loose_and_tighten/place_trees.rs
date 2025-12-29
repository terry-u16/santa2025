mod mcmc;

use std::f64::consts::PI;

use crate::{
    common::geo2d::Vec2,
    symmetric_annealer::loose_and_tighten::Square,
    tree::{self, Tree, TreeSet},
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
    let new_trees = calc_placement_combination(&tree_set, remove_count)?;

    for tree0 in new_trees.iter() {
        let tree1 = Tree::new(-tree0.center(), tree0.rotation() + PI);
        trees.push(tree0.clone());
        trees.push(tree1);
    }

    Ok(trees)
}

fn calc_placement_combination(tree_set: &TreeSet, remove_count: usize) -> Result<Vec<Tree>> {
    let collision_pairs = enumerate_collision_pairs(tree_set);

    if remove_count <= 4 {
        tree::combination::solve_k_clique(tree_set.trees(), collision_pairs, remove_count)
            .ok_or_else(|| anyhow::anyhow!("Failed to solve k-clique"))
    } else {
        tree::combination::solve_mis_by_or_tools(tree_set.trees(), collision_pairs, remove_count)
    }
}

pub fn enumerate_collision_pairs(tree_set: &TreeSet) -> Vec<[usize; 2]> {
    let mut pairs = vec![];

    for i in 0..tree_set.len() {
        let tree0 = &tree_set[i];
        let tree1 = Tree::new(-tree0.center(), tree0.rotation() + PI);

        let mut indices0 = tree_set.enumerate_collision_indices(tree0, Some(i));
        let indices1 = tree_set.enumerate_collision_indices(&tree1, Some(i));
        indices0.extend(indices1);
        indices0.sort_unstable();
        indices0.dedup();

        pairs.extend(indices0.into_iter().filter(|&j| j > i).map(|j| [i, j]));
    }

    pairs
}
