mod target_point;

use crate::{
    common::{geo2d::Vec2, util::ChangeMinMax as _},
    symmetric_annealer::loose_and_tighten::Square,
    tree::Tree,
};
use itertools::Itertools;
use ordered_float::OrderedFloat;
use rand::Rng;
pub use target_point::select_target_point;

pub(super) fn gen_square(trees: &[Tree]) -> Square {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for tree in trees {
        min_x.change_min(tree.min_x());
        max_x.change_max(tree.max_x());
        min_y.change_min(tree.min_y());
        max_y.change_max(tree.max_y());
    }

    let center_x = (min_x + max_x) / 2.0;
    let center_y = (min_y + max_y) / 2.0;
    let l0 = (max_x - min_x).max(max_y - min_y);

    Square::new(Vec2::new(center_x, center_y), l0)
}

pub(super) fn scale_square(n: usize, square: &Square, rng: &mut impl Rng) -> Square {
    // TODO: パラメータ調整
    let scale = if n <= 15 {
        rng.random_range(1.075f64..1.15)
    } else if n <= 30 {
        rng.random_range(1.05f64..1.1)
    } else if n <= 60 {
        rng.random_range(1.03f64..1.06)
    } else if n <= 150 {
        rng.random_range(1.02f64..1.04)
    } else {
        rng.random_range(1.015f64..1.04)
    };

    square.scale(scale)
}

pub(super) fn choose_trees_to_remove(
    trees: &[Tree],
    target_point: &Vec2,
    remove_count: usize,
) -> Vec<usize> {
    let mut indices = (0..trees.len() / 2).collect_vec();
    let dists_sq = indices
        .iter()
        .map(|i| {
            let tree0 = &trees[2 * i];
            let tree1 = &trees[2 * i + 1];
            let centroid0 = tree0.center() + Tree::CENTROID.rotate(tree0.rotation());
            let centroid1 = tree1.center() + Tree::CENTROID.rotate(tree1.rotation());
            centroid0
                .dist_sq(target_point)
                .min(centroid1.dist_sq(target_point))
        })
        .collect_vec();
    indices.select_nth_unstable_by_key(remove_count, |&d| OrderedFloat(dists_sq[d]));

    let mut result = indices[..remove_count].to_vec();
    result.sort_unstable();

    result
}
