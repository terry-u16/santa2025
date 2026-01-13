mod target_point;

use crate::{
    common::{geo2d::Vec2, util::ChangeMinMax as _},
    symmetric_annealer::loose_and_tighten::Square,
    tree::Tree,
};
use itertools::Itertools;
use ordered_float::OrderedFloat;
use rand::{Rng, seq::SliceRandom as _};
use std::cmp::Reverse;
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
    } else if n <= 80 {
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
    rng: &mut impl Rng,
) -> Vec<usize> {
    let n = trees.len() / 2;
    let mut graph = vec![vec![]; n];

    for i in 0..n {
        for j in (i + 1)..n {
            let ti0 = &trees[2 * i];
            let ti1 = &trees[2 * i + 1];
            let tj0 = &trees[2 * j];
            let tj1 = &trees[2 * j + 1];
            const THRESHOLD: f64 = 0.05;

            if ti0.is_neighbor_of(tj0, THRESHOLD)
                || ti0.is_neighbor_of(tj1, THRESHOLD)
                || ti1.is_neighbor_of(tj0, THRESHOLD)
                || ti1.is_neighbor_of(tj1, THRESHOLD)
            {
                graph[i].push(j);
                graph[j].push(i);
            }
        }
    }

    let mut dists_from_target = Vec::with_capacity(n);

    for i in 0..n {
        let tree0 = &trees[2 * i];
        let tree1 = &trees[2 * i + 1];
        let dist_sq = tree0
            .calc_dist_sq_from_tree_convex_to_point(target_point)
            .min(tree1.calc_dist_sq_from_tree_convex_to_point(target_point));
        dists_from_target.push(dist_sq);
    }

    // popしていきたいので逆順にソート
    // 凸包と近似しているので、距離0の点が複数ある可能性に注意
    let mut init_points = (0..n).collect_vec();
    init_points.shuffle(rng);
    init_points.sort_by_key(|&i| Reverse(OrderedFloat(dists_from_target[i])));

    let mut result = vec![];
    let mut candidates = vec![];

    // BFSっぽく乱択
    while result.len() < remove_count {
        while candidates.is_empty() {
            let next = init_points.pop().unwrap();

            if !result.contains(&next) {
                candidates.push(next);
            }
        }

        let i = rng.random_range(0..candidates.len());
        let v = candidates.swap_remove(i);
        result.push(v);

        for &u in &graph[v] {
            if !result.contains(&u) && !candidates.contains(&u) {
                candidates.push(u);
            }
        }
    }

    result.sort_unstable();
    result
}
