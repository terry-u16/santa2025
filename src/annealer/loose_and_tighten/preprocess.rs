use crate::{
    annealer::loose_and_tighten::Square,
    common::{geo2d::Vec2, util::ChangeMinMax as _},
    tree::Tree,
};
use itertools::Itertools;
use ordered_float::OrderedFloat;
use rand::Rng;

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

    // 木K本分の余裕をさらに持たせる
    let k = (trees.len() as f64).sqrt();
    let area = l0 * l0 + Tree::AREA * k;
    let l1 = area.sqrt();
    eprintln!("L: {} -> {}", l0, l1);

    Square::new(Vec2::new(center_x, center_y), l1)
}

pub(super) fn select_target_point(square: &Square, rng: &mut impl Rng) -> Vec2 {
    const ALPHA: i32 = 4;

    loop {
        let x = rng.random_range(square.min_x..square.max_x);
        let y = rng.random_range(square.min_y..square.max_y);
        let p = Vec2::new(x, y);
        let dx = (x - square.center.x).abs() / square.half_l;
        let dy = (y - square.center.y).abs() / square.half_l;
        let d = dx.max(dy);
        let r = d / square.half_l;

        assert!(0.0 <= r && r <= 1.0);
        let w = r.powi(ALPHA);

        if rng.random_bool(w) {
            return p;
        }
    }
}

pub(super) fn choose_trees_to_remove(
    trees: &[Tree],
    target_point: &Vec2,
    rng: &mut impl Rng,
) -> [usize; 2] {
    let dists_sq = trees
        .iter()
        .map(|t| {
            let centroid = t.center() + Tree::CENTROID.rotate(t.rotation());
            centroid.dist_sq(target_point)
        })
        .collect_vec();
    let mut indices = (0..trees.len()).collect_vec();
    indices.select_nth_unstable_by_key(1, |&d| OrderedFloat(dists_sq[d]));

    let mut result = [indices[0], indices[1]];

    if result[0] > result[1] {
        result.swap(0, 1);
    }

    result
}
