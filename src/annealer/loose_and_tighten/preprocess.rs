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

    Square::new(Vec2::new(center_x, center_y), l0)
}

pub(super) fn select_target_point(square: &Square, n: usize, rng: &mut impl Rng) -> Vec2 {
    const ALPHA: i32 = 4;

    // Nが小さければまんべんなく、大きければ端を重点的に選ぶようにする
    let a = sigmoid(n);
    let b = 1.0 - a;

    loop {
        let x = rng.random_range(square.min_x..square.max_x);
        let y = rng.random_range(square.min_y..square.max_y);
        let p = Vec2::new(x, y);
        let dx = (x - square.center.x).abs();
        let dy = (y - square.center.y).abs();
        let d = dx.max(dy);
        let r = d / square.half_l;

        assert!(0.0 <= r && r <= 1.0, "r = {}", r);
        let w = r.powi(ALPHA);

        if rng.random_bool(a + b * w) {
            return p;
        }
    }
}

fn sigmoid(n: usize) -> f64 {
    1.0 / (1.0 + (9.0f64.powf((n as f64 - 50.0) / 20.0)))
}

pub(super) fn scale_square(n: usize, square: &Square, rng: &mut impl Rng) -> Square {
    let scale = if n <= 40 {
        rng.random_range(1.05f64..1.2)
    } else {
        rng.random_range(1.025f64..1.1)
    };
    square.scale(scale)
}

pub(super) fn choose_trees_to_remove(trees: &[Tree], target_point: &Vec2) -> [usize; 2] {
    let dists_sq = trees
        .iter()
        .map(|t| {
            let dist_sq = t
                .calc_points()
                .iter()
                .map(|p| p.dist_sq(target_point))
                .min_by_key(|&d| OrderedFloat(d))
                .unwrap();
            dist_sq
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

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_sigmoid() {
        const EPS: f64 = 1e-6;
        assert!((sigmoid(1) - 0.995427901).abs() < EPS);
        assert!((sigmoid(30) - 0.9).abs() <= EPS);
        assert!((sigmoid(40) - 0.75).abs() <= EPS);
        assert!((sigmoid(50) - 0.5).abs() <= EPS);
        assert!((sigmoid(60) - 0.25).abs() <= EPS);
        assert!((sigmoid(70) - 0.1).abs() <= EPS);
        assert!((sigmoid(150) - 1.69348E-05).abs() <= EPS);
        assert!((sigmoid(200) - 6.96917E-08).abs() <= EPS);
    }
}
