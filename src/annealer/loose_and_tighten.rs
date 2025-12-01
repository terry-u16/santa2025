mod preprocess;
use crate::{common::geo2d::Vec2, tree::Tree};
use rand::Rng;

pub fn run(trees: &[Tree], rng: &mut impl Rng) -> Vec<Tree> {
    let square = preprocess::gen_square(trees);
    let target_point = preprocess::select_target_point(&square, rng);
    let trees_to_remove = preprocess::choose_trees_to_remove(trees, &target_point, rng);
    eprintln!(
        "{}",
        (target_point - Vec2::new(square.min_x, square.min_y)) / (square.half_l * 2.0)
    );

    let mut trees = trees.to_vec();
    trees.remove(trees_to_remove[1]);
    trees.remove(trees_to_remove[0]);

    trees
}

#[derive(Debug, Clone, Copy)]
struct Square {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    center: Vec2,
    half_l: f64,
}

impl Square {
    fn new(center: Vec2, l: f64) -> Self {
        let half_l = l / 2.0;
        let min_x = center.x - half_l;
        let max_x = center.x + half_l;
        let min_y = center.y - half_l;
        let max_y = center.y + half_l;

        Self {
            min_x,
            max_x,
            min_y,
            max_y,
            center,
            half_l,
        }
    }
}
