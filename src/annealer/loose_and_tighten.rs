mod loose;
mod place_trees;
mod preprocess;

use crate::{common::geo2d::Vec2, tree::Tree};
use anyhow::Result;
use rand::Rng;

pub fn run(trees: &[Tree], rng: &mut impl Rng) -> Result<Vec<Tree>> {
    let square = preprocess::gen_square(trees);
    let target_point = preprocess::select_target_point(&square, rng);
    let trees_to_remove = preprocess::choose_trees_to_remove(trees, &target_point);
    eprintln!(
        "{}",
        (target_point - Vec2::new(square.min_x, square.min_y)) / (square.half_l * 2.0)
    );
    let square = preprocess::scale_square(&square);

    let trees = loose::run(&trees, square, target_point, trees_to_remove, rng);
    let trees = match place_trees::place_trees(trees.clone(), target_point, rng) {
        Ok(trees) => trees,
        Err(e) => {
            eprintln!("Failed to place trees: {}", e);
            trees
        }
    };

    Ok(trees)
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

    fn scale(&self, scale: f64) -> Self {
        let half_l = self.half_l * scale;
        let min_x = self.center.x - half_l;
        let max_x = self.center.x + half_l;
        let min_y = self.center.y - half_l;
        let max_y = self.center.y + half_l;

        Self {
            min_x,
            max_x,
            min_y,
            max_y,
            center: self.center,
            half_l,
        }
    }
}
