use crate::{
    common::geo2d::Vec2,
    tile_pattern::{self, Pos, Tile, TileConfig},
    tree::Tree,
};
use ordered_float::OrderedFloat;
use std::f64::consts::PI;

const OFFSET: usize = 100;

pub fn generate(n: usize) -> Vec<Vec<Tree>> {
    assert!(n % 2 == 0);

    let theta156 = 21.7f64.to_radians();
    let theta168 = 12.3f64.to_radians();
    let mut candidates = vec![];

    let type_cands = [false, true];

    for is_type168 in type_cands {
        let theta = if is_type168 { theta168 } else { theta156 };

        for row_count in (1..=9).rev() {
            let odd_tiles = generate_odd_col(n, row_count);
            let odd_config = TileConfig::from_theta(theta, is_type168);
            let odd_trees = offset_trees(tile_pattern::tile_trees(&odd_tiles, &odd_config));
            candidates.push(odd_trees);

            let even_tiles = generate_even_col(n, row_count);
            let even_config = TileConfig::from_theta(theta, is_type168);
            let even_trees = offset_trees(tile_pattern::tile_trees(&even_tiles, &even_config));
            candidates.push(even_trees);
        }
    }

    let scores = candidates
        .iter()
        .map(|trees| calc_score(trees))
        .collect::<Vec<_>>();
    let mut indices = (0..candidates.len()).collect::<Vec<_>>();
    indices.sort_unstable_by_key(|&i| OrderedFloat(scores[i]));

    let result = indices
        .iter()
        .map(|&i| candidates[i].clone())
        .collect::<Vec<_>>();
    result
}

fn generate_odd_col(n: usize, row_count: usize) -> Vec<Tile> {
    let mut tiles = vec![];
    let mut remaining = n;

    // col = 0
    {
        for row in 0..row_count {
            tiles.push(Tile::Ordinal(Pos::new(OFFSET, row)));
            tiles.push(Tile::Rotated(Pos::new(OFFSET, row_count - row - 1)));
            remaining -= 2;

            if remaining == 0 {
                return tiles;
            }
        }
    }

    for col in 1.. {
        for row in 0..row_count {
            tiles.push(Tile::Rotated(Pos::new(OFFSET - col, row)));
            tiles.push(Tile::Ordinal(Pos::new(OFFSET + col, row_count - row - 1)));
            remaining -= 2;

            if remaining == 0 {
                return tiles;
            }

            tiles.push(Tile::Ordinal(Pos::new(OFFSET - col, row)));
            tiles.push(Tile::Rotated(Pos::new(OFFSET + col, row_count - row - 1)));
            remaining -= 2;

            if remaining == 0 {
                return tiles;
            }
        }
    }

    unreachable!();
}

fn generate_even_col(n: usize, row_count: usize) -> Vec<Tile> {
    let mut tiles = vec![];
    let mut remaining = n;

    for col in 0.. {
        for row in 0..row_count {
            tiles.push(Tile::Rotated(Pos::new(OFFSET - col - 1, row)));
            tiles.push(Tile::Ordinal(Pos::new(OFFSET + col, row_count - row - 1)));
            remaining -= 2;

            if remaining == 0 {
                return tiles;
            }

            tiles.push(Tile::Ordinal(Pos::new(OFFSET - col - 1, row)));
            tiles.push(Tile::Rotated(Pos::new(OFFSET + col, row_count - row - 1)));
            remaining -= 2;

            if remaining == 0 {
                return tiles;
            }
        }
    }

    unreachable!();
}

fn offset_trees(mut trees: Vec<Tree>) -> Vec<Tree> {
    let n = trees.len();
    let x_sum = trees.iter().map(|t| t.center().x).sum::<f64>();
    let y_sum = trees.iter().map(|t| t.center().y).sum::<f64>();
    let x_avg = x_sum / n as f64;
    let y_avg = y_sum / n as f64;
    let offset = -Vec2::new(x_avg, y_avg);

    for i in 0..n / 2 {
        let tree0 = &trees[2 * i];
        let tree0 = Tree::new(tree0.center() + offset, tree0.rotation());
        trees[2 * i] = tree0;
        trees[2 * i + 1] = Tree::new(-tree0.center(), tree0.rotation() + PI);
    }

    trees
}

fn calc_score(trees: &Vec<Tree>) -> f64 {
    let min_x = trees
        .iter()
        .map(|t| t.min_x())
        .fold(f64::INFINITY, f64::min);
    let max_x = trees
        .iter()
        .map(|t| t.max_x())
        .fold(f64::NEG_INFINITY, f64::max);
    let min_y = trees
        .iter()
        .map(|t| t.min_y())
        .fold(f64::INFINITY, f64::min);
    let max_y = trees
        .iter()
        .map(|t| t.max_y())
        .fold(f64::NEG_INFINITY, f64::max);

    let lx = max_x - min_x;
    let ly = max_y - min_y;

    (lx - ly).abs()
}
