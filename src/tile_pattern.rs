//! 敷き詰めパターンを求めるモジュール
use itertools::Itertools as _;
use ordered_float::OrderedFloat;

use crate::{
    common::{
        geo2d::Vec2,
        util::{binary_search_f64, ternary_search_f64},
    },
    normal_annealer,
    tree::Tree,
};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

const EPS: f64 = 1e-6;

pub fn generate_candidates(id: usize) -> Vec<Vec<Tree>> {
    let mut candidates = vec![];
    const CANDIDATE_COUNT: usize = 2;

    for side in [true, false] {
        for col_len in 1..=id {
            let trees = gen_tree_rowwise(id, col_len, side);
            let score = normal_annealer::single::calc_actual_score(&trees);
            candidates.push((trees, score));
        }

        for row_len in 1..=id {
            let trees = gen_tree_colwise(id, row_len, side);
            let score = normal_annealer::single::calc_actual_score(&trees);
            candidates.push((trees, score));
        }
    }

    candidates.sort_unstable_by_key(|&(_, score)| OrderedFloat(score));

    candidates
        .into_iter()
        .take(CANDIDATE_COUNT)
        .map(|(trees, _)| trees)
        .collect_vec()
}

fn gen_tree_rowwise(count: usize, col_len: usize, side: bool) -> Vec<Tree> {
    let mut remaining = count;
    let mut tiles = vec![];

    for row in 0.. {
        for col in 0..col_len {
            if row % 2 == 0 {
                tiles.push(Tile::Ordinal(Pos::new(col, row / 2)));
            } else {
                tiles.push(Tile::Rotated(Pos::new(col, row / 2)));
            }

            remaining -= 1;

            if remaining == 0 {
                let config = calc_best_config(&tiles, side);
                let mut trees = tile_trees(&tiles, &config);
                trees.sort_unstable_by_key(|t| {
                    (OrderedFloat(t.center().y), OrderedFloat(t.center().x))
                });
                return trees;
            }
        }
    }

    unreachable!();
}

pub fn gen_tree_colwise(count: usize, row_len: usize, side: bool) -> Vec<Tree> {
    let mut remaining = count;
    let mut tiles = vec![];

    for col in 0.. {
        for row in 0..row_len {
            if col % 2 == 0 {
                tiles.push(Tile::Ordinal(Pos::new(col / 2, row)));
            } else {
                tiles.push(Tile::Rotated(Pos::new(col / 2, row)));
            }

            remaining -= 1;

            if remaining == 0 {
                let config = calc_best_config(&tiles, side);
                let mut trees = tile_trees(&tiles, &config);
                trees.sort_unstable_by_key(|t| {
                    (OrderedFloat(t.center().x), OrderedFloat(t.center().y))
                });
                return trees;
            }
        }
    }

    unreachable!();
}

pub fn calc_best_config(tiles: &[Tile], side: bool) -> TileConfig {
    const DELTA: f64 = 1e-2;

    let mut best_theta = 0.0;
    let mut best_score = f64::INFINITY;

    let mut theta = 0.0;

    while theta < FRAC_PI_4 {
        let config = TileConfig::from_theta(theta, side);
        let score = calc_score(tiles, config);

        if score < best_score {
            best_score = score;
            best_theta = theta;
        }

        theta += DELTA;
    }

    let prev_theta = best_theta - DELTA;
    let next_theta = best_theta + DELTA;

    let prev_score = if prev_theta >= 0.0 {
        calc_score(tiles, TileConfig::from_theta(prev_theta, side))
    } else {
        f64::INFINITY
    };
    let next_score = if next_theta <= FRAC_PI_2 {
        calc_score(tiles, TileConfig::from_theta(next_theta, side))
    } else {
        f64::INFINITY
    };

    let (left, right) = if prev_score < next_score {
        (prev_theta, best_theta)
    } else {
        (best_theta, next_theta)
    };

    let best_theta = ternary_search_f64(
        left,
        right,
        |theta| calc_score(tiles, TileConfig::from_theta(theta, side)),
        EPS,
    );

    let config = TileConfig::from_theta(best_theta, side);
    config
}

pub fn tile_trees(tiles: &[Tile], config: &TileConfig) -> Vec<Tree> {
    let mut trees = vec![];

    for tile in tiles.iter() {
        trees.push(config.place_tree(tile));
    }

    // min_x, min_yを原点に合わせる
    let min_x = trees
        .iter()
        .map(|t| t.min_x())
        .fold(f64::INFINITY, f64::min);
    let min_y = trees
        .iter()
        .map(|t| t.min_y())
        .fold(f64::INFINITY, f64::min);
    let dv = -Vec2::new(min_x, min_y);

    for tree in trees.iter_mut() {
        let new_center = tree.center() + dv;
        *tree = Tree::new(new_center, tree.rotation());
    }

    trees
}

pub fn calc_score(tiles: &[Tile], config: TileConfig) -> f64 {
    let trees = tile_trees(tiles, &config);
    let min_x = trees
        .iter()
        .map(|t| t.min_x())
        .fold(f64::INFINITY, |a, b| a.min(b));
    let max_x = trees
        .iter()
        .map(|t| t.max_x())
        .fold(f64::NEG_INFINITY, |a, b| a.max(b));
    let min_y = trees
        .iter()
        .map(|t| t.min_y())
        .fold(f64::INFINITY, |a, b| a.min(b));
    let max_y = trees
        .iter()
        .map(|t| t.max_y())
        .fold(f64::NEG_INFINITY, |a, b| a.max(b));
    let width = max_x - min_x;
    let height = max_y - min_y;
    let length = width.max(height);
    let score = length * length / (tiles.len() as f64);
    score
}

fn calc_x_half_offset(theta: f64, side: bool) -> f64 {
    assert!(0.0 <= theta && theta <= std::f64::consts::FRAC_PI_2);
    let sin = theta.sin();
    let cos = theta.cos();
    let sign = if side { 1.0 } else { -1.0 };
    sign * 0.15 * cos + 0.2 * sin + EPS
}

fn calc_y_half_offset(theta: f64, x_half_offset: f64) -> f64 {
    let tree0 = Tree::new(Vec2::ZERO, theta);
    let sin = theta.sin();
    let cos = theta.cos();
    let y = binary_search_f64(
        2.0,
        0.0,
        |y| {
            let tree1 = Tree::new(Vec2::new(x_half_offset, y), theta + PI);
            let tree2 = Tree::new(Vec2::new(0.0, -0.15 * sin + 0.2 * cos + y), theta);
            !tree0.collides(&tree1) && !tree0.collides(&tree2)
        },
        EPS,
    );
    y
}

fn calc_x_offset(theta: f64, x_half_offset: f64, y_half_offset: f64, y_offset: f64) -> f64 {
    // 斜めに当たるケースも注意しないとダメ
    let trees = [
        Tree::new(Vec2::ZERO, theta),
        Tree::new(Vec2::new(x_half_offset, y_half_offset), theta + PI),
        Tree::new(Vec2::new(0.0, y_offset), theta),
        Tree::new(
            Vec2::new(x_half_offset, y_offset + y_half_offset),
            theta + PI,
        ),
    ];

    // 単調性はなさそうなので全探索チックに
    let mut x_ok = 2.0;

    for xi in 0..=200 {
        let x = xi as f64 * 0.01;
        let tree1 = Tree::new(Vec2::new(x, y_offset), theta);
        let tree2 = Tree::new(Vec2::new(x + x_half_offset, y_half_offset), theta + PI);

        if trees
            .iter()
            .all(|t| !t.collides(&tree1) && !t.collides(&tree2))
        {
            x_ok = x;
            break;
        }
    }

    let x = binary_search_f64(
        x_ok,
        0.0,
        |x| {
            let tree1 = Tree::new(Vec2::new(x, y_offset), theta);
            let tree2 = Tree::new(Vec2::new(x + x_half_offset, y_half_offset), theta + PI);
            !trees.iter().any(|t| t.collides(&tree1)) && !trees.iter().any(|t| t.collides(&tree2))
        },
        EPS,
    );
    x
}

fn calc_y_offset(theta: f64, y_half_offset: f64, side: bool) -> f64 {
    let sin = theta.sin();
    let cos = theta.cos();
    let sign = if side { 1.0 } else { -1.0 };
    sign * -0.15 * sin + 0.2 * cos + y_half_offset
}

/// タイルの敷き詰め設定
#[derive(Debug, Clone, Copy)]
pub struct TileConfig {
    pub x_offset: f64,
    pub y_offset: f64,
    pub x_half_offset: f64,
    pub y_half_offset: f64,
    pub theta: f64,
}

impl TileConfig {
    pub fn from_theta(theta: f64, side: bool) -> Self {
        let x_half_offset = calc_x_half_offset(theta, side);
        let y_half_offset = calc_y_half_offset(theta, x_half_offset);
        let y_offset = calc_y_offset(theta, y_half_offset, side);
        let x_offset = calc_x_offset(theta, x_half_offset, y_half_offset, y_offset);

        Self {
            x_offset,
            y_offset,
            x_half_offset,
            y_half_offset,
            theta,
        }
    }

    pub fn place_tree(&self, tile: &Tile) -> Tree {
        match tile {
            Tile::Ordinal(pos) => {
                let x = pos.x as f64 * self.x_offset;
                let y = pos.y as f64 * self.y_offset;
                Tree::new(Vec2::new(x, y), self.theta)
            }
            Tile::Rotated(pos) => {
                let x = pos.x as f64 * self.x_offset + self.x_half_offset;
                let y = pos.y as f64 * self.y_offset + self.y_half_offset;
                Tree::new(Vec2::new(x, y), self.theta + PI)
            }
        }
    }
}

/// タイルの種類
#[derive(Debug, Clone, Copy)]
pub enum Tile {
    /// 180°回転なし
    Ordinal(Pos),
    /// 180°回転あり
    Rotated(Pos),
}

/// タイル内の位置
#[derive(Debug, Clone, Copy)]
pub struct Pos {
    pub x: usize,
    pub y: usize,
}

impl Pos {
    pub fn new(x: usize, y: usize) -> Self {
        Self { x, y }
    }
}
