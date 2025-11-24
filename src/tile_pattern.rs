//! 敷き詰めパターンを求めるモジュール
use crate::{
    common::{
        geo2d::Vec2,
        util::{binary_search_f64, ternary_search_f64},
    },
    tree::Tree,
};
use std::f64::consts::{FRAC_PI_2, PI};

const EPS: f64 = 1e-6;

pub fn calc_best_config(tiles: &[Tile]) -> TileConfig {
    const DELTA: f64 = 1e-2;

    let mut best_theta = 0.0;
    let mut best_score = f64::INFINITY;

    let mut theta = 0.0;

    while theta < FRAC_PI_2 {
        let config = TileConfig::from_theta(theta);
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
        calc_score(tiles, TileConfig::from_theta(prev_theta))
    } else {
        f64::INFINITY
    };
    let next_score = if next_theta <= FRAC_PI_2 {
        calc_score(tiles, TileConfig::from_theta(next_theta))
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
        |theta| calc_score(tiles, TileConfig::from_theta(theta)),
        EPS,
    );

    let config = TileConfig::from_theta(best_theta);
    config
}

pub fn tile_trees(tiles: &[Tile], config: &TileConfig) -> Vec<Tree> {
    let mut trees = vec![];

    for tile in tiles.iter() {
        trees.push(config.place_tree(tile));
    }

    // 重心を原点に移動
    let sum = trees.iter().fold(Vec2::ZERO, |acc, t| acc + t.center());
    let center = sum / (trees.len() as f64);

    for tree in trees.iter_mut() {
        let new_center = tree.center() - center;
        *tree = Tree::new(new_center, tree.rotation());
    }

    trees
}

fn calc_score(tiles: &[Tile], config: TileConfig) -> f64 {
    let trees = tile_trees(tiles, &config);
    let min_x = trees
        .iter()
        .map(|t| t.center().x)
        .fold(f64::INFINITY, |a, b| a.min(b));
    let max_x = trees
        .iter()
        .map(|t| t.center().x)
        .fold(f64::NEG_INFINITY, |a, b| a.max(b));
    let min_y = trees
        .iter()
        .map(|t| t.center().y)
        .fold(f64::INFINITY, |a, b| a.min(b));
    let max_y = trees
        .iter()
        .map(|t| t.center().y)
        .fold(f64::NEG_INFINITY, |a, b| a.max(b));
    let width = max_x - min_x;
    let height = max_y - min_y;
    let length = width.max(height);
    let score = length * length;
    score
}

fn calc_x_half_offset(theta: f64) -> f64 {
    assert!(0.0 <= theta && theta <= std::f64::consts::FRAC_PI_2);
    let sin = theta.sin();
    let cos = theta.cos();
    -0.15 * cos + 0.2 * sin
}

fn calc_y_half_offset(theta: f64, x_half_offset: f64) -> f64 {
    let tree0 = Tree::new(Vec2::ZERO, theta);
    let y = binary_search_f64(
        2.0,
        0.0,
        |y| {
            let tree1 = Tree::new(Vec2::new(x_half_offset, y), theta + PI);
            !tree0.collides(&tree1)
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
    let x = binary_search_f64(
        2.0,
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

fn calc_y_offset(theta: f64, x_half_offset: f64, y_half_offset: f64) -> f64 {
    let trees = [
        Tree::new(Vec2::ZERO, theta),
        Tree::new(Vec2::new(x_half_offset, y_half_offset), theta + PI),
    ];
    let y = binary_search_f64(
        3.0,
        0.0,
        |y| {
            let tree2 = Tree::new(Vec2::new(0.0, y), theta);
            !trees.iter().any(|t| t.collides(&tree2))
        },
        EPS,
    );
    y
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
    fn from_theta(theta: f64) -> Self {
        let x_half_offset = calc_x_half_offset(theta);
        let y_half_offset = calc_y_half_offset(theta, x_half_offset);
        let y_offset = calc_y_offset(theta, x_half_offset, y_half_offset);
        let x_offset = calc_x_offset(theta, x_half_offset, y_half_offset, y_offset);

        Self {
            x_offset,
            y_offset,
            x_half_offset,
            y_half_offset,
            theta,
        }
    }

    fn place_tree(&self, tile: &Tile) -> Tree {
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
