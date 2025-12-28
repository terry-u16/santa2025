use crate::{
    common::geo2d::Vec2,
    io,
    tile_pattern::{self, Pos, Tile, TileConfig},
    tree::Tree,
};
use rand::Rng;
use std::f64::consts::FRAC_PI_2;

pub(super) struct Tessellation {
    all_trees: Vec<Tree>,
    wall_trees: Vec<Tree>,
    wall_left_x: f64,
    lx: f64,
    ly: f64,
    nx: usize,
    ny: usize,
    tessellation_type: &'static str,
}

impl Tessellation {
    const MAX_N: usize = 190;
    const MIN_NX: usize = 5;
    const MAX_NX: usize = 14;
    const MIN_NY: usize = 3;
    const MAX_NY: usize = 8;
    const MIN_WIDTH_MERGIN: f64 = 0.02; // ビムサするレーン幅に追加する最小の余裕
    const MAX_WIDTH_MERGIN: f64 = 0.2; // ビムサするレーン幅に追加する最大の余裕
    const MIN_WIDTH: f64 = 0.8; // ビムサする最小レーン幅
    const MAX_WIDTH: f64 = 1.5; // ビムサする最大レーン幅

    pub fn generate(rng: &mut impl Rng) -> Self {
        let min_theta_type156 = 20.0f64.to_radians();
        let max_theta_type156 = 21.7f64.to_radians();
        let min_theta_type168 = 9.5f64.to_radians();
        let max_theta_type168 = 16.1f64.to_radians();

        loop {
            let nx = rng.random_range(Self::MIN_NX..=Self::MAX_NX);
            let ny = rng.random_range(Self::MIN_NY..=Self::MAX_NY);
            let n = 2 * nx * ny;

            if n >= Self::MAX_N {
                continue;
            }

            let tessellation_type = rng.random_bool(0.5);
            let flip = rng.random_bool(0.5);
            let theta = if tessellation_type {
                rng.random_range(min_theta_type168..=max_theta_type168)
            } else {
                rng.random_range(min_theta_type156..=max_theta_type156)
            };

            let mut trees = Self::generate_trees(nx, ny, tessellation_type, theta);

            if flip {
                trees = Self::flip_left_right(trees);
            }

            let (mut lx, mut ly) = Self::calc_lx_ly(&trees);

            if lx > ly {
                std::mem::swap(&mut lx, &mut ly);
                trees = Self::flip_xy(trees);
            }

            assert!(lx <= ly);

            let width = ly - lx;
            let width_with_mergin =
                width + rng.random_range(Self::MIN_WIDTH_MERGIN..=Self::MAX_WIDTH_MERGIN);

            if width_with_mergin < Self::MIN_WIDTH || Self::MAX_WIDTH < width_with_mergin {
                continue;
            }

            trees = Self::offset_trees(trees);
            let wall_trees = Self::get_wall_trees(&trees);
            let wall_left_x = wall_trees
                .iter()
                .map(|t| t.min_x())
                .fold(f64::INFINITY, f64::min);

            let tessellation_type = if tessellation_type {
                "type168"
            } else {
                "type156"
            };

            /*
            println!("Tree count: {}", trees.len());
            println!("Tessellation type: {}", tessellation_type);
            println!("Theta (deg): {}", theta.to_degrees());
            println!("Lx: {}", lx);
            println!("Ly: {}", ly);
            println!("Width: {}", width);
            println!("Width with margin: {}", width_with_mergin);
            println!("Wall left x: {}", wall_left_x);
            */

            //crate::io::vis(&trees);
            //crate::io::vis(&wall_trees);

            return Self {
                all_trees: trees,
                wall_trees,
                wall_left_x,
                lx: width_with_mergin,
                ly,
                nx,
                ny,
                tessellation_type,
            };
        }
    }

    fn generate_trees(nx: usize, ny: usize, tessellation_type: bool, theta: f64) -> Vec<Tree> {
        let mut tiles = vec![];

        for y in 0..ny {
            for x in 0..nx {
                tiles.push(Tile::Ordinal(Pos::new(x, y)));
            }

            for x in 0..nx {
                tiles.push(Tile::Rotated(Pos::new(x, y)));
            }
        }

        let config = TileConfig::from_theta(theta, tessellation_type);
        let trees = tile_pattern::tile_trees(&tiles, &config);
        trees
    }

    fn calc_lx_ly(trees: &[Tree]) -> (f64, f64) {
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

        assert!(min_x.abs() < 1e-12);
        assert!(min_y.abs() < 1e-12);
        let lx = max_x - min_x;
        let ly = max_y - min_y;

        (lx, ly)
    }

    fn flip_xy(mut trees: Vec<Tree>) -> Vec<Tree> {
        for tree in trees.iter_mut() {
            let center = tree.center();
            let rotation = tree.rotation();
            let new_center = Vec2::new(center.y, center.x);
            let new_rotation = -FRAC_PI_2 - rotation;
            *tree = Tree::new(new_center, new_rotation);
        }

        trees
    }

    fn flip_left_right(mut trees: Vec<Tree>) -> Vec<Tree> {
        let max_x = trees
            .iter()
            .map(|t| t.max_x())
            .fold(f64::NEG_INFINITY, f64::max);

        for tree in trees.iter_mut() {
            let center = tree.center();
            let rotation = tree.rotation();
            let new_center = Vec2::new(max_x - center.x, center.y);
            let new_rotation = -rotation;
            *tree = Tree::new(new_center, new_rotation);
        }

        trees
    }

    fn offset_trees(mut trees: Vec<Tree>) -> Vec<Tree> {
        let max_x = trees
            .iter()
            .map(|t| t.max_x())
            .fold(f64::NEG_INFINITY, f64::max);
        let offset = Vec2::new(-max_x, 0.0);

        for tree in trees.iter_mut() {
            let center = tree.center();
            let rotation = tree.rotation();
            *tree = Tree::new(center + offset, rotation);
        }

        trees
    }

    fn get_wall_trees(trees: &[Tree]) -> Vec<Tree> {
        let max_x1 = trees
            .iter()
            .map(|t| t.max_x())
            .fold(f64::NEG_INFINITY, f64::max);
        let max_x2 = trees
            .iter()
            .map(|t| t.max_x())
            .filter(|&x| x < max_x1)
            .fold(f64::NEG_INFINITY, f64::max);

        let wall_trees = trees
            .iter()
            .filter(|t| t.max_x() == max_x1 || t.max_x() == max_x2)
            .cloned()
            .collect();
        wall_trees
    }

    pub fn all_trees(&self) -> &Vec<Tree> {
        &self.all_trees
    }

    pub fn wall_trees(&self) -> &Vec<Tree> {
        &self.wall_trees
    }

    pub fn wall_left_x(&self) -> f64 {
        self.wall_left_x
    }

    pub fn lx(&self) -> f64 {
        self.lx
    }

    pub fn ly(&self) -> f64 {
        self.ly
    }

    pub fn nx(&self) -> usize {
        self.nx
    }

    pub fn ny(&self) -> usize {
        self.ny
    }

    pub fn tessellation_type(&self) -> &str {
        self.tessellation_type
    }
}
