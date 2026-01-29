pub mod bottolneck_matching;
pub mod combination;
mod convex_dist;

use crate::common::{
    geo2d::{Vec2, intersects4},
    simd::{AVX2_F64_W, AlignedF64},
};
use anyhow::Result;
use num::Integer;
use std::{arch::x86_64::*, ops::Index};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
}

/// Hard constraint for bounding-box span on a chosen axis.
///
/// In "fixed-height" mode, the constrained axis is chosen from the initial solution:
/// whichever axis (X or Y) is shorter at start is constrained thereafter.
#[derive(Debug, Clone, Copy)]
pub struct FixedAxisConstraint {
    pub axis: Axis,
    pub max_len: f64,
}

impl FixedAxisConstraint {
    pub fn from_initial_solution(trees: &[Tree]) -> Self {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        for t in trees {
            min_x = min_x.min(t.min_x());
            max_x = max_x.max(t.max_x());
            min_y = min_y.min(t.min_y());
            max_y = max_y.max(t.max_y());
        }

        let lx = max_x - min_x;
        let ly = max_y - min_y;
        if lx <= ly {
            Self {
                axis: Axis::X,
                max_len: lx,
            }
        } else {
            Self {
                axis: Axis::Y,
                max_len: ly,
            }
        }
    }

    pub fn axis_len_from_lens(&self, lx: f64, ly: f64) -> f64 {
        match self.axis {
            Axis::X => lx,
            Axis::Y => ly,
        }
    }

    pub fn is_feasible_lens(&self, lx: f64, ly: f64) -> bool {
        self.axis_len_from_lens(lx, ly) <= self.max_len
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tree {
    points_x0: [AlignedF64; Self::POINT_SIMD_COUNT],
    points_y0: [AlignedF64; Self::POINT_SIMD_COUNT],
    points_x1: [AlignedF64; Self::POINT_SIMD_COUNT],
    points_y1: [AlignedF64; Self::POINT_SIMD_COUNT],
    min_xs: [AlignedF64; Self::POINT_SIMD_COUNT],
    max_xs: [AlignedF64; Self::POINT_SIMD_COUNT],
    min_ys: [AlignedF64; Self::POINT_SIMD_COUNT],
    max_ys: [AlignedF64; Self::POINT_SIMD_COUNT],
    center: Vec2,
    rotation: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl Tree {
    const POINT_SIMD_COUNT: usize = 3;
    const ORIGINAL_POINTS_X0: [AlignedF64; Self::POINT_SIMD_COUNT] = [
        AlignedF64([0.0, 0.125, -0.125, 0.0]),
        AlignedF64([0.2, -0.2, 0.0, 0.35]),
        AlignedF64([-0.35, 0.075, 0.075, -0.075]),
    ];
    const ORIGINAL_POINTS_X1: [AlignedF64; Self::POINT_SIMD_COUNT] = [
        AlignedF64([0.125, -0.125, 0.0, 0.2]),
        AlignedF64([-0.2, 0.0, 0.35, -0.35]),
        AlignedF64([0.0, 0.075, -0.075, -0.075]),
    ];
    const ORIGINAL_POINTS_Y0: [AlignedF64; Self::POINT_SIMD_COUNT] = [
        AlignedF64([0.8, 0.5, 0.5, 0.613636363636364]),
        AlignedF64([0.25, 0.25, 0.35, 0.0]),
        AlignedF64([0.0, 0.0, -0.2, -0.2]),
    ];
    const ORIGINAL_POINTS_Y1: [AlignedF64; Self::POINT_SIMD_COUNT] = [
        AlignedF64([0.5, 0.5, 0.8, 0.25]),
        AlignedF64([0.25, 0.613636363636364, 0.0, 0.0]),
        AlignedF64([0.35, -0.2, -0.2, 0.0]),
    ];
    pub const CENTROID: Vec2 = Vec2::new(0.0, 5197.0 / 23580.0);
    const ORIGINAL_TOP: Vec2 = Vec2::new(0.0, 0.8);
    const ORIGINAL_BOTTOM: Vec2 = Vec2::new(0.0, -0.2);
    const ORIGINAL_POINTS: [Vec2; 15] = [
        Vec2::new(0.0, 0.8),
        Vec2::new(0.125, 0.5),
        Vec2::new(0.0625, 0.5),
        Vec2::new(0.2, 0.25),
        Vec2::new(0.1, 0.25),
        Vec2::new(0.35, 0.0),
        Vec2::new(0.075, 0.0),
        Vec2::new(0.075, -0.2),
        Vec2::new(-0.075, -0.2),
        Vec2::new(-0.075, 0.0),
        Vec2::new(-0.35, 0.0),
        Vec2::new(-0.1, 0.25),
        Vec2::new(-0.2, 0.25),
        Vec2::new(-0.0625, 0.5),
        Vec2::new(-0.125, 0.5),
    ];
    const ORIGINAL_CONVEX_HULL: [Vec2; 5] = [
        Vec2::new(0.0, 0.8),
        Vec2::new(-0.35, 0.0),
        Vec2::new(-0.075, -0.2),
        Vec2::new(0.075, -0.2),
        Vec2::new(0.35, 0.0),
    ];

    pub fn new(center: Vec2, rotation: f64) -> Self {
        unsafe { Self::new_inner(center, rotation) }
    }

    #[target_feature(enable = "avx,avx2,fma")]
    unsafe fn new_inner(center: Vec2, rotation: f64) -> Self {
        let (sin, cos) = rotation.sin_cos();
        let sin = _mm256_set1_pd(sin);
        let cos = _mm256_set1_pd(cos);
        let shift_x = _mm256_set1_pd(center.x);
        let shift_y = _mm256_set1_pd(center.y);

        let mut points_x0 = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
        let mut points_y0 = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
        let mut points_x1 = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
        let mut points_y1 = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
        let mut max_xs = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
        let mut min_xs = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
        let mut max_ys = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
        let mut min_ys = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];

        let mut min_x_all = _mm256_set1_pd(f64::INFINITY);
        let mut max_x_all = _mm256_set1_pd(f64::NEG_INFINITY);
        let mut min_y_all = _mm256_set1_pd(f64::INFINITY);
        let mut max_y_all = _mm256_set1_pd(f64::NEG_INFINITY);

        for i in 0..Self::POINT_SIMD_COUNT {
            let orig_x0 = Self::ORIGINAL_POINTS_X0[i].load();
            let orig_y0 = Self::ORIGINAL_POINTS_Y0[i].load();
            let orig_x1 = Self::ORIGINAL_POINTS_X1[i].load();
            let orig_y1 = Self::ORIGINAL_POINTS_Y1[i].load();

            let x0 = _mm256_fmsub_pd(cos, orig_x0, _mm256_fmsub_pd(sin, orig_y0, shift_x));
            let y0 = _mm256_fmadd_pd(sin, orig_x0, _mm256_fmadd_pd(cos, orig_y0, shift_y));
            let x1 = _mm256_fmsub_pd(cos, orig_x1, _mm256_fmsub_pd(sin, orig_y1, shift_x));
            let y1 = _mm256_fmadd_pd(sin, orig_x1, _mm256_fmadd_pd(cos, orig_y1, shift_y));

            let min_x = _mm256_min_pd(x0, x1);
            let max_x = _mm256_max_pd(x0, x1);
            let min_y = _mm256_min_pd(y0, y1);
            let max_y = _mm256_max_pd(y0, y1);

            points_x0[i] = AlignedF64::from(x0);
            points_y0[i] = AlignedF64::from(y0);
            points_x1[i] = AlignedF64::from(x1);
            points_y1[i] = AlignedF64::from(y1);
            min_xs[i] = AlignedF64::from(min_x);
            max_xs[i] = AlignedF64::from(max_x);
            min_ys[i] = AlignedF64::from(min_y);
            max_ys[i] = AlignedF64::from(max_y);
            min_x_all = _mm256_min_pd(min_x_all, min_x);
            max_x_all = _mm256_max_pd(max_x_all, max_x);
            min_y_all = _mm256_min_pd(min_y_all, min_y);
            max_y_all = _mm256_max_pd(max_y_all, max_y);
        }

        let min_x = AlignedF64::from(min_x_all)
            .0
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b));
        let max_x = AlignedF64::from(max_x_all)
            .0
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let min_y = AlignedF64::from(min_y_all)
            .0
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b));
        let max_y = AlignedF64::from(max_y_all)
            .0
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        Self {
            points_x0,
            points_y0,
            points_x1,
            points_y1,
            min_xs,
            max_xs,
            min_ys,
            max_ys,
            center,
            rotation,
            min_x,
            max_x,
            min_y,
            max_y,
        }
    }

    pub fn center(&self) -> Vec2 {
        self.center
    }

    pub fn rotation(&self) -> f64 {
        self.rotation
    }

    pub fn min_x(&self) -> f64 {
        self.min_x
    }

    pub fn max_x(&self) -> f64 {
        self.max_x
    }

    pub fn min_y(&self) -> f64 {
        self.min_y
    }

    pub fn max_y(&self) -> f64 {
        self.max_y
    }

    /// ツリーの一番「上」の点の座標を計算する
    pub fn calc_top(&self) -> Vec2 {
        let top = self.center + Self::ORIGINAL_TOP.rotate(self.rotation);
        top
    }

    /// ツリーの一番「下」の点の座標を計算する
    pub fn calc_bottom(&self) -> Vec2 {
        let bottom = self.center + Self::ORIGINAL_BOTTOM.rotate(self.rotation);
        bottom
    }

    /// ツリーの全頂点の座標を計算する
    pub fn calc_points(&self) -> [Vec2; 15] {
        let (sin, cos) = self.rotation.sin_cos();

        let points = Self::ORIGINAL_POINTS.map(|p| {
            let x = p.x * cos - p.y * sin + self.center.x;
            let y = p.x * sin + p.y * cos + self.center.y;
            Vec2::new(x, y)
        });

        points
    }

    /// ツリーの全頂点の座標を計算する
    pub fn calc_convex_hull(&self) -> [Vec2; 5] {
        let (sin, cos) = self.rotation.sin_cos();

        let points = Self::ORIGINAL_CONVEX_HULL.map(|p| {
            let x = p.x * cos - p.y * sin + self.center.x;
            let y = p.x * sin + p.y * cos + self.center.y;
            Vec2::new(x, y)
        });

        points
    }

    pub fn calc_centroid(&self) -> Vec2 {
        self.center + Self::CENTROID.rotate(self.rotation)
    }

    pub fn maybe_collides_scalar(&self, min_x: f64, max_x: f64, min_y: f64, max_y: f64) -> bool {
        !(self.min_x > max_x || self.max_x < min_x || self.min_y > max_y || self.max_y < min_y)
    }

    pub fn maybe_collides(
        &self,
        min_x: &AlignedF64,
        max_x: &AlignedF64,
        min_y: &AlignedF64,
        max_y: &AlignedF64,
    ) -> u32 {
        unsafe { self.maybe_collides_inner(min_x, max_x, min_y, max_y) }
    }

    #[target_feature(enable = "avx,avx2")]
    unsafe fn maybe_collides_inner(
        &self,
        min_x: &AlignedF64,
        max_x: &AlignedF64,
        min_y: &AlignedF64,
        max_y: &AlignedF64,
    ) -> u32 {
        let self_min_x = _mm256_set1_pd(self.min_x);
        let self_max_x = _mm256_set1_pd(self.max_x);
        let self_min_y = _mm256_set1_pd(self.min_y);
        let self_max_y = _mm256_set1_pd(self.max_y);

        let mask = _mm256_and_pd(
            _mm256_and_pd(
                _mm256_cmp_pd(self_min_x, max_x.load(), _CMP_LE_OQ),
                _mm256_cmp_pd(min_x.load(), self_max_x, _CMP_LE_OQ),
            ),
            _mm256_and_pd(
                _mm256_cmp_pd(self_min_y, max_y.load(), _CMP_LE_OQ),
                _mm256_cmp_pd(min_y.load(), self_max_y, _CMP_LE_OQ),
            ),
        );

        _mm256_movemask_pd(mask) as u32
    }

    pub fn collides(&self, other: &Self) -> bool {
        unsafe { self.collides_inner(other) }
    }

    #[target_feature(enable = "avx,avx2,fma")]
    unsafe fn collides_inner(&self, other: &Self) -> bool {
        let other_all_min_x = _mm256_set1_pd(other.min_x);
        let other_all_max_x = _mm256_set1_pd(other.max_x);
        let other_all_min_y = _mm256_set1_pd(other.min_y);
        let other_all_max_y = _mm256_set1_pd(other.max_y);

        for i0 in 0..Self::POINT_SIMD_COUNT {
            let min_x0_a = &self.min_xs[i0];
            let max_x0_a = &self.max_xs[i0];
            let min_y0_a = &self.min_ys[i0];
            let max_y0_a = &self.max_ys[i0];
            let min_x0 = min_x0_a.load();
            let max_x0 = max_x0_a.load();
            let min_y0 = min_y0_a.load();
            let max_y0 = max_y0_a.load();

            let mask = _mm256_and_pd(
                _mm256_and_pd(
                    _mm256_cmp_pd(other_all_min_x, max_x0, _CMP_LE_OQ),
                    _mm256_cmp_pd(min_x0, other_all_max_x, _CMP_LE_OQ),
                ),
                _mm256_and_pd(
                    _mm256_cmp_pd(other_all_min_y, max_y0, _CMP_LE_OQ),
                    _mm256_cmp_pd(min_y0, other_all_max_y, _CMP_LE_OQ),
                ),
            );
            let mask = _mm256_movemask_pd(mask);

            if mask == 0 {
                continue;
            }

            for i1 in 0..4 {
                if (mask >> i1) & 1 == 0 {
                    continue;
                }

                let x0 = _mm256_set1_pd(self.points_x0[i0].0[i1]);
                let y0 = _mm256_set1_pd(self.points_y0[i0].0[i1]);
                let x1 = _mm256_set1_pd(self.points_x1[i0].0[i1]);
                let y1 = _mm256_set1_pd(self.points_y1[i0].0[i1]);

                let min_x0 = _mm256_set1_pd(min_x0_a.0[i1]);
                let max_x0 = _mm256_set1_pd(max_x0_a.0[i1]);
                let min_y0 = _mm256_set1_pd(min_y0_a.0[i1]);
                let max_y0 = _mm256_set1_pd(max_y0_a.0[i1]);

                for j0 in 0..Self::POINT_SIMD_COUNT {
                    let min_x1 = other.min_xs[j0].load();
                    let max_x1 = other.max_xs[j0].load();
                    let min_y1 = other.min_ys[j0].load();
                    let max_y1 = other.max_ys[j0].load();

                    let mask = _mm256_and_pd(
                        _mm256_and_pd(
                            _mm256_cmp_pd(min_x1, max_x0, _CMP_LE_OQ),
                            _mm256_cmp_pd(min_x0, max_x1, _CMP_LE_OQ),
                        ),
                        _mm256_and_pd(
                            _mm256_cmp_pd(min_y1, max_y0, _CMP_LE_OQ),
                            _mm256_cmp_pd(min_y0, max_y1, _CMP_LE_OQ),
                        ),
                    );
                    let mask = _mm256_movemask_pd(mask);

                    if mask == 0 {
                        continue;
                    }

                    let cx = other.points_x0[j0].load();
                    let cy = other.points_y0[j0].load();
                    let dx = other.points_x1[j0].load();
                    let dy = other.points_y1[j0].load();

                    if unsafe { intersects4(x0, y0, x1, y1, cx, cy, dx, dy) } {
                        return true;
                    }
                }
            }
        }

        false
    }
}

/// 木の配列。衝突判定をSIMDで高速に行う。
#[derive(Debug, Clone)]
pub struct TreeSet {
    trees: Vec<Tree>,
    min_x: Vec<AlignedF64>,
    max_x: Vec<AlignedF64>,
    min_y: Vec<AlignedF64>,
    max_y: Vec<AlignedF64>,
}

impl TreeSet {
    pub fn new(trees: Vec<Tree>) -> Self {
        const M: usize = AVX2_F64_W;
        let n = trees.len();

        let mut min_x = vec![AlignedF64([f64::INFINITY; M]); n.div_ceil(M)];
        let mut max_x = vec![AlignedF64([f64::NEG_INFINITY; M]); n.div_ceil(M)];
        let mut min_y = vec![AlignedF64([f64::INFINITY; M]); n.div_ceil(M)];
        let mut max_y = vec![AlignedF64([f64::NEG_INFINITY; M]); n.div_ceil(M)];

        for (i, tree) in trees.iter().enumerate() {
            let (ii, jj) = i.div_mod_floor(&M);
            min_x[ii].0[jj] = tree.min_x();
            max_x[ii].0[jj] = tree.max_x();
            min_y[ii].0[jj] = tree.min_y();
            max_y[ii].0[jj] = tree.max_y();
        }

        Self {
            trees,
            min_x,
            max_x,
            min_y,
            max_y,
        }
    }

    pub fn trees(&self) -> &Vec<Tree> {
        &self.trees
    }

    pub fn set_tree(&mut self, index: usize, tree: Tree) {
        const M: usize = AVX2_F64_W;

        let (ii, jj) = index.div_mod_floor(&M);
        self.min_x[ii].0[jj] = tree.min_x();
        self.max_x[ii].0[jj] = tree.max_x();
        self.min_y[ii].0[jj] = tree.min_y();
        self.max_y[ii].0[jj] = tree.max_y();
        self.trees[index] = tree;
    }

    pub fn check_collision(&self, new_tree: &Tree, skip_index: Option<usize>) -> bool {
        const M: usize = AVX2_F64_W;
        let skip_index = skip_index.unwrap_or(usize::MAX);
        let n_chunks = self.min_x.len();

        for chunk_index in 0..n_chunks {
            let min_x_chunk = &self.min_x[chunk_index];
            let max_x_chunk = &self.max_x[chunk_index];
            let min_y_chunk = &self.min_y[chunk_index];
            let max_y_chunk = &self.max_y[chunk_index];

            let collision_mask =
                new_tree.maybe_collides(min_x_chunk, max_x_chunk, min_y_chunk, max_y_chunk);

            if collision_mask == 0 {
                continue;
            }

            for j in 0..M {
                let tree_index = chunk_index * M + j;

                if ((collision_mask >> j) & 1 == 0) || tree_index == skip_index {
                    continue;
                }

                let other_tree = &self.trees[tree_index];

                if new_tree.collides(other_tree) {
                    return true;
                }
            }
        }

        false
    }

    pub fn enumerate_collision_indices(
        &self,
        new_tree: &Tree,
        skip_index: Option<usize>,
    ) -> Vec<usize> {
        const M: usize = AVX2_F64_W;
        let skip_index = skip_index.unwrap_or(usize::MAX);
        let n_chunks = self.min_x.len();
        let mut result = vec![];

        for chunk_index in 0..n_chunks {
            let min_x_chunk = &self.min_x[chunk_index];
            let max_x_chunk = &self.max_x[chunk_index];
            let min_y_chunk = &self.min_y[chunk_index];
            let max_y_chunk = &self.max_y[chunk_index];

            let collision_mask =
                new_tree.maybe_collides(min_x_chunk, max_x_chunk, min_y_chunk, max_y_chunk);

            if collision_mask == 0 {
                continue;
            }

            for j in 0..M {
                let tree_index = chunk_index * M + j;

                if ((collision_mask >> j) & 1 == 0) || tree_index == skip_index {
                    continue;
                }

                let other_tree = &self.trees[tree_index];

                if new_tree.collides(other_tree) {
                    result.push(tree_index);
                }
            }
        }

        result
    }

    #[allow(dead_code)]
    pub fn count_collisions(&self, new_tree: &Tree, skip_index: Option<usize>) -> u32 {
        const M: usize = AVX2_F64_W;
        let skip_index = skip_index.unwrap_or(usize::MAX);
        let n_chunks = self.min_x.len();
        let mut result = 0;

        for chunk_index in 0..n_chunks {
            let min_x_chunk = &self.min_x[chunk_index];
            let max_x_chunk = &self.max_x[chunk_index];
            let min_y_chunk = &self.min_y[chunk_index];
            let max_y_chunk = &self.max_y[chunk_index];

            let collision_mask =
                new_tree.maybe_collides(min_x_chunk, max_x_chunk, min_y_chunk, max_y_chunk);

            if collision_mask == 0 {
                continue;
            }

            for j in 0..M {
                let tree_index = chunk_index * M + j;

                if ((collision_mask >> j) & 1 == 0) || tree_index == skip_index {
                    continue;
                }

                let other_tree = &self.trees[tree_index];

                if new_tree.collides(other_tree) {
                    result += 1;
                }
            }
        }

        result
    }

    pub fn calc_edge_len(&self) -> f64 {
        let (lx, ly) = self.calc_edge_len_xy();
        lx.max(ly)
    }

    pub fn calc_edge_len_xy(&self) -> (f64, f64) {
        unsafe { self.calc_edge_len_xy_inner() }
    }

    pub fn calc_edge_len_xy_with_replacement(&self, index: usize, new_tree: &Tree) -> (f64, f64) {
        assert!(index < self.trees.len());
        unsafe { self.calc_edge_len_xy_with_replacement_inner(index, new_tree) }
    }

    #[target_feature(enable = "avx,avx2")]
    unsafe fn calc_edge_len_xy_inner(&self) -> (f64, f64) {
        use std::arch::x86_64::*;

        let mut min_x = _mm256_set1_pd(f64::INFINITY);
        let mut max_x = _mm256_set1_pd(f64::NEG_INFINITY);
        let mut min_y = _mm256_set1_pd(f64::INFINITY);
        let mut max_y = _mm256_set1_pd(f64::NEG_INFINITY);

        let n_chunks = self.min_x.len();

        for chunk_index in 0..n_chunks {
            let min_x_chunk = self.min_x[chunk_index].load();
            let max_x_chunk = self.max_x[chunk_index].load();
            let min_y_chunk = self.min_y[chunk_index].load();
            let max_y_chunk = self.max_y[chunk_index].load();

            min_x = _mm256_min_pd(min_x, min_x_chunk);
            max_x = _mm256_max_pd(max_x, max_x_chunk);
            min_y = _mm256_min_pd(min_y, min_y_chunk);
            max_y = _mm256_max_pd(max_y, max_y_chunk);
        }

        let min_x: AlignedF64 = min_x.into();
        let max_x: AlignedF64 = max_x.into();
        let min_y: AlignedF64 = min_y.into();
        let max_y: AlignedF64 = max_y.into();

        let min_x = min_x.0.iter().copied().fold(f64::INFINITY, f64::min);
        let max_x = max_x.0.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_y = min_y.0.iter().copied().fold(f64::INFINITY, f64::min);
        let max_y = max_y.0.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let lx = max_x - min_x;
        let ly = max_y - min_y;
        (lx, ly)
    }

    #[target_feature(enable = "avx,avx2")]
    unsafe fn calc_edge_len_xy_with_replacement_inner(
        &self,
        index: usize,
        new_tree: &Tree,
    ) -> (f64, f64) {
        use std::arch::x86_64::*;

        const M: usize = AVX2_F64_W;
        let (replace_chunk, replace_lane) = index.div_mod_floor(&M);

        let mut min_x = _mm256_set1_pd(f64::INFINITY);
        let mut max_x = _mm256_set1_pd(f64::NEG_INFINITY);
        let mut min_y = _mm256_set1_pd(f64::INFINITY);
        let mut max_y = _mm256_set1_pd(f64::NEG_INFINITY);

        let n_chunks = self.min_x.len();

        for chunk_index in 0..n_chunks {
            let (min_x_chunk, max_x_chunk, min_y_chunk, max_y_chunk) =
                if chunk_index == replace_chunk {
                    let mut min_x_chunk = self.min_x[chunk_index];
                    let mut max_x_chunk = self.max_x[chunk_index];
                    let mut min_y_chunk = self.min_y[chunk_index];
                    let mut max_y_chunk = self.max_y[chunk_index];

                    min_x_chunk.0[replace_lane] = new_tree.min_x();
                    max_x_chunk.0[replace_lane] = new_tree.max_x();
                    min_y_chunk.0[replace_lane] = new_tree.min_y();
                    max_y_chunk.0[replace_lane] = new_tree.max_y();

                    (
                        min_x_chunk.load(),
                        max_x_chunk.load(),
                        min_y_chunk.load(),
                        max_y_chunk.load(),
                    )
                } else {
                    (
                        self.min_x[chunk_index].load(),
                        self.max_x[chunk_index].load(),
                        self.min_y[chunk_index].load(),
                        self.max_y[chunk_index].load(),
                    )
                };

            min_x = _mm256_min_pd(min_x, min_x_chunk);
            max_x = _mm256_max_pd(max_x, max_x_chunk);
            min_y = _mm256_min_pd(min_y, min_y_chunk);
            max_y = _mm256_max_pd(max_y, max_y_chunk);
        }

        let min_x: AlignedF64 = min_x.into();
        let max_x: AlignedF64 = max_x.into();
        let min_y: AlignedF64 = min_y.into();
        let max_y: AlignedF64 = max_y.into();

        let min_x = min_x.0.iter().copied().fold(f64::INFINITY, f64::min);
        let max_x = max_x.0.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_y = min_y.0.iter().copied().fold(f64::INFINITY, f64::min);
        let max_y = max_y.0.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let lx = max_x - min_x;
        let ly = max_y - min_y;
        (lx, ly)
    }

    pub fn len(&self) -> usize {
        self.trees.len()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Tree> {
        self.trees.iter()
    }

    /// 衝突しない木の組み合わせを1つ探す
    pub fn calc_placement_combination(&self, needed_count: usize) -> Result<Vec<Tree>> {
        let collision_pairs = self.enumerate_collision_pairs();

        if needed_count <= 4 {
            combination::solve_k_clique(&self.trees, collision_pairs, needed_count)
                .ok_or_else(|| anyhow::anyhow!("Failed to solve k-clique"))
        } else {
            combination::solve_mis_by_or_tools(&self.trees, collision_pairs, needed_count)
        }
    }

    pub fn enumerate_collision_pairs(&self) -> Vec<[usize; 2]> {
        let mut pairs = vec![];

        for i in 0..self.len() {
            let tree = &self[i];

            let indices = self.enumerate_collision_indices(tree, Some(i));
            pairs.extend(indices.into_iter().filter(|&j| j > i).map(|j| [i, j]));
        }

        pairs
    }
}

impl Index<usize> for TreeSet {
    type Output = Tree;

    fn index(&self, index: usize) -> &Self::Output {
        &self.trees[index]
    }
}
