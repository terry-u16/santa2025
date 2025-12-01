use std::arch::x86_64::{
    _CMP_LE_OQ, _mm256_and_pd, _mm256_cmp_pd, _mm256_fmadd_pd, _mm256_fmsub_pd, _mm256_max_pd,
    _mm256_min_pd, _mm256_movemask_pd, _mm256_set1_pd,
};

use crate::common::{
    geo2d::{Segment, Vec2},
    simd::{AVX2_F64_W, AlignedF64},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tree {
    points_x: [AlignedF64; Self::POINT_SIMD_COUNT],
    points_y: [AlignedF64; Self::POINT_SIMD_COUNT],
    points_x_shifted: [AlignedF64; Self::POINT_SIMD_COUNT],
    points_y_shifted: [AlignedF64; Self::POINT_SIMD_COUNT],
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
    const POINT_SIMD_COUNT: usize = 4;
    const ORIGINAL_POINTS_X: [AlignedF64; Self::POINT_SIMD_COUNT] = [
        AlignedF64([0.0, 0.125, 0.0625, 0.2]),
        AlignedF64([0.1, 0.35, 0.075, 0.075]),
        AlignedF64([-0.075, -0.075, -0.35, -0.1]),
        AlignedF64([-0.2, -0.0625, -0.125, 0.0]),
    ];
    const ORIGINAL_POINTS_Y: [AlignedF64; Self::POINT_SIMD_COUNT] = [
        AlignedF64([0.8, 0.5, 0.5, 0.25]),
        AlignedF64([0.25, 0.0, 0.0, -0.2]),
        AlignedF64([-0.2, 0.0, 0.0, 0.25]),
        AlignedF64([0.25, 0.5, 0.5, 0.8]),
    ];
    const ORIGINAL_POINTS_X_SHIFTED: [AlignedF64; Self::POINT_SIMD_COUNT] = [
        AlignedF64([0.125, 0.0625, 0.2, 0.1]),
        AlignedF64([0.35, 0.075, 0.075, -0.075]),
        AlignedF64([-0.075, -0.35, -0.1, -0.2]),
        AlignedF64([-0.0625, -0.125, 0.0, f64::NAN]),
    ];
    const ORIGINAL_POINTS_Y_SHIFTED: [AlignedF64; Self::POINT_SIMD_COUNT] = [
        AlignedF64([0.5, 0.5, 0.25, 0.25]),
        AlignedF64([0.0, 0.0, -0.2, -0.2]),
        AlignedF64([0.0, 0.0, 0.25, 0.25]),
        AlignedF64([0.5, 0.5, 0.8, f64::NAN]),
    ];
    pub const CENTROID: Vec2 = Vec2::new(0.0, 5197.0 / 23580.0);
    pub const AREA: f64 = 0.245625;
    pub const NONE: Self = Self {
        points_x: [AlignedF64([f64::NAN; AVX2_F64_W]); Self::POINT_SIMD_COUNT],
        points_y: [AlignedF64([f64::NAN; AVX2_F64_W]); Self::POINT_SIMD_COUNT],
        points_x_shifted: [AlignedF64([f64::NAN; AVX2_F64_W]); Self::POINT_SIMD_COUNT],
        points_y_shifted: [AlignedF64([f64::NAN; AVX2_F64_W]); Self::POINT_SIMD_COUNT],
        min_xs: [AlignedF64([f64::NAN; AVX2_F64_W]); Self::POINT_SIMD_COUNT],
        max_xs: [AlignedF64([f64::NAN; AVX2_F64_W]); Self::POINT_SIMD_COUNT],
        min_ys: [AlignedF64([f64::NAN; AVX2_F64_W]); Self::POINT_SIMD_COUNT],
        max_ys: [AlignedF64([f64::NAN; AVX2_F64_W]); Self::POINT_SIMD_COUNT],
        center: Vec2::new(f64::NAN, f64::NAN),
        rotation: f64::NAN,
        min_x: f64::NAN,
        max_x: f64::NAN,
        min_y: f64::NAN,
        max_y: f64::NAN,
    };

    pub fn new(center: Vec2, rotation: f64) -> Self {
        unsafe { Self::new_inner(center, rotation) }
    }

    #[target_feature(enable = "avx,avx2")]
    unsafe fn new_inner(center: Vec2, rotation: f64) -> Self {
        unsafe {
            let (sin, cos) = rotation.sin_cos();
            let sin = _mm256_set1_pd(sin);
            let cos = _mm256_set1_pd(cos);
            let shift_x = _mm256_set1_pd(center.x);
            let shift_y = _mm256_set1_pd(center.y);

            let mut points_x = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
            let mut points_y = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
            let mut points_x_shifted = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
            let mut points_y_shifted = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
            let mut max_xs = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
            let mut min_xs = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
            let mut max_ys = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];
            let mut min_ys = [AlignedF64::ZERO; Self::POINT_SIMD_COUNT];

            let mut min_x_all = _mm256_set1_pd(f64::INFINITY);
            let mut max_x_all = _mm256_set1_pd(f64::NEG_INFINITY);
            let mut min_y_all = _mm256_set1_pd(f64::INFINITY);
            let mut max_y_all = _mm256_set1_pd(f64::NEG_INFINITY);

            for i in 0..Self::POINT_SIMD_COUNT {
                let orig_x0 = Self::ORIGINAL_POINTS_X[i].load();
                let orig_y0 = Self::ORIGINAL_POINTS_Y[i].load();
                let orig_x1 = Self::ORIGINAL_POINTS_X_SHIFTED[i].load();
                let orig_y1 = Self::ORIGINAL_POINTS_Y_SHIFTED[i].load();

                let x0 = _mm256_fmsub_pd(cos, orig_x0, _mm256_fmsub_pd(sin, orig_y0, shift_x));
                let y0 = _mm256_fmadd_pd(sin, orig_x0, _mm256_fmadd_pd(cos, orig_y0, shift_y));
                let x1 = _mm256_fmsub_pd(cos, orig_x1, _mm256_fmsub_pd(sin, orig_y1, shift_x));
                let y1 = _mm256_fmadd_pd(sin, orig_x1, _mm256_fmadd_pd(cos, orig_y1, shift_y));

                let min_x = _mm256_min_pd(x0, x1);
                let max_x = _mm256_max_pd(x0, x1);
                let min_y = _mm256_min_pd(y0, y1);
                let max_y = _mm256_max_pd(y0, y1);

                points_x[i] = AlignedF64::from(x0);
                points_y[i] = AlignedF64::from(y0);
                points_x_shifted[i] = AlignedF64::from(x1);
                points_y_shifted[i] = AlignedF64::from(y1);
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
                points_x,
                points_y,
                points_x_shifted,
                points_y_shifted,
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

    #[target_feature(enable = "avx,avx2")]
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

                let p0 = Vec2::new(self.points_x[i0].0[i1], self.points_y[i0].0[i1]);
                let p1 = Vec2::new(
                    self.points_x_shifted[i0].0[i1],
                    self.points_y_shifted[i0].0[i1],
                );
                let s0 = Segment::new(p0, p1);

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

                    let other_x0 = other.points_x[j0];
                    let other_y0 = other.points_y[j0];
                    let other_x1 = other.points_x_shifted[j0];
                    let other_y1 = other.points_y_shifted[j0];

                    for j1 in 0..4 {
                        if (mask >> j1) & 1 == 0 {
                            continue;
                        }

                        let q0 = Vec2::new(other_x0.0[j1], other_y0.0[j1]);
                        let q1 = Vec2::new(other_x1.0[j1], other_y1.0[j1]);
                        let s1 = Segment::new(q0, q1);

                        if s0.intersects(&s1) {
                            return true;
                        }
                    }
                }
            }
        }

        false
    }
}
