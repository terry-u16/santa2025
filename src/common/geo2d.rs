use std::{
    arch::x86_64::__m256d,
    fmt::Display,
    ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign},
};

use robust::Coord;

/// 2次元ベクトルを表す構造体
#[repr(align(32))]
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    /// ゼロベクトルを表す定数
    pub const ZERO: Self = Self::new(0.0, 0.0);

    /// 新しいベクトルを生成する
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// ベクトルの長さを計算する
    pub fn len(&self) -> f64 {
        (self.len_sq() as f64).sqrt()
    }

    /// ベクトルの長さの二乗を計算する
    pub fn len_sq(&self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    /// 2点間の距離を計算する
    pub fn dist(&self, other: &Self) -> f64 {
        (self.dist_sq(other) as f64).sqrt()
    }

    /// 2点間の距離の二乗を計算する
    pub fn dist_sq(&self, other: &Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }

    /// ベクトルの内積を計算する
    pub fn dot(&self, p: &Self) -> f64 {
        (self.x * p.x) + (self.y * p.y)
    }

    /// ベクトルの外積を計算する
    pub fn cross(&self, p: &Self) -> f64 {
        (self.x * p.y) - (self.y * p.x)
    }

    pub fn rotate(&self, angle: f64) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self::new(self.x * cos - self.y * sin, self.x * sin + self.y * cos)
    }
}

impl Display for Vec2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}, {})", self.x, self.y)
    }
}

impl Add for Vec2 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Add for &Vec2 {
    type Output = Vec2;

    fn add(self, rhs: Self) -> Self::Output {
        Vec2::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl Sub for &Vec2 {
    type Output = Vec2;

    fn sub(self, rhs: Self) -> Self::Output {
        Vec2::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl AddAssign<Vec2> for Vec2 {
    fn add_assign(&mut self, rhs: Vec2) {
        *self = *self + rhs;
    }
}

impl SubAssign<Vec2> for Vec2 {
    fn sub_assign(&mut self, rhs: Vec2) {
        *self = *self - rhs;
    }
}

impl Mul<f64> for Vec2 {
    type Output = Vec2;

    fn mul(self, rhs: f64) -> Self::Output {
        Vec2::new(self.x * rhs, self.y * rhs)
    }
}

impl Mul<f64> for &Vec2 {
    type Output = Vec2;

    fn mul(self, rhs: f64) -> Self::Output {
        Vec2::new(self.x * rhs, self.y * rhs)
    }
}

impl MulAssign<f64> for Vec2 {
    fn mul_assign(&mut self, rhs: f64) {
        *self = *self * rhs;
    }
}

impl Div<f64> for Vec2 {
    type Output = Vec2;

    fn div(self, rhs: f64) -> Self::Output {
        Vec2::new(self.x / rhs, self.y / rhs)
    }
}

impl Div<f64> for &Vec2 {
    type Output = Vec2;

    fn div(self, rhs: f64) -> Self::Output {
        Vec2::new(self.x / rhs, self.y / rhs)
    }
}

impl Neg for Vec2 {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.x, -self.y)
    }
}

impl From<(f64, f64)> for Vec2 {
    fn from(value: (f64, f64)) -> Self {
        Self::new(value.0, value.1)
    }
}

impl From<Vec2> for (f64, f64) {
    fn from(value: Vec2) -> Self {
        (value.x, value.y)
    }
}

impl From<[f64; 2]> for Vec2 {
    fn from(value: [f64; 2]) -> Self {
        Self::new(value[0], value[1])
    }
}

impl From<Vec2> for [f64; 2] {
    fn from(value: Vec2) -> Self {
        [value.x, value.y]
    }
}

impl Into<Coord<f64>> for Vec2 {
    fn into(self) -> Coord<f64> {
        Coord {
            x: self.x,
            y: self.y,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    pub p0: Vec2,
    pub p1: Vec2,
}

impl Segment {
    pub fn new(p0: Vec2, p1: Vec2) -> Self {
        Self { p0, p1 }
    }

    /// 線分同士が交差しているかどうかを判定する
    pub fn intersects(&self, other: &Segment) -> bool {
        let ab = self.p1 - self.p0;
        let ac = other.p0 - self.p0;
        let ad = other.p1 - self.p0;
        let ca = self.p0 - other.p0;
        let cb = self.p1 - other.p0;
        let cd = other.p1 - other.p0;

        ab.cross(&ac) * ab.cross(&ad) <= 0.0 && cd.cross(&ca) * cd.cross(&cb) <= 0.0
    }
}

#[target_feature(enable = "avx,avx2,fma")]
pub unsafe fn intersects4(
    ax: __m256d,
    ay: __m256d,
    bx: __m256d,
    by: __m256d,
    cx: __m256d,
    cy: __m256d,
    dx: __m256d,
    dy: __m256d,
) -> bool {
    use std::arch::x86_64::*;

    let abx = _mm256_sub_pd(bx, ax);
    let aby = _mm256_sub_pd(by, ay);
    let zero = _mm256_setzero_pd();

    let acx = _mm256_sub_pd(cx, ax);
    let acy = _mm256_sub_pd(cy, ay);
    let adx = _mm256_sub_pd(dx, ax);
    let ady = _mm256_sub_pd(dy, ay);

    let ab_cross_ac = _mm256_fmsub_pd(abx, acy, _mm256_mul_pd(aby, acx));
    let ab_cross_ad = _mm256_fmsub_pd(abx, ady, _mm256_mul_pd(aby, adx));

    let prod = _mm256_mul_pd(ab_cross_ac, ab_cross_ad);
    let mask0 = _mm256_cmp_pd(prod, zero, _CMP_LE_OQ);
    let cond0 = _mm256_movemask_pd(mask0);

    let cdx = _mm256_sub_pd(dx, cx);
    let cdy = _mm256_sub_pd(dy, cy);

    let cax = _mm256_sub_pd(ax, cx);
    let cay = _mm256_sub_pd(ay, cy);
    let cbx = _mm256_sub_pd(bx, cx);
    let cby = _mm256_sub_pd(by, cy);

    let cd_cross_ca = _mm256_fmsub_pd(cdx, cay, _mm256_mul_pd(cdy, cax));
    let cd_cross_cb = _mm256_fmsub_pd(cdx, cby, _mm256_mul_pd(cdy, cbx));

    let prod = _mm256_mul_pd(cd_cross_ca, cd_cross_cb);
    let mask1 = _mm256_cmp_pd(prod, zero, _CMP_LE_OQ);
    let cond1 = _mm256_movemask_pd(mask1);

    (cond0 & cond1) != 0
}
