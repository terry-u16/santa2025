use std::{
    arch::x86_64::__m256d,
    fmt::Display,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

use ordered_float::OrderedFloat;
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

    /// ベクトルを回転させる
    pub fn rotate(&self, angle: f64) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self::new(self.x * cos - self.y * sin, self.x * sin + self.y * cos)
    }

    /// self -> p0 -> p1 の折れ曲がり方向を判定する
    pub fn turn_direction(&self, p0: &Self, p1: &Self) -> TurnDirection {
        let a = *p0 - *self;
        let b = *p1 - *self;
        let cross = a.cross(&b).signum();

        if cross > 0.0 {
            TurnDirection::Left
        } else if cross < 0.0 {
            TurnDirection::Right
        } else {
            TurnDirection::Colinear
        }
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

impl DivAssign<f64> for Vec2 {
    fn div_assign(&mut self, rhs: f64) {
        *self = *self / rhs;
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

/// 2次元の回転方向を表す列挙型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TurnDirection {
    /// 時計回り（右回り）
    Right = 0,
    /// 同一直線上
    Colinear = 1,
    /// 反時計回り（左回り）
    Left = 2,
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

    pub fn dist_to_point(&self, p: &Vec2) -> f64 {
        self.dist_sq_to_point(p).sqrt()
    }

    /// 線分と点との距離の二乗を計算する
    pub fn dist_sq_to_point(&self, p: &Vec2) -> f64 {
        const EPS: f64 = 1e-9;
        let ap = *p - self.p0;
        let ab = self.p1 - self.p0;
        let ab_len_sq = ab.len_sq();

        if ab_len_sq == 0.0 {
            // a == b
            return ap.len_sq();
        }

        let t = (ap.dot(&ab) / ab_len_sq).clamp(0.0, 1.0);
        let projection = self.p0 + ab * t;
        let pp = *p - projection;
        pp.len_sq()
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

#[derive(Debug, Clone)]
pub struct ConvexHull {
    points: Vec<Vec2>,
    len: usize,
}

impl ConvexHull {
    pub fn new(mut points: Vec<Vec2>) -> Self {
        points.sort_unstable_by_key(|p| (OrderedFloat(p.x), OrderedFloat(p.y)));
        points.dedup();

        if points.len() <= 2 {
            let len = points.len();
            return Self { points, len };
        }

        let mut lower: Vec<Vec2> = vec![];

        for &p in &points {
            while lower.len() >= 2 {
                let q = lower[lower.len() - 1];
                let r = lower[lower.len() - 2];

                if r.turn_direction(&q, &p) != TurnDirection::Left {
                    lower.pop();
                } else {
                    break;
                }
            }

            lower.push(p);
        }

        let mut upper: Vec<Vec2> = vec![];

        for &p in points.iter().rev() {
            while upper.len() >= 2 {
                let q = upper[upper.len() - 1];
                let r = upper[upper.len() - 2];

                if r.turn_direction(&q, &p) != TurnDirection::Left {
                    upper.pop();
                } else {
                    break;
                }
            }

            upper.push(p);
        }

        lower.pop();
        upper.pop();
        lower.extend(upper);
        let len = lower.len();

        Self { points: lower, len }
    }

    pub fn add_points(&self, points: &[Vec2]) -> Self {
        let mut new_points = self.points.clone();
        new_points.extend_from_slice(points);
        ConvexHull::new(new_points)
    }

    pub fn calc_area(&self) -> f64 {
        let n = self.points.len();

        if n < 3 {
            return 0.0;
        }

        let mut area = 0.0;

        for i in 0..n {
            let p0 = self.points[i];
            let p1 = self.points[(i + 1) % n];
            area += p0.cross(&p1);
        }

        area.abs() * 0.5
    }

    pub fn points(&self) -> &Vec<Vec2> {
        &self.points
    }

    pub fn len(&self) -> usize {
        self.len
    }
}
