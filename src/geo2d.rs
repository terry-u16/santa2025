use std::{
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

    pub fn intersects(&self, other: &Self) -> bool {
        let p0: Coord<f64> = self.p0.into();
        let p1: Coord<f64> = self.p1.into();
        let q0: Coord<f64> = other.p0.into();
        let q1: Coord<f64> = other.p1.into();

        let o0 = robust::orient2d(p0, p1, q0);
        let o1 = robust::orient2d(p0, p1, q1);
        let o2 = robust::orient2d(q0, q1, p0);
        let o3 = robust::orient2d(q0, q1, p1);

        fn sign(v: f64) -> i8 {
            if v > 0.0 {
                1
            } else if v < 0.0 {
                -1
            } else {
                0
            }
        }

        let s0 = sign(o0);
        let s1 = sign(o1);
        let s2 = sign(o2);
        let s3 = sign(o3);

        // 線分同士の接触は稀なので考慮しない
        s1 * s2 < 0 && s0 * s3 < 0
    }
}
