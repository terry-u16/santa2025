use crate::common::geo2d::{Segment, Vec2};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tree {
    points: [Vec2; Self::POINT_COUNT],
    min_xs: [f64; Self::POINT_COUNT],
    max_xs: [f64; Self::POINT_COUNT],
    min_ys: [f64; Self::POINT_COUNT],
    max_ys: [f64; Self::POINT_COUNT],
    center: Vec2,
    rotation: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl Tree {
    const POINT_COUNT: usize = 15;
    const ORIGINAL_POINTS: [Vec2; Self::POINT_COUNT] = [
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

    pub fn new(center: Vec2, rotation: f64) -> Self {
        let sin = rotation.sin();
        let cos = rotation.cos();

        let points = Self::ORIGINAL_POINTS.map(|p| {
            let rotated = Vec2::new(p.x * cos - p.y * sin, p.x * sin + p.y * cos);
            rotated + center
        });

        let mut min_xs = [0.0; Self::POINT_COUNT];
        let mut max_xs = [0.0; Self::POINT_COUNT];
        let mut min_ys = [0.0; Self::POINT_COUNT];
        let mut max_ys = [0.0; Self::POINT_COUNT];

        for i in 0..Self::POINT_COUNT {
            let p0 = &points[i];
            let p1 = &points[(i + 1) % Self::POINT_COUNT];

            min_xs[i] = p0.x.min(p1.x);
            max_xs[i] = p0.x.max(p1.x);
            min_ys[i] = p0.y.min(p1.y);
            max_ys[i] = p0.y.max(p1.y);
        }

        let min_x = points.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let max_x = points.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max);
        let min_y = points.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let max_y = points.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);

        Self {
            points,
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

    pub fn collides(&self, other: &Self) -> bool {
        if self.max_x < other.min_x
            || self.min_x > other.max_x
            || self.max_y < other.min_y
            || self.min_y > other.max_y
        {
            return false;
        }

        for i in 0..Self::POINT_COUNT {
            let min_x0 = self.min_xs[i];
            let max_x0 = self.max_xs[i];
            let min_y0 = self.min_ys[i];
            let max_y0 = self.max_ys[i];

            if min_x0 > other.max_x
                || max_x0 < other.min_x
                || min_y0 > other.max_y
                || max_y0 < other.min_y
            {
                continue;
            }

            let p0 = &self.points[i];
            let p1 = &self.points[(i + 1) % Self::POINT_COUNT];
            let s0 = Segment::new(*p0, *p1);

            for j in 0..Self::POINT_COUNT {
                let min_x1 = other.min_xs[j];
                let max_x1 = other.max_xs[j];
                let min_y1 = other.min_ys[j];
                let max_y1 = other.max_ys[j];

                if min_x1 > max_x0 || max_x1 < min_x0 || min_y1 > max_y0 || max_y1 < min_y0 {
                    continue;
                }

                let q0 = &other.points[j];
                let q1 = &other.points[(j + 1) % Self::POINT_COUNT];
                let s1 = Segment::new(*q0, *q1);

                if s0.intersects(&s1) {
                    return true;
                }
            }
        }

        false
    }
}
