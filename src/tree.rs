use crate::geo2d::{Segment, Vec2};

pub const EPS: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tree {
    points: [Vec2; Self::POINT_COUNT],
    /// 枝狩り用
    rough_points: [Vec2; Self::ROUGH_POINT_COUNT],
    edge_centers: [Vec2; Self::POINT_COUNT],
    center: Vec2,
    rotation: f64,
    circumcenter: Vec2,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl Tree {
    const POINT_COUNT: usize = 15;
    const ROUGH_POINT_COUNT: usize = 3;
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
    const ORIGINAL_ROUGH_POINTS: [Vec2; Self::ROUGH_POINT_COUNT] = [
        Vec2::new(0.0, 0.8),
        Vec2::new(0.4375, -0.2),
        Vec2::new(-0.4375, -0.2),
    ];
    const EDGE_RADIUSES: [f64; Self::POINT_COUNT] = [
        EPS + 0.1625,
        EPS + 0.03125,
        EPS + 0.142658902631417,
        EPS + 0.05,
        EPS + 0.176776695296637,
        EPS + 0.1375,
        EPS + 0.1,
        EPS + 0.075,
        EPS + 0.1,
        EPS + 0.1375,
        EPS + 0.176776695296637,
        EPS + 0.05,
        EPS + 0.142658902631417,
        EPS + 0.03125,
        EPS + 0.1625,
    ];
    const ORIGINAL_CIRCUMCENTER: Vec2 = Vec2::new(0.0, 0.2971875);
    const CIRCUMRADIUS: f64 = 0.5028125 + EPS;

    pub fn new(center: Vec2, rotation: f64) -> Self {
        let sin = rotation.sin();
        let cos = rotation.cos();

        let points = Self::ORIGINAL_POINTS.map(|p| {
            let rotated = Vec2::new(p.x * cos - p.y * sin, p.x * sin + p.y * cos);
            rotated + center
        });
        let rough_points = Self::ORIGINAL_ROUGH_POINTS.map(|p| {
            let rotated = Vec2::new(p.x * cos - p.y * sin, p.x * sin + p.y * cos);
            rotated + center
        });
        let mut edge_centers = [Vec2::ZERO; Self::POINT_COUNT];

        for i in 0..Self::POINT_COUNT {
            edge_centers[i] = (points[i] + points[(i + 1) % Self::POINT_COUNT]) * 0.5;
        }

        let circumcenter = Vec2::new(
            Self::ORIGINAL_CIRCUMCENTER.x * cos - Self::ORIGINAL_CIRCUMCENTER.y * sin,
            Self::ORIGINAL_CIRCUMCENTER.x * sin + Self::ORIGINAL_CIRCUMCENTER.y * cos,
        ) + center;
        let min_x = points.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let max_x = points.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max);
        let min_y = points.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let max_y = points.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);

        Self {
            points,
            rough_points,
            edge_centers,
            center,
            rotation,
            circumcenter,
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

    pub fn circumcenter(&self) -> Vec2 {
        self.circumcenter
    }

    pub fn points(&self) -> &[Vec2; Self::POINT_COUNT] {
        &self.points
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
        let dist_sq = self.circumcenter.dist_sq(&other.circumcenter);
        let radius_sum = Self::CIRCUMRADIUS * 2.0;

        if dist_sq > radius_sum * radius_sum {
            return false;
        }

        let mut rough_overlap = false;

        'rough: for i in 0..Self::ROUGH_POINT_COUNT {
            let p0 = &self.rough_points[i];
            let p1 = &self.rough_points[(i + 1) % Self::ROUGH_POINT_COUNT];
            let s0 = Segment::new(*p0, *p1);

            for j in 0..Self::ROUGH_POINT_COUNT {
                let q0 = &other.rough_points[j];
                let q1 = &other.rough_points[(j + 1) % Self::ROUGH_POINT_COUNT];
                let s1 = Segment::new(*q0, *q1);

                if s0.intersects(&s1) {
                    rough_overlap = true;
                    break 'rough;
                }
            }
        }

        if !rough_overlap {
            return false;
        }

        for i in 0..Self::POINT_COUNT {
            let p0 = &self.points[i];
            let p1 = &self.points[(i + 1) % Self::POINT_COUNT];
            let c0 = &self.edge_centers[i];
            let r0 = Self::EDGE_RADIUSES[i];
            let rr0 = r0 + Self::CIRCUMRADIUS;

            if rr0 * rr0 < c0.dist_sq(&other.circumcenter) {
                continue;
            }

            let s0 = Segment::new(*p0, *p1);

            for j in 0..Self::POINT_COUNT {
                let q0 = &other.points[j];
                let q1 = &other.points[(j + 1) % Self::POINT_COUNT];
                let c1 = &other.edge_centers[j];
                let r1 = Self::EDGE_RADIUSES[j];
                let rr1 = r1 + Self::CIRCUMRADIUS;

                if rr1 * rr1 < c0.dist_sq(&c1) {
                    continue;
                }

                let s1 = Segment::new(*q0, *q1);

                if s0.intersects(&s1) {
                    return true;
                }
            }
        }

        false
    }
}
