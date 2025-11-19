use crate::geo2d::{Segment, Vec2};

pub const EPS: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tree {
    points: [Vec2; Self::POINT_COUNT],
    circumcenter: Vec2,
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
    const ORIGINAL_CIRCUMCENTER: Vec2 = Vec2::new(0.0, 0.2971875);
    const CIRCUMRADIUS: f64 = 0.5028125 + EPS;

    pub fn new(center: Vec2, rot: f64) -> Self {
        let sin = rot.sin();
        let cos = rot.cos();

        let points = Self::ORIGINAL_POINTS.map(|p| {
            let rotated = Vec2::new(p.x * cos - p.y * sin, p.x * sin + p.y * cos);
            rotated + center
        });

        let circumcenter = Vec2::new(
            Self::ORIGINAL_CIRCUMCENTER.x * cos - Self::ORIGINAL_CIRCUMCENTER.y * sin,
            Self::ORIGINAL_CIRCUMCENTER.x * sin + Self::ORIGINAL_CIRCUMCENTER.y * cos,
        ) + center;

        Self {
            points,
            circumcenter,
        }
    }

    pub fn collides(&self, other: &Self) -> bool {
        let dist_sq = self.circumcenter.dist_sq(&other.circumcenter);
        let radius_sum = Self::CIRCUMRADIUS * 2.0;

        if dist_sq > radius_sum * radius_sum {
            return false;
        }

        for i in 0..Self::POINT_COUNT {
            let p0 = &self.points[i];
            let p1 = &self.points[(i + 1) % Self::POINT_COUNT];
            let s0 = Segment::new(*p0, *p1);

            for j in 0..Self::POINT_COUNT {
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

    pub fn circumcenter(&self) -> Vec2 {
        self.circumcenter
    }
}
