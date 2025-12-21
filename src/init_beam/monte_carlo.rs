use crate::{common::geo2d::Vec2, tree::Tree};
use rand::Rng;
use rand_distr::{Distribution as _, Normal};
use std::f64::consts::PI;

pub fn run_monte_carlo(lx: f64, ly: f64, rng: &mut impl Rng) -> Vec<Tree> {
    const SAMPLE_COUNT: usize = 1000;
    const INTERVAL: usize = 30;
    const SCALE: f64 = 1.0;

    let mut samples = Vec::with_capacity(SAMPLE_COUNT);
    let mut tree = Tree::new(Vec2::new(lx / 2.0, ly / 2.0), 0.0);
    assert!(in_square(&tree, lx, ly));

    let xy_dist = Normal::new(0.0, SCALE).unwrap();
    let theta_dist = Normal::new(0.0, PI * SCALE).unwrap();

    for _ in 0..SAMPLE_COUNT {
        for _ in 0..INTERVAL {
            let dx = xy_dist.sample(rng);
            let dy = xy_dist.sample(rng);
            let dtheta = theta_dist.sample(rng);
            let dv = Vec2::new(dx, dy);
            let v = tree.center() + dv;
            let mut theta = tree.rotation() + dtheta;

            while theta > PI {
                theta -= 2.0 * PI;
            }

            while theta < -PI {
                theta += 2.0 * PI;
            }

            let new_tree = Tree::new(v, theta);

            if in_square(&new_tree, lx, ly) {
                tree = new_tree;
            }
        }

        samples.push(tree);
    }

    samples
}

fn in_square(tree: &Tree, lx: f64, ly: f64) -> bool {
    tree.min_x() >= 0.0 && tree.min_y() >= 0.0 && tree.max_x() <= lx && tree.max_y() <= ly
}
