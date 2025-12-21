use crate::{common::geo2d::Vec2, tree::Tree};
use rand::Rng;
use rand_distr::{Distribution as _, Normal};
use std::f64::consts::PI;

pub fn run_monte_carlo(side_length: f64, rng: &mut impl Rng) -> Vec<Tree> {
    const SAMPLE_COUNT: usize = 2000;
    const INTERVAL: usize = 30;
    const SCALE: f64 = 1.0;

    let mut samples = Vec::with_capacity(SAMPLE_COUNT);
    let mut tree = Tree::new(Vec2::new(side_length / 2.0, side_length / 2.0), 0.0);
    assert!(in_square(&tree, side_length));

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

            if in_square(&new_tree, side_length) {
                tree = new_tree;
            } else {
                // 二分探索
                let mut ok = 0.0;
                let mut ng = 1.0;
                let len = dv.len();
                let mut new_tree = tree.clone();

                while len * (ng - ok) >= 1e-6 {
                    let mid = (ok + ng) / 2.0;
                    let mid_dv = dv * mid;
                    let mid_dtheta = dtheta * mid;
                    let mid_v = tree.center() + mid_dv;
                    let mut mid_theta = tree.rotation() + mid_dtheta;

                    while mid_theta > PI {
                        mid_theta -= 2.0 * PI;
                    }

                    while mid_theta < -PI {
                        mid_theta += 2.0 * PI;
                    }

                    let mid_tree = Tree::new(mid_v, theta);

                    if in_square(&mid_tree, side_length) {
                        ok = mid;
                        new_tree = mid_tree;
                    } else {
                        ng = mid;
                    }
                }

                tree = new_tree;
            }
        }

        samples.push(tree);
    }

    samples
}

fn in_square(tree: &Tree, side_len: f64) -> bool {
    tree.min_x() >= 0.0
        && tree.min_y() >= 0.0
        && tree.max_x() <= side_len
        && tree.max_y() <= side_len
}
