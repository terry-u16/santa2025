use std::f64::consts::PI;

use crate::{
    common::{
        annealing::{self, SimdSelector, SingleScore},
        geo2d::Vec2,
    },
    neighbors,
    tree::{Tree, TreeSet},
};
use rand::{Rng, seq::IndexedRandom};
use rand_distr::{Distribution as _, Normal};

pub fn place_tree(
    samples: &[Tree],
    placed_trees: &[Tree],
    side_length: f64,
    rng: &mut impl rand::Rng,
) -> Tree {
    let env = Env::new(samples, placed_trees, side_length);
    let state = State::new(&env, rng);
    let (state, stats) = annealing::run_annealing::<Neighbors, SimdSelector, 16>(
        &env,
        state,
        5e0,
        5e-1,
        std::time::Duration::from_millis(10),
        rng.random(),
    );

    println!("{}", stats);
    println!("pos: {}", state.tree.center());
    println!("rot: {} deg", state.tree.rotation().to_degrees());
    println!(
        "min_x: {}, max_x: {}",
        state.tree.min_x(),
        state.tree.max_x()
    );
    println!(
        "min_y: {}, max_y: {}",
        state.tree.min_y(),
        state.tree.max_y()
    );

    state.tree
}

neighbors! {
    Neighbors,
    Env,
    State,
    [
        MoveTree => 1.0,
    ]
}

pub struct Env {
    samples: TreeSet,
    placed_trees: TreeSet,
    side_length: f64,
}

impl Env {
    const START_SCALE: f64 = 1.0;
    const END_SCALE: f64 = 1e-2;

    fn new(samples: &[Tree], placed_trees: &[Tree], side_length: f64) -> Self {
        Self {
            samples: TreeSet::new(samples.to_vec()),
            placed_trees: TreeSet::new(placed_trees.to_vec()),
            side_length,
        }
    }

    fn calc_scale(&self, progress: f64) -> f64 {
        Self::START_SCALE * (Self::END_SCALE / Self::START_SCALE).powf(progress)
    }

    fn is_valid(&self, tree: &Tree) -> bool {
        tree.min_x() >= 0.0
            && tree.max_x() <= self.side_length
            && tree.min_y() >= 0.0
            && tree.max_y() <= self.side_length
            && !self.placed_trees.check_collision(tree, None)
    }
}

#[derive(Clone)]
pub struct State {
    tree: Tree,
}

impl State {
    fn new(env: &Env, rng: &mut impl Rng) -> Self {
        let tree = env.samples.trees().choose(rng).unwrap().clone();
        Self { tree }
    }
}

impl annealing::State for State {
    type Env = Env;
    type Score = SingleScore;

    fn score(&self, env: &Self::Env) -> Self::Score {
        let score = env.samples.count_collisions(&self.tree, None) as f64;
        SingleScore(-score)
    }
}

struct MoveTree {
    old_tree: Tree,
    new_tree: Tree,
}

impl annealing::Neighbor for MoveTree {
    type Env = Env;
    type State = State;

    fn generate(
        env: &Self::Env,
        state: &mut Self::State,
        rng: &mut annealing::AnnealingRng,
        progress: f64,
    ) -> Option<Self> {
        let old_tree = state.tree.clone();
        let scale = env.calc_scale(progress);
        let xy_dist = Normal::new(0.0, scale).unwrap();
        let theta_dist = Normal::new(0.0, PI * scale).unwrap();

        let dx = xy_dist.sample(rng);
        let dy = xy_dist.sample(rng);
        let dtheta = theta_dist.sample(rng);
        let dv = Vec2::new(dx, dy);
        let v = old_tree.center() + dv;

        let mut theta = old_tree.rotation() + dtheta;

        while theta > PI {
            theta -= 2.0 * PI;
        }

        while theta < -PI {
            theta += 2.0 * PI;
        }

        let new_tree = Tree::new(v, theta);

        if env.is_valid(&new_tree) {
            Some(Self { old_tree, new_tree })
        } else {
            // 二分探索
            const THRESHOLD: f64 = 1e-3;
            let mut ok = 0.0;
            let mut ng = 1.0;
            let len = dv.len();
            let mut new_tree = old_tree.clone();

            while len * (ng - ok) >= THRESHOLD {
                let mid = (ok + ng) / 2.0;
                let mid_dv = dv * mid;
                let mid_dtheta = dtheta * mid;
                let mid_v = old_tree.center() + mid_dv;
                let mut mid_theta = old_tree.rotation() + mid_dtheta;

                while mid_theta > PI {
                    mid_theta -= 2.0 * PI;
                }

                while mid_theta < -PI {
                    mid_theta += 2.0 * PI;
                }

                let mid_tree = Tree::new(mid_v, mid_theta);

                if env.is_valid(&mid_tree) {
                    ok = mid;
                    new_tree = mid_tree;
                } else {
                    ng = mid;
                }
            }

            Some(Self { old_tree, new_tree })
        }
    }

    fn preprocess(&mut self, _env: &Self::Env, state: &mut Self::State) {
        state.tree = self.new_tree.clone();
    }

    fn postprocess(self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }

    fn rollback(self, _env: &Self::Env, state: &mut Self::State) {
        state.tree = self.old_tree;
    }
}
