use rand::{Rng, SeedableRng};
use rand_distr::Distribution as _;
use rand_distr::Normal;
use rand_pcg::Pcg64Dxsm;
use std::f64::consts::PI;
use std::time::Duration;

use crate::annealing::SimdSelector;
use crate::random::RandExtension;
use crate::{
    annealing::{self, SingleScore},
    geo2d::Vec2,
    tree::Tree,
    util::ChangeMinMax,
};

pub fn solve(id: usize, duration: Duration) -> Vec<Tree> {
    assert!(1 <= id && id <= 200);

    let start_temp = 1e0;
    let end_temp = 1e-4;
    let env = Env::new(id, start_temp, end_temp);
    let mut rng = Pcg64Dxsm::from_os_rng();
    let state = State::generate(&env, &mut rng);

    let (state, stats) = annealing::run_annealing::<Neighbors, SimdSelector, 16>(
        &env,
        state,
        env.start_temp,
        env.end_temp,
        duration,
        rng.random(),
    );

    eprintln!("=== id: {} ===", id);
    eprintln!("{}", stats);

    state.trees
}

neighbors! {
    Neighbors,
    Env,
    State,
    [
        MoveSingle => 1.0,
        RotateAll => 0.01,
    ]
}

#[derive(Debug, Clone)]
struct Env {
    n: usize,
    start_temp: f64,
    end_temp: f64,
}

impl Env {
    fn new(n: usize, start_temp: f64, end_temp: f64) -> Self {
        Self {
            n,
            start_temp,
            end_temp,
        }
    }
}

#[derive(Debug, Clone)]
struct State {
    trees: Vec<Tree>,
}

impl State {
    fn generate(env: &Env, rng: &mut impl Rng) -> Self {
        let mut trees: Vec<Tree> = Vec::with_capacity(env.n);

        for _ in 0..env.n {
            loop {
                let center =
                    Vec2::new(rng.random_range(-10.0..10.0), rng.random_range(-10.0..10.0));
                let rotation = rng.random_range(-PI..PI);
                let tree = Tree::new(center, rotation);

                if trees.iter().all(|t| !t.collides(&tree)) {
                    trees.push(tree);
                    break;
                }
            }
        }

        Self { trees }
    }
}

impl annealing::State for State {
    type Env = Env;
    type Score = SingleScore;

    fn score(&self, env: &Self::Env) -> Self::Score {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        let mut far_penalty = 0.0;

        for tree in self.trees.iter() {
            min_x.change_min(tree.min_x());
            max_x.change_max(tree.max_x());
            min_y.change_min(tree.min_y());
            max_y.change_max(tree.max_y());
            far_penalty += (tree.center().x.abs() - 10.0).max(0.0);
            far_penalty += (tree.center().y.abs() - 10.0).max(0.0);
        }

        let lx = max_x - min_x;
        let ly = max_y - min_y;
        let l = lx.max(ly);
        let score = (l * l + far_penalty) / env.n as f64;
        SingleScore(-score)
    }
}

#[derive(Debug, Clone, Copy)]
struct MoveSingle {
    tree_index: usize,
    old_tree: Tree,
    new_tree: Tree,
}

impl annealing::Neighbor for MoveSingle {
    type Env = Env;
    type State = State;

    fn generate(
        env: &Self::Env,
        state: &Self::State,
        rng: &mut annealing::AnnealingRng,
        progress: f64,
    ) -> Option<Self> {
        let scale = env.start_temp.powf(1.0 - progress) * env.end_temp.powf(progress);
        let xy_dist = Normal::new(0.0, scale).unwrap();
        let theta_dist = Normal::new(0.0, PI * scale).unwrap();

        let dx = xy_dist.sample(rng);
        let dy = xy_dist.sample(rng);
        let dtheta = theta_dist.sample(rng);

        let tree_index = rng.fast_gen_range_u16x1(0..env.n);
        let old_tree = state.trees[tree_index].clone();
        let new_center = Vec2::new(old_tree.center().x + dx, old_tree.center().y + dy);
        let mut new_rotation = old_tree.rotation() + dtheta;

        while new_rotation > PI {
            new_rotation -= 2.0 * PI;
        }

        while new_rotation < -PI {
            new_rotation += 2.0 * PI;
        }

        let new_tree = Tree::new(new_center, new_rotation);

        for (i, tree) in state.trees.iter().enumerate() {
            if i != tree_index && tree.collides(&new_tree) {
                return None;
            }
        }

        Some(Self {
            tree_index,
            old_tree,
            new_tree,
        })
    }

    fn preprocess(&mut self, _env: &Self::Env, state: &mut Self::State) {
        state.trees[self.tree_index] = self.new_tree;
    }

    fn postprocess(self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }

    fn rollback(self, _env: &Self::Env, state: &mut Self::State) {
        state.trees[self.tree_index] = self.old_tree;
    }
}

struct RotateAll {
    state: State,
}

impl annealing::Neighbor for RotateAll {
    type Env = Env;

    type State = State;

    fn generate(
        env: &Self::Env,
        state: &Self::State,
        rng: &mut annealing::AnnealingRng,
        progress: f64,
    ) -> Option<Self> {
        let mut new_state = state.clone();
        let scale = env.start_temp.powf(1.0 - progress) * env.end_temp.powf(progress);
        let theta_dist = Normal::new(0.0, PI * scale).unwrap();

        let dtheta = theta_dist.sample(rng);
        let sin = dtheta.sin();
        let cos = dtheta.cos();

        for tree in new_state.trees.iter_mut() {
            let x = tree.center().x;
            let y = tree.center().y;
            let center = Vec2::new(x * cos - y * sin, x * sin + y * cos);
            let mut new_rotation = tree.rotation() + dtheta;

            while new_rotation > PI {
                new_rotation -= 2.0 * PI;
            }

            while new_rotation < -PI {
                new_rotation += 2.0 * PI;
            }

            *tree = Tree::new(center, new_rotation);
        }

        Some(Self { state: new_state })
    }

    fn preprocess(&mut self, _env: &Self::Env, state: &mut Self::State) {
        std::mem::swap(state, &mut self.state);
    }

    fn postprocess(self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }

    fn rollback(self, _env: &Self::Env, state: &mut Self::State) {
        *state = self.state;
    }
}
