use crate::common::random::RandExtension;
use crate::neighbors;
use crate::tree::TreeSet;
use crate::{
    common::annealing::{self, SingleScore},
    common::geo2d::Vec2,
    tree::{FixedAxisConstraint, Tree},
};
use rand::Rng;
use rand_distr::Distribution as _;
use rand_distr::Normal;
use std::f64::consts::PI;

pub fn calc_actual_score(trees: &[Tree]) -> f64 {
    let min_x = trees
        .iter()
        .map(|t| t.min_x())
        .fold(f64::INFINITY, f64::min);
    let max_x = trees
        .iter()
        .map(|t| t.max_x())
        .fold(f64::NEG_INFINITY, f64::max);
    let min_y = trees
        .iter()
        .map(|t| t.min_y())
        .fold(f64::INFINITY, f64::min);
    let max_y = trees
        .iter()
        .map(|t| t.max_y())
        .fold(f64::NEG_INFINITY, f64::max);
    let lx = max_x - min_x;
    let ly = max_y - min_y;
    let l = lx.max(ly);

    let score = l * l / trees.len() as f64;
    score
}

neighbors! {
    Neighbors,
    Env,
    State,
    [
        MoveSingle => 1.0,
        MoveAll => 1e-4,
    ]
}

#[derive(Debug, Clone)]
pub struct Env {
    pub n: usize,
    pub start_temp: f64,
    pub end_temp: f64,
    pub constraint: Option<FixedAxisConstraint>,
}

impl Env {
    pub fn new(n: usize, start_temp: f64, end_temp: f64) -> Self {
        Self {
            n,
            start_temp,
            end_temp,
            constraint: None,
        }
    }

    pub fn set_constraint(&mut self, constraint: FixedAxisConstraint) {
        self.constraint = Some(constraint);
    }

    pub fn scale(&self, progress: f64) -> f64 {
        self.start_temp.powf(1.0 - progress) * self.end_temp.powf(progress) * 3e1
    }
}

#[derive(Clone)]
pub struct State {
    trees: TreeSet,
    iter: u64,
    neigh_scale: f64,
}

impl State {
    pub fn new(env: &Env, trees: Vec<Tree>) -> Self {
        let trees = TreeSet::new(trees);
        let scale = env.start_temp;

        Self {
            trees,
            iter: 0,
            neigh_scale: scale,
        }
    }

    pub fn generate(env: &Env, rng: &mut impl Rng) -> Self {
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

        Self::new(env, trees)
    }

    pub fn trees(&self) -> &Vec<Tree> {
        self.trees.trees()
    }

    pub fn calc_score(&self, env: &Env) -> f64 {
        let (lx, ly) = self.trees.calc_edge_len_xy();
        if let Some(constraint) = env.constraint {
            if !constraint.is_feasible_lens(lx, ly) {
                return f64::INFINITY;
            }
        }
        lx.max(ly)
    }

    fn update_neigh_scale_if_needed(&mut self, env: &Env, progress: f64) {
        self.iter += 1;

        if self.iter % 128 == 0 {
            self.neigh_scale = env.scale(progress);
        }
    }
}

impl annealing::State for State {
    type Env = Env;
    type Score = SingleScore;

    fn score(&self, env: &Self::Env) -> Self::Score {
        let score = self.calc_score(env);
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
        state: &mut Self::State,
        rng: &mut annealing::AnnealingRng,
        progress: f64,
    ) -> Option<Self> {
        state.update_neigh_scale_if_needed(env, progress);
        let xy_dist = Normal::new(0.0, state.neigh_scale).unwrap();
        let theta_dist = Normal::new(0.0, PI * state.neigh_scale).unwrap();

        let dx = xy_dist.sample(rng);
        let dy = xy_dist.sample(rng);
        let dtheta = theta_dist.sample(rng);

        let tree_index = rng.fast_gen_range_u16x1(0..env.n);
        let old_tree = state.trees[tree_index].clone();
        let new_center = Vec2::new(old_tree.center().x + dx, old_tree.center().y + dy);
        let mut new_rotation = old_tree.rotation() + dtheta;

        if new_center.x <= -100.0
            || new_center.x >= 100.0
            || new_center.y <= -100.0
            || new_center.y >= 100.0
        {
            return None;
        }

        while new_rotation > PI {
            new_rotation -= 2.0 * PI;
        }

        while new_rotation < -PI {
            new_rotation += 2.0 * PI;
        }

        let new_tree = Tree::new(new_center, new_rotation);

        if state.trees.check_collision(&new_tree, Some(tree_index)) {
            return None;
        }

        Some(Self {
            tree_index,
            old_tree,
            new_tree,
        })
    }

    fn preprocess(&mut self, _env: &Self::Env, state: &mut Self::State) {
        state.trees.set_tree(self.tree_index, self.new_tree);
    }

    fn postprocess(self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }

    fn rollback(self, _env: &Self::Env, state: &mut Self::State) {
        state.trees.set_tree(self.tree_index, self.old_tree);
    }
}

struct MoveAll {
    state: State,
}

impl annealing::Neighbor for MoveAll {
    type Env = Env;
    type State = State;

    fn generate(
        env: &Self::Env,
        state: &mut Self::State,
        rng: &mut annealing::AnnealingRng,
        progress: f64,
    ) -> Option<Self> {
        state.update_neigh_scale_if_needed(env, progress);
        let theta_dist = Normal::new(0.0, PI * state.neigh_scale).unwrap();

        // 中心を原点に移動
        // 遠いところに行って欲しくないため
        let x_average = state.trees.iter().map(|tree| tree.center().x).sum::<f64>() / env.n as f64;
        let y_average = state.trees.iter().map(|tree| tree.center().y).sum::<f64>() / env.n as f64;
        let dx = -x_average;
        let dy = -y_average;
        let dtheta = theta_dist.sample(rng);

        let mut new_trees: Vec<Tree> = Vec::with_capacity(env.n);

        for tree in state.trees.iter() {
            let new_center = Vec2::new(tree.center().x + dx, tree.center().y + dy);
            let mut new_rotation = tree.rotation() + dtheta;

            while new_rotation > PI {
                new_rotation -= 2.0 * PI;
            }

            while new_rotation < -PI {
                new_rotation += 2.0 * PI;
            }

            let new_tree = Tree::new(new_center, new_rotation);
            new_trees.push(new_tree);
        }

        let state = State::new(env, new_trees);

        for i in 0..env.n {
            let tree = &state.trees[i];

            if state.trees.check_collision(tree, Some(i)) {
                return None;
            }
        }

        Some(Self { state })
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
