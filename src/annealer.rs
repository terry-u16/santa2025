use crate::common::random::RandExtension;
use crate::common::simd::AlignedF64;
use crate::neighbors;
use crate::{
    common::annealing::{self, SingleScore},
    common::geo2d::Vec2,
    tree::Tree,
};
use ac_library::Monoid;
use ac_library::Segtree;
use rand::Rng;
use rand_distr::Distribution as _;
use rand_distr::Normal;
use std::convert::Infallible;
use std::f64::consts::PI;
use std::marker::PhantomData;

pub fn calc_score(trees: &Vec<Tree>) -> f64 {
    let env = Env::new(trees.len(), 1e0, 1e0);
    let state = State::new(&env, trees.clone());
    let score = state.calc_score(&env) / trees.len() as f64;
    score
}

pub fn calc_score_all(trees: &[Vec<Tree>]) -> f64 {
    let mut total_score = 0.0;

    for trees in trees.iter() {
        total_score += calc_score(trees);
    }

    total_score
}

neighbors! {
    Neighbors,
    Env,
    State,
    [
        MoveSingle => 1.0,
        MoveAll => 0.001,
    ]
}

#[derive(Debug, Clone)]
pub struct Env {
    pub n: usize,
    pub start_temp: f64,
    pub end_temp: f64,
}

impl Env {
    pub fn new(n: usize, start_temp: f64, end_temp: f64) -> Self {
        Self {
            n,
            start_temp,
            end_temp,
        }
    }

    pub fn far_penalty(&self, tree: &Tree) -> f64 {
        (tree.center().x.abs() - 10.0)
            .max(tree.center().y.abs() - 10.0)
            .max(0.0)
    }

    pub fn scale(&self, progress: f64) -> f64 {
        self.start_temp.powf(1.0 - progress) * self.end_temp.powf(progress)
    }
}

#[derive(Clone)]
pub struct State {
    pub trees: Vec<Tree>,
    min_x_segtree: Segtree<Min>,
    max_x_segtree: Segtree<Max>,
    min_y_segtree: Segtree<Min>,
    max_y_segtree: Segtree<Max>,
    min_x: Vec<AlignedF64>,
    max_x: Vec<AlignedF64>,
    min_y: Vec<AlignedF64>,
    max_y: Vec<AlignedF64>,
    sum_penalty_segtree: Segtree<Additive>,
}

impl State {
    pub fn new(env: &Env, trees: Vec<Tree>) -> Self {
        let n = env.n;

        let mut min_x_segtree = Segtree::new(n);
        let mut max_x_segtree = Segtree::new(n);
        let mut min_y_segtree = Segtree::new(n);
        let mut max_y_segtree = Segtree::new(n);
        let mut sum_penalty_segtree = Segtree::new(n);
        let mut min_x = vec![AlignedF64([f64::NAN; 4]); (n + 3) / 4];
        let mut max_x = vec![AlignedF64([f64::NAN; 4]); (n + 3) / 4];
        let mut min_y = vec![AlignedF64([f64::NAN; 4]); (n + 3) / 4];
        let mut max_y = vec![AlignedF64([f64::NAN; 4]); (n + 3) / 4];

        for (i, tree) in trees.iter().enumerate() {
            min_x_segtree.set(i, tree.min_x());
            max_x_segtree.set(i, tree.max_x());
            min_y_segtree.set(i, tree.min_y());
            max_y_segtree.set(i, tree.max_y());
            sum_penalty_segtree.set(i, env.far_penalty(tree));

            let ii = i / 4;
            let jj = i % 4;
            min_x[ii].0[jj] = tree.min_x();
            max_x[ii].0[jj] = tree.max_x();
            min_y[ii].0[jj] = tree.min_y();
            max_y[ii].0[jj] = tree.max_y();
        }

        Self {
            trees,
            min_x_segtree,
            max_x_segtree,
            min_y_segtree,
            max_y_segtree,
            sum_penalty_segtree,
            min_x,
            max_x,
            min_y,
            max_y,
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

    pub fn calc_score(&self, _env: &Env) -> f64 {
        let min_x = self.min_x_segtree.all_prod();
        let max_x = self.max_x_segtree.all_prod();
        let min_y = self.min_y_segtree.all_prod();
        let max_y = self.max_y_segtree.all_prod();

        let lx = max_x - min_x;
        let ly = max_y - min_y;
        let l = lx.max(ly);
        let score = l * l;
        score
    }

    #[target_feature(enable = "avx,avx2")]
    unsafe fn check_collision(&self, new_tree: &Tree, skip_index: usize) -> bool {
        let n_chunks = self.min_x.len();

        for chunk_index in 0..n_chunks {
            let min_x_chunk = &self.min_x[chunk_index];
            let max_x_chunk = &self.max_x[chunk_index];
            let min_y_chunk = &self.min_y[chunk_index];
            let max_y_chunk = &self.max_y[chunk_index];

            let collision_mask =
                new_tree.maybe_collides(min_x_chunk, max_x_chunk, min_y_chunk, max_y_chunk);

            if collision_mask == 0 {
                continue;
            }

            for j in 0..4 {
                let tree_index = chunk_index * 4 + j;

                if ((collision_mask >> j) & 1 == 0) || chunk_index * 4 + j == skip_index {
                    continue;
                }

                let other_tree = &self.trees[tree_index];

                if new_tree.collides(other_tree) {
                    return true;
                }
            }
        }

        false
    }
}

impl annealing::State for State {
    type Env = Env;
    type Score = SingleScore;

    fn score(&self, env: &Self::Env) -> Self::Score {
        let mut score = self.calc_score(env);
        let far_penalty = self.sum_penalty_segtree.all_prod();
        score += far_penalty;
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
        let scale = env.scale(progress);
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

        if unsafe { state.check_collision(&new_tree, tree_index) } {
            return None;
        }

        Some(Self {
            tree_index,
            old_tree,
            new_tree,
        })
    }

    fn preprocess(&mut self, env: &Self::Env, state: &mut Self::State) {
        state
            .min_x_segtree
            .set(self.tree_index, self.new_tree.min_x());
        state
            .max_x_segtree
            .set(self.tree_index, self.new_tree.max_x());
        state
            .min_y_segtree
            .set(self.tree_index, self.new_tree.min_y());
        state
            .max_y_segtree
            .set(self.tree_index, self.new_tree.max_y());
        state
            .sum_penalty_segtree
            .set(self.tree_index, env.far_penalty(&self.new_tree));

        let ii = self.tree_index / 4;
        let jj = self.tree_index % 4;

        state.min_x[ii].0[jj] = self.new_tree.min_x();
        state.max_x[ii].0[jj] = self.new_tree.max_x();
        state.min_y[ii].0[jj] = self.new_tree.min_y();
        state.max_y[ii].0[jj] = self.new_tree.max_y();
    }

    fn postprocess(self, _env: &Self::Env, state: &mut Self::State) {
        state.trees[self.tree_index] = self.new_tree;
    }

    fn rollback(self, env: &Self::Env, state: &mut Self::State) {
        state
            .min_x_segtree
            .set(self.tree_index, self.old_tree.min_x());
        state
            .max_x_segtree
            .set(self.tree_index, self.old_tree.max_x());
        state
            .min_y_segtree
            .set(self.tree_index, self.old_tree.min_y());
        state
            .max_y_segtree
            .set(self.tree_index, self.old_tree.max_y());
        state
            .sum_penalty_segtree
            .set(self.tree_index, env.far_penalty(&self.old_tree));

        let ii = self.tree_index / 4;
        let jj = self.tree_index % 4;

        state.min_x[ii].0[jj] = self.old_tree.min_x();
        state.max_x[ii].0[jj] = self.old_tree.max_x();
        state.min_y[ii].0[jj] = self.old_tree.min_y();
        state.max_y[ii].0[jj] = self.old_tree.max_y();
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
        state: &Self::State,
        rng: &mut annealing::AnnealingRng,
        progress: f64,
    ) -> Option<Self> {
        let scale = env.scale(progress);
        let theta_dist = Normal::new(0.0, PI * scale).unwrap();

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

            if unsafe { state.check_collision(tree, i) } {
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

#[derive(Clone)]
pub struct Min(Infallible, PhantomData<fn() -> f64>);

impl Monoid for Min {
    type S = f64;

    fn identity() -> Self::S {
        f64::INFINITY
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        a.min(*b)
    }
}

#[derive(Clone)]
pub struct Max(Infallible, PhantomData<fn() -> f64>);

impl Monoid for Max {
    type S = f64;

    fn identity() -> Self::S {
        f64::NEG_INFINITY
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        a.max(*b)
    }
}

#[derive(Clone)]
pub struct Additive(Infallible, PhantomData<fn() -> f64>);

impl Monoid for Additive {
    type S = f64;

    fn identity() -> Self::S {
        0.0
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        a + b
    }
}
