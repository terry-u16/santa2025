pub mod loose_and_tighten;

use crate::common::random::RandExtension;
use crate::common::simd::AlignedF64;
use crate::neighbors;
use crate::{
    common::annealing::{self, SingleScore},
    common::geo2d::Vec2,
    tree::Tree,
};
use rand::Rng;
use rand_distr::Distribution as _;
use rand_distr::Normal;
use std::arch::x86_64::{_mm256_max_pd, _mm256_min_pd, _mm256_set1_pd};
use std::f64::consts::PI;

pub fn calc_score(trees: &[Tree]) -> f64 {
    let env = Env::new(trees.len(), f64::NAN, f64::NAN);
    let state = State::new(&env, trees.to_vec());
    let score = state.calc_score(&env) / trees.len() as f64;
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
}

impl Env {
    pub fn new(n: usize, start_temp: f64, end_temp: f64) -> Self {
        Self {
            n,
            start_temp,
            end_temp,
        }
    }

    pub fn scale(&self, progress: f64) -> f64 {
        self.start_temp.powf(1.0 - progress) * self.end_temp.powf(progress) * 3.0
    }
}

#[derive(Clone)]
pub struct State {
    pub trees: Vec<Tree>,
    min_x: Vec<AlignedF64>,
    max_x: Vec<AlignedF64>,
    min_y: Vec<AlignedF64>,
    max_y: Vec<AlignedF64>,
    min_x_all: f64,
    max_x_all: f64,
    min_y_all: f64,
    max_y_all: f64,
    iter: u64,
    neigh_scale: f64,
}

impl State {
    pub fn new(env: &Env, trees: Vec<Tree>) -> Self {
        let n = env.n;

        let mut min_x = vec![AlignedF64([f64::INFINITY; 4]); (n + 3) / 4];
        let mut max_x = vec![AlignedF64([f64::NEG_INFINITY; 4]); (n + 3) / 4];
        let mut min_y = vec![AlignedF64([f64::INFINITY; 4]); (n + 3) / 4];
        let mut max_y = vec![AlignedF64([f64::NEG_INFINITY; 4]); (n + 3) / 4];

        for (i, tree) in trees.iter().enumerate() {
            let ii = i / 4;
            let jj = i % 4;
            min_x[ii].0[jj] = tree.min_x();
            max_x[ii].0[jj] = tree.max_x();
            min_y[ii].0[jj] = tree.min_y();
            max_y[ii].0[jj] = tree.max_y();
        }

        let min_x_all = min_x
            .iter()
            .flat_map(|a| a.0.iter().cloned())
            .fold(f64::INFINITY, f64::min);
        let max_x_all = max_x
            .iter()
            .flat_map(|a| a.0.iter().cloned())
            .fold(f64::NEG_INFINITY, f64::max);
        let min_y_all = min_y
            .iter()
            .flat_map(|a| a.0.iter().cloned())
            .fold(f64::INFINITY, f64::min);
        let max_y_all = max_y
            .iter()
            .flat_map(|a| a.0.iter().cloned())
            .fold(f64::NEG_INFINITY, f64::max);

        let scale = env.start_temp;

        Self {
            trees,
            min_x,
            max_x,
            min_y,
            max_y,
            min_x_all,
            max_x_all,
            min_y_all,
            max_y_all,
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

    pub fn calc_score(&self, env: &Env) -> f64 {
        Self::calc_score_from_xy(
            self.min_x_all,
            self.max_x_all,
            self.min_y_all,
            self.max_y_all,
            env,
        )
    }

    pub fn calc_score_from_xy(min_x: f64, max_x: f64, min_y: f64, max_y: f64, _env: &Env) -> f64 {
        let lx = max_x - min_x;
        let ly = max_y - min_y;
        let l = lx.max(ly);
        let score = l * l;
        score
    }

    #[target_feature(enable = "avx,avx2")]
    unsafe fn update_min_max_all(&mut self) {
        let mut min_x = _mm256_set1_pd(f64::INFINITY);
        let mut max_x = _mm256_set1_pd(f64::NEG_INFINITY);
        let mut min_y = _mm256_set1_pd(f64::INFINITY);
        let mut max_y = _mm256_set1_pd(f64::NEG_INFINITY);

        let n_chunks = self.min_x.len();

        for chunk_index in 0..n_chunks {
            let min_x_chunk = self.min_x[chunk_index].load();
            let max_x_chunk = self.max_x[chunk_index].load();
            let min_y_chunk = self.min_y[chunk_index].load();
            let max_y_chunk = self.max_y[chunk_index].load();

            min_x = _mm256_min_pd(min_x, min_x_chunk);
            max_x = _mm256_max_pd(max_x, max_x_chunk);
            min_y = _mm256_min_pd(min_y, min_y_chunk);
            max_y = _mm256_max_pd(max_y, max_y_chunk);
        }

        let min_x: AlignedF64 = min_x.into();
        let max_x: AlignedF64 = max_x.into();
        let min_y: AlignedF64 = min_y.into();
        let max_y: AlignedF64 = max_y.into();

        let min_x = min_x.0.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_x = max_x.0.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let min_y = min_y.0.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_y = max_y.0.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

        self.min_x_all = min_x;
        self.max_x_all = max_x;
        self.min_y_all = min_y;
        self.max_y_all = max_y;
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
        let old_tree = &state.trees[tree_index];
        let new_center = Vec2::new(old_tree.center().x + dx, old_tree.center().y + dy);
        let mut new_rotation = old_tree.rotation() + dtheta;
        let new_tree = Tree::new(new_center, new_rotation);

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

        Some(Self {
            tree_index,
            new_tree,
        })
    }

    fn eval(
        &mut self,
        env: &Self::Env,
        state: &Self::State,
        _progress: f64,
        threshold: f64,
    ) -> Option<<Self::State as annealing::State>::Score> {
        // 微妙に嘘だが、安全方向なので気にしない
        let min_x = state.min_x_all.min(self.new_tree.min_x());
        let max_x = state.max_x_all.max(self.new_tree.max_x());
        let min_y = state.min_y_all.min(self.new_tree.min_y());
        let max_y = state.max_y_all.max(self.new_tree.max_y());
        let score = -State::calc_score_from_xy(min_x, max_x, min_y, max_y, env);

        if score < threshold {
            return None;
        }

        // 衝突判定
        if unsafe { state.check_collision(&self.new_tree, self.tree_index) } {
            return None;
        }

        Some(SingleScore(score))
    }

    fn preprocess(&mut self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }

    fn postprocess(self, _env: &Self::Env, state: &mut Self::State) {
        state.trees[self.tree_index] = self.new_tree;

        let ii = self.tree_index / 4;
        let jj = self.tree_index % 4;

        state.min_x[ii].0[jj] = self.new_tree.min_x();
        state.max_x[ii].0[jj] = self.new_tree.max_x();
        state.min_y[ii].0[jj] = self.new_tree.min_y();
        state.max_y[ii].0[jj] = self.new_tree.max_y();
        unsafe {
            state.update_min_max_all();
        }
    }

    fn rollback(self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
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
