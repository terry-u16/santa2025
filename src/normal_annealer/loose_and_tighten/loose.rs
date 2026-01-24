use crate::{
    common::{
        annealing::{self, SimdSelector, SingleScore},
        geo2d::Vec2,
        random::RandExtension as _,
    },
    neighbors,
    normal_annealer::loose_and_tighten::Square,
    tree::{FixedAxisConstraint, Tree, TreeSet},
};
use rand::Rng;
use rand_distr::Distribution as _;
use rand_distr::Normal;
use std::f64::consts::PI;

pub(super) fn run(
    trees: &[Tree],
    square: Square,
    target_point: Vec2,
    trees_to_remove: Vec<usize>,
    high_temp: f64,
    low_temp: f64,
    duration_mul: f64,
    constraint: Option<FixedAxisConstraint>,
    rng: &mut impl Rng,
) -> Vec<Tree> {
    let temp0 = high_temp * 1e1;
    let temp1 = low_temp * 1e2;
    let env = Env::new(
        trees.len(),
        temp0,
        temp1,
        target_point,
        square,
        trees_to_remove,
        constraint,
    );
    let state = State::new(&env, trees.to_vec());
    let (state, _stats) = annealing::run_annealing::<Neighbors, SimdSelector, 128>(
        &env,
        state,
        env.start_temp,
        env.end_temp,
        std::time::Duration::from_millis((env.n as f64 * 5.0 * duration_mul) as u64),
        rng.random(),
    );
    //eprintln!("{}", stats);

    state.trees().clone()
}

neighbors! {
    Neighbors,
    Env,
    State,
    [
        MoveSingle => 1.0,
    ]
}

#[derive(Debug, Clone)]
pub struct Env {
    pub n: usize,
    pub start_temp: f64,
    pub end_temp: f64,
    target_point: Vec2,
    square: Square,
    trees_to_remove: Vec<usize>,
    constraint: Option<FixedAxisConstraint>,
}

impl Env {
    pub fn new(
        n: usize,
        start_temp: f64,
        end_temp: f64,
        target_point: Vec2,
        square: Square,
        trees_to_remove: Vec<usize>,
        constraint: Option<FixedAxisConstraint>,
    ) -> Self {
        let n = n - trees_to_remove.len();

        Self {
            n,
            start_temp,
            end_temp,
            target_point,
            square,
            trees_to_remove,
            constraint,
        }
    }

    pub fn scale(&self, progress: f64) -> f64 {
        self.start_temp.powf(1.0 - progress) * self.end_temp.powf(progress)
    }
}

#[derive(Clone)]
pub struct State {
    trees: TreeSet,
    iter: u64,
    neigh_scale: f64,
    score: f64,
}

impl State {
    pub fn new(env: &Env, mut trees: Vec<Tree>) -> Self {
        for &i in env.trees_to_remove.iter().rev() {
            trees.remove(i);
        }

        let trees = TreeSet::new(trees);
        let mut score = 0.0;

        for tree in trees.iter() {
            score += tree.calc_dist_from_tree_convex_to_point(&env.target_point);
        }

        let scale = env.start_temp;

        Self {
            trees,
            iter: 0,
            neigh_scale: scale,
            score,
        }
    }

    pub fn trees(&self) -> &Vec<Tree> {
        &self.trees.trees()
    }

    pub fn calc_score(&self, _env: &Env) -> f64 {
        self.score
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
        SingleScore(score)
    }
}

#[derive(Debug, Clone, Copy)]
struct MoveSingle {
    tree_index: usize,
    dxy: Vec2,
    dtheta: f64,
    new_tree: Option<Tree>,
    score_diff: f64,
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
        let dxy = Vec2::new(dx, dy);

        let tree_index = rng.fast_gen_range_u16x1(0..env.n);

        Some(Self {
            tree_index,
            dxy,
            dtheta,
            new_tree: None,
            score_diff: f64::NAN,
        })
    }

    fn preprocess(&mut self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }

    fn eval(
        &mut self,
        env: &Self::Env,
        state: &Self::State,
        _progress: f64,
        threshold: f64,
    ) -> Option<<Self::State as annealing::State>::Score> {
        let tree = &state.trees[self.tree_index];
        let new_center = tree.center() + self.dxy;
        let new_theta = tree.rotation() + self.dtheta;
        let new_tree = Tree::new(new_center, new_theta);

        let old_dist = tree.calc_dist_from_tree_convex_to_point(&env.target_point);
        let new_dist = new_tree.calc_dist_from_tree_convex_to_point(&env.target_point);
        let dist_diff = new_dist - old_dist;
        let new_score = state.score + dist_diff;

        if new_score < threshold {
            return None;
        }

        if new_tree.min_x() < env.square.min_x
            || new_tree.max_x() > env.square.max_x
            || new_tree.min_y() < env.square.min_y
            || new_tree.max_y() > env.square.max_y
        {
            return None;
        }

        if state
            .trees
            .check_collision(&new_tree, Some(self.tree_index))
        {
            return None;
        }

        if let Some(constraint) = env.constraint {
            let (lx, ly) = state
                .trees
                .calc_edge_len_xy_with_replacement(self.tree_index, &new_tree);
            if !constraint.is_feasible_lens(lx, ly) {
                return None;
            }
        }

        self.new_tree = Some(new_tree);
        self.score_diff = dist_diff;

        Some(SingleScore(new_score))
    }

    fn postprocess(self, _env: &Self::Env, state: &mut Self::State) {
        let new_tree = self.new_tree.unwrap();
        state.score += self.score_diff;
        state.trees.set_tree(self.tree_index, new_tree);
    }

    fn rollback(self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }
}
