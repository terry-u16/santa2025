use crate::{
    common::{
        annealing::{self, SimdSelector, SingleScore},
        geo2d::Vec2,
        random::RandExtension as _,
    },
    neighbors,
    symmetric_annealer::loose_and_tighten::Square,
    tree::{Tree, TreeSet},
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

    //println!("{}", stats);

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
}

impl Env {
    pub fn new(
        n: usize,
        start_temp: f64,
        end_temp: f64,
        target_point: Vec2,
        square: Square,
        trees_to_remove: Vec<usize>,
    ) -> Self {
        let n = n - trees_to_remove.len() * 2;

        Self {
            n,
            start_temp,
            end_temp,
            target_point,
            square,
            trees_to_remove,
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
            trees.remove(2 * i + 1);
            trees.remove(2 * i);
        }

        let trees = TreeSet::new(trees);
        let mut score = 0.0;

        for i in 0..env.n / 2 {
            let tree0 = &trees[2 * i];
            let tree1 = &trees[2 * i + 1];

            let d0 = tree0.calc_dist_from_tree_convex_to_point(&env.target_point);
            let d1 = tree1.calc_dist_from_tree_convex_to_point(&env.target_point);
            score += d0.min(d1);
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
    new_tree0: Option<Tree>,
    new_tree1: Option<Tree>,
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

        let tree_index = rng.fast_gen_range_u16x1(0..env.n / 2);

        Some(Self {
            tree_index,
            dxy,
            dtheta,
            new_tree0: None,
            new_tree1: None,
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
        let tree0 = &state.trees[2 * self.tree_index];
        let tree1 = &state.trees[2 * self.tree_index + 1];
        let new_center0 = tree0.center() + self.dxy;
        let new_theta0 = tree0.rotation() + self.dtheta;

        let new_tree0 = Tree::new(new_center0, new_theta0);
        let new_tree1 = Tree::new(-new_center0, new_theta0 + PI);

        let old_dist = tree0
            .calc_dist_from_tree_convex_to_point(&env.target_point)
            .min(tree1.calc_dist_from_tree_convex_to_point(&env.target_point));
        let new_dist = new_tree0
            .calc_dist_from_tree_convex_to_point(&env.target_point)
            .min(new_tree1.calc_dist_from_tree_convex_to_point(&env.target_point));
        let dist_diff = new_dist - old_dist;
        let new_score = state.score + dist_diff;

        if new_score < threshold {
            return None;
        }

        if new_tree0.min_x() < env.square.min_x
            || new_tree0.max_x() > env.square.max_x
            || new_tree0.min_y() < env.square.min_y
            || new_tree0.max_y() > env.square.max_y
        {
            return None;
        }

        if state
            .trees
            .check_collision(&new_tree0, Some(2 * self.tree_index))
            || (new_tree0.maybe_collides_scalar(
                new_tree1.min_x(),
                new_tree1.max_x(),
                new_tree1.min_y(),
                new_tree1.max_y(),
            ) && new_tree0.collides(&new_tree1))
        {
            return None;
        }

        self.new_tree0 = Some(new_tree0);
        self.new_tree1 = Some(new_tree1);
        self.score_diff = dist_diff;

        Some(SingleScore(new_score))
    }

    fn postprocess(self, _env: &Self::Env, state: &mut Self::State) {
        let new_tree0 = self.new_tree0.unwrap();
        let new_tree1 = self.new_tree1.unwrap();
        state.score += self.score_diff;
        state.trees.set_tree(2 * self.tree_index, new_tree0);
        state.trees.set_tree(2 * self.tree_index + 1, new_tree1);
    }

    fn rollback(self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }
}
