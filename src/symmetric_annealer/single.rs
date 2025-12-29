use crate::common::random::RandExtension;
use crate::neighbors;
use crate::tree::TreeSet;
use crate::{
    common::annealing::{self, SingleScore},
    common::geo2d::Vec2,
    tree::Tree,
};
use anyhow::ensure;
use rand::Rng;
use rand_distr::Distribution as _;
use rand_distr::Normal;
use std::f64::consts::PI;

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
}

impl Env {
    pub fn new(n: usize, start_temp: f64, end_temp: f64) -> Self {
        assert!(n % 2 == 0);

        Self {
            n,
            start_temp,
            end_temp,
        }
    }

    pub fn scale(&self, progress: f64) -> f64 {
        self.start_temp.powf(1.0 - progress) * self.end_temp.powf(progress) * 1e1
    }
}

#[derive(Clone)]
pub struct State {
    trees: TreeSet,
    iter: u64,
    neigh_scale: f64,
}

impl State {
    pub fn generate(env: &Env, rng: &mut impl Rng) -> Self {
        let mut trees = Vec::with_capacity(env.n);

        for _ in 0..env.n / 2 {
            let set = TreeSet::new(trees.clone());

            loop {
                let x = rng.random_range(1.0..20.0);
                let y = rng.random_range(1.0..20.0);
                let center1 = Vec2::new(x, y);
                let center2 = Vec2::new(-x, -y);
                let rotation = rng.random_range(-PI..PI);
                let tree1 = Tree::new(center1, rotation);
                let tree2 = Tree::new(center2, rotation + PI);

                if !set.check_collision(&tree1, None) && !set.check_collision(&tree2, None) {
                    trees.push(tree1);
                    trees.push(tree2);
                    break;
                }
            }
        }

        Self::new(env, trees).unwrap()
    }

    pub fn new(env: &Env, trees: Vec<Tree>) -> anyhow::Result<Self> {
        for i in 0..env.n / 2 {
            let tree0 = &trees[2 * i];
            let tree1 = &trees[2 * i + 1];
            ensure!(
                tree0.center() == -tree1.center()
                    && ((tree0.rotation() - tree1.rotation()).abs() - PI).abs() < 1e-9,
                "Trees at index {} and {} are not symmetric",
                2 * i,
                2 * i + 1
            );
        }

        let trees = TreeSet::new(trees);
        let scale = env.start_temp;

        Ok(Self {
            trees,
            iter: 0,
            neigh_scale: scale,
        })
    }

    pub fn trees(&self) -> &Vec<Tree> {
        self.trees.trees()
    }

    pub fn calc_score(&self, _env: &Env) -> f64 {
        self.trees.calc_edge_len()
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
    tree_index1: usize,
    tree_index2: usize,
    old_tree1: Tree,
    old_tree2: Tree,
    new_tree1: Tree,
    new_tree2: Tree,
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

        let tree_index1 = rng.fast_gen_range_u16x1(0..env.n / 2) * 2;
        let tree_index2 = tree_index1 + 1;
        let old_tree1 = state.trees[tree_index1].clone();
        let old_tree2 = state.trees[tree_index2].clone();
        let new_center = Vec2::new(old_tree1.center().x + dx, old_tree1.center().y + dy);
        let mut new_rotation = old_tree1.rotation() + dtheta;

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

        let new_tree1 = Tree::new(new_center, new_rotation);
        let new_tree2 = Tree::new(-new_center, new_rotation + PI);

        if state.trees.check_collision(&new_tree1, Some(tree_index1))
            || (new_tree1.maybe_collides_scalar(
                new_tree2.min_x(),
                new_tree2.max_x(),
                new_tree2.min_y(),
                new_tree2.max_y(),
            ) && new_tree1.collides(&new_tree2))
        {
            return None;
        }

        Some(Self {
            tree_index1,
            tree_index2,
            old_tree1,
            old_tree2,
            new_tree1,
            new_tree2,
        })
    }

    fn preprocess(&mut self, _env: &Self::Env, state: &mut Self::State) {
        state.trees.set_tree(self.tree_index1, self.new_tree1);
        state.trees.set_tree(self.tree_index2, self.new_tree2);
    }

    fn postprocess(self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }

    fn rollback(self, _env: &Self::Env, state: &mut Self::State) {
        state.trees.set_tree(self.tree_index1, self.old_tree1);
        state.trees.set_tree(self.tree_index2, self.old_tree2);
    }
}
