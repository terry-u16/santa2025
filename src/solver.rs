use ac_library::Monoid;
use ac_library::Segtree;
use primitive_types::U256;
use rand::{Rng, SeedableRng};
use rand_distr::Distribution as _;
use rand_distr::Normal;
use rand_pcg::Pcg64Dxsm;
use std::convert::Infallible;
use std::f64::consts::PI;
use std::marker::PhantomData;
use std::time::Duration;

use crate::annealing::SimdSelector;
use crate::random::RandExtension;
use crate::{
    annealing::{self, SingleScore},
    geo2d::Vec2,
    tree::Tree,
};

pub fn solve(id: usize, duration: Duration, trees: Option<Vec<Tree>>, verbose: bool) -> Vec<Tree> {
    assert!(1 <= id && id <= 200);

    let start_temp = 1e-2;
    let end_temp = 1e-5;
    let env = Env::new(id, start_temp, end_temp);
    let mut rng = Pcg64Dxsm::from_os_rng();
    let state = trees
        .map(|trees| State::new(&env, trees))
        .unwrap_or_else(|| State::generate(&env, &mut rng));

    let (state, stats) = annealing::run_annealing::<Neighbors, SimdSelector, 16>(
        &env,
        state,
        env.start_temp,
        env.end_temp,
        duration,
        rng.random(),
    );

    if verbose {
        eprintln!("=== id: {} ===", id);
        eprintln!("{}", stats);
    }

    let initial_score = -stats.initial_score();
    let final_score = -stats.best_score();
    let n = env.n as f64;

    if initial_score > final_score {
        eprintln!(
            "id: {:0>3} | {:.5} -> {:.5} updated!",
            id,
            -stats.initial_score() / n,
            -stats.best_score() / n
        );
    } else {
        eprintln!(
            "id: {:0>3} | {:.5} -> {:.5}",
            id,
            -stats.initial_score() / n,
            -stats.best_score() / n
        );
    }

    state.trees
}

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
        MoveAll => 0.005,
    ]
}

#[derive(Debug, Clone)]
struct Env {
    n: usize,
    start_temp: f64,
    end_temp: f64,
}

impl Env {
    const FLAG_MATRIX_SIZE: usize = 31;
    const OFFSET: f64 = 15.0;

    fn new(n: usize, start_temp: f64, end_temp: f64) -> Self {
        Self {
            n,
            start_temp,
            end_temp,
        }
    }

    fn far_penalty(&self, tree: &Tree) -> f64 {
        (tree.center().x.abs() - 10.0)
            .max(tree.center().y.abs() - 10.0)
            .max(0.0)
    }

    fn scale(&self, progress: f64) -> f64 {
        self.start_temp.powf(1.0 - progress) * self.end_temp.powf(progress)
    }
}

#[derive(Clone)]
struct State {
    trees: Vec<Tree>,
    min_x_segtree: Segtree<Min>,
    max_x_segtree: Segtree<Max>,
    min_y_segtree: Segtree<Min>,
    max_y_segtree: Segtree<Max>,
    sum_penalty_segtree: Segtree<Additive>,
    flags: [[U256; Env::FLAG_MATRIX_SIZE]; Env::FLAG_MATRIX_SIZE],
}

impl State {
    fn new(env: &Env, trees: Vec<Tree>) -> Self {
        let n = env.n;

        let mut min_x_segtree = Segtree::new(n);
        let mut max_x_segtree = Segtree::new(n);
        let mut min_y_segtree = Segtree::new(n);
        let mut max_y_segtree = Segtree::new(n);
        let mut sum_penalty_segtree = Segtree::new(n);
        let mut flags = [[U256::zero(); Env::FLAG_MATRIX_SIZE]; Env::FLAG_MATRIX_SIZE];

        for (i, tree) in trees.iter().enumerate() {
            min_x_segtree.set(i, tree.min_x());
            max_x_segtree.set(i, tree.max_x());
            min_y_segtree.set(i, tree.min_y());
            max_y_segtree.set(i, tree.max_y());
            sum_penalty_segtree.set(i, env.far_penalty(tree));

            let min_x = (tree.min_x() + Env::OFFSET) as usize;
            let max_x = (tree.max_x() + Env::OFFSET) as usize;
            let min_y = (tree.min_y() + Env::OFFSET) as usize;
            let max_y = (tree.max_y() + Env::OFFSET) as usize;

            for x in min_x..=max_x {
                for y in min_y..=max_y {
                    flags[x][y] |= U256::one() << i;
                }
            }
        }

        Self {
            trees,
            min_x_segtree,
            max_x_segtree,
            min_y_segtree,
            max_y_segtree,
            sum_penalty_segtree,
            flags,
        }
    }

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

        Self::new(env, trees)
    }

    fn calc_score(&self, _env: &Env) -> f64 {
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

        let min_x = (new_tree.min_x() + Env::OFFSET) as usize;
        let max_x = (new_tree.max_x() + Env::OFFSET) as usize;
        let min_y = (new_tree.min_y() + Env::OFFSET) as usize;
        let max_y = (new_tree.max_y() + Env::OFFSET) as usize;

        if min_x >= Env::FLAG_MATRIX_SIZE
            || max_x >= Env::FLAG_MATRIX_SIZE
            || min_y >= Env::FLAG_MATRIX_SIZE
            || max_y >= Env::FLAG_MATRIX_SIZE
        {
            return None;
        }

        let mut flag = U256::zero();

        for x in min_x..=max_x {
            for y in min_y..=max_y {
                flag |= state.flags[x][y];
            }
        }

        while flag > U256::zero() {
            let other_index = flag.trailing_zeros() as usize;
            flag ^= U256::one() << other_index;

            if other_index != tree_index && state.trees[other_index].collides(&new_tree) {
                return None;
            }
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
    }

    fn postprocess(self, _env: &Self::Env, state: &mut Self::State) {
        let min_x = (self.old_tree.min_x() + Env::OFFSET) as usize;
        let max_x = (self.old_tree.max_x() + Env::OFFSET) as usize;
        let min_y = (self.old_tree.min_y() + Env::OFFSET) as usize;
        let max_y = (self.old_tree.max_y() + Env::OFFSET) as usize;

        for x in min_x..=max_x {
            for y in min_y..=max_y {
                state.flags[x][y] &= !(U256::one() << self.tree_index);
            }
        }

        let min_x = (self.new_tree.min_x() + Env::OFFSET) as usize;
        let max_x = (self.new_tree.max_x() + Env::OFFSET) as usize;
        let min_y = (self.new_tree.min_y() + Env::OFFSET) as usize;
        let max_y = (self.new_tree.max_y() + Env::OFFSET) as usize;

        for x in min_x..=max_x {
            for y in min_y..=max_y {
                state.flags[x][y] |= U256::one() << self.tree_index;
            }
        }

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

        for i in 0..new_trees.len() {
            let tree_i = &new_trees[i];

            for j in i + 1..new_trees.len() {
                let tree_j = &new_trees[j];

                if tree_i.collides(tree_j) {
                    return None;
                }
            }
        }

        let state = State::new(env, new_trees);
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
