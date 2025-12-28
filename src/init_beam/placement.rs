use crate::{
    common::{
        annealing::{self, SimdSelector, SingleScore},
        geo2d::Vec2,
    },
    init_beam::{common::ConvexHullY, tessellation::Tessellation},
    neighbors,
    tree::{Tree, TreeSet},
};
use anyhow::ensure;
use ordered_float::OrderedFloat;
use rand::Rng;
use rand_distr::{Distribution as _, Normal};
use std::f64::consts::PI;

pub fn place_tree(
    placed_trees: &[Tree],
    tessellation: &Tessellation,
    rng: &mut impl rand::Rng,
) -> anyhow::Result<Vec<Tree>> {
    let env = Env::new(placed_trees, tessellation);
    let state = State::random_new(&env, rng)?;
    let (state, _stats) = annealing::run_annealing::<Neighbors, SimdSelector, 16>(
        &env,
        state,
        1e-100,
        1e-100,
        std::time::Duration::from_millis(1),
        rng.random(),
    );

    Ok(state.trees.trees().clone())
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
    placed_trees: TreeSet,
    placed_convex_hull: ConvexHullY,
    lx: f64,
    ly: f64,
    wall_left_x: f64,
}

impl Env {
    const START_SCALE: f64 = 1.0;
    const END_SCALE: f64 = 1e-2;

    fn new(placed_trees: &[Tree], tessellation: &Tessellation) -> Self {
        let points = vec![Vec2::ZERO, Vec2::new(tessellation.lx(), 0.0)];
        let mut placed_convex_hull = ConvexHullY::new(points);

        // 凸包はビームで置いたツリーのみで計算
        placed_convex_hull = placed_convex_hull.add_trees(placed_trees);

        // 壁になっているツリーと既に配置されているツリーの両方との衝突判定を行うためにまとめる
        let placed_trees = TreeSet::new(
            tessellation
                .wall_trees()
                .iter()
                .chain(placed_trees.iter())
                .cloned()
                .collect(),
        );

        Self {
            placed_trees,
            placed_convex_hull,
            lx: tessellation.lx(),
            ly: tessellation.ly(),
            wall_left_x: tessellation.wall_left_x(),
        }
    }

    fn calc_scale(&self, progress: f64) -> f64 {
        Self::START_SCALE * (Self::END_SCALE / Self::START_SCALE).powf(progress)
    }

    fn is_valid(&self, tree: &Tree) -> bool {
        tree.min_x() >= self.wall_left_x
            && tree.max_x() <= self.lx
            && tree.min_y() >= 0.0
            && tree.max_y() <= self.ly
            && !self.placed_trees.check_collision(tree, None)
    }
}

#[derive(Clone)]
pub struct State {
    trees: TreeSet,
    tree_count: usize,
}

impl State {
    fn random_new(env: &Env, rng: &mut impl Rng) -> anyhow::Result<Self> {
        const MAX_TRIALS: usize = 100;
        let mut candidates = Vec::with_capacity(MAX_TRIALS);
        let new_tree_count = rng.random_range(1..=3);

        // 適当に置く候補の領域を設定
        let min_y = env
            .placed_convex_hull
            .points()
            .iter()
            .filter(|p| p.y > 0.0)
            .map(|p| (p.y - 1.0).max(0.0))
            .min_by_key(|&y| OrderedFloat(y))
            .unwrap_or(0.0);

        for _ in 0..MAX_TRIALS {
            let x = rng.random_range(0.0..env.lx);
            let y = rng.random_range(min_y..env.ly);
            let theta = rng.random_range(-PI..PI);
            let tree = Tree::new(Vec2::new(x, y), theta);
            if env.is_valid(&tree) {
                candidates.push(tree);
            }
        }

        ensure!(!candidates.is_empty(), "No candidate trees generated");

        let tree_set = TreeSet::new(candidates);

        for new_tree_count in (1..=new_tree_count).rev() {
            if let Ok(trees) = tree_set.calc_placement_combination(new_tree_count) {
                let trees = TreeSet::new(trees);
                let tree_count = trees.len();
                return Ok(Self { trees, tree_count });
            }
        }

        anyhow::bail!("Failed to generate initial state for placement annealing");
    }
}

impl annealing::State for State {
    type Env = Env;
    type Score = SingleScore;

    fn score(&self, env: &Self::Env) -> Self::Score {
        let convex_hull = env.placed_convex_hull.add_trees(self.trees.trees());
        let area = convex_hull.calc_area();

        SingleScore(-area)
    }
}

struct MoveTree {
    old_tree: Tree,
    new_tree: Tree,
    tree_index: usize,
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
        let scale = env.calc_scale(progress);
        let xy_dist = Normal::new(0.0, scale).unwrap();
        let theta_dist = Normal::new(0.0, PI * scale).unwrap();
        let tree_index = rng.random_range(0..state.tree_count);
        let old_tree = state.trees[tree_index].clone();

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

        if !state.trees.check_collision(&new_tree, Some(tree_index)) && env.is_valid(&new_tree) {
            Some(Self {
                old_tree,
                new_tree,
                tree_index,
            })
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

                if !state.trees.check_collision(&mid_tree, Some(tree_index))
                    && env.is_valid(&mid_tree)
                {
                    ok = mid;
                    new_tree = mid_tree;
                } else {
                    ng = mid;
                }
            }

            Some(Self {
                old_tree,
                new_tree,
                tree_index,
            })
        }
    }

    fn preprocess(&mut self, _env: &Self::Env, state: &mut Self::State) {
        state.trees.set_tree(self.tree_index, self.new_tree.clone());
    }

    fn postprocess(self, _env: &Self::Env, _state: &mut Self::State) {
        // do nothing
    }

    fn rollback(self, _env: &Self::Env, state: &mut Self::State) {
        state.trees.set_tree(self.tree_index, self.old_tree.clone());
    }
}
