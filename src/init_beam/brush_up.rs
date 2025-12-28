use crate::{
    annealer::{self, Env, Neighbors, State},
    common::annealing::{self, SimdSelector},
    tree::Tree,
};
use ordered_float::OrderedFloat;
use rand::{Rng as _, SeedableRng as _};
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::time::Duration;

pub(super) fn brush_up_trees(
    mut trees: Vec<Vec<crate::tree::Tree>>,
    tree_count: usize,
    high_temp: f64,
    low_temp: f64,
) -> Vec<Vec<Tree>> {
    println!("Running brush-up annealing...");

    // CPUコア数に合わせて並列化
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    trees.truncate(threads);

    let duration = Duration::from_millis(tree_count as u64 * 100);
    let mut trees = trees
        .into_par_iter()
        .map(|trees| brush_up_single(trees, duration, high_temp, low_temp))
        .collect::<Vec<_>>();
    trees.sort_unstable_by_key(|trees| {
        let score = annealer::calc_actual_score(trees);
        OrderedFloat(score)
    });

    trees
}

fn brush_up_single(
    trees: Vec<Tree>,
    duration: Duration,
    high_temp: f64,
    low_temp: f64,
) -> Vec<Tree> {
    let n = trees.len();
    assert!(1 <= n && n <= 200);

    let start_temp = high_temp;
    let end_temp = low_temp;
    let env = Env::new(n, start_temp, end_temp);
    let mut rng = Pcg64Dxsm::from_os_rng();
    let state = State::new(&env, trees);

    let (state, _stats) = annealing::run_annealing::<Neighbors, SimdSelector, 128>(
        &env,
        state,
        env.start_temp,
        env.end_temp,
        duration,
        rng.random(),
    );

    state.trees().clone()
}
