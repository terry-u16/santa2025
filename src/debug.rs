use crate::{
    common::annealing,
    io::{self},
    symmetric_annealer, symmetric_tessellation,
};
use ordered_float::OrderedFloat;
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use rayon::iter::{IntoParallelIterator, ParallelIterator as _};

pub fn run_debug() -> anyhow::Result<()> {
    let id = 56;
    let mut rng = Pcg64Mcg::from_os_rng();

    // 初期解作成
    let mut candidates = symmetric_tessellation::tessellation::generate(id);
    candidates.truncate(num_cpus::get_physical());

    let mut results = candidates
        .into_par_iter()
        .map(|trees| {
            let env = symmetric_annealer::single::Env::new(id, 1e-3, 1e-6);

            let state = symmetric_annealer::single::State::new(&env, trees).unwrap();
            let (state, stats) = annealing::run_annealing::<
                symmetric_annealer::single::Neighbors,
                annealing::SimdSelector,
                128,
            >(
                &env,
                state,
                env.start_temp,
                env.end_temp,
                std::time::Duration::from_millis(id as u64 * 100),
                rand::random(),
            );
            let score = -stats.best_score();
            (state.trees().clone(), score)
        })
        .collect::<Vec<_>>();
    results.sort_unstable_by_key(|&(_, score)| OrderedFloat(score));

    for i in 0.. {
        io::vis(&results[i].0)?;
    }

    // ベスト解を取得
    let trees = results[0].0.clone();

    io::vis(&trees)?;

    // loose_and_tighten
    let trees = symmetric_annealer::loose_and_tighten::run(&trees, 1e-3, 1e-6, 1.0, &mut rng)?;
    io::vis(&trees)?;

    Ok(())
}
