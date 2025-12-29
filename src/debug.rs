use crate::{
    common::annealing,
    io::{self, SUBMISSION_PATH},
    symmetric_annealer,
};
use rand::{Rng as _, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub fn run_debug() -> anyhow::Result<()> {
    let id = 14;
    let trees = io::load(SUBMISSION_PATH)?;

    let mut rng = Pcg64Mcg::from_os_rng();

    // 初期解作成
    let env = symmetric_annealer::single::Env::new(trees[id - 1].len(), 1e-1, 1e-6);
    let state = symmetric_annealer::single::State::generate(&env, &mut rng);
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
        rng.random(),
    );

    println!("{}", stats);
    let trees = state.trees().clone();
    io::vis(&trees)?;

    // loose_and_tighten
    let trees = symmetric_annealer::loose_and_tighten::run(&trees, 1e-3, 1e-6, &mut rng)?;
    io::vis(&trees)?;

    Ok(())
}
