use crate::{
    io::{self, SUBMISSION_PATH},
    normal_annealer,
};
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

pub fn run_debug() -> anyhow::Result<()> {
    let id = 125;
    let trees = io::load(SUBMISSION_PATH)?;
    let mut iter = 0;

    let mut rng = Pcg64Mcg::from_os_rng();
    let new_trees = loop {
        iter += 1;

        eprintln!("[Iteration {}]", iter);
        let new_trees =
            match normal_annealer::loose_and_tighten::run(&trees[id - 1], 1e-3, 1e-6, &mut rng) {
                Ok(ts) => ts,
                Err(e) => {
                    eprintln!("Failed to run loose_and_tighten: {}", e);
                    continue;
                }
            };

        break new_trees;
    };

    io::vis(&new_trees)?;

    Ok(())
}
