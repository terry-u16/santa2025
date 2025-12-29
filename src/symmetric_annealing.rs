use crate::annealer::symmetric;
use crate::common::annealing;
use crate::common::annealing::SimdSelector;
use crate::io::{self, Candidate, DATETIME_FORMAT};
use itertools::Itertools;
use ordered_float::OrderedFloat;
use rand::seq::SliceRandom as _;
use rand::{Rng, rng};
use rayon::iter::{IntoParallelIterator, ParallelIterator as _};
use std::time::Duration;

pub fn run(
    min_n: usize,
    max_n: usize,
    high_temp: f64,
    low_temp: f64,
    path: &str,
) -> anyhow::Result<()> {
    loop {
        let datetime = time::OffsetDateTime::now_local()
            .unwrap()
            .format(DATETIME_FORMAT)
            .unwrap();
        println!("[{}] Start solving...", datetime);

        let updater = io::SolutionUpdater::new(path)?;
        let sender = updater.sender();

        let mut instances = (min_n..=max_n).filter(|&i| i % 2 == 0).collect_vec();
        instances.shuffle(&mut rng());

        for id in instances {
            let num_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);

            let env = symmetric::Env::new(id, high_temp, low_temp);

            let results = (0..num_threads)
                .collect_vec()
                .into_par_iter()
                .map(|_| {
                    let state = symmetric::State::generate(&env, &mut rng());
                    let (state, stats) =
                        annealing::run_annealing::<symmetric::Neighbors, SimdSelector, 128>(
                            &env,
                            state,
                            env.start_temp,
                            env.end_temp,
                            Duration::from_millis(id as u64 * 1000),
                            rng().random(),
                        );

                    (state.trees().clone(), stats.best_score())
                })
                .collect::<Vec<_>>();

            let best_trees = results
                .into_iter()
                .min_by_key(|(_, score)| OrderedFloat(*score))
                .unwrap()
                .0;

            let candidate = Candidate::new(id, best_trees);
            sender.send(io::Message::Update(candidate))?;
        }
    }
}
