use std::time::Duration;

use crate::{
    beam,
    io::{self, DATETIME_FORMAT, SUBMISSION_PATH},
    tile_pattern,
    tree::Tree,
};
use anyhow::{Context as _, Result};
use itertools::Itertools;
use rand::{SeedableRng as _, seq::SliceRandom as _};
use rand_pcg::Pcg64Dxsm;

pub fn run(
    high_temp: f64,
    low_temp: f64,
    beam_width: usize,
    beam_depth: usize,
    generate_tile_pattern: bool,
) -> Result<()> {
    let mut rng = Pcg64Dxsm::from_os_rng();

    loop {
        let datetime = time::OffsetDateTime::now_local()
            .unwrap()
            .format(DATETIME_FORMAT)
            .unwrap();
        println!("[{}] Start solving...", datetime);

        // loaded_treesは最新じゃないかもしれないけど許して
        let loaded_trees = io::load(SUBMISSION_PATH).context("Failed to load trees")?;
        let updater = io::SolutionUpdater::new(SUBMISSION_PATH)?;
        let sender = updater.sender();

        let mut cases = (4..=200).collect_vec();
        cases.shuffle(&mut rng);

        for n in cases {
            // 出力が被ることがあるので避けるためのワークアラウンド
            std::thread::sleep(Duration::from_millis(100));

            let trees = if generate_tile_pattern {
                println!("Generating tile pattern for n = {}", n);
                generate_initial_solution(n, &mut rng)
            } else {
                println!("Using initial solution from loaded_trees for n = {}", n);
                loaded_trees[n - 1].clone()
            };

            let trees = beam::run_beam(
                &trees, high_temp, low_temp, beam_width, beam_depth, &mut rng,
            );
            let cand = io::Candidate::new(n, trees);
            sender.send(io::Message::Update(cand)).unwrap();
        }
    }
}

fn generate_initial_solution(n: usize, rng: &mut impl rand::Rng) -> Vec<Tree> {
    let mut candidates = tile_pattern::generate_candidates(n);
    let i = rng.random_range(0..candidates.len());
    candidates.remove(i)
}
