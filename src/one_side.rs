mod beam;
mod brush_up;
mod common;
mod placement;
mod tessellation;

use crate::{
    common::util::ChangeMinMax, io, normal_annealer, one_side::brush_up::brush_up_trees, tree::Tree,
};
use itertools::Itertools;
use owo_colors::OwoColorize;
use rand::{Rng, SeedableRng as _, seq::SliceRandom};
use rand_pcg::Pcg64Dxsm;

pub fn run(
    high_temp: f64,
    low_temp: f64,
    beam_width: usize,
    beam_depth: usize,
    max_turns: usize,
    neigh_count: usize,
    threshold: f64,
    path: &str,
) -> anyhow::Result<()> {
    let mut best_scores = io::load(path)?
        .iter()
        .map(|trees| normal_annealer::single::calc_actual_score(trees))
        .collect::<Vec<_>>();
    let updater = io::SolutionUpdater::new(path)?;
    let sender = updater.sender();
    let mut rng = Pcg64Dxsm::from_os_rng();

    loop {
        println!("Generating initial solutions by beam search...");
        let trees = match generate_init_by_beam(high_temp, low_temp, &mut rng) {
            Ok(trees) => trees,
            Err(e) => {
                println!("Failed to generate initial solutions: {}", e);
                continue;
            }
        };

        let n = trees[0].len();
        let score = normal_annealer::single::calc_actual_score(&trees[0]);
        let best_score = best_scores[n - 1];
        println!("Initial solution score: {:.6}", score);
        println!("Best known score for {} trees: {:.6}", n, best_score);

        let mut init_trees = trees
            .into_iter()
            .filter(|ts| normal_annealer::single::calc_actual_score(ts) <= best_score * threshold)
            .collect_vec();

        if init_trees.is_empty() {
            let message = format!(
                "Initial solution is not good enough ({:.6} > {:.6} (= {:.6} x {})). Retrying...",
                score,
                best_score * threshold,
                best_score,
                threshold,
            );
            println!("{}", message.magenta());
            continue;
        } else {
            let message = format!(
                "Initial solution is good enough ({:.6} <= {:.6} (= {:.6} x {})). Proceeding to beam search...",
                score,
                best_score * threshold,
                best_score,
                threshold,
            );
            println!("{}", message.yellow());
        }

        println!("Running beam search...");

        // ベスト解は残す。それ以外はシャッフル
        if init_trees.len() > 2 {
            init_trees[1..].shuffle(&mut rng);
        }

        let trees = crate::beam::run_beam(
            init_trees,
            high_temp,
            low_temp,
            beam_width,
            beam_depth,
            max_turns,
            neigh_count,
            None,
            None,
        );
        let score = normal_annealer::single::calc_actual_score(&trees);
        best_scores[n - 1].change_min(score);

        let cand = io::Candidate::new(n, trees);
        sender.send(io::Message::Update(cand)).unwrap();
    }
}

pub fn generate_init_by_beam(
    high_temp: f64,
    low_temp: f64,
    rng: &mut impl Rng,
) -> anyhow::Result<Vec<Vec<Tree>>> {
    const BEAM_NEIGH_COUNT: usize = 20;
    const BEAM_WIDTH: usize = 1000;
    const MAX_BRUSH_UP_COUNT: usize = 128;
    let tessellation = tessellation::Tessellation::generate(rng);

    println!(
        "┗Generated tessellation patterns. (N = {}, Nx = {}, Ny = {}, {}, area = {:.3} x {:.3})",
        tessellation.all_trees().len(),
        tessellation.nx(),
        tessellation.ny(),
        tessellation.tessellation_type(),
        tessellation.lx(),
        tessellation.ly()
    );
    println!("Running beam search to generate candidate solutions...");

    let mut trees = beam::run_beam(&tessellation, BEAM_WIDTH, BEAM_NEIGH_COUNT, rng)?;

    let tree_count = trees[0].len();
    println!(
        "┣Generated {} candidate solutions by beam search.",
        trees.len()
    );
    println!("┗Each solution has {} trees.", tree_count);

    println!("Running brush-up annealing...");
    trees.shuffle(rng);
    trees.truncate(MAX_BRUSH_UP_COUNT);
    let trees = brush_up_trees(trees, tree_count, high_temp, low_temp);
    println!("┗Completed brush-up annealing for candidate solutions.");

    Ok(trees)
}
