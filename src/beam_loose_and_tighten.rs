use std::time::Duration;

use crate::{
    annealer::{self, loose_and_tighten},
    io::{self, DATETIME_FORMAT, SUBMISSION_PATH},
    tree::Tree,
};
use anyhow::{Context as _, Result};
use itertools::Itertools;
use owo_colors::OwoColorize;
use rand::{SeedableRng as _, seq::SliceRandom as _};
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator, ParallelIterator as _};

pub fn run(high_temp: f64, low_temp: f64, beam_width: usize, beam_depth: usize) -> Result<()> {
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
            let trees = &loaded_trees[n - 1];
            let trees = run_beam(trees, high_temp, low_temp, beam_width, beam_depth, &mut rng);
            let cand = io::Candidate::new(n, trees);
            sender.send(io::Message::Update(cand)).unwrap();
        }
    }
}

fn run_beam(
    trees: &[Tree],
    high_temp: f64,
    low_temp: f64,
    beam_width: usize,
    beam_depth: usize,
    rng: &mut impl rand::Rng,
) -> Vec<Tree> {
    const NEIGH_COUNT: usize = 32;

    let n = trees.len();

    // 出力が被ることがあるので避けるためのワークアラウンド
    std::thread::sleep(Duration::from_millis(100));

    eprintln!("[Solving for n = {}]", n);

    let mut beam = vec![BeamNode::new(trees.to_vec(), vec![])];
    let mut best_node = beam[0].clone();
    eprintln!("turn 0: {:.6}", beam[0].score);

    for turn in 1..=beam_depth {
        let mut next_beam = vec![];

        for node in beam.iter() {
            let seeds = (0..NEIGH_COUNT).map(|_| rng.random()).collect_vec();
            let neighbors = seeds
                .into_par_iter()
                .map(|seed| {
                    let mut rng = Pcg64Dxsm::seed_from_u64(seed);
                    loose_and_tighten::run(&node.trees, high_temp, low_temp, &mut rng).ok()
                })
                .flatten()
                .map(|trees| BeamNode::new(trees, node.score_history.clone()))
                .collect::<Vec<_>>();
            next_beam.extend(neighbors);
        }

        if next_beam.is_empty() {
            println!("No node found, stopping beam search.");
            break;
        }

        next_beam.sort_unstable();
        next_beam.truncate(beam_width);

        let output = next_beam
            .iter()
            .map(|node| format!("{:.6}", node.score))
            .join(", ");
        eprintln!("turn {}: {}", turn, output);

        if next_beam[0].score < best_node.score {
            best_node = next_beam[0].clone();
        }

        beam = next_beam;
    }

    let history = best_node
        .score_history
        .iter()
        .map(|s| format!("{:.6}", s))
        .join(" -> ");
    eprintln!("{}", format!("best history: {}", history).yellow());

    best_node.trees.clone()
}

#[derive(Debug, Clone)]
struct BeamNode {
    trees: Vec<Tree>,
    score: f64,
    score_history: Vec<f64>,
}

impl BeamNode {
    fn new(trees: Vec<Tree>, mut score_history: Vec<f64>) -> Self {
        let score = annealer::calc_actual_score(&trees);
        score_history.push(score);
        Self {
            trees,
            score,
            score_history,
        }
    }
}

impl PartialEq for BeamNode {
    fn eq(&self, other: &Self) -> bool {
        self.score.eq(&other.score)
    }
}

impl Eq for BeamNode {}

impl PartialOrd for BeamNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.score.partial_cmp(&other.score)
    }
}

impl Ord for BeamNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score.partial_cmp(&other.score).unwrap()
    }
}
