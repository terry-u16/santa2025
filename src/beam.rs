use itertools::Itertools as _;
use owo_colors::OwoColorize as _;
use rand::SeedableRng as _;
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator as _, ParallelIterator as _};

use crate::{
    annealer::{self, loose_and_tighten},
    tree::Tree,
};

pub fn run_beam(
    trees: &[Tree],
    high_temp: f64,
    low_temp: f64,
    beam_width: usize,
    beam_depth: usize,
    neigh_count: usize,
) -> Vec<Tree> {
    let n = trees.len();
    eprintln!("[Solving for n = {}]", n);

    let mut beam = vec![BeamNode::new(trees.to_vec(), vec![])];
    let mut best_node = beam[0].clone();
    eprintln!("turn 0: {}", (beam[0].score * 1e6).round() as i64);

    for turn in 1..=beam_depth {
        let neigh_count = neigh_count * beam_width / beam.len();

        let mut next_beam = beam
            .iter()
            .flat_map(|node| (0..neigh_count).map(move |_| node))
            .rev() // 良さげなノードを並列スレッド数が少ない状態で処理できると嬉しい
            .collect_vec()
            .into_par_iter()
            .map(|node| {
                let mut rng = Pcg64Dxsm::from_os_rng();
                loose_and_tighten::run(&node.trees, high_temp, low_temp, &mut rng)
                    .ok()
                    .map(|trees| BeamNode::new(trees, node.score_history.clone()))
            })
            .flatten()
            .collect::<Vec<_>>();

        if next_beam.is_empty() {
            println!("No node found, stopping beam search.");
            break;
        }

        next_beam.sort_unstable();
        next_beam.truncate(beam_width);

        let output = next_beam
            .iter()
            .map(|node| format!("{}", (node.score * 1e6).round() as i64))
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
        .map(|s| format!("{}", (s * 1e6).round() as i64))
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
