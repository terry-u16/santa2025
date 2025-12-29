use std::time::Duration;

use crate::symmetric_annealer::loose_and_tighten;
use crate::{
    common::annealing::{self},
    io::{self, DATETIME_FORMAT},
    symmetric_annealer,
    symmetric_annealer::single::*,
    tree::Tree,
};
use anyhow::Result;
use itertools::Itertools;
use ordered_float::OrderedFloat;
use owo_colors::OwoColorize as _;
use rand::seq::SliceRandom as _;
use rand::{Rng as _, SeedableRng as _};
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator as _, ParallelIterator as _};
use rustc_hash::{FxHashSet, FxHasher};
use std::hash::{Hash as _, Hasher as _};

pub fn run(
    min_n: usize,
    max_n: usize,
    high_temp: f64,
    low_temp: f64,
    beam_width: usize,
    beam_depth: usize,
    neigh_count: usize,
    path: &str,
) -> Result<()> {
    let mut rng = Pcg64Dxsm::from_os_rng();

    loop {
        let datetime = time::OffsetDateTime::now_local()
            .unwrap()
            .format(DATETIME_FORMAT)
            .unwrap();
        println!("[{}] Start solving...", datetime);

        let updater = io::SolutionUpdater::new(path)?;
        let sender = updater.sender();

        let mut cases = (min_n..=max_n).filter(|n| n % 2 == 0).collect_vec();
        cases.shuffle(&mut rng);

        for n in cases {
            // 出力が被ることがあるので避けるためのワークアラウンド
            std::thread::sleep(Duration::from_millis(100));

            let trees = generate_initial_solution(n, beam_width * neigh_count);
            let trees = run_beam(
                trees,
                high_temp,
                low_temp,
                beam_width,
                beam_depth,
                neigh_count,
            );

            //io::vis(&trees)?;

            let cand = io::Candidate::new(n, trees);
            sender.send(io::Message::Update(cand)).unwrap();
        }
    }
}

fn generate_initial_solution(n: usize, count: usize) -> Vec<Vec<Tree>> {
    // 高温で焼く
    let env = symmetric_annealer::single::Env::new(n, 1e-1, 1e-6);

    let trees =
        (0..count)
            .collect_vec()
            .into_par_iter()
            .map(|_| {
                let mut rng = Pcg64Dxsm::from_os_rng();
                let state = State::generate(&env, &mut rng);
                let (state, _stats) =
                    annealing::run_annealing::<Neighbors, annealing::SimdSelector, 128>(
                        &env,
                        state,
                        env.start_temp,
                        env.end_temp,
                        Duration::from_millis(n as u64 * 100),
                        rng.random(),
                    );

                state.trees().clone()
            })
            .collect::<Vec<_>>();

    trees
}

pub fn run_beam(
    trees: Vec<Vec<Tree>>,
    high_temp: f64,
    low_temp: f64,
    beam_width: usize,
    beam_depth: usize,
    neigh_count: usize,
) -> Vec<Tree> {
    let n = trees[0].len();
    eprintln!("[Solving for n = {}]", n);

    let mut beam = trees
        .into_iter()
        .map(|trees| BeamNode::new(trees, vec![]))
        .collect::<Vec<_>>();
    beam.truncate(beam_width);
    beam.sort_unstable_by_key(|node| OrderedFloat(node.score));

    let mut best_node = beam[0].clone();
    show_scores(0, &beam);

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

        // 重複除去
        let mut hashset = FxHashSet::default();
        next_beam.retain(|node| hashset.insert(node.hash));

        next_beam.truncate(beam_width);

        show_scores(turn, &next_beam);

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

fn show_scores(turn: usize, beam: &Vec<BeamNode>) {
    let output = beam
        .iter()
        .map(|node| format!("{}", (node.score * 1e6).round() as i64))
        .join(", ");
    eprintln!("turn {}: {}", turn, output);
}

#[derive(Debug, Clone)]
struct BeamNode {
    trees: Vec<Tree>,
    score: f64,
    score_history: Vec<f64>,
    hash: u64,
}

impl BeamNode {
    fn new(trees: Vec<Tree>, mut score_history: Vec<f64>) -> Self {
        let score = crate::normal_annealer::single::calc_actual_score(&trees);
        score_history.push(score);

        let min_x = trees
            .iter()
            .map(|t| t.center().x)
            .fold(f64::INFINITY, f64::min);
        let min_y = trees
            .iter()
            .map(|t| t.center().y)
            .fold(f64::INFINITY, f64::min);

        // 木のtop/bottomの座標をGRID_SIZE単位のグリッドに丸め込んだものを考え、
        // その多重集合をハッシュとする
        let mut hash = 0u64;

        const GRID_SIZE: f64 = 0.5;

        for tree in &trees {
            let mut hasher = FxHasher::default();
            let top = tree.calc_top();
            let bottom = tree.calc_bottom();

            let x0 = ((top.x - min_x) / GRID_SIZE).round() as u64;
            let y0 = ((top.y - min_y) / GRID_SIZE).round() as u64;
            let x1 = ((bottom.x - min_x) / GRID_SIZE).round() as u64;
            let y1 = ((bottom.y - min_y) / GRID_SIZE).round() as u64;
            x0.hash(&mut hasher);
            y0.hash(&mut hasher);
            x1.hash(&mut hasher);
            y1.hash(&mut hasher);

            hash = hash.wrapping_add(hasher.finish());
        }

        Self {
            trees,
            score,
            score_history,
            hash,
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
