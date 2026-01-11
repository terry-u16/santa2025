pub mod tessellation;

use std::time::Duration;

use crate::symmetric_tessellation;
use crate::tree::TreeSet;
use crate::{
    common::annealing::{self},
    io::{self, DATETIME_FORMAT},
    symmetric_annealer,
    tree::Tree,
};
use anyhow::Result;
use itertools::Itertools;
use ordered_float::OrderedFloat;
use owo_colors::OwoColorize as _;
use rand::SeedableRng as _;
use rand::seq::SliceRandom as _;
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator as _, ParallelIterator as _};

pub fn run(
    min_n: usize,
    max_n: usize,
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

        let mut cases = (min_n..=max_n).collect_vec();
        cases.retain(|&n| n % 2 == 0);
        cases.shuffle(&mut rng);

        for n in cases {
            // 出力が被ることがあるので避けるためのワークアラウンド
            std::thread::sleep(Duration::from_millis(100));

            let message = format!("[Start symmetric beam for n = {}]", n);
            println!("{}", message.cyan());

            let trees = generate_initial_solution(n);
            let trees = run_beam(trees, beam_width, beam_depth, neigh_count);

            //io::vis(&trees)?;

            let cand = io::Candidate::new(n, trees);
            sender.send(io::Message::Update(cand)).unwrap();
        }
    }
}

fn generate_initial_solution(n: usize) -> Vec<Vec<Tree>> {
    // 初期解作成
    let mut candidates = symmetric_tessellation::tessellation::generate(n);
    candidates.truncate(num_cpus::get_physical());

    let mut results = candidates
        .into_par_iter()
        .map(|trees| {
            let env = symmetric_annealer::single::Env::new(n, 1e-3, 1e-6);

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
                std::time::Duration::from_millis(n as u64 * 100),
                rand::random(),
            );
            let score = -stats.best_score();
            (state.trees().clone(), score)
        })
        .collect::<Vec<_>>();
    results.sort_unstable_by_key(|&(_, score)| OrderedFloat(score));

    // 上位TOP_K個のみを返す
    const TOP_K: usize = 3;
    let results = results
        .into_iter()
        .take(TOP_K)
        .map(|(trees, _)| trees)
        .collect::<Vec<_>>();
    results
}

fn run_beam(
    trees: Vec<Vec<Tree>>,
    beam_width: usize,
    beam_depth: usize,
    neigh_count: usize,
) -> Vec<Tree> {
    let mut beam = trees
        .into_iter()
        .map(|trees| BeamNode::new(trees, vec![]))
        .collect::<Vec<_>>();
    beam.sort_unstable_by_key(|node| OrderedFloat(node.score));
    beam = dedup_nodes(beam, beam_width);

    let mut best_node = beam[0].clone();
    show_scores(0, &beam);

    for turn in 1..=beam_depth {
        let neigh_count = neigh_count * beam_width / beam.len();

        let next_beam = beam
            .iter()
            .flat_map(|node| (0..neigh_count).map(move |_| node))
            .rev() // 良さげなノードを並列スレッド数が少ない状態で処理できると嬉しい
            .collect_vec()
            .into_par_iter()
            .map(|node| {
                let mut rng = Pcg64Dxsm::from_os_rng();
                let trees = symmetric_annealer::loose_and_tighten::run(
                    &node.trees,
                    1e-3,
                    1e-6,
                    1.0,
                    &mut rng,
                )
                .ok();
                trees.map(|trees| BeamNode::new(trees, node.score_history.clone()))
            })
            .flatten()
            .collect::<Vec<_>>();

        beam.extend(next_beam);

        beam.sort_unstable();

        // 重複除去
        beam = dedup_nodes(beam, beam_width);

        show_scores(turn, &beam);

        if beam[0].score < best_node.score {
            best_node = beam[0].clone();
        }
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

/// ノードの重複除去を行う
fn dedup_nodes(nodes: Vec<BeamNode>, beam_width: usize) -> Vec<BeamNode> {
    let mut result: Vec<BeamNode> = vec![];

    for node in nodes {
        if result.len() >= beam_width {
            break;
        }

        let treeset = TreeSet::new(node.trees.clone());
        let is_unique = result
            .iter()
            .all(|other| !treeset.is_within_default_bottleneck_threshold(&other.trees, true));

        if is_unique {
            result.push(node);
        }
    }

    result
}

#[derive(Debug, Clone)]
struct BeamNode {
    trees: Vec<Tree>,
    score: f64,
    score_history: Vec<f64>,
}

impl BeamNode {
    fn new(trees: Vec<Tree>, mut score_history: Vec<f64>) -> Self {
        let score = crate::normal_annealer::single::calc_actual_score(&trees);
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
