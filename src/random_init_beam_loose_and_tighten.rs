use std::time::Duration;

use crate::normal_annealer;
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
    asymmetric_prob: f64,
    even_only: bool,
    beam_width: usize,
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

        if even_only {
            cases.retain(|&n| n % 2 == 0);
        }

        cases.shuffle(&mut rng);

        for n in cases {
            // 出力が被ることがあるので避けるためのワークアラウンド
            std::thread::sleep(Duration::from_millis(100));

            let annealer: Box<dyn Annealer> = if n % 2 != 0 || rng.random_bool(asymmetric_prob) {
                let message = format!("[Start asymmetric annealer for n = {}]", n);
                println!("{}", message.magenta());
                Box::new(AsymmetricAnnealer::new(high_temp, low_temp, n))
            } else {
                let message = format!("[Start symmetric annealer for n = {}]", n);
                println!("{}", message.cyan());
                Box::new(SymmetricAnnealer::new(high_temp, low_temp, n))
            };

            // ビーム深さを木の本数と同一に設定
            let beam_depth = n;

            let trees = generate_initial_solution(beam_width * neigh_count, annealer.as_ref());
            let trees = run_beam(
                trees,
                beam_width,
                beam_depth,
                neigh_count,
                annealer.as_ref(),
            );

            //io::vis(&trees)?;

            let cand = io::Candidate::new(n, trees);
            sender.send(io::Message::Update(cand)).unwrap();
        }
    }
}

fn generate_initial_solution(count: usize, annealer: &dyn Annealer) -> Vec<Vec<Tree>> {
    let trees = (0..count)
        .collect_vec()
        .into_par_iter()
        .map(|_| annealer.run_single())
        .collect::<Vec<_>>();

    trees
}

fn run_beam(
    trees: Vec<Vec<Tree>>,
    beam_width: usize,
    beam_depth: usize,
    neigh_count: usize,
    annealer: &dyn Annealer,
) -> Vec<Tree> {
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
                annealer
                    .run_loose_and_tighten(&node.trees)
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

trait Annealer: Send + Sync {
    fn run_single(&self) -> Vec<Tree>;
    fn run_loose_and_tighten(&self, trees: &[Tree]) -> Option<Vec<Tree>>;
}

struct AsymmetricAnnealer {
    start_temp: f64,
    end_temp: f64,
    n: usize,
}

impl AsymmetricAnnealer {
    fn new(start_temp: f64, end_temp: f64, n: usize) -> Self {
        Self {
            start_temp,
            end_temp,
            n,
        }
    }
}

impl Annealer for AsymmetricAnnealer {
    fn run_single(&self) -> Vec<Tree> {
        // 高温で焼く
        const START_TEMP: f64 = 1e-1;
        let env = normal_annealer::single::Env::new(self.n, START_TEMP, self.end_temp);

        let mut rng = Pcg64Dxsm::from_os_rng();
        let state = normal_annealer::single::State::generate(&env, &mut rng);
        let (state, _stats) = annealing::run_annealing::<
            normal_annealer::single::Neighbors,
            annealing::SimdSelector,
            128,
        >(
            &env,
            state,
            env.start_temp,
            env.end_temp,
            Duration::from_millis(self.n as u64 * 100),
            rng.random(),
        );

        state.trees().clone()
    }

    fn run_loose_and_tighten(&self, trees: &[Tree]) -> Option<Vec<Tree>> {
        let mut rng = Pcg64Dxsm::from_os_rng();
        normal_annealer::loose_and_tighten::run(trees, self.start_temp, self.end_temp, &mut rng)
            .ok()
    }
}

struct SymmetricAnnealer {
    start_temp: f64,
    end_temp: f64,
    n: usize,
}

impl SymmetricAnnealer {
    fn new(start_temp: f64, end_temp: f64, n: usize) -> Self {
        Self {
            start_temp,
            end_temp,
            n,
        }
    }
}

impl Annealer for SymmetricAnnealer {
    fn run_single(&self) -> Vec<Tree> {
        // 高温で焼く
        const START_TEMP: f64 = 1e-1;
        let env = symmetric_annealer::single::Env::new(self.n, START_TEMP, self.end_temp);

        let mut rng = Pcg64Dxsm::from_os_rng();
        let state = symmetric_annealer::single::State::generate(&env, &mut rng);
        let (state, _stats) = annealing::run_annealing::<
            symmetric_annealer::single::Neighbors,
            annealing::SimdSelector,
            128,
        >(
            &env,
            state,
            env.start_temp,
            env.end_temp,
            Duration::from_millis(self.n as u64 * 100),
            rng.random(),
        );

        state.trees().clone()
    }

    fn run_loose_and_tighten(&self, trees: &[Tree]) -> Option<Vec<Tree>> {
        let mut rng = Pcg64Dxsm::from_os_rng();
        symmetric_annealer::loose_and_tighten::run(trees, self.start_temp, self.end_temp, &mut rng)
            .ok()
    }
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
