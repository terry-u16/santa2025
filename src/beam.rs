use crate::{
    normal_annealer::{self, loose_and_tighten},
    tree::{FixedAxisConstraint, Tree, TreeSet},
};
use itertools::Itertools as _;
use ordered_float::OrderedFloat;
use owo_colors::OwoColorize as _;
use rand::Rng as _;
use rand::SeedableRng as _;
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator as _, ParallelIterator as _};
use std::sync::Arc;

pub fn run_beam(
    trees: Vec<Vec<Tree>>,
    high_temp: f64,
    low_temp: f64,
    beam_width: usize,
    beam_patience: usize,
    max_turns: usize,
    neigh_count: usize,
    cross_options: Option<CrossSizeOptions>,
    constraint: Option<FixedAxisConstraint>,
) -> Vec<Tree> {
    let n = trees[0].len();
    eprintln!("[Solving for n = {}]", n);

    let cross_patterns = prepare_cross_patterns(n, &cross_options);
    let show_origin = cross_options.is_some();

    let mut beam = trees
        .into_iter()
        .map(|trees| BeamNode::new(trees, vec![]))
        .collect::<Vec<_>>();
    beam.sort_unstable_by_key(|node| OrderedFloat(node.score));
    beam = dedup_nodes(beam, beam_width);

    let mut best_node = beam[0].clone();
    let mut best_score_i = score_i(best_node.score);
    let mut no_improve = 0usize;
    show_scores(0, &beam, show_origin);

    if beam_patience == 0 || max_turns == 0 {
        return best_node.trees.clone();
    }

    for turn in 1..=max_turns {
        let neigh_count = neigh_count * beam_width / beam.len();

        let use_cross = turn == 1 && !cross_patterns.is_empty();
        let cross_per_node = if use_cross { neigh_count / 2 } else { 0 };
        let normal_per_node = neigh_count - cross_per_node;

        let mut tasks: Vec<BeamTask<'_>> = Vec::with_capacity(beam.len() * neigh_count);

        for node in beam.iter() {
            for _ in 0..normal_per_node {
                tasks.push(BeamTask::Normal(node));
            }
        }

        if cross_per_node > 0 {
            let cross_total = beam.len() * cross_per_node;
            let counts = split_counts(cross_total, cross_patterns.len());

            for (pattern, count) in cross_patterns.iter().cloned().zip(counts) {
                for _ in 0..count {
                    tasks.push(BeamTask::Cross(pattern.clone()));
                }
            }
        }

        tasks.reverse(); // 良さげなノードを並列スレッド数が少ない状態で処理できると嬉しい

        let next_beam = tasks
            .into_par_iter()
            .map(|task| {
                let mut rng = Pcg64Dxsm::from_os_rng();

                match task {
                    BeamTask::Normal(node) => {
                        if rng.random_bool(crate::warp_kick::WARP_KICK_PROB) {
                            let Some(kicked_trees) = crate::warp_kick::opposite_warp_kick(
                                &node.trees,
                                constraint,
                                &mut rng,
                            ) else {
                                return None;
                            };
                            loose_and_tighten::run(
                                &kicked_trees,
                                high_temp,
                                low_temp,
                                1.0,
                                constraint,
                                &mut rng,
                            )
                            .ok()
                            .map(|trees| {
                                BeamNode::new_with_origin(
                                    trees,
                                    node.score_history.clone(),
                                    node.origin,
                                )
                            })
                        } else {
                            loose_and_tighten::run(
                                &node.trees,
                                high_temp,
                                low_temp,
                                1.0,
                                constraint,
                                &mut rng,
                            )
                            .ok()
                            .map(|trees| {
                                BeamNode::new_with_origin(
                                    trees,
                                    node.score_history.clone(),
                                    node.origin,
                                )
                            })
                        }
                    }
                    BeamTask::Cross(pattern) => {
                        if rng.random_bool(crate::warp_kick::WARP_KICK_PROB) {
                            let Some(kicked_trees) = crate::warp_kick::opposite_warp_kick(
                                pattern.base.as_slice(),
                                constraint,
                                &mut rng,
                            ) else {
                                return None;
                            };
                            loose_and_tighten::run_with_counts(
                                kicked_trees.as_slice(),
                                high_temp,
                                low_temp,
                                1.0,
                                pattern.remove_count,
                                pattern.add_count,
                                constraint,
                                &mut rng,
                            )
                            .ok()
                            .map(|trees| BeamNode::new_with_origin(trees, vec![], pattern.origin))
                        } else {
                            loose_and_tighten::run_with_counts(
                                pattern.base.as_slice(),
                                high_temp,
                                low_temp,
                                1.0,
                                pattern.remove_count,
                                pattern.add_count,
                                constraint,
                                &mut rng,
                            )
                            .ok()
                            .map(|trees| BeamNode::new_with_origin(trees, vec![], pattern.origin))
                        }
                    }
                }
            })
            .flatten()
            .collect::<Vec<_>>();

        beam.extend(next_beam);

        beam.sort_unstable();

        // 重複除去
        beam = dedup_nodes(beam, beam_width);

        if beam.is_empty() {
            break;
        }

        show_scores(turn, &beam, show_origin);

        let current_best_score_i = score_i(beam[0].score);
        if current_best_score_i < best_score_i {
            best_node = beam[0].clone();
            best_score_i = current_best_score_i;
            no_improve = 0;
        } else {
            no_improve += 1;
            if no_improve >= beam_patience {
                break;
            }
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

fn score_i(score: f64) -> i64 {
    (score * 1e6).round() as i64
}

#[derive(Clone)]
struct CrossPattern {
    base: Arc<Vec<Tree>>,
    remove_count: usize,
    add_count: usize,
    origin: Origin,
}

enum BeamTask<'a> {
    Normal(&'a BeamNode),
    Cross(CrossPattern),
}

pub struct CrossSizeOptions {
    lower_seed: Option<Vec<Tree>>,
    upper_seed: Option<Vec<Tree>>,
}

impl CrossSizeOptions {
    pub fn new(lower_seed: Option<Vec<Tree>>, upper_seed: Option<Vec<Tree>>) -> Self {
        Self {
            lower_seed,
            upper_seed,
        }
    }
}

fn prepare_cross_patterns(n: usize, options: &Option<CrossSizeOptions>) -> Vec<CrossPattern> {
    let Some(options) = options else {
        return vec![];
    };

    if n < 3 {
        return vec![];
    }

    let mut patterns = Vec::new();

    if let Some(lower) = options.lower_seed.clone() {
        if lower.len() + 1 == n {
            if lower.len() >= 3 {
                let base = Arc::new(lower);
                patterns.push(CrossPattern {
                    base,
                    remove_count: 1,
                    add_count: 2,
                    origin: Origin::FromMinus1,
                });
            } else {
                eprintln!(
                    "[beam] cross-size lower seed too small (got {})",
                    lower.len()
                );
            }
        } else {
            eprintln!(
                "[beam] cross-size lower seed length mismatch (expected {}, got {})",
                n.saturating_sub(1),
                lower.len()
            );
        }
    }

    if let Some(upper) = options.upper_seed.clone() {
        if upper.len() == n + 1 {
            let base = Arc::new(upper);
            patterns.push(CrossPattern {
                base: base.clone(),
                remove_count: 2,
                add_count: 1,
                origin: Origin::FromPlus1,
            });
            patterns.push(CrossPattern {
                base,
                remove_count: 3,
                add_count: 2,
                origin: Origin::FromPlus1,
            });
        } else {
            eprintln!(
                "[beam] cross-size upper seed length mismatch (expected {}, got {})",
                n + 1,
                upper.len()
            );
        }
    }

    patterns
}

fn split_counts(total: usize, parts: usize) -> Vec<usize> {
    if parts == 0 {
        return vec![];
    }

    let base = total / parts;
    let remainder = total % parts;

    (0..parts)
        .map(|i| base + if i < remainder { 1 } else { 0 })
        .collect()
}

/// ノードの重複除去を行う
fn dedup_nodes(nodes: Vec<BeamNode>, beam_width: usize) -> Vec<BeamNode> {
    let mut result: Vec<BeamNode> = vec![];

    for node in nodes {
        if result.len() >= beam_width {
            break;
        }

        let treeset = TreeSet::new(node.trees.clone());
        let is_unique = result.iter().all(|other| {
            !treeset.is_within_bottleneck_threshold(
                &other.trees,
                TreeSet::BOTTLENECK_THRESHOLD_DIST,
                true,
            )
        });

        if is_unique {
            result.push(node);
        }
    }

    result
}

fn show_scores(turn: usize, beam: &Vec<BeamNode>, show_origin: bool) {
    let output = beam
        .iter()
        .map(|node| format_score(node, show_origin))
        .join(", ");
    eprintln!("turn {}: {}", turn, output);
}

fn format_score(node: &BeamNode, show_origin: bool) -> String {
    let score = (node.score * 1e6).round() as i64;
    if !show_origin {
        return format!("{}", score);
    }

    match node.origin {
        Origin::Normal => format!("{}", score),
        Origin::FromMinus1 => format!("{}[-1]", score),
        Origin::FromPlus1 => format!("{}[+1]", score),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    Normal,
    FromMinus1,
    FromPlus1,
}

#[derive(Debug, Clone)]
struct BeamNode {
    trees: Vec<Tree>,
    score: f64,
    score_history: Vec<f64>,
    origin: Origin,
}

impl BeamNode {
    fn new(trees: Vec<Tree>, score_history: Vec<f64>) -> Self {
        Self::new_with_origin(trees, score_history, Origin::Normal)
    }

    fn new_with_origin(trees: Vec<Tree>, mut score_history: Vec<f64>, origin: Origin) -> Self {
        let score = normal_annealer::single::calc_actual_score(&trees);
        score_history.push(score);

        Self {
            trees,
            score,
            score_history,
            origin,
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
