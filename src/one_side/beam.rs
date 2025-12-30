use anyhow::ensure;
use itertools::Itertools as _;
use ordered_float::OrderedFloat;
use rand::SeedableRng as _;
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator as _, ParallelIterator as _};

use crate::{
    common::geo2d::Vec2,
    one_side::{common::ConvexHullY, placement, tessellation::Tessellation},
    tree::{Tree, TreeSet},
};

pub(super) fn run_beam(
    tessellation: &Tessellation,
    beam_width: usize,
    beam_neigh_count: usize,
    rng: &mut impl rand::Rng,
) -> anyhow::Result<Vec<Vec<Tree>>> {
    let mut beam = vec![vec![BeamNode::new(vec![], tessellation.lx(), rng)]];
    let mut turn = 0;

    while turn < beam.len() {
        beam[turn].sort_unstable_by_key(|node| OrderedFloat(node.score));
        beam[turn] = dedup_nodes(beam[turn].clone(), beam_width);
        //println!("[turn {}] beam size = {}", turn, beam[turn].len());

        let next_nodes = beam[turn]
            .iter()
            .flat_map(|node| (0..beam_neigh_count).map(move |_| node))
            .collect_vec()
            .into_par_iter()
            .map(|node| {
                let mut rng = Pcg64Dxsm::from_os_rng();

                let new_trees = placement::place_tree(&node.placed_trees, tessellation, &mut rng);

                new_trees.ok().map(|new_tree| {
                    let mut new_trees = node.placed_trees.clone();
                    new_trees.extend_from_slice(&new_tree);
                    BeamNode::new(new_trees, tessellation.lx(), &mut rng)
                })
            })
            .flatten()
            .collect::<Vec<_>>();

        for node in next_nodes {
            let next_n = tessellation.all_trees().len() + node.placed_trees.len();

            // Nが200を超えるほどのスペースがある場合、効率が悪いので打ち切る
            ensure!(
                next_n <= 200,
                "Number of trees exceeded 200 (Too much space)",
            );

            while beam.len() <= node.placed_trees.len() {
                beam.push(vec![]);
            }

            beam[node.placed_trees.len()].push(node);
        }

        turn += 1;
    }

    let trees = beam
        .last()
        .unwrap()
        .iter()
        .map(|node| {
            let mut trees = tessellation.all_trees().clone();
            trees.extend_from_slice(&node.placed_trees);
            trees
        })
        .collect();

    Ok(trees)
}

#[derive(Clone)]
struct BeamNode {
    placed_trees: Vec<Tree>,
    score: f64,
}

impl BeamNode {
    fn new(placed_trees: Vec<Tree>, lx: f64, rng: &mut impl rand::Rng) -> Self {
        let mut convex_hull = ConvexHullY::new(vec![Vec2::ZERO, Vec2::new(lx, 0.0)]);
        convex_hull = convex_hull.add_trees(&placed_trees);
        let area = convex_hull.calc_area();

        const TREE_AREA: f64 = 0.245625;
        let score = area + rng.random_range(0.0..TREE_AREA * 2.0);

        Self {
            placed_trees,
            score,
        }
    }
}

/// ノードの重複除去を行う
fn dedup_nodes(nodes: Vec<BeamNode>, beam_width: usize) -> Vec<BeamNode> {
    let mut result: Vec<BeamNode> = vec![];

    for node in nodes {
        let treeset = TreeSet::new(node.placed_trees.clone());
        let is_unique = result.iter().all(|other| {
            !treeset.is_within_bottleneck_threshold(
                &other.placed_trees,
                TreeSet::BOTTLENECK_THRESHOLD_DIST,
                false,
            )
        });

        if is_unique {
            result.push(node);

            if result.len() >= beam_width {
                break;
            }
        }
    }

    result
}
