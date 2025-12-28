use itertools::Itertools as _;
use ordered_float::OrderedFloat;
use rand::{SeedableRng as _, seq::IndexedRandom as _};
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator as _, ParallelIterator as _};

use crate::{
    common::geo2d::Vec2,
    init_beam::{common::ConvexHullY, placement},
    tree::Tree,
};

pub(super) fn run_beam(
    side_length_x: f64,
    side_length_y: f64,
    beam_width: usize,
    beam_neigh_count: usize,
    rng: &mut impl rand::Rng,
) {
    let mut beam = vec![vec![BeamNode::new(vec![], side_length_x, rng)]];
    let mut turn = 0;

    while turn < beam.len() {
        beam[turn].sort_unstable_by_key(|node| OrderedFloat(node.score));
        beam[turn].truncate(beam_width);

        println!("[turn {}] beam size = {}", turn, beam[turn].len());

        let next_nodes = beam[turn]
            .iter()
            .flat_map(|node| (0..beam_neigh_count).map(move |_| node))
            .collect_vec()
            .into_par_iter()
            .map(|node| {
                let mut rng = Pcg64Dxsm::from_os_rng();

                let new_trees = placement::place_tree(
                    &node.placed_trees,
                    side_length_x,
                    side_length_y,
                    &mut rng,
                );

                new_trees.ok().map(|new_tree| {
                    let mut new_trees = node.placed_trees.clone();
                    new_trees.extend_from_slice(&new_tree);
                    BeamNode::new(new_trees, side_length_x, &mut rng)
                })
            })
            .flatten()
            .collect::<Vec<_>>();

        for node in next_nodes {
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
        .choose(rng)
        .unwrap()
        .placed_trees
        .clone();

    println!("Placed {} trees.", trees.len());

    crate::io::vis(&trees).unwrap();
}

#[derive(Clone)]
struct BeamNode {
    placed_trees: Vec<Tree>,
    score: f64,
}

impl BeamNode {
    fn new(placed_trees: Vec<Tree>, lx: f64, rng: &mut impl rand::Rng) -> Self {
        let mut convex_hull_points = vec![Vec2::ZERO, Vec2::new(lx, 0.0)];
        for tree in placed_trees.iter() {
            convex_hull_points.extend_from_slice(&tree.calc_convex_hull());
        }

        let convex_hull = ConvexHullY::new(convex_hull_points);
        let area = convex_hull.calc_area();

        const TREE_AREA: f64 = 0.245625;
        let score = area + rng.random_range(0.0..TREE_AREA);

        Self {
            placed_trees,
            score,
        }
    }
}
