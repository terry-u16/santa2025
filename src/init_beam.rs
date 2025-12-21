mod monte_carlo;
mod placement;

use std::cmp::Reverse;

use crate::{
    common::geo2d::{ConvexHull, Vec2},
    tree::{Tree, TreeSet},
};
use itertools::Itertools;
use ordered_float::OrderedFloat;
use rand::{SeedableRng as _, seq::IndexedRandom};
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator as _, ParallelIterator as _};

pub fn generate_init_by_beam(n: usize) -> anyhow::Result<()> {
    const BEAM_NEIGH_COUNT: usize = 5;
    const BEAM_WIDTH: usize = 1000;
    let mut rng = Pcg64Dxsm::from_os_rng();

    let side_length_x = 1.2;
    let side_length_y = 7.0;

    //println!("Start Monte Carlo sampling...");
    //let samples = monte_carlo::run_monte_carlo(side_length_x, side_length_y, &mut rng);
    //println!("Sampled {} candidates.", samples.len());

    //crate::io::vis(&samples).unwrap();

    let mut beam = vec![BeamNode::new(vec![], side_length_x, &mut rng)];
    let mut best_trees = vec![];

    while beam.len() > 0 {
        println!(
            "Placeing {}-th tree, beam size = {}",
            best_trees.len() + 1,
            beam.len()
        );

        let mut next_beam = beam
            .iter()
            .flat_map(|node| (0..BEAM_NEIGH_COUNT).map(move |_| node))
            .collect_vec()
            .into_par_iter()
            .map(|node| {
                let mut rng = Pcg64Dxsm::from_os_rng();

                let new_tree = placement::place_tree(
                    &node.placed_trees,
                    side_length_x,
                    side_length_y,
                    &mut rng,
                );

                new_tree.ok().map(|new_tree| {
                    let mut new_trees = node.placed_trees.clone();
                    new_trees.push(new_tree);
                    BeamNode::new(new_trees, side_length_x, &mut rng)
                })
            })
            .flatten()
            .collect::<Vec<_>>();

        best_trees = match next_beam.choose(&mut rng) {
            Some(node) => node.placed_trees.clone(),
            None => {
                println!("No more tree can be placed, stopping.");
                break;
            }
        };

        next_beam.sort_unstable_by_key(|node| OrderedFloat(node.score));
        next_beam.truncate(BEAM_WIDTH);

        beam = next_beam;
    }

    println!("Placed {} trees.", best_trees.len());

    crate::io::vis(&best_trees).unwrap();

    todo!();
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

        let convex_hull = ConvexHull::new(convex_hull_points);
        let area = convex_hull.calc_area();
        let score = area + rng.random_range(0.0..0.3);

        Self {
            placed_trees,
            score,
        }
    }
}
