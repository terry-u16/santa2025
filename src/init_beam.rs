mod monte_carlo;
mod placement;

use std::cmp::Reverse;

use crate::tree::{Tree, TreeSet};
use itertools::Itertools;
use rand::SeedableRng as _;
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator as _, ParallelIterator as _};

pub fn generate_init_by_beam(n: usize) -> anyhow::Result<()> {
    const BEAM_NEIGH_COUNT: usize = 50;
    const BEAM_WIDTH: usize = 100;
    let mut rng = Pcg64Dxsm::from_os_rng();

    let side_length_x = 1.0;
    let side_length_y = 7.0;

    println!("Start Monte Carlo sampling...");
    let samples = monte_carlo::run_monte_carlo(side_length_x, side_length_y, &mut rng);
    println!("Sampled {} candidates.", samples.len());

    crate::io::vis(&samples).unwrap();

    let mut beam = vec![BeamNode::new(vec![], samples.clone())];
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
                let mut new_trees = node.placed_trees.clone();
                let mut remaining_samples = node.remaining_samples.clone();

                let new_tree = placement::place_tree(
                    &remaining_samples,
                    &new_trees,
                    side_length_x,
                    side_length_y,
                    &mut rng,
                );
                let old_tree_set = TreeSet::new(remaining_samples.clone());
                let mut collisions = old_tree_set.enumerate_collision_indices(&new_tree, None);

                while let Some(i) = collisions.pop() {
                    remaining_samples.swap_remove(i);
                }

                new_trees.push(new_tree);

                BeamNode::new(new_trees, remaining_samples)
            })
            .collect::<Vec<_>>();

        next_beam.sort_unstable_by_key(|node| Reverse(node.remaining_samples.len()));
        best_trees = next_beam[0].placed_trees.clone();
        next_beam.retain(|node| !node.remaining_samples.is_empty());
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
    remaining_samples: Vec<Tree>,
}

impl BeamNode {
    fn new(placed_trees: Vec<Tree>, remaining_samples: Vec<Tree>) -> Self {
        Self {
            placed_trees,
            remaining_samples,
        }
    }
}
