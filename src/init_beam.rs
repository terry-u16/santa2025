mod monte_carlo;
mod placement;

use crate::tree::{Tree, TreeSet};
use rand::SeedableRng as _;
use rand_pcg::Pcg64Dxsm;

pub fn generate_init_by_beam(n: usize) -> anyhow::Result<()> {
    let mut rng = Pcg64Dxsm::from_os_rng();

    let side_length = 3.3;

    println!("Start Monte Carlo sampling...");
    let mut samples = monte_carlo::run_monte_carlo(side_length, &mut rng);
    println!("Sampled {} candidates.", samples.len());

    crate::io::vis(&samples).unwrap();

    let mut trees = Vec::new();

    while samples.len() > 0 {
        let new_tree = placement::place_tree(&samples, &trees, side_length, &mut rng);
        let old_tree_set = TreeSet::new(samples.clone());
        let mut collisions = old_tree_set.enumerate_collision_indices(&new_tree, None);

        while let Some(i) = collisions.pop() {
            samples.swap_remove(i);
        }

        trees.push(new_tree);
    }

    println!("Placed {} trees.", trees.len());

    crate::io::vis(&trees).unwrap();

    todo!();
}
