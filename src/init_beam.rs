mod beam;
mod brush_up;
mod common;
mod placement;
mod tessellation;

use crate::init_beam::brush_up::brush_up_trees;
use rand::{SeedableRng as _, seq::SliceRandom};
use rand_pcg::Pcg64Dxsm;

pub fn generate_init_by_beam(n: usize) -> anyhow::Result<()> {
    const BEAM_NEIGH_COUNT: usize = 20;
    const BEAM_WIDTH: usize = 1000;
    let mut rng = Pcg64Dxsm::from_os_rng();

    let tessellation = tessellation::Tessellation::generate(&mut rng);

    let mut trees = beam::run_beam(&tessellation, BEAM_WIDTH, BEAM_NEIGH_COUNT, &mut rng);
    trees.shuffle(&mut rng);

    let tree_count = trees[0].len();
    println!(
        "Generated {} candidate solutions by beam search.",
        trees.len()
    );
    println!("Each solution has {} trees.", tree_count);

    let trees = brush_up_trees(trees, tree_count, 1e-3, 1e-6);

    let best_trees = trees[0].clone();

    Ok(())
}
