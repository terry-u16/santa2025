mod beam;
mod common;
mod placement;
mod tessellation;

use rand::SeedableRng as _;
use rand_pcg::Pcg64Dxsm;

pub fn generate_init_by_beam(n: usize) -> anyhow::Result<()> {
    const BEAM_NEIGH_COUNT: usize = 50;
    const BEAM_WIDTH: usize = 1000;
    let mut rng = Pcg64Dxsm::from_os_rng();

    let side_length_x = 1.5;
    let side_length_y = 7.0;

    let tessellation = tessellation::Tessellation::generate(&mut rng);

    beam::run_beam(
        side_length_x,
        side_length_y,
        BEAM_WIDTH,
        BEAM_NEIGH_COUNT,
        &mut rng,
    );

    todo!();
}
