mod monte_carlo;

use crate::tree::Tree;
use rand::SeedableRng as _;
use rand_pcg::Pcg64Dxsm;

pub fn generate_init_by_beam(n: usize) -> anyhow::Result<()> {
    let mut rng = Pcg64Dxsm::from_os_rng();

    println!("Start Monte Carlo sampling...");
    let samples = monte_carlo::run_monte_carlo(3.3, &mut rng);
    println!("Sampled {} candidates.", samples.len());

    crate::io::vis(&samples).unwrap();
    todo!();
}
