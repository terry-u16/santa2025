use std::f64::consts::PI;

use rayon::iter::{IntoParallelIterator, ParallelIterator as _};

use crate::solver::solve;

#[allow(dead_code)]
mod annealing;
#[allow(dead_code)]
mod geo2d;
#[allow(dead_code)]
mod random;
mod solver;
mod tree;
#[allow(dead_code)]
mod util;

fn main() {
    let mut result = (1..=200)
        .into_par_iter()
        .map(|id| solve(id, std::time::Duration::from_secs(10)))
        .collect::<Vec<_>>();

    result.sort_unstable_by_key(|result| result.len());

    println!("id,x,y,deg");

    for trees in result.iter() {
        let id = trees.len();

        for (i, tree) in trees.iter().enumerate() {
            println!(
                "{:0>3}_{},s{},s{},s{}",
                id,
                i,
                tree.center().x,
                tree.center().y,
                tree.rotation() * 180.0 / PI
            );
        }
    }
}
