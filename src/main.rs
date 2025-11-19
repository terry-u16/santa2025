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
    solve(10);
}
