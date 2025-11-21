mod annealer;
mod common;
mod io;
mod iterative_annealing;
mod rule_based_init_solution;
mod tree;

fn main() -> anyhow::Result<()> {
    //iterative_annealing::run()
    rule_based_init_solution::run()
}
