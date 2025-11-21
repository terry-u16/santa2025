mod annealer;
mod common;
mod io;
mod iterative_annealing;
mod tree;

fn main() -> anyhow::Result<()> {
    iterative_annealing::run()
}
