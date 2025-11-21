use anyhow::{Context, ensure};

use crate::{common::geo2d::Vec2, tree::Tree};

pub fn load(path: &str) -> anyhow::Result<Vec<Vec<Tree>>> {
    let input = std::fs::read_to_string(path).expect("Failed to read input file");
    let mut lines = input.lines();

    let mut trees = vec![];

    lines.next(); // ヘッダー行をスキップ

    for id in 1..=200 {
        let mut ts = vec![];

        for _ in 0..id {
            let line = lines.next().context("Not enough lines in input file")?;
            let parts: Vec<&str> = line.split(',').collect();

            ensure!(parts.len() == 4, "Invalid line format");
            ensure!(
                parts[0] == format!("{:0>3}_{}", id, ts.len()),
                "Invalid ID format"
            );
            let x_str = parts[1].trim_start_matches('s');
            let y_str = parts[2].trim_start_matches('s');
            let deg_str = parts[3].trim_start_matches('s');

            let x: f64 = x_str.parse().context("Failed to parse x")?;
            let y: f64 = y_str.parse().context("Failed to parse y")?;
            let deg: f64 = deg_str.parse().context("Failed to parse degree")?;

            let rotation = deg.to_radians();

            ts.push(Tree::new(Vec2::new(x, y), rotation));
        }

        trees.push(ts);
    }

    Ok(trees)
}

pub fn save(path: &str, all_trees: &Vec<Vec<Tree>>) -> anyhow::Result<()> {
    let mut output = String::new();
    output.push_str("id,x,y,deg\n");

    for (id, trees) in all_trees.iter().enumerate() {
        let id = id + 1;

        for (i, tree) in trees.iter().enumerate() {
            output.push_str(&format!(
                "{:0>3}_{},s{},s{},s{}\n",
                id,
                i,
                tree.center().x,
                tree.center().y,
                tree.rotation().to_degrees()
            ));
        }
    }

    std::fs::write(path, output).context("Failed to write output file")?;

    Ok(())
}
