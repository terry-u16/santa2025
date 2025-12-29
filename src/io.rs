use crate::{common::geo2d::Vec2, normal_annealer::single::calc_actual_score, tree::Tree};
use anyhow::{Context, ensure};
use itertools::Itertools;
use owo_colors::OwoColorize;
use std::{process::Command, sync::mpsc::Sender, thread};
use tempfile::NamedTempFile;
use time::{OffsetDateTime, format_description::FormatItem};

pub const SUBMISSION_PATH: &str = "data/submission.csv";
pub static DATETIME_FORMAT: &[FormatItem<'_>] =
    time::macros::format_description!("[year]-[month]-[day] [hour]:[minute]:[second]");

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

pub fn save(path: impl AsRef<std::path::Path>, all_trees: &Vec<Vec<Tree>>) -> anyhow::Result<()> {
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

pub fn vis(trees: &[Tree]) -> anyhow::Result<()> {
    let tempfile = NamedTempFile::new()?;

    let mut output = String::new();
    output.push_str("id,x,y,deg\n");

    let id = trees.len();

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

    std::fs::write(tempfile.path(), output).context("Failed to write output file")?;

    Command::new("uv")
        .args(&[
            "run",
            "py/vis.py",
            "-s",
            tempfile.path().to_str().unwrap(),
            "-i",
            &id.to_string(),
        ])
        .spawn()?
        .wait()?;

    Ok(())
}

pub struct Candidate {
    id: usize,
    trees: Vec<Tree>,
}

impl Candidate {
    pub fn new(id: usize, trees: Vec<Tree>) -> Self {
        Self { id, trees }
    }
}

pub enum Message {
    Update(Candidate),
    Shutdown,
}

pub struct SolutionUpdater {
    tx: Sender<Message>,
    handle: Option<thread::JoinHandle<()>>,
}

impl SolutionUpdater {
    pub fn new(path: &str) -> anyhow::Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<Message>();
        let path = path.to_string();
        let mut best_trees = load(&path)?;
        let mut best_scores = best_trees
            .iter()
            .map(|trees| calc_actual_score(trees))
            .collect_vec();

        for i in 0..200 {
            println!("id: {:0>3} | {:.5}", i + 1, best_scores[i]);
        }

        let handle = thread::spawn(move || {
            // メッセージループ
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::Update(cand) => {
                        assert!(1 <= cand.id && cand.id <= 200);
                        let score = calc_actual_score(&cand.trees);
                        let best_score = &mut best_scores[cand.id - 1];
                        let datetime = OffsetDateTime::now_local()
                            .unwrap()
                            .format(DATETIME_FORMAT)
                            .unwrap();

                        if score < *best_score {
                            println!(
                                "{}",
                                format!(
                                    "[{}] id: {:0>3} | {:.5} -> {:.5} (improved!)",
                                    datetime, cand.id, *best_score, score
                                )
                                .green()
                                .bold()
                            );

                            *best_score = score;

                            let temp_file =
                                NamedTempFile::new().expect("failed to create temp file");
                            let mut temp_trees = best_trees.clone();
                            temp_trees[cand.id - 1] = cand.trees;
                            save(temp_file.path(), &temp_trees).expect("failed to save temp file");

                            let status = Command::new("uv")
                                .args(&[
                                    "run",
                                    "py/metric.py",
                                    "-f",
                                    temp_file.path().to_str().unwrap(),
                                ])
                                .status()
                                .expect("Failed to execute metric.py");

                            if status.success() {
                                std::fs::rename(temp_file.path(), &path)
                                    .expect("Failed to rename temp file");
                                best_trees = temp_trees;
                            } else {
                                println!(
                                    "{}",
                                    "Overlapping detected, not updating the submission file."
                                        .red()
                                        .bold()
                                );
                            }
                        } else {
                            println!(
                                "{}",
                                format!(
                                    "[{}] id: {:0>3} | {:.5} -> {:.5}",
                                    datetime, cand.id, *best_score, score
                                )
                                .bright_black()
                            );
                        }
                    }
                    Message::Shutdown => {
                        break;
                    }
                }
            }
        });

        Ok(Self {
            tx,
            handle: Some(handle),
        })
    }

    pub fn sender(&self) -> Sender<Message> {
        self.tx.clone()
    }
}

// Drop 時にライタースレッドをきれいに止める
impl Drop for SolutionUpdater {
    fn drop(&mut self) {
        // 終了用メッセージを送る
        // すでに receiver が死んでいれば Err だが、その場合は無視してよい
        let _ = self.tx.send(Message::Shutdown);

        // JoinHandle を take して join（エラーはログだけ）
        if let Some(handle) = self.handle.take() {
            if let Err(e) = handle.join() {
                eprintln!("AsyncWriter thread panicked: {:?}", e);
            }
        }
    }
}
