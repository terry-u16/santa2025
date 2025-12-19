use std::{
    io::{Read as _, Write as _},
    process::{Command, Stdio},
};

use crate::tree::Tree;
use anyhow::Result;
use serde::{Deserialize, Serialize};

pub fn calc_tree_placement(
    trees: Vec<Tree>,
    collision_pairs: Vec<[usize; 2]>,
    needed_count: usize,
) -> Result<Vec<Tree>> {
    let input = MisInput::new(trees.len(), needed_count, collision_pairs);
    let time = 5.0.to_string();
    let workers = 1.to_string();

    eprintln!("Starting MIS solver subprocess...");
    eprintln!("Number of candidate trees: {}", trees.len());
    eprintln!("Number of collision edges: {}", input.edges.len());

    let mut child = Command::new("uv")
        .args([
            "run",
            "py/solve_mis.py",
            "--time",
            &time,
            "--workers",
            &workers,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit()) // --log を使うなら stderr を見ると便利
        .spawn()?;

    // stdinにJSONを書き込む
    {
        let mut stdin = child.stdin.take().expect("stdin");
        serde_json::to_writer(&mut stdin, &input)?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;

        // stdin を閉じる（Python側が read() でEOF待ちなので重要）
        drop(stdin);
    }

    // stdoutを読み取ってJSONとしてパース
    let mut stdout = child.stdout.take().expect("stdout");
    let mut buf = String::new();
    stdout.read_to_string(&mut buf)?;
    let mut out: MisOutput = serde_json::from_str(buf.trim())?;

    anyhow::ensure!(child.wait()?.success(), "MIS solver process failed");

    match out.status_enum() {
        Ok(CpSatStatus::Optimal) | Ok(CpSatStatus::Feasible) => {
            anyhow::ensure!(
                out.selected.len() >= needed_count,
                "Not enough trees selected"
            );

            out.selected.truncate(needed_count);

            let trees = out
                .selected
                .iter()
                .map(|&i| trees[i].clone())
                .collect::<Vec<Tree>>();

            Ok(trees)
        }
        Ok(status) => Err(anyhow::anyhow!(
            "MIS solver returned infeasible status: {:?}",
            status
        )),
        Err(code) => Err(anyhow::anyhow!(
            "MIS solver returned unknown status code: {}",
            code
        )),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MisInput {
    /// 候補の数
    pub n: usize,
    /// 必要な木の数
    pub m: usize,
    /// 衝突する木のペアのリスト
    pub edges: Vec<[usize; 2]>, // [[i,j], ...]
}

impl MisInput {
    pub fn new(n: usize, m: usize, edges: Vec<[usize; 2]>) -> Self {
        Self { n, m, edges }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MisOutput {
    pub status: i32,
    pub objective: f64,
    pub best_bound: f64,
    pub selected: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpSatStatus {
    Unknown,
    ModelInvalid,
    Feasible,
    Infeasible,
    Optimal,
}

impl TryFrom<i32> for CpSatStatus {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        // OR-Tools CP-SAT の生ステータス値（cp_model_pb2.CpSolverStatus）に合わせる
        // 0 UNKNOWN, 1 MODEL_INVALID, 2 FEASIBLE, 3 INFEASIBLE, 4 OPTIMAL
        match v {
            0 => Ok(Self::Unknown),
            1 => Ok(Self::ModelInvalid),
            2 => Ok(Self::Feasible),
            3 => Ok(Self::Infeasible),
            4 => Ok(Self::Optimal),
            _ => Err(v),
        }
    }
}

impl MisOutput {
    pub fn status_enum(&self) -> Result<CpSatStatus, i32> {
        CpSatStatus::try_from(self.status)
    }
}
