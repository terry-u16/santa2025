use crate::tree::Tree;
use anyhow::Result;
use fixedbitset::FixedBitSet;
use serde::{Deserialize, Serialize};
use std::{
    io::{Read as _, Write as _},
    process::{Command, Stdio},
};

pub fn calc_tree_placement(
    trees: Vec<Tree>,
    collision_pairs: Vec<[usize; 2]>,
    needed_count: usize,
) -> Result<Vec<Tree>> {
    if needed_count <= 4 {
        solve_k_clique(trees, collision_pairs, needed_count)
            .ok_or_else(|| anyhow::anyhow!("Failed to solve k-clique"))
    } else {
        solve_mis_by_or_tools(trees, collision_pairs, needed_count)
    }
}

fn solve_k_clique(
    trees: Vec<Tree>,
    collision_pairs: Vec<[usize; 2]>,
    needed_count: usize,
) -> Option<Vec<Tree>> {
    let n = trees.len();
    let adj = build_adj_from_conflict(n, &collision_pairs);

    match needed_count {
        0 => Some(vec![]),
        1 => (n > 0).then_some(vec![trees[0].clone()]),
        2 => {
            for u in 0..n {
                if let Some(v) = adj[u].ones().find(|&v| v > u) {
                    return Some(vec![trees[u].clone(), trees[v].clone()]);
                }
            }
            None
        }
        3 => {
            for u in 0..n {
                for v in adj[u].ones().filter(|&v| v > u) {
                    // S = N(u) ∩ N(v)
                    let mut s = adj[u].clone();
                    s.intersect_with(&adj[v]);
                    if let Some(w) = s.ones().next() {
                        return Some(vec![trees[u].clone(), trees[v].clone(), trees[w].clone()]);
                    }
                }
            }
            None
        }
        4 => {
            for u in 0..n {
                for v in adj[u].ones().filter(|&v| v > u) {
                    // S = N(u) ∩ N(v)
                    let mut s = adj[u].clone();
                    s.intersect_with(&adj[v]);

                    // w を1つ選んで T = S ∩ N(w) が非空かを見る
                    for w in s.ones() {
                        let mut t = s.clone();
                        t.intersect_with(&adj[w]);
                        if let Some(x) = t.ones().next() {
                            return Some(vec![
                                trees[u].clone(),
                                trees[v].clone(),
                                trees[w].clone(),
                                trees[x].clone(),
                            ]);
                        }
                    }
                }
            }
            None
        }
        _ => panic!("k must be <= 4"),
    }
}

/// 衝突辺から「両立グラフ（補グラフ）」の隣接ビット集合を作る（n=500程度なら余裕）
/// - 初期状態：自分以外は全部「両立」として立てる
/// - 衝突辺が来たら、その2頂点間の両立を落とす
pub fn build_adj_from_conflict(n: usize, conflict_edges: &[[usize; 2]]) -> Vec<FixedBitSet> {
    let mut adj = (0..n)
        .map(|i| {
            let mut bs = FixedBitSet::with_capacity(n);
            // 全部立ててから自己ループだけ落とす
            bs.insert_range(..n);
            bs.set(i, false);
            bs
        })
        .collect::<Vec<_>>();

    for &[u, v] in conflict_edges {
        if u == v {
            continue;
        }

        adj[u].set(v, false);
        adj[v].set(u, false);
    }
    adj
}

fn solve_mis_by_or_tools(
    trees: Vec<Tree>,
    collision_pairs: Vec<[usize; 2]>,
    needed_count: usize,
) -> std::result::Result<Vec<Tree>, anyhow::Error> {
    let input = MisInput::new(trees.len(), needed_count, collision_pairs);
    let time = 5.0.to_string();
    let workers = 1.to_string();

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
