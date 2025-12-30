use ac_library::MfGraph;
use itertools::Itertools;

use crate::{
    common::{geo2d::Vec2, util::ChangeMinMax},
    tree::{Tree, TreeSet},
};

impl TreeSet {
    /// ボトルネック距離の閾値（デフォルト値）
    pub const BOTTLENECK_THRESHOLD_DIST: f64 = 0.15;

    /// 2つの木の集合に対して木同士のマッチングを考えるとき、木ごとにデフォルトの移動距離だけ動かして完全マッチング可能かどうかを判定する。
    ///
    /// - 2つの木の集合が「似ている」かどうかを判定するのに使う。
    /// - 平行移動・90°回転・左右反転した結果は同一のものとして判定したい場合、 `normalize_trees` を `true` にすること。
    pub fn is_within_default_bottleneck_threshold(
        &self,
        other: &[Tree],
        normalize_trees: bool,
    ) -> bool {
        self.is_within_bottleneck_threshold(
            other,
            Self::BOTTLENECK_THRESHOLD_DIST,
            normalize_trees,
        )
    }

    /// 2つの木の集合に対して木同士のマッチングを考えるとき、指定された最大移動距離で完全マッチング可能かどうかを判定する。
    ///
    /// - 2つの木の集合が「似ている」かどうかを判定するのに使う。
    /// - 平行移動・90°回転・左右反転した結果は同一のものとして判定したい場合、 `normalize_trees` を `true` にすること。
    pub fn is_within_bottleneck_threshold(
        &self,
        other: &[Tree],
        threshold_dist: f64,
        normalize_trees: bool,
    ) -> bool {
        assert_eq!(self.trees.len(), other.len());

        let n = self.trees.len();
        let points0 = to_points(&self.trees, normalize_trees);
        let mut points1 = to_points(other, normalize_trees);
        let threshold_dist_squared = threshold_dist * threshold_dist;

        for _ in 0..2 {
            for _ in 0..4 {
                points1 = rotate90(points1);

                if has_matching(n, threshold_dist_squared, &points0, &points1) {
                    return true;
                }

                if !normalize_trees {
                    return false;
                }
            }

            points1 = flip(points1);
        }

        false
    }
}

/// 最大流を使って、2つの木の集合に対して完全マッチングが存在するかを判定する。
fn has_matching(
    n: usize,
    threshold_dist_squared: f64,
    points0: &[[Vec2; 15]],
    points1: &[[Vec2; 15]],
) -> bool {
    let mut graph = MfGraph::new(2 * n + 2);
    let source = 2 * n;
    let sink = source + 1;

    for i in 0..n {
        graph.add_edge(source, i, 1);
        graph.add_edge(n + i, sink, 1);
    }

    for i in 0..n {
        for j in 0..n {
            let dist_sq = calc_dist_squared(&points0[i], &points1[j]);

            if dist_sq <= threshold_dist_squared {
                graph.add_edge(i, n + j, 1);
            }
        }
    }

    let matching = graph.flow(source, sink);
    matching == n
}

/// 各木の15点を原点中心に正規化したものを返す
fn to_points(trees: &[Tree], normalize_translation: bool) -> Vec<[Vec2; 15]> {
    let mut points = trees.iter().map(|tree| tree.calc_points()).collect_vec();

    if !normalize_translation {
        return points;
    }

    let mut mean = Vec2::ZERO;

    for &p in points.iter().flatten() {
        mean += p;
    }

    mean /= (points.len() * 15) as f64;

    for tree_points in points.iter_mut() {
        for p in tree_points.iter_mut() {
            *p -= mean;
        }
    }

    points
}

/// 2つの木の15点同士の距離を計算する
fn calc_dist_squared(points0: &[Vec2; 15], points1: &[Vec2; 15]) -> f64 {
    // ツリーが左右反転することもあるので、両方調べて小さい方を返す
    let points1a = points1.clone();
    let mut points1b = points1a.clone();
    points1b.rotate_left(1);
    points1b.reverse();

    let mut min_dist = f64::MAX;

    for points1 in [&points1a, &points1b] {
        // 木の15点のうち、最も離れている点の距離を採用する（その距離だけ木の移動が必要）
        let mut max_dist = 0.0;

        for i in 0..15 {
            let p = &points0[i];
            let q = &points1[i];
            max_dist.change_max(p.dist_sq(q));
        }

        min_dist.change_min(max_dist);
    }

    min_dist
}

/// 90度回転
fn rotate90(mut points: Vec<[Vec2; 15]>) -> Vec<[Vec2; 15]> {
    for p in points.iter_mut().flatten() {
        let tmp = p.x;
        p.x = -p.y;
        p.y = tmp;
    }

    points
}

/// 左右反転
fn flip(mut points: Vec<[Vec2; 15]>) -> Vec<[Vec2; 15]> {
    for p in points.iter_mut().flatten() {
        p.x = -p.x;
    }

    points
}
