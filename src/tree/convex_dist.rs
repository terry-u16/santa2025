use crate::{
    common::{
        geo2d::{Segment, TurnDirection, Vec2},
        util::ChangeMinMax,
    },
    tree::Tree,
};

impl Tree {
    /// 2つのツリーが十分近くにあるかどうかを判定する
    ///
    /// 十分近いとは、ツリーの凸包同士の距離が 0.1 以下であることを指す
    pub fn are_neighbors(&self, other: &Tree) -> bool {
        const PRUNE_DISTANCE: f64 = 2.0;
        const NEIGHBOR_THRESHOLD: f64 = 0.1;

        if self.center().dist_sq(&other.center()) >= PRUNE_DISTANCE * PRUNE_DISTANCE {
            return false;
        }

        let dist = self.calc_distance_between_tree_convex(other);

        dist <= NEIGHBOR_THRESHOLD
    }

    /// 2つのツリーの凸包同士の距離を計算する
    pub fn calc_distance_between_tree_convex(&self, tree1: &Tree) -> f64 {
        let minkowski_sub =
            calc_minkowski_sub_convex(self.calc_convex_hull(), tree1.calc_convex_hull());

        if contains_origin(&minkowski_sub) {
            return 0.0;
        }

        let mut min_dist_sq = f64::INFINITY;
        let n = minkowski_sub.len();

        for i in 0..n {
            let p = minkowski_sub[i];
            let q = minkowski_sub[(i + 1) % n];
            let seg = Segment::new(p, q);

            let dist_sq = seg.dist_sq_to_point(&Vec2::ZERO);
            min_dist_sq.change_min(dist_sq);
        }

        min_dist_sq.sqrt()
    }
}

/// 凸包同士のミンコフスキー差を求める
fn calc_minkowski_sub_convex(tree0: [Vec2; 5], tree1: [Vec2; 5]) -> Vec<Vec2> {
    let minus_tree1 = tree1.map(|p| -p);

    ensure_ccw(&tree0);
    ensure_ccw(&minus_tree1);

    let points0 = rotate_to_lowest_yx(tree0);
    let points1 = rotate_to_lowest_yx(minus_tree1);

    let edges0 = to_edge_vecs(points0);
    let edges1 = to_edge_vecs(points1);

    let mut current = points0[0] + points1[0];
    let mut result = vec![current];

    let mut i = 0;
    let mut j = 0;
    const N: usize = 5;

    while i < N || j < N {
        if i == N {
            current += edges1[j];
            j += 1;
        } else if j == N {
            current += edges0[i];
            i += 1;
        } else {
            let cross = edges0[i].cross(&edges1[j]);

            if cross > 0.0 {
                current += edges0[i];
                i += 1;
            } else {
                current += edges1[j];
                j += 1;
            }
        }

        result.push(current);
    }

    result
}

/// 凸包の頂点が反時計回りになっていることを確認する
/// 同一直線上のものは許容
fn ensure_ccw(polygon: &[Vec2]) {
    let m = polygon.len();
    const EPS: f64 = 1e-9;

    for i in 0..m {
        let a = &polygon[i];
        let b = &polygon[(i + 1) % m];
        let c = &polygon[(i + 2) % m];

        let cross = (b - a).cross(&(c - b));
        assert!(
            cross >= -EPS,
            "凸包の頂点が反時計回りになっていません: {}",
            cross
        );
    }
}

fn rotate_to_lowest_yx(mut polygon: [Vec2; 5]) -> [Vec2; 5] {
    let mut min_index = 0;

    for i in 1..polygon.len() {
        let p = &polygon[min_index];
        let q = &polygon[i];

        if (p.y, p.x) > (q.y, q.x) {
            min_index = i;
        }
    }

    polygon.rotate_left(min_index);
    polygon
}

fn to_edge_vecs(polygon: [Vec2; 5]) -> [Vec2; 5] {
    let mut segments = [Vec2::ZERO; 5];

    for i in 0..polygon.len() {
        let a = polygon[i];
        let b = polygon[(i + 1) % polygon.len()];

        segments[i] = b - a;
    }

    segments
}

fn contains_origin(polygon: &[Vec2]) -> bool {
    ensure_ccw(polygon);

    let n = polygon.len();

    for i in 0..n {
        let a = &polygon[i];
        let b = &polygon[(i + 1) % n];

        let dir = a.turn_direction(b, &Vec2::ZERO);

        if dir == TurnDirection::Right {
            return false;
        }
    }

    true
}
