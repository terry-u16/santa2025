use itertools::Itertools;
use rand::Rng;
use rand_distr::Distribution as _;

use crate::{common::geo2d::Vec2, normal_annealer::loose_and_tighten::Square, tree::Tree};

const GAUSS_KERNEL_SIGMA: f64 = 0.5;

/// 木の向きが無秩序な領域から重点的にサンプリングを行う
pub fn select_target_point(trees: &[Tree], square: &Square, rng: &mut impl Rng) -> Vec2 {
    let nematic_directors = calc_nematic_directors(trees);
    let disorders = calc_tree_disorder(trees, &nematic_directors);
    sample_point(square, trees, &disorders, rng)
}

/// θとθ+πの向きを同じとみなすようなベクトルを計算する
fn calc_nematic_directors(trees: &[Tree]) -> Vec<Vec2> {
    trees
        .iter()
        .map(|tree| {
            let theta2 = tree.rotation() * 2.0;
            let (sin, cos) = theta2.sin_cos();
            Vec2::new(cos, sin)
        })
        .collect_vec()
}

/// 木の重心位置における、周囲の木の向きベクトルの無秩序さを計算する
fn calc_tree_disorder(trees: &[Tree], nematic_directors: &[Vec2]) -> Vec<f64> {
    assert_eq!(trees.len(), nematic_directors.len());
    let n = trees.len();

    let mut results = vec![];

    for i in 0..n {
        let mut vec2_sum = Vec2::ZERO;
        let mut weight_sum = 0.0;

        for j in 0..n {
            // 向きベクトルの平均をガウスカーネルで重み付けしながら足していく
            let dist2 = trees[i].calc_centroid().dist_sq(&trees[j].calc_centroid());
            let weight = (-dist2 / (2.0 * GAUSS_KERNEL_SIGMA * GAUSS_KERNEL_SIGMA)).exp();

            vec2_sum += nematic_directors[j] * weight;
            weight_sum += weight;
        }

        // 向きが揃っていればdisorderは0、バラバラなら1になる
        // ChatGPT曰く、液晶でいう nematic order parameter そのものらしい
        let avg_director = vec2_sum / weight_sum;
        // 浮動小数誤差で order が 1 を僅かに超えることがあるので clamp する
        let order = avg_director.len().clamp(0.0, 1.0);
        let disorder = (1.0 - order).clamp(0.0, 1.0);
        results.push(disorder);
    }

    results
}

/// 無秩序さに基づいて点をサンプリングする
/// 周囲の木の無秩序さが高いほどサンプリングされやすい
fn sample_point(square: &Square, trees: &[Tree], disorders: &[f64], rng: &mut impl Rng) -> Vec2 {
    // 10%の確率で、四隅をサンプリングする
    if rng.random_bool(0.1) {
        match (rng.random_bool(0.5), rng.random_bool(0.5)) {
            (true, true) => return Vec2::new(square.min_x, square.min_y),
            (true, false) => return Vec2::new(square.min_x, square.max_y),
            (false, true) => return Vec2::new(square.max_x, square.min_y),
            (false, false) => return Vec2::new(square.max_x, square.max_y),
        }
    }

    const CANDIDATE_COUNTS: usize = 100;
    const ALPHA: i32 = 1;
    let mut points = Vec::with_capacity(CANDIDATE_COUNTS);
    let mut weights = Vec::with_capacity(CANDIDATE_COUNTS);

    for _ in 0..CANDIDATE_COUNTS {
        let x = rng.random_range(square.min_x..square.max_x);
        let y = rng.random_range(square.min_y..square.max_y);
        let p = Vec2::new(x, y);

        // 周囲の木の無秩序さを、ガウスカーネルで重み付けする
        let mut disorder_sum = 0.0;
        let mut weight_sum = 0.0;

        for (tree, &disorder) in trees.iter().zip(disorders.iter()) {
            let dist2 = p.dist_sq(&tree.calc_centroid());
            let weight = (-dist2 / (2.0 * GAUSS_KERNEL_SIGMA * GAUSS_KERNEL_SIGMA)).exp();

            disorder_sum += disorder * weight;
            weight_sum += weight;
        }

        // weight_sum が 0 になる（expが全て0へアンダーフローする、など）ケースがあるのでガードする
        let disorder = if weight_sum > 0.0 {
            (disorder_sum / weight_sum).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let weight = disorder.powi(ALPHA).max(0.0);

        points.push(p);
        weights.push(weight);
    }

    // 重み付きサンプリングで点を1つ選ぶ
    let idx = match rand_distr::weighted::WeightedIndex::new(&weights) {
        Ok(dist) => dist.sample(rng),
        Err(_) => rng.random_range(0..points.len()),
    };
    points[idx]
}
