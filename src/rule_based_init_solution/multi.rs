use crate::{
    annealer,
    common::{geo2d::Vec2, util::binary_search_f64},
    tile_pattern::{self, Pos, Tile, TileConfig},
    tree::Tree,
};
use itertools::Itertools as _;
use ordered_float::OrderedFloat;
use rand::Rng;
use std::{collections::BinaryHeap, f64::consts::FRAC_PI_2};

const EPS: f64 = 1e-6;

/// 13.156822831967046°
const BEST_THETA: f64 = 0.229629877519389;

pub(super) fn generate_initial_solution_multi_block(id: usize, rng: &mut impl Rng) -> Vec<Tree> {
    const CANDIDATE_COUNT: usize = 10;
    let mut candidates = BinaryHeap::new();

    for count0 in 1..id {
        let count1 = id - count0;

        for row0 in 1..=13.min(count0) {
            for dec0 in [true, false] {
                let mut trees0 = gen_tree_colwise(count0, Some(row0), Some(dec0), rng);

                let min_x0 = trees0
                    .iter()
                    .map(|t| t.min_x())
                    .fold(f64::INFINITY, |a, b| a.min(b));
                let max_x0 = trees0
                    .iter()
                    .map(|t| t.max_x())
                    .fold(f64::NEG_INFINITY, |a, b| a.max(b));
                let min_y0 = trees0
                    .iter()
                    .map(|t| t.min_y())
                    .fold(f64::INFINITY, |a, b| a.min(b));
                let max_y0 = trees0
                    .iter()
                    .map(|t| t.max_y())
                    .fold(f64::NEG_INFINITY, |a, b| a.max(b));

                for tree in trees0.iter_mut() {
                    let new_center = tree.center() - Vec2::new(min_x0, min_y0);
                    *tree = Tree::new(new_center, tree.rotation());
                }

                let max_x0 = max_x0 - min_x0;
                let min_x0 = 0.0;
                let max_y0 = max_y0 - min_y0;
                let min_y0 = 0.0;

                for col1 in 1..=13.min(count1) {
                    for dec1 in [true, false] {
                        let mut trees1 = gen_tree_rowwise(count1, Some(col1), Some(dec1), rng);
                        let min_x = trees1
                            .iter()
                            .map(|t| t.min_x())
                            .fold(f64::INFINITY, |a, b| a.min(b));
                        let min_y = trees1
                            .iter()
                            .map(|t| t.min_y())
                            .fold(f64::INFINITY, |a, b| a.min(b));

                        for tree in trees1.iter_mut() {
                            let new_center = tree.center() - Vec2::new(min_x, min_y);
                            let new_center_rotated = Vec2::new(-new_center.y, new_center.x);
                            *tree = Tree::new(new_center_rotated, tree.rotation() + FRAC_PI_2);
                        }

                        let dx = binary_search_f64(
                            1000.0,
                            0.5,
                            |dx| {
                                let trees1 = trees1
                                    .iter()
                                    .map(|t| {
                                        let new_center = t.center() + Vec2::new(dx, 0.0);
                                        Tree::new(new_center, t.rotation())
                                    })
                                    .collect_vec();

                                let min_x1 = trees1
                                    .iter()
                                    .map(|t| t.min_x())
                                    .fold(f64::INFINITY, |a, b| a.min(b));
                                let max_x1 = trees1
                                    .iter()
                                    .map(|t| t.max_x())
                                    .fold(f64::NEG_INFINITY, |a, b| a.max(b));
                                let min_y1 = trees1
                                    .iter()
                                    .map(|t| t.min_y())
                                    .fold(f64::INFINITY, |a, b| a.min(b));
                                let max_y1 = trees1
                                    .iter()
                                    .map(|t| t.max_y())
                                    .fold(f64::NEG_INFINITY, |a, b| a.max(b));

                                let maybe_collides_0 = trees0
                                    .iter()
                                    .map(|t| {
                                        t.maybe_collides_scalar(min_x1, max_x1, min_y1, max_y1)
                                    })
                                    .collect_vec();
                                let maybe_collides_1 = trees1
                                    .iter()
                                    .map(|t| {
                                        t.maybe_collides_scalar(min_x0, max_x0, min_y0, max_y0)
                                    })
                                    .collect_vec();

                                for (i, tree0) in trees0.iter().enumerate() {
                                    if !maybe_collides_0[i] {
                                        continue;
                                    }

                                    for (j, tree1) in trees1.iter().enumerate() {
                                        if !maybe_collides_1[j] {
                                            continue;
                                        }

                                        if tree0.collides(tree1) {
                                            return false;
                                        }
                                    }
                                }

                                true
                            },
                            EPS,
                        );

                        let mut trees = trees0.clone();

                        for tree in trees1.iter() {
                            let new_center = tree.center() + Vec2::new(dx, 0.0);
                            let new_tree = Tree::new(new_center, tree.rotation());
                            trees.push(new_tree);
                        }

                        let score = annealer::calc_actual_score(&trees);

                        candidates.push(HeapEntry {
                            trees,
                            score,
                            rand: rng.random::<u32>(),
                        });

                        if candidates.len() > CANDIDATE_COUNT {
                            candidates.pop();
                        }
                    }
                }
            }
        }
    }

    let candidates = candidates.into_sorted_vec();
    candidates[rng.random_range(0..candidates.len())]
        .trees
        .clone()
}

struct HeapEntry {
    score: f64,
    rand: u32,
    trees: Vec<Tree>,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        (self.score, self.rand) == (other.score, other.rand)
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some((OrderedFloat(self.score), self.rand).cmp(&(OrderedFloat(other.score), other.rand)))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (OrderedFloat(self.score), self.rand).cmp(&(OrderedFloat(other.score), other.rand))
    }
}

fn gen_tree_rowwise(
    count: usize,
    col_len_even: Option<usize>,
    decrement_col_len_odd: Option<bool>,
    rng: &mut impl Rng,
) -> Vec<Tree> {
    let col_len_even = col_len_even.unwrap_or_else(|| {
        let col_lower = (((count as f64).sqrt() * 0.9).round() as usize - 1).max(1);
        let col_upper = col_lower + 2;
        rng.random_range(col_lower..=col_upper)
    });
    let col_len_odd = if decrement_col_len_odd.unwrap_or_else(|| rng.random_bool(0.2)) {
        (col_len_even - 1).max(1)
    } else {
        col_len_even
    };

    let mut remaining = count;
    let offset = rng.random_range(0..col_len_even);

    let mut tiles = vec![];

    for row in 0.. {
        let row_cnt = if row % 2 == 0 {
            col_len_even
        } else {
            col_len_odd
        };

        for i in 0..col_len_even {
            let col = (i + offset) % col_len_even;

            if col >= row_cnt {
                continue;
            }

            if row % 2 == 0 {
                tiles.push(Tile::Ordinal(Pos::new(col, row / 2)));
            } else {
                tiles.push(Tile::Rotated(Pos::new(col, row / 2)));
            }

            remaining -= 1;

            if remaining == 0 {
                let config = TileConfig::from_theta(BEST_THETA);
                let mut trees = tile_pattern::tile_trees(&tiles, &config);
                trees.sort_unstable_by_key(|t| {
                    (OrderedFloat(t.center().y), OrderedFloat(t.center().x))
                });
                return trees;
            }
        }
    }

    unreachable!();
}

fn gen_tree_colwise(
    count: usize,
    row_len_even: Option<usize>,
    decrement_row_len_odd: Option<bool>,
    rng: &mut impl Rng,
) -> Vec<Tree> {
    let row_len_even = row_len_even.unwrap_or_else(|| {
        let row_lower = (((count as f64).sqrt() * 0.6).round() as usize - 1).max(1);
        let row_upper = row_lower + 2;
        rng.random_range(row_lower..=row_upper)
    });
    let row_len_odd = if decrement_row_len_odd.unwrap_or_else(|| rng.random_bool(0.2)) {
        (row_len_even - 1).max(1)
    } else {
        row_len_even
    };

    let mut remaining = count;
    let offset = rng.random_range(0..row_len_even);
    let mut tiles = vec![];

    for col in 0.. {
        let col_cnt = if col % 2 == 0 {
            row_len_even
        } else {
            row_len_odd
        };

        for i in 0..row_len_even {
            let row = (i + offset) % row_len_even;

            if row >= col_cnt {
                continue;
            }

            if col % 2 == 0 {
                tiles.push(Tile::Ordinal(Pos::new(col / 2, row)));
            } else {
                tiles.push(Tile::Rotated(Pos::new(col / 2, row)));
            }

            remaining -= 1;

            if remaining == 0 {
                let config = TileConfig::from_theta(BEST_THETA);
                let mut trees = tile_pattern::tile_trees(&tiles, &config);
                trees.sort_unstable_by_key(|t| {
                    (OrderedFloat(t.center().x), OrderedFloat(t.center().y))
                });
                return trees;
            }
        }
    }

    unreachable!();
}
