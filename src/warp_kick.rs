use crate::{
    common::geo2d::Vec2,
    tree::{FixedAxisConstraint, Tree, TreeSet},
};
use rand::Rng;
use std::f64::consts::PI;

pub(crate) const WARP_KICK_PROB: f64 = 0.25;

#[derive(Clone, Copy, PartialEq, Eq)]
enum WarpAxis {
    X,
    Y,
}

#[derive(Clone, Copy)]
enum WarpDir {
    LeftToRight,
    RightToLeft,
    BottomToTop,
    TopToBottom,
}

pub(crate) fn opposite_warp_kick(
    trees: &[Tree],
    constraint: Option<FixedAxisConstraint>,
    rng: &mut impl Rng,
) -> Option<Vec<Tree>> {
    let n = trees.len();
    if n < 3 {
        return None;
    }

    let (min_x, max_x, min_y, max_y) = bbox(trees);
    let w = max_x - min_x;
    let h = max_y - min_y;
    let short = w.min(h);
    if !(short > 0.0) {
        return None;
    }

    let mut band = (0.15 * short).max(0.5);
    band = band.min(short);
    if !(band > 0.0) {
        return None;
    }

    let warp_axis = if h >= w { WarpAxis::X } else { WarpAxis::Y };
    let dir = match warp_axis {
        WarpAxis::X => {
            if rng.random_bool(0.5) {
                WarpDir::RightToLeft
            } else {
                WarpDir::LeftToRight
            }
        }
        WarpAxis::Y => {
            if rng.random_bool(0.5) {
                WarpDir::TopToBottom
            } else {
                WarpDir::BottomToTop
            }
        }
    };

    let tree_index = select_edge_tree(trees, dir, band, min_x, max_x, min_y, max_y, rng)?;
    let (min_x_o, max_x_o, min_y_o, max_y_o) = bbox_excluding(trees, tree_index);

    let collision_checker = TreeSet::new(trees.to_vec());

    let outer_trials = n.clamp(32, 128);

    for _ in 0..outer_trials {
        let theta = rng.random_range(-PI..PI);
        let rel = Tree::new(Vec2::new(0.0, 0.0), theta);
        let rel_min_x = rel.min_x();
        let rel_max_x = rel.max_x();
        let rel_min_y = rel.min_y();
        let rel_max_y = rel.max_y();

        let mut x_allowed: (f64, f64) = (-100.0, 100.0);
        let mut y_allowed: (f64, f64) = (-100.0, 100.0);

        if let Some(c) = constraint {
            let l = c.max_len;
            match c.axis {
                crate::tree::Axis::X => {
                    if max_x_o - min_x_o > l || rel_max_x - rel_min_x > l {
                        continue;
                    }
                    let lo = max_x_o - l - rel_min_x;
                    let hi = min_x_o + l - rel_max_x;
                    x_allowed.0 = x_allowed.0.max(lo);
                    x_allowed.1 = x_allowed.1.min(hi);
                }
                crate::tree::Axis::Y => {
                    if max_y_o - min_y_o > l || rel_max_y - rel_min_y > l {
                        continue;
                    }
                    let lo = max_y_o - l - rel_min_y;
                    let hi = min_y_o + l - rel_max_y;
                    y_allowed.0 = y_allowed.0.max(lo);
                    y_allowed.1 = y_allowed.1.min(hi);
                }
            }
        }

        // Perpendicular coordinate range: random, but keep within current bbox.
        match warp_axis {
            WarpAxis::X => {
                y_allowed.0 = y_allowed.0.max(min_y);
                y_allowed.1 = y_allowed.1.min(max_y);
            }
            WarpAxis::Y => {
                x_allowed.0 = x_allowed.0.max(min_x);
                x_allowed.1 = x_allowed.1.min(max_x);
            }
        }

        if x_allowed.0 > x_allowed.1 || y_allowed.0 > y_allowed.1 {
            continue;
        }

        let (u_allowed, v) = match warp_axis {
            WarpAxis::X => {
                let Some(y) = sample_f64(rng, y_allowed.0, y_allowed.1) else {
                    continue;
                };
                let u_band = match dir {
                    WarpDir::RightToLeft => (min_x, min_x + band),
                    WarpDir::LeftToRight => (max_x - band, max_x),
                    _ => unreachable!(),
                };
                let mut x_range = u_band;
                x_range.0 = x_range.0.max(x_allowed.0);
                x_range.1 = x_range.1.min(x_allowed.1);
                (x_range, y)
            }
            WarpAxis::Y => {
                let Some(x) = sample_f64(rng, x_allowed.0, x_allowed.1) else {
                    continue;
                };
                let u_band = match dir {
                    WarpDir::TopToBottom => (min_y, min_y + band),
                    WarpDir::BottomToTop => (max_y - band, max_y),
                    _ => unreachable!(),
                };
                let mut y_range = u_band;
                y_range.0 = y_range.0.max(y_allowed.0);
                y_range.1 = y_range.1.min(y_allowed.1);
                (y_range, x)
            }
        };

        if u_allowed.0 > u_allowed.1 {
            continue;
        }

        let Some(u0) = sample_f64(rng, u_allowed.0, u_allowed.1) else {
            continue;
        };
        let center_dir = match dir {
            WarpDir::RightToLeft => 1.0,
            WarpDir::LeftToRight => -1.0,
            WarpDir::TopToBottom => 1.0,
            WarpDir::BottomToTop => -1.0,
        };

        let make_tree = |u: f64| -> Tree {
            match warp_axis {
                WarpAxis::X => Tree::new(Vec2::new(u, v), theta),
                WarpAxis::Y => Tree::new(Vec2::new(v, u), theta),
            }
        };

        let is_ok = |t: &Tree| -> bool {
            if collision_checker.check_collision(t, Some(tree_index)) {
                return false;
            }
            if let Some(c) = constraint {
                let mut out = trees.to_vec();
                out[tree_index] = *t;
                if !is_feasible(&out, c) {
                    return false;
                }
            }
            true
        };

        let t0 = make_tree(u0);
        if is_ok(&t0) {
            let mut out = trees.to_vec();
            out[tree_index] = t0;
            return Some(out);
        }

        // Exponential search + binary search on u (warp axis) towards the center.
        let step0 = (band / 32.0).max(1e-6);
        let mut u_bad = u0;
        let mut u_good = None;
        let mut step = step0;

        // Keep u inside allowed interval.
        for _ in 0..32 {
            let u = u0 + center_dir * step;
            if u < u_allowed.0 || u > u_allowed.1 {
                break;
            }

            let t = make_tree(u);
            if is_ok(&t) {
                u_good = Some(u);
                break;
            }

            u_bad = u;
            step *= 2.0;
        }

        let Some(mut u_good) = u_good else {
            continue;
        };

        for _ in 0..32 {
            let mid = (u_bad + u_good) * 0.5;
            let t = make_tree(mid);
            if is_ok(&t) {
                u_good = mid;
            } else {
                u_bad = mid;
            }
        }

        let t = make_tree(u_good);
        if !is_ok(&t) {
            continue;
        }

        let mut out = trees.to_vec();
        out[tree_index] = t;
        return Some(out);
    }

    None
}

fn is_feasible(trees: &[Tree], constraint: FixedAxisConstraint) -> bool {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for t in trees {
        min_x = min_x.min(t.min_x());
        max_x = max_x.max(t.max_x());
        min_y = min_y.min(t.min_y());
        max_y = max_y.max(t.max_y());
    }
    let lx = max_x - min_x;
    let ly = max_y - min_y;
    constraint.is_feasible_lens(lx, ly)
}

fn bbox(trees: &[Tree]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for t in trees {
        min_x = min_x.min(t.min_x());
        max_x = max_x.max(t.max_x());
        min_y = min_y.min(t.min_y());
        max_y = max_y.max(t.max_y());
    }
    (min_x, max_x, min_y, max_y)
}

fn bbox_excluding(trees: &[Tree], skip: usize) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (i, t) in trees.iter().enumerate() {
        if i == skip {
            continue;
        }
        min_x = min_x.min(t.min_x());
        max_x = max_x.max(t.max_x());
        min_y = min_y.min(t.min_y());
        max_y = max_y.max(t.max_y());
    }
    (min_x, max_x, min_y, max_y)
}

fn select_edge_tree(
    trees: &[Tree],
    dir: WarpDir,
    band: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    rng: &mut impl Rng,
) -> Option<usize> {
    let mut dists = Vec::with_capacity(trees.len());

    for (i, t) in trees.iter().enumerate() {
        let d = match dir {
            WarpDir::RightToLeft => max_x - t.max_x(),
            WarpDir::LeftToRight => t.min_x() - min_x,
            WarpDir::TopToBottom => max_y - t.max_y(),
            WarpDir::BottomToTop => t.min_y() - min_y,
        };
        dists.push((i, d.max(0.0)));
    }

    let mut candidates = dists
        .iter()
        .copied()
        .filter(|&(_i, d)| d <= band)
        .collect::<Vec<_>>();

    if candidates.is_empty() {
        dists.sort_by(|a, b| a.1.total_cmp(&b.1));
        let m = 8.min(dists.len());
        candidates.extend_from_slice(&dists[..m]);
    }

    if candidates.is_empty() {
        return None;
    }

    // Weight by closeness to the edge.
    let mut weights = Vec::with_capacity(candidates.len());
    let mut sum = 0.0;
    for &(_i, d) in &candidates {
        let t = (1.0 - (d / band)).clamp(0.0, 1.0);
        let w = t * t;
        weights.push(w);
        sum += w;
    }

    if !(sum > 0.0) {
        let idx = rng.random_range(0..candidates.len());
        return Some(candidates[idx].0);
    }

    let mut r = rng.random_range(0.0..sum);
    for ((i, _d), w) in candidates.into_iter().zip(weights.into_iter()) {
        if r <= w {
            return Some(i);
        }
        r -= w;
    }

    // Fallback
    Some(dists[0].0)
}

fn sample_f64(rng: &mut impl Rng, lo: f64, hi: f64) -> Option<f64> {
    if lo.is_nan() || hi.is_nan() {
        return None;
    }
    if lo > hi {
        return None;
    }
    if lo == hi {
        return Some(lo);
    }
    Some(rng.random_range(lo..hi))
}
