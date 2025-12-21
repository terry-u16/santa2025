mod placement;

use crate::{
    common::{
        geo2d::{ConvexHull, Vec2},
        util::ChangeMinMax,
    },
    tree::Tree,
};
use itertools::Itertools;
use ordered_float::OrderedFloat;
use rand::{SeedableRng as _, seq::IndexedRandom};
use rand_pcg::Pcg64Dxsm;
use rayon::iter::{IntoParallelIterator as _, ParallelIterator as _};

pub fn generate_init_by_beam(n: usize) -> anyhow::Result<()> {
    const BEAM_NEIGH_COUNT: usize = 20;
    const BEAM_WIDTH: usize = 1000;
    let mut rng = Pcg64Dxsm::from_os_rng();

    let side_length_x = 2.0;
    let side_length_y = 7.0;

    let mut beam = vec![BeamNode::new(vec![], side_length_x, &mut rng)];
    let mut best_trees = vec![];

    while beam.len() > 0 {
        println!(
            "Placeing {}-th tree, beam size = {}",
            best_trees.len() + 1,
            beam.len()
        );

        let mut next_beam = beam
            .iter()
            .flat_map(|node| (0..BEAM_NEIGH_COUNT).map(move |_| node))
            .collect_vec()
            .into_par_iter()
            .map(|node| {
                let mut rng = Pcg64Dxsm::from_os_rng();

                let new_tree = placement::place_tree(
                    &node.placed_trees,
                    side_length_x,
                    side_length_y,
                    &mut rng,
                );

                new_tree.ok().map(|new_tree| {
                    let mut new_trees = node.placed_trees.clone();
                    new_trees.push(new_tree);
                    BeamNode::new(new_trees, side_length_x, &mut rng)
                })
            })
            .flatten()
            .collect::<Vec<_>>();

        best_trees = match next_beam.choose(&mut rng) {
            Some(node) => node.placed_trees.clone(),
            None => {
                println!("No more tree can be placed, stopping.");
                break;
            }
        };

        next_beam.sort_unstable_by_key(|node| OrderedFloat(node.score));
        next_beam.truncate(BEAM_WIDTH);

        beam = next_beam;
    }

    println!("Placed {} trees.", best_trees.len());

    crate::io::vis(&best_trees).unwrap();

    todo!();
}

#[derive(Clone)]
struct BeamNode {
    placed_trees: Vec<Tree>,
    score: f64,
}

impl BeamNode {
    fn new(placed_trees: Vec<Tree>, lx: f64, rng: &mut impl rand::Rng) -> Self {
        let mut convex_hull_points = vec![Vec2::ZERO, Vec2::new(lx, 0.0)];
        for tree in placed_trees.iter() {
            convex_hull_points.extend_from_slice(&tree.calc_convex_hull());
        }

        let convex_hull = ConvexHullY::new(convex_hull_points);
        let area = convex_hull.calc_area();

        const TREE_AREA: f64 = 0.245625;
        let score = area + rng.random_range(0.0..TREE_AREA);

        Self {
            placed_trees,
            score,
        }
    }
}

/// Y方向にツリーを積み上げていく凸包
///
/// 基本的には底辺の左右の点とツリーの頂点からなる凸包を考えるが、
/// 普通にやると凸包と左右の壁との間にツリーが入らない鋭角の領域が出来てしまうことがある。
/// そこで、どう頑張ってもツリーが入らない領域を凸包に追加してしまう。
/// なお、ここではツリーを無限長の三角形（頂点角のθ=47.2588°）としている
#[derive(Clone)]
struct ConvexHullY {
    convex_hull: ConvexHull,
}

impl ConvexHullY {
    /// tan(47.2588°)
    const TAN_THETA: f64 = 1.08213;

    fn new(points: Vec<Vec2>) -> Self {
        for point in points.iter() {
            assert!(point.x >= 0.0);
            assert!(point.y >= 0.0);
        }

        let convex_hull = ConvexHull::new(points);

        if convex_hull.points().len() < 3 {
            return Self { convex_hull };
        }

        // 底辺
        let p_l = convex_hull.points()[0];
        let p_r = convex_hull.points()[1];
        assert_eq!(p_l.y, 0.0);
        assert_eq!(p_r.y, 0.0);

        let mut points = convex_hull.points().clone();

        // ツリーの先端が入らない場合、入るギリギリの点を凸包に追加する
        let mut y_l = 0.0;

        for &q in convex_hull.points()[2..].iter() {
            let pq_l = q - p_l;
            assert!(pq_l.x >= 0.0);
            assert!(pq_l.y >= 0.0);
            let y = pq_l.y - pq_l.x * Self::TAN_THETA;
            y_l.change_max(y);
        }

        if y_l > 0.0 {
            points.push(p_l + Vec2::new(0.0, y_l));
        }

        let mut y_r = 0.0;

        for &q in convex_hull.points()[2..].iter() {
            // 符号に注意
            let pq_r = q - p_r;
            assert!(pq_r.x <= 0.0);
            assert!(pq_r.y >= 0.0);
            let y = pq_r.y - -pq_r.x * Self::TAN_THETA;
            y_r.change_max(y);
        }

        if y_r > 0.0 {
            points.push(p_r + Vec2::new(0.0, y_r));
        }

        let convex_hull = ConvexHull::new(points);
        Self { convex_hull }
    }

    fn calc_area(&self) -> f64 {
        self.convex_hull.calc_area()
    }

    pub fn add_points(&self, points: &[Vec2]) -> Self {
        let mut new_points = self.convex_hull.points().clone();
        new_points.extend_from_slice(points);
        ConvexHullY::new(new_points)
    }
}
