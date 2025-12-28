use crate::{
    common::{
        geo2d::{ConvexHull, Vec2},
        util::ChangeMinMax as _,
    },
    tree::Tree,
};

/// Y方向にツリーを積み上げていく凸包
///
/// 基本的には底辺の左右の点とツリーの頂点からなる凸包を考えるが、
/// 普通にやると凸包と左右の壁との間にツリーが入らない鋭角の領域が出来てしまうことがある。
/// そこで、どう頑張ってもツリーが入らない領域を凸包に追加してしまう。
/// なお、ここではツリーを無限長の三角形（頂点角のθ=47.2588°）としている
#[derive(Clone)]
pub(super) struct ConvexHullY {
    convex_hull: ConvexHull,
}

impl ConvexHullY {
    /// tan(47.2588°)
    const TAN_THETA: f64 = 1.08213;

    pub fn new(points: Vec<Vec2>) -> Self {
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

    pub fn calc_area(&self) -> f64 {
        self.convex_hull.calc_area()
    }

    pub fn add_trees(&self, trees: &[Tree]) -> Self {
        let mut new_points = self.convex_hull.points().clone();

        for tree in trees.iter() {
            let tree_convex_hull = tree.calc_convex_hull();
            let tree_points = tree.calc_points();

            // x座標が0以上のもののみ追加
            new_points.extend(tree_convex_hull.into_iter().filter(|p| p.x >= 0.0));

            // 線分がx=0を横切る場合、その交点も追加
            for i in 0..tree_points.len() {
                let p1 = tree_points[i];
                let p2 = tree_points[(i + 1) % tree_points.len()];

                if (p1.x < 0.0 && p2.x > 0.0) || (p1.x > 0.0 && p2.x < 0.0) {
                    let t = -p1.x / (p2.x - p1.x);
                    let y = p1.y + t * (p2.y - p1.y);
                    new_points.push(Vec2::new(0.0, y));
                }
            }
        }

        assert!(new_points.iter().all(|p| p.x >= 0.0 && p.y >= 0.0));

        ConvexHullY::new(new_points)
    }

    pub fn points(&self) -> &[Vec2] {
        self.convex_hull.points()
    }
}
