from __future__ import annotations
from typing import List, Tuple
import math

Point = Tuple[float, float]
EPS = 1e-12


# ----------------------------
# 基本演算
# ----------------------------


def add(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1])


def sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def neg(a: Point) -> Point:
    return (-a[0], -a[1])


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def norm2(a: Point) -> float:
    return dot(a, a)


# ----------------------------
# 幾何補助
# ----------------------------


def polygon_area2(poly: List[Point]) -> float:
    """符号付き面積の2倍（CCWなら正）"""
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - y1 * x2
    return s


def ensure_ccw(poly: List[Point]) -> List[Point]:
    """反時計回りに統一（面積が負なら反転）"""
    if len(poly) <= 2:
        return poly[:]
    if polygon_area2(poly) < 0:
        return poly[::-1]
    return poly[:]


def rotate_to_lowest_yx(poly: List[Point]) -> List[Point]:
    """最小 (y, x) の頂点が先頭になるよう回転"""
    n = len(poly)
    if n == 0:
        return []
    k = min(range(n), key=lambda i: (poly[i][1], poly[i][0]))
    return poly[k:] + poly[:k]


def remove_collinear(poly: List[Point]) -> List[Point]:
    """
    連続3点が共線の中点を削除（凸性は維持）。
    poly は周回順を想定。
    """
    n = len(poly)
    if n <= 2:
        return poly[:]

    def is_collinear(a: Point, b: Point, c: Point) -> bool:
        return abs(cross(sub(b, a), sub(c, b))) <= EPS

    res = poly[:]
    changed = True
    while changed and len(res) >= 3:
        changed = False
        m = len(res)
        nxt = []
        for i in range(m):
            a = res[(i - 1) % m]
            b = res[i]
            c = res[(i + 1) % m]
            if is_collinear(a, b, c):
                changed = True
                continue
            nxt.append(b)
        res = nxt
    return res


def dist2_point_segment(p: Point, a: Point, b: Point) -> float:
    """点 p と線分 ab の距離^2"""
    ab = sub(b, a)
    ap = sub(p, a)
    d = norm2(ab)
    if d <= EPS:
        return norm2(ap)  # a==b
    t = dot(ap, ab) / d
    if t < 0.0:
        return norm2(sub(p, a))
    if t > 1.0:
        return norm2(sub(p, b))
    proj = (a[0] + t * ab[0], a[1] + t * ab[1])
    return norm2(sub(p, proj))


# ----------------------------
# 原点が凸多角形の内部（境界含む）か
# ----------------------------


def origin_in_convex_polygon(poly: List[Point]) -> bool:
    """
    poly: CCW の凸多角形を想定
    原点が内部または境界上なら True
    """
    n = len(poly)
    if n == 0:
        return False
    if n == 1:
        return norm2(poly[0]) <= EPS
    if n == 2:
        return dist2_point_segment((0.0, 0.0), poly[0], poly[1]) <= EPS

    o = (0.0, 0.0)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        if cross(sub(b, a), sub(o, a)) < -EPS:
            return False
    return True


# ----------------------------
# ミンコフスキー和（凸多角形同士、線形時間）
# ----------------------------


def minkowski_sum_convex(A: List[Point], B: List[Point]) -> List[Point]:
    """
    A, B: CCW の凸多角形（頂点列は周回順）
    戻り値: A ⊕ B の頂点列（CCW）
    """
    if not A or not B:
        return []

    A = remove_collinear(rotate_to_lowest_yx(A))
    B = remove_collinear(rotate_to_lowest_yx(B))
    n, m = len(A), len(B)

    if n == 1 and m == 1:
        return [add(A[0], B[0])]
    if n == 1:
        return [add(A[0], b) for b in B]
    if m == 1:
        return [add(a, B[0]) for a in A]

    eA = [sub(A[(i + 1) % n], A[i]) for i in range(n)]
    eB = [sub(B[(j + 1) % m], B[j]) for j in range(m)]

    cur = add(A[0], B[0])
    res = [cur]

    i = j = 0
    while i < n or j < m:
        if i == n:
            cur = add(cur, eB[j])
            j += 1
        elif j == m:
            cur = add(cur, eA[i])
            i += 1
        else:
            cr = cross(eA[i], eB[j])
            if cr > EPS:
                cur = add(cur, eA[i])
                i += 1
            elif cr < -EPS:
                cur = add(cur, eB[j])
                j += 1
            else:
                cur = add(cur, add(eA[i], eB[j]))
                i += 1
                j += 1
        res.append(cur)

    if len(res) >= 2 and norm2(sub(res[-1], res[0])) <= EPS:
        res.pop()

    return remove_collinear(res)


# ----------------------------
# メイン：凸多角形間距離（ミンコフスキー差→原点距離）
# ----------------------------


def distance_convex_polygons(P: List[Point], Q: List[Point]) -> float:
    if not P or not Q:
        raise ValueError("P, Q は空でない必要があります。")

    P = ensure_ccw(P)
    Q = ensure_ccw(Q)

    minusQ = ensure_ccw([neg(q) for q in Q])
    R = minkowski_sum_convex(P, minusQ)
    if not R:
        return 0.0

    if origin_in_convex_polygon(R):
        return 0.0

    best2 = float("inf")
    o = (0.0, 0.0)
    n = len(R)

    if n == 1:
        best2 = norm2(R[0])
    elif n == 2:
        best2 = dist2_point_segment(o, R[0], R[1])
    else:
        for i in range(n):
            best2 = min(best2, dist2_point_segment(o, R[i], R[(i + 1) % n]))

    return math.sqrt(best2)


# ----------------------------
# 描画（追加部分）
# ----------------------------


def _closed_xy(poly: List[Point]) -> Tuple[List[float], List[float]]:
    """頂点列を閉じた折れ線として描くため、先頭点を末尾に付ける"""
    if not poly:
        return [], []
    xs = [p[0] for p in poly] + [poly[0][0]]
    ys = [p[1] for p in poly] + [poly[0][1]]
    return xs, ys


def plot_polygons_overlay(P: List[Point], Q: List[Point]) -> None:
    """
    1枚の図に P, Q, -Q, R を重ね描きする。
    """
    import matplotlib.pyplot as plt

    P = ensure_ccw(P)
    Q = ensure_ccw(Q)
    minusQ = ensure_ccw([neg(q) for q in Q])
    R = minkowski_sum_convex(P, minusQ)

    fig = plt.figure()
    ax = fig.add_subplot(111)

    # 原点
    ax.plot([0.0], [0.0], marker="o", linestyle="None", label="origin")

    # P
    xs, ys = _closed_xy(P)
    ax.plot(xs, ys, label="P")

    # Q
    xs, ys = _closed_xy(Q)
    ax.plot(xs, ys, linestyle="--", label="Q")

    # -Q
    xs, ys = _closed_xy(minusQ)
    ax.plot(xs, ys, linestyle=":", label="-Q")

    # R = P ⊕ (-Q)
    if R:
        xs, ys = _closed_xy(R)
        ax.plot(xs, ys, linewidth=2.0, label="R = P ⊕ (-Q)")

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.legend()
    ax.set_title("P, Q, -Q, and Minkowski difference R")

    plt.show()


def plot_polygons_separately(P: List[Point], Q: List[Point]) -> None:
    """
    PとQ、-Q、R を個別の図として順に表示する（3枚）。
    """
    import matplotlib.pyplot as plt

    P = ensure_ccw(P)
    Q = ensure_ccw(Q)
    minusQ = ensure_ccw([neg(q) for q in Q])
    R = minkowski_sum_convex(P, minusQ)

    def show_one(title: str, polys: List[Tuple[str, List[Point], str]]) -> None:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot([0.0], [0.0], marker="o", linestyle="None", label="origin")
        for name, poly, ls in polys:
            if not poly:
                continue
            xs, ys = _closed_xy(poly)
            ax.plot(xs, ys, linestyle=ls, label=name)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        ax.legend()
        ax.set_title(title)
        plt.show()

    show_one("Original polygons: P and Q", [("P", P, "-"), ("Q", Q, "--")])
    show_one("Reflected polygon: -Q", [("-Q", minusQ, "-")])
    show_one("Minkowski difference: R = P ⊕ (-Q)", [("R", R, "-")])


# ----------------------------
# 使用例
# ----------------------------

if __name__ == "__main__":
    P = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    Q = [(3, -0.5), (4, -0.5), (4, 0.5), (3, 0.5)]

    print("distance =", distance_convex_polygons(P, Q))

    # どちらか一方を呼んでください
    plot_polygons_overlay(P, Q)
    # plot_polygons_separately(P, Q)
