import argparse
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from shapely import affinity
from shapely.geometry import Polygon
from shapely.strtree import STRtree


TREE_POINTS = np.array(
    [
        # Tip
        (0.0, 0.8),
        # Right side - Top Tier
        (0.125, 0.5),
        (0.0625, 0.5),
        # Right side - Middle Tier
        (0.2, 0.25),
        (0.1, 0.25),
        # Right side - Bottom Tier
        (0.35, 0.0),
        # Right Trunk
        (0.075, 0.0),
        (0.075, -0.2),
        # Left Trunk
        (-0.075, -0.2),
        (-0.075, 0.0),
        # Left side - Bottom Tier
        (-0.35, 0.0),
        # Left side - Middle Tier
        (-0.1, 0.25),
        (-0.2, 0.25),
        # Left side - Top Tier
        (-0.0625, 0.5),
        (-0.125, 0.5),
    ],
    dtype=np.float64,
)

def signed_area(points: np.ndarray) -> float:
    s = 0.0
    n = points.shape[0]
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def point_in_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    eps = 1e-15
    c0 = cross2(b - a, p - a)
    c1 = cross2(c - b, p - b)
    c2 = cross2(a - c, p - c)
    return (c0 >= -eps) and (c1 >= -eps) and (c2 >= -eps)


def triangulate_polygon(points: np.ndarray) -> list[tuple[int, int, int]]:
    """
    Ear clipping triangulation.
    Returns triangles as triples of vertex indices (referring to the original `points` order).
    """
    n = points.shape[0]
    idx = list(range(n))

    # Ensure CCW order for convexity tests.
    if signed_area(points) < 0.0:
        idx = idx[::-1]

    out: list[tuple[int, int, int]] = []
    eps = 1e-15

    while len(idx) > 3:
        m = len(idx)
        found = False
        for t in range(m):
            i0 = idx[(t - 1) % m]
            i1 = idx[t]
            i2 = idx[(t + 1) % m]
            a = points[i0]
            b = points[i1]
            c = points[i2]

            # convex ear in CCW polygon: cross((b-a),(c-b)) > 0
            if cross2(b - a, c - b) <= eps:
                continue

            any_inside = False
            for k in idx:
                if k in (i0, i1, i2):
                    continue
                if point_in_triangle(points[k], a, b, c):
                    any_inside = True
                    break
            if any_inside:
                continue

            out.append((i0, i1, i2))
            del idx[t]
            found = True
            break

        if not found:
            # Fallback: fan triangulation.
            root = idx[0]
            for w in range(1, len(idx) - 1):
                out.append((root, idx[w], idx[w + 1]))
            return out

    out.append((idx[0], idx[1], idx[2]))
    return out


TRIANGLES: list[tuple[int, int, int]] = triangulate_polygon(TREE_POINTS)
TRI_IDX = np.array(TRIANGLES, dtype=np.int64)


def _perp(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]], dtype=np.float64)


def _wrap_pi(theta: np.ndarray) -> np.ndarray:
    return (theta + math.pi) % (2.0 * math.pi) - math.pi


def tree_vertices(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      verts: (N, 15, 2) world vertices
      rel:   (N, 15, 2) rotated local vertices (vertex - center)
    """
    c = np.cos(theta)[:, None]
    s = np.sin(theta)[:, None]
    ux = TREE_POINTS[:, 0][None, :]
    uy = TREE_POINTS[:, 1][None, :]
    rx = c * ux - s * uy
    ry = s * ux + c * uy
    rel = np.stack([rx, ry], axis=2)
    verts = rel + np.stack([x, y], axis=1)[:, None, :]
    return verts, rel


def calc_actual_score_from_verts(verts: np.ndarray) -> float:
    min_xy = verts.reshape(-1, 2).min(axis=0)
    max_xy = verts.reshape(-1, 2).max(axis=0)
    dx, dy = max_xy - min_xy
    l = float(max(dx, dy))
    return (l * l) / verts.shape[0]


def logsumexp_and_softmax(v: np.ndarray) -> tuple[float, np.ndarray]:
    m = float(np.max(v))
    exps = np.exp(v - m)
    s = float(np.sum(exps))
    return m + math.log(s), exps / s


def smooth_max_and_weights(vals: np.ndarray, tau: float) -> tuple[float, np.ndarray]:
    lse, w = logsumexp_and_softmax(vals / tau)
    return tau * lse, w


def smooth_min_and_weights(vals: np.ndarray, tau: float) -> tuple[float, np.ndarray]:
    lse, w = logsumexp_and_softmax(-vals / tau)
    return -tau * lse, w


def smooth_max2(a: float, b: float, tau: float) -> tuple[float, float, float]:
    va = a / tau
    vb = b / tau
    m = max(va, vb)
    ea = math.exp(va - m)
    eb = math.exp(vb - m)
    s = ea + eb
    w_a = ea / s
    w_b = eb / s
    return tau * (m + math.log(s)), w_a, w_b


def smooth_score_and_grad(
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    tau: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Smooth approximation of the metric:
      score = L^2 / N, L = max(dx, dy) with smooth max/min via log-sum-exp.
    Returns score and gradients wrt x,y,theta.
    """
    n = x.shape[0]
    verts, rel = tree_vertices(x, y, theta)
    vx = verts[:, :, 0].reshape(-1)
    vy = verts[:, :, 1].reshape(-1)
    owner = np.repeat(np.arange(n, dtype=np.int64), 15)

    max_x, wmax_x = smooth_max_and_weights(vx, tau)
    min_x, wmin_x = smooth_min_and_weights(vx, tau)
    max_y, wmax_y = smooth_max_and_weights(vy, tau)
    min_y, wmin_y = smooth_min_and_weights(vy, tau)

    dx = max_x - min_x
    dy = max_y - min_y
    l, wdx, wdy = smooth_max2(dx, dy, tau)

    score = (l * l) / n
    dscore_dl = 2.0 * l / n

    dscore_dvx = dscore_dl * (wdx * (wmax_x - wmin_x))
    dscore_dvy = dscore_dl * (wdy * (wmax_y - wmin_y))

    gx = np.zeros(n, dtype=np.float64)
    gy = np.zeros(n, dtype=np.float64)
    gtheta = np.zeros(n, dtype=np.float64)

    np.add.at(gx, owner, dscore_dvx)
    np.add.at(gy, owner, dscore_dvy)

    rel_x = rel[:, :, 0].reshape(-1)
    rel_y = rel[:, :, 1].reshape(-1)
    dvx_dtheta = -rel_y
    dvy_dtheta = rel_x
    torque = dscore_dvx * dvx_dtheta + dscore_dvy * dvy_dtheta
    np.add.at(gtheta, owner, torque)

    return score, gx, gy, gtheta


def aabb_distance_lower_bound(a: np.ndarray, b: np.ndarray) -> float:
    """
    a,b: (4,) arrays [minx, maxx, miny, maxy]
    """
    dx = 0.0
    if a[1] < b[0]:
        dx = b[0] - a[1]
    elif b[1] < a[0]:
        dx = a[0] - b[1]
    dy = 0.0
    if a[3] < b[2]:
        dy = b[2] - a[3]
    elif b[3] < a[2]:
        dy = a[2] - b[3]
    return math.hypot(dx, dy)


def closest_points_on_segments(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray, float]:
    """
    Returns (s, t, p, q, dist2) where
      p = a0 + s*(a1-a0), q = b0 + t*(b1-b0), s,t in [0,1]
    """
    eps = 1e-15
    u = a1 - a0
    v = b1 - b0
    w0 = a0 - b0

    a = float(u @ u)
    b = float(u @ v)
    c = float(v @ v)
    d = float(u @ w0)
    e = float(v @ w0)
    denom = a * c - b * b

    if denom > eps:
        s = (b * e - c * d) / denom
        s = float(min(1.0, max(0.0, s)))
    else:
        s = 0.0

    if c > eps:
        t = (b * s + e) / c
        t = float(min(1.0, max(0.0, t)))
    else:
        t = 0.0

    if a > eps:
        s = (b * t - d) / a
        s = float(min(1.0, max(0.0, s)))
    else:
        s = 0.0

    p = a0 + u * s
    q = b0 + v * t
    dist2 = float(np.sum((p - q) ** 2))
    return s, t, p, q, dist2


@dataclass(frozen=True)
class Contact:
    i: int
    j: int
    ei: int
    ti: float
    ej: int
    tj: float
    n: np.ndarray  # (2,)
    gstar: float


def detect_contacts(
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    detect_eps: float,
    clearance: float,
) -> list[Contact]:
    verts, _rel = tree_vertices(x, y, theta)
    aabbs = np.empty((x.shape[0], 4), dtype=np.float64)
    aabbs[:, 0] = verts[:, :, 0].min(axis=1)
    aabbs[:, 1] = verts[:, :, 0].max(axis=1)
    aabbs[:, 2] = verts[:, :, 1].min(axis=1)
    aabbs[:, 3] = verts[:, :, 1].max(axis=1)

    contacts: list[Contact] = []
    n_trees = x.shape[0]

    for i in range(n_trees):
        for j in range(i + 1, n_trees):
            if aabb_distance_lower_bound(aabbs[i], aabbs[j]) > detect_eps:
                continue

            best = float("inf")
            best_w = None
            vi = verts[i]
            vj = verts[j]
            for ei in range(15):
                a0 = vi[ei]
                a1 = vi[(ei + 1) % 15]
                for ej in range(15):
                    b0 = vj[ej]
                    b1 = vj[(ej + 1) % 15]
                    si, tj, p, q, d2 = closest_points_on_segments(a0, a1, b0, b1)
                    if d2 < best:
                        best = d2
                        best_w = (ei, si, ej, tj, p, q)

            if best_w is None:
                continue

            dist = math.sqrt(best)
            if dist > detect_eps:
                continue

            ei, ti, ej, tj, p0, q0 = best_w
            if dist > 1e-12:
                n = (q0 - p0) / dist
            else:
                evec = vi[(ei + 1) % 15] - vi[ei]
                elen = float(np.linalg.norm(evec))
                if elen > 1e-15:
                    n = _perp(evec) / elen
                else:
                    d = np.array([x[j] - x[i], y[j] - y[i]], dtype=np.float64)
                    dlen = float(np.linalg.norm(d))
                    n = d / dlen if dlen > 1e-15 else np.array([1.0, 0.0], dtype=np.float64)

            # Orient so that n·(q0-p0) >= 0 (feasible at the initial solution).
            if float(n @ (q0 - p0)) < 0.0:
                n = -n

            gstar = max(float(n @ (q0 - p0)), clearance)
            contacts.append(Contact(i=i, j=j, ei=ei, ti=float(ti), ej=ej, tj=float(tj), n=n, gstar=gstar))

    return contacts


@dataclass(frozen=True)
class Separation:
    a: int
    b: int
    ta: int
    tb: int
    u: np.ndarray  # (2,) unit axis, separation is (min_b - max_a) along u


def detect_separations(
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    sep_eps: float,
) -> list[Separation]:
    """
    Non-overlap constraints for *non-convex* trees via triangulation (active-set assumption).

    Two disjoint non-convex sets may be not linearly separable, so we cannot rely on a single
    separating halfspace for the whole polygons. Instead we:
      - triangulate each tree polygon once (fixed base triangulation),
      - for near tree pairs, select a few nearest triangle pairs,
      - for each selected triangle pair, choose a separating axis among the 6 triangle edge normals,
      - fix the active support vertices at the initial solution and enforce a linearized gap:

          smooth_min(u·Vb) - smooth_max(u·Va) >= 0

    This keeps the selected triangle pairs disjoint as long as the same support vertices remain
    active (local polish assumption).
    """
    verts, _rel = tree_vertices(x, y, theta)
    aabbs = np.empty((x.shape[0], 4), dtype=np.float64)
    aabbs[:, 0] = verts[:, :, 0].min(axis=1)
    aabbs[:, 1] = verts[:, :, 0].max(axis=1)
    aabbs[:, 2] = verts[:, :, 1].min(axis=1)
    aabbs[:, 3] = verts[:, :, 1].max(axis=1)

    out: list[Separation] = []
    n_trees = x.shape[0]

    tri_idx = np.array(TRIANGLES, dtype=np.int64)  # (T,3)
    tcount = tri_idx.shape[0]

    tri_min = np.empty((n_trees, tcount, 2), dtype=np.float64)
    tri_max = np.empty((n_trees, tcount, 2), dtype=np.float64)
    for t in range(tcount):
        vv = verts[:, tri_idx[t], :]  # (N,3,2)
        tri_min[:, t, :] = vv.min(axis=1)
        tri_max[:, t, :] = vv.max(axis=1)

    def tri_aabb_dist(i: int, ti: int, j: int, tj: int) -> float:
        a0 = tri_min[i, ti]
        a1 = tri_max[i, ti]
        b0 = tri_min[j, tj]
        b1 = tri_max[j, tj]
        dx = 0.0
        if a1[0] < b0[0]:
            dx = b0[0] - a1[0]
        elif b1[0] < a0[0]:
            dx = a0[0] - b1[0]
        dy = 0.0
        if a1[1] < b0[1]:
            dy = b0[1] - a1[1]
        elif b1[1] < a0[1]:
            dy = a0[1] - b1[1]
        return math.hypot(dx, dy)

    def best_tri_sep_axis(a_tri: np.ndarray, b_tri: np.ndarray) -> tuple[np.ndarray, str] | None:
        """
        Returns (u, orient) where:
          - orient is "i->j" meaning max(a_tri) <= min(b_tri) along u
            or "j->i" meaning max(b_tri) <= min(a_tri) along u.
        """
        best_gap = -1e30
        best = None
        axes: list[np.ndarray] = []
        for pts in (a_tri, b_tri):
            for e in range(3):
                d = pts[(e + 1) % 3] - pts[e]
                dn = float(np.linalg.norm(d))
                if dn > 1e-15:
                    axes.append(_perp(d) / dn)

        for u in axes:
            pa = a_tri @ u
            pb = b_tri @ u
            amax = int(np.argmax(pa))
            amin = int(np.argmin(pa))
            bmax = int(np.argmax(pb))
            bmin = int(np.argmin(pb))

            gap_ab = float(pb[bmin] - pa[amax])
            if gap_ab >= -1e-15 and gap_ab > best_gap:
                best_gap = gap_ab
                best = (u, "i->j")

            gap_ba = float(pa[amin] - pb[bmax])
            if gap_ba >= -1e-15 and gap_ba > best_gap:
                best_gap = gap_ba
                best = (u, "j->i")

        return best

    TRI_MIN_PER_TREE_PAIR = 8
    TRI_MAX_PER_TREE_PAIR = 64
    TRI_KEEP_EPS = 1e-2

    for i in range(n_trees):
        for j in range(i + 1, n_trees):
            if aabb_distance_lower_bound(aabbs[i], aabbs[j]) > sep_eps:
                continue

            vi = verts[i]
            vj = verts[j]
            cand: list[tuple[float, int, int]] = []
            for ta in range(tcount):
                for tb in range(tcount):
                    cand.append((tri_aabb_dist(i, ta, j, tb), ta, tb))
            cand.sort(key=lambda x: x[0])

            used = 0
            for d, ta, tb in cand:
                if used >= TRI_MAX_PER_TREE_PAIR:
                    break
                if used >= TRI_MIN_PER_TREE_PAIR and d > TRI_KEEP_EPS:
                    break
                a_tri = vi[tri_idx[ta]]
                b_tri = vj[tri_idx[tb]]
                best = best_tri_sep_axis(a_tri, b_tri)
                if best is None:
                    continue
                u, orient = best
                if orient == "i->j":
                    out.append(
                        Separation(
                            a=i,
                            b=j,
                            ta=ta,
                            tb=tb,
                            u=np.array(u, dtype=np.float64),
                        )
                    )
                else:
                    out.append(
                        Separation(
                            a=j,
                            b=i,
                            ta=tb,
                            tb=ta,
                            u=np.array(u, dtype=np.float64),
                        )
                    )
                used += 1

    return out


def separation_ineq_and_jac(
    z: np.ndarray,
    n_trees: int,
    theta0: np.ndarray,
    contacts_len: int,
    seps: list[Separation],
    clearance: float,
    tau_sep: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inequality constraints: g(z) >= 0, where
      g = smooth_min(u·Vb) - smooth_max(u·Va) - clearance
    Returns g and its dense Jacobian (M, 3N+K).
    """
    m = len(seps)
    x = z[0:n_trees]
    y = z[n_trees : 2 * n_trees]
    dtheta = z[2 * n_trees : 3 * n_trees]
    theta = _wrap_pi(theta0 + dtheta)

    verts, rel = tree_vertices(x, y, theta)
    dv_dtheta = np.stack([-rel[:, :, 1], rel[:, :, 0]], axis=2)  # (N,15,2)
    tri_idx = np.array(TRIANGLES, dtype=np.int64)  # (T,3)

    g = np.empty(m, dtype=np.float64)
    J = np.zeros((m, 3 * n_trees + contacts_len), dtype=np.float64)

    for idx, c in enumerate(seps):
        a = c.a
        b = c.b
        ta = c.ta
        tb = c.tb
        u = c.u

        a_vid = tri_idx[ta]  # (3,)
        b_vid = tri_idx[tb]  # (3,)
        a_tri = verts[a, a_vid]  # (3,2)
        b_tri = verts[b, b_vid]  # (3,2)

        pa = a_tri @ u  # (3,)
        pb = b_tri @ u  # (3,)
        max_a, w_max_a = smooth_max_and_weights(pa, tau_sep)
        min_b, w_min_b = smooth_min_and_weights(pb, tau_sep)
        g[idx] = float(min_b - max_a - clearance)

        # translation derivatives (weights sum to 1)
        J[idx, a] = -u[0]
        J[idx, n_trees + a] = -u[1]
        J[idx, b] = u[0]
        J[idx, n_trees + b] = u[1]

        # rotation derivatives: weighted sum of u·dv/dθ over triangle vertices
        da = dv_dtheta[a, a_vid]  # (3,2)
        db = dv_dtheta[b, b_vid]  # (3,2)
        dmax = float(np.dot(w_max_a, da @ u))
        dmin = float(np.dot(w_min_b, db @ u))
        J[idx, 2 * n_trees + a] = -dmax
        J[idx, 2 * n_trees + b] = dmin

    return g, J


def contact_residuals_and_jac(
    z: np.ndarray,
    n_trees: int,
    x0: np.ndarray,
    y0: np.ndarray,
    theta0: np.ndarray,
    contacts: list[Contact],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      h: (K,)
      J: (K, 3N+K) dense
    """
    k = len(contacts)
    x = z[0:n_trees]
    y = z[n_trees : 2 * n_trees]
    dtheta = z[2 * n_trees : 3 * n_trees]
    s = z[3 * n_trees : 3 * n_trees + k]
    theta = _wrap_pi(theta0 + dtheta)

    verts, rel = tree_vertices(x, y, theta)
    dv_dtheta = np.stack([-rel[:, :, 1], rel[:, :, 0]], axis=2)  # (N,15,2)

    h = np.empty(k, dtype=np.float64)
    J = np.zeros((k, 3 * n_trees + k), dtype=np.float64)

    for idx, c in enumerate(contacts):
        i = c.i
        j = c.j
        ei0 = c.ei
        ei1 = (ei0 + 1) % 15
        ej0 = c.ej
        ej1 = (ej0 + 1) % 15
        ti = c.ti
        tj = c.tj

        pi = (1.0 - ti) * verts[i, ei0] + ti * verts[i, ei1]
        qj = (1.0 - tj) * verts[j, ej0] + tj * verts[j, ej1]

        dpi_dtheta = (1.0 - ti) * dv_dtheta[i, ei0] + ti * dv_dtheta[i, ei1]
        dqj_dtheta = (1.0 - tj) * dv_dtheta[j, ej0] + tj * dv_dtheta[j, ej1]

        n = c.n
        h[idx] = float(n @ (qj - pi) - c.gstar - s[idx])

        # x,y parts
        J[idx, i] = -n[0]
        J[idx, n_trees + i] = -n[1]
        J[idx, j] = n[0]
        J[idx, n_trees + j] = n[1]

        # theta parts
        J[idx, 2 * n_trees + i] = -float(n @ dpi_dtheta)
        J[idx, 2 * n_trees + j] = float(n @ dqj_dtheta)

        # slack
        J[idx, 3 * n_trees + idx] = -1.0

    return h, J


def make_tree_polygons(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> list[Polygon]:
    polys = []
    base = Polygon(TREE_POINTS.tolist())
    for xi, yi, ti in zip(x, y, theta):
        rotated = affinity.rotate(base, float(math.degrees(ti)), origin=(0.0, 0.0))
        moved = affinity.translate(rotated, xoff=float(xi), yoff=float(yi))
        polys.append(moved)
    return polys


def is_valid_group(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> bool:
    polys = make_tree_polygons(x, y, theta)
    rtree = STRtree(polys)
    for i, poly in enumerate(polys):
        for j in rtree.query(poly):
            if j == i:
                continue
            if poly.intersects(polys[j]) and not poly.touches(polys[j]):
                return False
    return True


def overlapping_pairs(polys: list[Polygon]) -> list[tuple[int, int]]:
    rtree = STRtree(polys)
    pairs: list[tuple[int, int]] = []
    for i, poly in enumerate(polys):
        for j in rtree.query(poly):
            j = int(j)
            if j <= i:
                continue
            other = polys[j]
            if poly.intersects(other) and not poly.touches(other):
                pairs.append((i, j))
    return pairs


def triangle_required_separation_mtv(a: np.ndarray, b: np.ndarray, clearance: float) -> np.ndarray | None:
    """
    Returns the minimum translation vector to apply to triangle B to achieve separation with
    `clearance` (>=0). If already separated enough, returns None.
    """
    axis_eps = 1e-15
    axes: list[np.ndarray] = []
    for tri in (a, b):
        for e in range(3):
            d = tri[(e + 1) % 3] - tri[e]
            dn = float(np.linalg.norm(d))
            if dn <= axis_eps:
                continue
            axes.append(_perp(d) / dn)

    min_required = float("inf")
    best_axis = None

    for axis in axes:
        pa = a @ axis
        pb = b @ axis
        amin, amax = float(np.min(pa)), float(np.max(pa))
        bmin, bmax = float(np.min(pb)), float(np.max(pb))
        overlap = min(amax, bmax) - max(amin, bmin)

        if overlap <= -clearance:
            return None

        required = overlap + clearance
        if required < min_required:
            min_required = required
            best_axis = axis

    if best_axis is None or not math.isfinite(min_required):
        return None

    ca = np.mean(a, axis=0)
    cb = np.mean(b, axis=0)
    if float(best_axis @ (cb - ca)) < 0.0:
        best_axis = -best_axis
    return best_axis * min_required


def trees_required_separation_mtv(va: np.ndarray, vb: np.ndarray, clearance: float) -> np.ndarray | None:
    """
    va,vb: (15,2) tree polygon vertices in world coordinates.
    Returns an MTV to apply to tree B to resolve overlaps (using triangle decomposition).
    """
    best = None
    best_len = 0.0
    for ia in range(TRI_IDX.shape[0]):
        a = va[TRI_IDX[ia]]
        for ib in range(TRI_IDX.shape[0]):
            b = vb[TRI_IDX[ib]]
            mtv = triangle_required_separation_mtv(a, b, clearance)
            if mtv is None:
                continue
            l = float(np.linalg.norm(mtv))
            if l > best_len:
                best_len = l
                best = mtv
    return best


def repair_feasible(
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    contacts: list[Contact],
    clearance: float,
    iters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lightweight Gauss-Seidel style feasibility repair:
      - resolve overlaps via triangle MTV,
      - re-enforce contact equalities along fixed normals (with small relaxation).
    """
    n = x.shape[0]
    x = x.copy()
    y = y.copy()
    relax_col = 0.8
    relax_con = 0.5

    for _ in range(iters):
        polys = make_tree_polygons(x, y, theta)
        pairs = overlapping_pairs(polys)
        if not pairs:
            break

        verts, _rel = tree_vertices(x, y, theta)
        moved = False
        for i, j in pairs:
            mtv = trees_required_separation_mtv(verts[i], verts[j], clearance)
            if mtv is None:
                continue
            moved = True
            dp = 0.5 * relax_col * mtv
            x[i] -= dp[0]
            y[i] -= dp[1]
            x[j] += dp[0]
            y[j] += dp[1]

        # Optional: keep contact equalities roughly (can be harmful; leave off by default)
        if contacts:
            verts, _rel = tree_vertices(x, y, theta)
            for c in contacts:
                i = c.i
                j = c.j
                ei0 = c.ei
                ei1 = (ei0 + 1) % 15
                ej0 = c.ej
                ej1 = (ej0 + 1) % 15
                pi = (1.0 - c.ti) * verts[i, ei0] + c.ti * verts[i, ei1]
                qj = (1.0 - c.tj) * verts[j, ej0] + c.tj * verts[j, ej1]
                gap = float(c.n @ (qj - pi) - c.gstar)
                if abs(gap) < 1e-12:
                    continue
                corr = -relax_con * gap * c.n
                x[i] -= 0.5 * corr[0]
                y[i] -= 0.5 * corr[1]
                x[j] += 0.5 * corr[0]
                y[j] += 0.5 * corr[1]

        if not moved:
            break

    return x, y


def polish_group_slsqp(
    x0: np.ndarray,
    y0: np.ndarray,
    theta0: np.ndarray,
    detect_eps: float,
    clearance: float,
    slack_eps: float,
    tau: float,
    rho: float,
    delta_xy: float,
    delta_theta: float,
    sep_eps: float,
    sep_clearance: float,
    sep_tau: float,
    maxiter: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    n = x0.shape[0]
    contacts = detect_contacts(x0, y0, theta0, detect_eps=detect_eps, clearance=clearance)
    k = len(contacts)
    seps = [] if sep_eps <= 0.0 else detect_separations(x0, y0, theta0, sep_eps=sep_eps)
    m = len(seps)

    z0 = np.concatenate([x0, y0, np.zeros(n, dtype=np.float64), np.zeros(k, dtype=np.float64)])

    bounds = []
    for xi in x0:
        bounds.append((float(xi - delta_xy), float(xi + delta_xy)))
    for yi in y0:
        bounds.append((float(yi - delta_xy), float(yi + delta_xy)))
    for _ in range(n):
        bounds.append((float(-delta_theta), float(delta_theta)))
    for _ in range(k):
        bounds.append((float(-slack_eps), float(slack_eps)))

    def fun(z: np.ndarray) -> float:
        x = z[0:n]
        y = z[n : 2 * n]
        dtheta = z[2 * n : 3 * n]
        s = z[3 * n : 3 * n + k]
        theta = _wrap_pi(theta0 + dtheta)
        score, _gx, _gy, _gtheta = smooth_score_and_grad(x, y, theta, tau=tau)
        return float(score + rho * float(np.sum(s * s)))

    def fun_jac(z: np.ndarray) -> np.ndarray:
        x = z[0:n]
        y = z[n : 2 * n]
        dtheta = z[2 * n : 3 * n]
        s = z[3 * n : 3 * n + k]
        theta = _wrap_pi(theta0 + dtheta)
        _score, gx, gy, gtheta = smooth_score_and_grad(x, y, theta, tau=tau)
        g = np.zeros_like(z)
        g[0:n] = gx
        g[n : 2 * n] = gy
        g[2 * n : 3 * n] = gtheta
        if k:
            g[3 * n : 3 * n + k] = 2.0 * rho * s
        return g

    if k == 0:
        cons = []
        if m:
            def sep_fun(z: np.ndarray) -> np.ndarray:
                g, _J = separation_ineq_and_jac(
                    z, n, theta0, 0, seps, clearance=sep_clearance, tau_sep=sep_tau
                )
                return g

            def sep_jac(z: np.ndarray) -> np.ndarray:
                _g, J = separation_ineq_and_jac(
                    z, n, theta0, 0, seps, clearance=sep_clearance, tau_sep=sep_tau
                )
                return J

            cons.append({"type": "ineq", "fun": sep_fun, "jac": sep_jac})

        res = minimize(
            fun,
            z0,
            jac=fun_jac,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": maxiter, "ftol": 1e-12},
        )
        z = res.x
        x = z[0:n]
        y = z[n : 2 * n]
        theta = _wrap_pi(theta0 + z[2 * n : 3 * n])
        return x, y, theta, bool(res.success)

    def con_fun(z: np.ndarray) -> np.ndarray:
        h, _J = contact_residuals_and_jac(z, n, x0, y0, theta0, contacts)
        return h

    def con_jac(z: np.ndarray) -> np.ndarray:
        _h, J = contact_residuals_and_jac(z, n, x0, y0, theta0, contacts)
        return J

    cons = [{"type": "eq", "fun": con_fun, "jac": con_jac}]

    if m:
        def sep_fun(z: np.ndarray) -> np.ndarray:
            g, _J = separation_ineq_and_jac(
                z, n, theta0, k, seps, clearance=sep_clearance, tau_sep=sep_tau
            )
            return g

        def sep_jac(z: np.ndarray) -> np.ndarray:
            _g, J = separation_ineq_and_jac(
                z, n, theta0, k, seps, clearance=sep_clearance, tau_sep=sep_tau
            )
            return J

        cons.append({"type": "ineq", "fun": sep_fun, "jac": sep_jac})

    res = minimize(
        fun,
        z0,
        jac=fun_jac,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": maxiter, "ftol": 1e-12},
    )

    z = res.x
    x = z[0:n]
    y = z[n : 2 * n]
    theta = _wrap_pi(theta0 + z[2 * n : 3 * n])
    return x, y, theta, bool(res.success)


def polish_submission(
    input_path: str,
    output_path: str,
    n_from: int,
    n_to: int,
    detect_eps: float,
    clearance: float,
    slack_eps: float,
    tau: float,
    rho: float,
    delta_xy: float,
    delta_theta: float,
    sep_eps: float,
    sep_clearance: float,
    sep_tau: float,
    repair_iters: int,
    maxiter: int,
    max_retries: int,
) -> None:
    df = pd.read_csv(input_path)

    def strip_s(col: pd.Series) -> np.ndarray:
        return col.astype(str).str[1:].astype(float).to_numpy()

    x_all = strip_s(df["x"])
    y_all = strip_s(df["y"])
    deg_all = strip_s(df["deg"])
    theta_all = np.deg2rad(deg_all)

    # group boundaries: group N has rows [offset, offset+N)
    offsets = np.cumsum([0] + list(range(1, 201)))

    total_before = 0.0
    total_after = 0.0

    for n in range(1, 201):
        off = int(offsets[n - 1])
        x0 = x_all[off : off + n].copy()
        y0 = y_all[off : off + n].copy()
        th0 = theta_all[off : off + n].copy()

        verts0, _ = tree_vertices(x0, y0, th0)
        before = calc_actual_score_from_verts(verts0)
        after = before
        x_best, y_best, th_best = x0, y0, th0

        if n_from <= n <= n_to:
            t_start = time.time()
            print(f"N={n:3d} start...", flush=True)
            ok = False
            dx = delta_xy
            dth = delta_theta
            for _ in range(max_retries):
                x1, y1, th1, _success = polish_group_slsqp(
                    x0=x0,
                    y0=y0,
                    theta0=th0,
                    detect_eps=detect_eps,
                    clearance=clearance,
                    slack_eps=slack_eps,
                    tau=tau,
                    rho=rho,
                    delta_xy=dx,
                    delta_theta=dth,
                    sep_eps=sep_eps,
                    sep_clearance=sep_clearance,
                    sep_tau=sep_tau,
                    maxiter=maxiter,
                )

                if not is_valid_group(x1, y1, th1):
                    x1r, y1r = repair_feasible(
                        x1, y1, th1, contacts=[], clearance=clearance, iters=repair_iters
                    )
                    x1, y1 = x1r, y1r
                    if not is_valid_group(x1, y1, th1):
                        dx *= 0.5
                        dth *= 0.5
                        continue

                verts1, _ = tree_vertices(x1, y1, th1)
                cand = calc_actual_score_from_verts(verts1)
                if cand + 1e-15 < after:
                    after = cand
                    x_best, y_best, th_best = x1, y1, th1
                    ok = True
                    break
                else:
                    # no improvement: don't expand; just stop for polish.
                    ok = True
                    break

            if not ok:
                x_best, y_best, th_best = x0, y0, th0
                after = before

            elapsed = time.time() - t_start
            print(
                f"N={n:3d}  {before:.9f} -> {after:.9f}  (Δ={after-before:+.9f})  [{elapsed:.2f}s]",
                flush=True,
            )

        total_before += before
        total_after += after

        x_all[off : off + n] = x_best
        y_all[off : off + n] = y_best
        theta_all[off : off + n] = th_best

    print(f"[sum] {total_before:.9f} -> {total_after:.9f}  (Δ={total_after-total_before:+.9f})")

    out = df.copy()
    def fmt(v: float) -> str:
        return f"s{float(v):.17g}"

    out["x"] = [fmt(v) for v in x_all]
    out["y"] = [fmt(v) for v in y_all]
    out["deg"] = [fmt(v) for v in np.rad2deg(theta_all)]
    out.to_csv(output_path, index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-i", "--input", default="data/submission.csv")
    p.add_argument("-o", "--output", default="data/submission_slsqp.csv")
    p.add_argument("--from", dest="n_from", type=int, default=20)
    p.add_argument("--to", dest="n_to", type=int, default=50)
    p.add_argument("--detect-eps", type=float, default=1e-6)
    p.add_argument("--clearance", type=float, default=1e-8)
    p.add_argument("--slack-eps", type=float, default=1e-6)
    p.add_argument("--tau", type=float, default=2e-2)
    p.add_argument("--rho", type=float, default=1e10)
    p.add_argument("--delta-xy", type=float, default=5e-6)
    p.add_argument("--delta-theta", type=float, default=5e-6)
    p.add_argument("--sep-eps", type=float, default=0.0)
    p.add_argument("--sep-clearance", type=float, default=0.0)
    p.add_argument("--sep-tau", type=float, default=1e-3)
    p.add_argument("--repair-iters", type=int, default=120)
    p.add_argument("--maxiter", type=int, default=80)
    p.add_argument("--retries", type=int, default=5)
    args = p.parse_args()

    polish_submission(
        input_path=args.input,
        output_path=args.output,
        n_from=args.n_from,
        n_to=args.n_to,
        detect_eps=args.detect_eps,
        clearance=args.clearance,
        slack_eps=args.slack_eps,
        tau=args.tau,
        rho=args.rho,
        delta_xy=args.delta_xy,
        delta_theta=args.delta_theta,
        sep_eps=args.sep_eps,
        sep_clearance=args.sep_clearance,
        sep_tau=args.sep_tau,
        repair_iters=args.repair_iters,
        maxiter=args.maxiter,
        max_retries=args.retries,
    )


if __name__ == "__main__":
    main()
