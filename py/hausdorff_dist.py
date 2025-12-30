import numpy as np


# ---------- 基本：最近傍距離と Hausdorff ----------
def nn_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    A: (NA,2), B: (NB,2)
    return d: (NA,)  d[i]=min_j ||A[i]-B[j]||
    """
    diff = A[:, None, :] - B[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    return np.sqrt(np.min(dist2, axis=1))


def directed_hausdorff(S: np.ndarray, T: np.ndarray) -> float:
    return float(np.max(nn_distances(S, T)))


def symmetric_hausdorff(S: np.ndarray, T: np.ndarray) -> float:
    return max(directed_hausdorff(S, T), directed_hausdorff(T, S))


# ---------- 平行移動不変（重心を引く） ----------
def center_points(P: np.ndarray) -> np.ndarray:
    if len(P) == 0:
        return P.copy()
    c = np.mean(P, axis=0)
    return P - c


# ---------- D4（回転4×反転有無） ----------
def apply_sym(P: np.ndarray, sym: str) -> np.ndarray:
    """
    sym in {"r0","r90","r180","r270","m_r0","m_r90","m_r180","m_r270"}
    回転は原点周り。反転は x->-x（y軸反転）。回転と組み合わせれば「左右反転」全般を包含。
    """
    x = P[:, 0]
    y = P[:, 1]

    if sym in ("r0", "m_r0"):
        rx, ry = x, y
    elif sym in ("r90", "m_r90"):
        rx, ry = -y, x
    elif sym in ("r180", "m_r180"):
        rx, ry = -x, -y
    elif sym in ("r270", "m_r270"):
        rx, ry = y, -x
    else:
        raise ValueError("unknown sym")

    if sym.startswith("m_"):
        rx = -rx

    return np.stack([rx, ry], axis=1)


SYMS = ["r0", "r90", "r180", "r270", "m_r0", "m_r90", "m_r180", "m_r270"]


# ---------- 対称変換を考慮した Hausdorff ----------
def invariant_hausdorff(
    S: np.ndarray,
    T: np.ndarray,
    translation_invariant: bool = True,
) -> tuple[float, str]:
    """
    戻り値: (最小Hausdorff距離, 達成したsym)
    """
    S2 = center_points(S) if translation_invariant else S
    T2 = center_points(T) if translation_invariant else T

    best = float("inf")
    best_sym = "r0"
    for sym in SYMS:
        TT = apply_sym(T2, sym)
        d = symmetric_hausdorff(S2, TT)
        if d < best:
            best = d
            best_sym = sym
    return best, best_sym


# ---------- 使い方例 ----------
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # 例：点集合（top+bottomなど）
    S = rng.uniform(0, 8.2, size=(40, 2))

    # T は S を90度回転 + 平行移動 + 少しノイズ
    R90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    T = (S @ R90.T) + np.array([5.0, -2.0])
    delta = np.zeros_like(S)
    delta[0, 0] = 0.1  # 少しだけズレを加える
    T = T + delta
    T = T + rng.normal(scale=0.01, size=S.shape)

    d_raw = symmetric_hausdorff(S, T)
    d_inv, sym = invariant_hausdorff(S, T, translation_invariant=True)

    print("raw hausdorff:", d_raw)
    print("invariant hausdorff:", d_inv, "best_sym:", sym)
