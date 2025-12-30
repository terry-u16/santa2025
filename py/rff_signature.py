import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# RFF (Random Fourier Features)
# ----------------------------
def sample_ws(seed: int, lengthscales, freqs_per_scale: int) -> np.ndarray:
    """
    RBFカーネル由来のRFF: w ~ N(0, ell^{-2} I)
    生成した w は固定して使い回す。
    """
    rg = np.random.default_rng(seed)
    ws = []
    for ell in lengthscales:
        inv = 1.0 / float(ell)
        ws.append(rg.normal(loc=0.0, scale=inv, size=(freqs_per_scale, 2)))
    return np.vstack(ws)  # (M,2)


def rff_signature(
    points: np.ndarray,
    ws: np.ndarray,
    scale_mode: str = "mean",
    l2_normalize: bool = False,
) -> np.ndarray:
    """
    points: (N,2)
    ws:     (M,2)
    署名: v = scale * [ sum cos(w·p), sum sin(w·p) ]_{k=1..M}

    scale_mode:
      - "mean"  : scale = 1/N
      - "sqrt"  : scale = 1/sqrt(N)
      - "sum"   : scale = 1（参考）
    l2_normalize:
      True なら最後に v /= ||v||
    """
    n = max(len(points), 1)
    dots = points @ ws.T  # (N,M)

    c = np.cos(dots).sum(axis=0)
    s = np.sin(dots).sum(axis=0)

    if scale_mode == "mean":
        scale = 1.0 / n
    elif scale_mode == "sqrt":
        scale = 1.0 / np.sqrt(n)
    elif scale_mode == "sum":
        scale = 1.0
    else:
        raise ValueError("scale_mode must be one of: mean, sqrt, sum")

    c *= scale
    s *= scale

    v = np.empty((2 * ws.shape[0],), dtype=np.float64)
    v[0::2] = c
    v[1::2] = s

    if l2_normalize:
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm

    return v


def l2_distance(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.linalg.norm(u - v))


def cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
    du = np.linalg.norm(u)
    dv = np.linalg.norm(v)
    if du == 0 or dv == 0:
        return float("inf")
    return float(1.0 - (u @ v) / (du * dv))


# ----------------------------
# 実験用データ生成
# ----------------------------
def make_base_points(
    rng: np.random.Generator, n_points: int, box_size: float = 8.0
) -> np.ndarray:
    """
    例として、箱サイズ程度の範囲で点を作る。
    box_size は座標スケールの目安（N=200で一辺~8.15のイメージに合わせるなら8前後）。
    """
    return rng.uniform(low=[0.0, 0.0], high=[box_size, box_size], size=(n_points, 2))


def perturb_k_points(
    rng: np.random.Generator,
    points: np.ndarray,
    k: int,
    move_sigma: float = 0.02,
    replace: bool = False,
    box_size: float = 8.0,
) -> np.ndarray:
    """
    points のうち k 点だけ変更する。
      - replace=False: 既存点を小さく移動（ズレ）
      - replace=True : 既存点を全く別の位置に置換（大きく違う）
    """
    out = points.copy()
    n = len(points)
    idx = rng.choice(n, size=min(k, n), replace=False)

    if replace:
        out[idx] = rng.uniform(
            low=[0.0, 0.0], high=[box_size, box_size], size=(len(idx), 2)
        )
    else:
        out[idx] = out[idx] + rng.normal(scale=move_sigma, size=(len(idx), 2))
    return out


# ----------------------------
# 1) まずは1ケースを可視化（プロット + ベクトル出力）
# ----------------------------
def demo_single_case():
    rng = np.random.default_rng(0)

    # 例: 木N=200なら top+bottom の点は 2N=400点、など
    N_trees = 200
    n_points = 2 * N_trees

    S = make_base_points(rng, n_points, box_size=8.2)

    # 「190本ほぼ同じ、10本だけ違う」なら、点としては 10本×2点=20点 だけ違う想定が自然
    k_trees_diff = 10
    k_points_diff = 2 * k_trees_diff

    # 2通り用意：小さなズレ / 置換
    T_small = perturb_k_points(
        rng, S, k=k_points_diff, move_sigma=0.03, replace=False, box_size=8.2
    )
    T_replace = perturb_k_points(rng, S, k=k_points_diff, replace=True, box_size=8.2)

    # RFF パラメータ
    lengthscales = [0.03, 0.06, 0.12, 0.25]
    freqs_per_scale = 32  # M=128, 次元=256
    ws = sample_ws(
        seed=123456789, lengthscales=lengthscales, freqs_per_scale=freqs_per_scale
    )

    # 署名（3種類）
    configs = [
        ("mean + cosine", "mean", True, cosine_distance),
        ("sqrt + L2", "sqrt", False, l2_distance),
        ("sqrt + cosine", "sqrt", True, cosine_distance),
    ]

    def run(label, scale_mode, l2norm, dist_fn, A, B):
        u = rff_signature(A, ws, scale_mode=scale_mode, l2_normalize=l2norm)
        v = rff_signature(B, ws, scale_mode=scale_mode, l2_normalize=l2norm)
        d = dist_fn(u, v)
        return u, v, d

    # 距離出力
    print("=== Settings ===")
    print(
        f"N_trees={N_trees}, n_points={n_points}, k_trees_diff={k_trees_diff}, k_points_diff={k_points_diff}"
    )
    print(
        f"lengthscales={lengthscales}, freqs_per_scale={freqs_per_scale}, feature_dim={2*ws.shape[0]}"
    )
    print()

    for name, scale_mode, l2norm, dist_fn in configs:
        _, _, d_small = run(name, scale_mode, l2norm, dist_fn, S, T_small)
        _, _, d_repl = run(name, scale_mode, l2norm, dist_fn, S, T_replace)
        print(
            f"[{name:14s}]  small-shift dist = {d_small:.6f}   replace dist = {d_repl:.6f}"
        )

    print("\nNote:")
    print(
        "- 「sqrt + L2」は、k/N（違う割合）に対して距離が比較的素直に増減しやすい設計です。"
    )
    print(
        "- 「mean + cosine」は、Nが大きいと差が小さく見えやすいので、部分違いを拾いたい場合は注意が必要です。"
    )
    print()

    # 可視化（400点全部は見づらいので先頭の40点だけ描画）
    m = 40
    plt.figure()
    plt.scatter(S[:m, 0], S[:m, 1], label="S (head)")
    plt.scatter(T_small[:m, 0], T_small[:m, 1], label="T_small (head)", marker="x")
    plt.axis("equal")
    plt.legend()
    plt.title("S vs T_small (first 40 points shown)")
    plt.show()


# ----------------------------
# 2) k（違う本数）を振って距離がどう変わるかを見る（本命）
# ----------------------------
def sweep_k():
    rng = np.random.default_rng(1)

    N_trees = 200
    n_points = 2 * N_trees
    S = make_base_points(rng, n_points, box_size=8.2)

    lengthscales = [0.03, 0.06, 0.12, 0.25]
    freqs_per_scale = 32
    ws = sample_ws(
        seed=123456789, lengthscales=lengthscales, freqs_per_scale=freqs_per_scale
    )

    # 比較したい方式
    methods = [
        ("mean + cosine", "mean", True, cosine_distance),
        ("sqrt + L2", "sqrt", False, l2_distance),
        ("sqrt + cosine", "sqrt", True, cosine_distance),
    ]

    # k_trees を振る（点は 2k）
    ks = [0, 1, 2, 5, 10, 20, 40, 80]
    print("=== Sweep k_trees_diff (N_trees=200) ===")
    print("k_trees_diff | " + " | ".join([f"{m[0]:>13s}" for m in methods]))
    print("-" * (13 + 3 + len(methods) * 16))

    for k in ks:
        T = perturb_k_points(
            rng, S, k=2 * k, move_sigma=0.03, replace=False, box_size=8.2
        )

        row = [f"{k:>11d}  "]
        for name, scale_mode, l2norm, dist_fn in methods:
            u = rff_signature(S, ws, scale_mode=scale_mode, l2_normalize=l2norm)
            v = rff_signature(T, ws, scale_mode=scale_mode, l2_normalize=l2norm)
            d = dist_fn(u, v)
            row.append(f"{d:>13.6f}")
        print(" | ".join(row))


if __name__ == "__main__":
    demo_single_case()
    sweep_k()
