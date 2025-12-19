#!/usr/bin/env python3
"""
stdin から JSON を受け取り、最大独立集合（MIS）を OR-Tools CP-SAT で解いて
結果を stdout に JSON で返す。
独立集合の大きさが m 以上の解が見つかったら即打ち切る。

入力(JSON, stdin):
  {
    "n": <int>,                    # 頂点数
    "m": <int>,                    # 選びたい頂点数
    "edges": [[i, j], [i, j], ...] # 衝突辺（0-based）。i<j推奨
  }

出力(JSON, stdout):
  {"status":..., "objective":..., "best_bound":..., "selected":[...]}

Rust からの利用例（概念）:
  - Rust: stdin に上の JSON を流し込む
  - Python: stdout の JSON を読み取る
"""

import argparse
import json
import sys
from ortools.sat.python import cp_model


def solve_mis(n: int, m: int, edges: list[tuple[int, int]], time_limit: float, workers: int, log: bool):
    """MISを時間制限付きで解く（M本置ける解が見つかったら終わり）。"""
    model = cp_model.CpModel()

    # x[i]=1 なら頂点 i を選ぶ
    x = [model.NewBoolVar(f"x{i}") for i in range(n)]

    # 衝突している2候補は同時に選べない
    for i, j in edges:
        if i == j:
            # 自己ループは無視
            continue
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"edge out of range: ({i},{j}) with m={n}")
        model.Add(x[i] + x[j] <= 1)

    # 目的：M本以上選ぶ
    model.Add(sum(x) >= m)

    # ソルバ設定
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.stop_after_first_solution = True
    if log:
        solver.parameters.log_search_progress = True

    status = solver.Solve(model)

    selected = [i for i in range(n) if solver.Value(x[i])]
    return {
        "status": int(status),
        "objective": float(solver.ObjectiveValue()),
        "best_bound": float(solver.BestObjectiveBound()),
        "selected": selected,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", type=float, default=5.0, help="制限時間[sec]")
    ap.add_argument("--workers", type=int, default=8, help="並列ワーカー数")
    ap.add_argument("--log", action="store_true", help="探索ログを stderr に出す")
    args = ap.parse_args()

    # stdin から JSON を読む
    raw = sys.stdin.read()
    if not raw.strip():
        raise SystemExit("empty stdin")
    data = json.loads(raw)

    n = int(data["n"])
    m = int(data["m"])
    edges = [(int(a), int(b)) for a, b in data.get("edges", [])]

    ans = solve_mis(
        n=n,
        m=m,
        edges=edges,
        time_limit=args.time,
        workers=args.workers,
        log=args.log,
    )

    # stdout に JSON で出す
    sys.stdout.write(json.dumps(ans, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
