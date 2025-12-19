"""Generate a random geometric graph, solve MIS with OR-Tools, and plot result."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import matplotlib

# Use a non-interactive backend so the script works in headless environments.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from ortools.sat.python import cp_model

POINT_COUNT = 1000
SQUARE_SIZE = 10.0
CIRCLE_RADIUS = 1.0
EDGE_THRESHOLD = 2.0 * CIRCLE_RADIUS
LOWER_BOUND = CIRCLE_RADIUS
UPPER_BOUND = SQUARE_SIZE - CIRCLE_RADIUS
OUTPUT_PLOT = "or_tools_mis.png"


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def distance_to(self, other: "Point") -> float:
        dx = self.x - other.x
        dy = self.y - other.y
        return math.hypot(dx, dy)


def generate_points(
    count: int, low: float = LOWER_BOUND, high: float = UPPER_BOUND, seed: int | None = None
) -> List[Point]:
    print(f"Generating {count} random points in [{low}, {high}] x [{low}, {high}]")
    rng = random.Random(seed)
    return [Point(rng.uniform(low, high), rng.uniform(low, high)) for _ in range(count)]


def build_edges(points: Sequence[Point], threshold: float = EDGE_THRESHOLD) -> List[Tuple[int, int]]:
    print(f"Building edges for points with distance threshold {threshold}")
    edges: List[Tuple[int, int]] = []
    for i, p_i in enumerate(points):
        for j in range(i + 1, len(points)):
            if p_i.distance_to(points[j]) < threshold:
                edges.append((i, j))
    return edges


def solve_maximum_independent_set(
    point_count: int, edges: Sequence[Tuple[int, int]]
) -> Tuple[int, List[int]]:
    print(f"Solving maximum independent set for {point_count} points and {len(edges)} edges")
    model = cp_model.CpModel()
    vars_: List[cp_model.IntVar] = [model.NewBoolVar(f"x_{i}") for i in range(point_count)]

    for i, j in edges:
        model.Add(vars_[i] + vars_[j] <= 1)

    model.Maximize(sum(vars_))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0
    solver.parameters.num_search_workers = 32

    result_status = solver.Solve(model)
    if result_status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("Failed to find a feasible solution for the MIS problem.")

    print(f"Solver status: {solver.StatusName(result_status)}")
    selected = [i for i in range(point_count) if solver.BooleanValue(vars_[i])]
    return len(selected), selected


def plot_solution(
    points: Sequence[Point], selected_indices: Sequence[int], radius: float, output_path: str
) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    ax.scatter(xs, ys, s=10, alpha=0.4, label="Points")

    for idx in selected_indices:
        point = points[idx]
        ax.add_patch(Circle((point.x, point.y), radius=radius, fill=False, edgecolor="red", linewidth=0.8))
        ax.plot(point.x, point.y, "ro", markersize=3)

    ax.set_xlim(0, SQUARE_SIZE)
    ax.set_ylim(0, SQUARE_SIZE)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Maximum Independent Set with Unit Disks")
    ax.legend()
    ax.grid(True, linestyle=":", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved plot to {output_path}")


def main() -> None:
    points = generate_points(POINT_COUNT)
    edges = build_edges(points)
    size, selected = solve_maximum_independent_set(len(points), edges)
    print(f"Selected {size} out of {len(points)} points")
    plot_solution(points, selected, CIRCLE_RADIUS, OUTPUT_PLOT)


if __name__ == "__main__":
    main()
