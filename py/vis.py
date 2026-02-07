import argparse
import math
import os
import random
from decimal import Decimal, getcontext

import matplotlib

# Use a non-interactive backend on headless environments.
if os.environ.get("DISPLAY", "") == "":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.patches import Rectangle
from shapely import affinity, touches
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

pd.set_option("display.float_format", "{:.12f}".format)

# Set precision for Decimal
getcontext().prec = 25
scale_factor = Decimal("1e15")

# Build the index of the submission, in the format:
#  <trees_in_problem>_<tree_index>

index = [f"{n:03d}_{t}" for n in range(1, 201) for t in range(n)]


class ChristmasTree:
    """Represents a single, rotatable Christmas tree of a fixed size."""

    def __init__(self, center_x="0", center_y="0", angle="0"):
        """Initializes the Christmas tree with a specific position and rotation."""
        self.center_x = Decimal(center_x)
        self.center_y = Decimal(center_y)
        self.angle = Decimal(angle)

        trunk_w = Decimal("0.15")
        trunk_h = Decimal("0.2")
        base_w = Decimal("0.7")
        mid_w = Decimal("0.4")
        top_w = Decimal("0.25")
        tip_y = Decimal("0.8")
        tier_1_y = Decimal("0.5")
        tier_2_y = Decimal("0.25")
        base_y = Decimal("0.0")
        trunk_bottom_y = -trunk_h

        initial_polygon = Polygon(
            [
                # Start at Tip
                (Decimal("0.0") * scale_factor, tip_y * scale_factor),
                # Right side - Top Tier
                (top_w / Decimal("2") * scale_factor, tier_1_y * scale_factor),
                (top_w / Decimal("4") * scale_factor, tier_1_y * scale_factor),
                # Right side - Middle Tier
                (mid_w / Decimal("2") * scale_factor, tier_2_y * scale_factor),
                (mid_w / Decimal("4") * scale_factor, tier_2_y * scale_factor),
                # Right side - Bottom Tier
                (base_w / Decimal("2") * scale_factor, base_y * scale_factor),
                # Right Trunk
                (trunk_w / Decimal("2") * scale_factor, base_y * scale_factor),
                (trunk_w / Decimal("2") * scale_factor, trunk_bottom_y * scale_factor),
                # Left Trunk
                (
                    -(trunk_w / Decimal("2")) * scale_factor,
                    trunk_bottom_y * scale_factor,
                ),
                (-(trunk_w / Decimal("2")) * scale_factor, base_y * scale_factor),
                # Left side - Bottom Tier
                (-(base_w / Decimal("2")) * scale_factor, base_y * scale_factor),
                # Left side - Middle Tier
                (-(mid_w / Decimal("4")) * scale_factor, tier_2_y * scale_factor),
                (-(mid_w / Decimal("2")) * scale_factor, tier_2_y * scale_factor),
                # Left side - Top Tier
                (-(top_w / Decimal("4")) * scale_factor, tier_1_y * scale_factor),
                (-(top_w / Decimal("2")) * scale_factor, tier_1_y * scale_factor),
            ]
        )
        rotated = affinity.rotate(initial_polygon, float(self.angle), origin=(0, 0))
        self.polygon = affinity.translate(
            rotated,
            xoff=float(self.center_x * scale_factor),
            yoff=float(self.center_y * scale_factor),
        )


def initialize_trees(
    data: pd.DataFrame, id: int
) -> tuple[list[ChristmasTree], Decimal]:
    """
    This builds a simple, greedy starting configuration, by using the previous n-tree
    placements, and adding more tree for the (n+1)-tree configuration. We place a tree
    fairly far away at a (weighted) random angle, and the bring it closer to the center
    until it overlaps. Then we back it up until it no longer overlaps.

    You can easily modify this code to build each n-tree configuration completely
    from scratch.
    """
    placed_trees = []
    id = f"{id:03d}"

    for _, row in data.iterrows():
        if row["id"].startswith(id):
            placed_trees.append(
                ChristmasTree(
                    center_x=row["x"][1:], center_y=row["y"][1:], angle=row["deg"][1:]
                )
            )

    all_polygons = [t.polygon for t in placed_trees]
    bounds = unary_union(all_polygons).bounds

    minx = Decimal(bounds[0]) / scale_factor
    miny = Decimal(bounds[1]) / scale_factor
    maxx = Decimal(bounds[2]) / scale_factor
    maxy = Decimal(bounds[3]) / scale_factor

    width = maxx - minx
    height = maxy - miny
    # this forces a square bounding using the largest side
    side_length = max(width, height)

    return placed_trees, side_length


def plot_results(
    side_length: Decimal,
    placed_trees: list[ChristmasTree],
    num_trees: int,
    *,
    out_path: str | None = None,
    dpi: int = 200,
    show: bool = True,
):
    fig, ax = plt.subplots(figsize=(6, 6))
    plot_single_case(ax, side_length, placed_trees)
    score = side_length * side_length / num_trees

    plt.title(f"{num_trees} Trees: {score:.8f} (side={side_length:.8f})")
    if out_path is not None:
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_results_all(
    df_submission: pd.DataFrame,
    *,
    out_path: str | None = None,
    dpi: int = 200,
    show: bool = True,
):
    rows, cols = 10, 20  # 縦10 x 横20
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0))
    axes = axes.flatten()

    for idx in range(0, 200):
        ax = axes[idx]
        id = idx + 1
        trees, side = initialize_trees(df_submission, id)
        score = side * side / id
        plot_single_case(ax, side, trees)

        ax.set_title(f"{id} : {score:.6f} (side={side:.6f})", fontsize=6)
        print(f"id: {id:03d} | {score:.8f} (side={side:.8f})")

    plt.tight_layout()
    if out_path is not None:
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_single_case(
    ax: plt.Axes,
    side_length: Decimal,
    placed_trees: list[ChristmasTree],
):
    num_trees = len(placed_trees)
    colors = plt.cm.viridis([i / num_trees for i in range(num_trees)])

    all_polygons = [t.polygon for t in placed_trees]
    bounds = unary_union(all_polygons).bounds

    for i, tree in enumerate(placed_trees):
        x_scaled, y_scaled = tree.polygon.exterior.xy
        x = [Decimal(val) / scale_factor for val in x_scaled]
        y = [Decimal(val) / scale_factor for val in y_scaled]
        ax.plot(x, y, color=colors[i])
        ax.fill(x, y, alpha=0.5, color=colors[i])

    minx = Decimal(bounds[0]) / scale_factor
    miny = Decimal(bounds[1]) / scale_factor
    maxx = Decimal(bounds[2]) / scale_factor
    maxy = Decimal(bounds[3]) / scale_factor

    width = maxx - minx
    height = maxy - miny

    square_x = minx if width >= height else minx - (side_length - width) / 2
    square_y = miny if height >= width else miny - (side_length - height) / 2
    bounding_square = Rectangle(
        (float(square_x), float(square_y)),
        float(side_length),
        float(side_length),
        fill=False,
        edgecolor="red",
        linewidth=2,
        linestyle="--",
    )
    ax.add_patch(bounding_square)

    padding = 0.5
    ax.set_xlim(
        float(square_x - Decimal(str(padding))),
        float(square_x + side_length + Decimal(str(padding))),
    )
    ax.set_ylim(
        float(square_y - Decimal(str(padding))),
        float(square_y + side_length + Decimal(str(padding))),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--id",
        type=int,
        help="The number of trees in the problem to visualize (1-200). If not provided, all problems will be visualized.",
    )
    parser.add_argument(
        "-s",
        "--submission",
        type=str,
        default="data/submission.csv",
        help="Path to the submission CSV file.",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=str,
        help="Output image file path (e.g., .png/.svg). If set, saves the figure instead of showing it.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="DPI for saved images (only used with --out).",
    )
    args = parser.parse_args()
    id = args.id
    submission_path = args.submission

    df_submission = pd.read_csv(submission_path)
    show = args.out is None

    if args.id is None:
        plot_results_all(df_submission, out_path=args.out, dpi=args.dpi, show=show)
    else:
        id = args.id
        trees, side = initialize_trees(df_submission, id)
        score = side * side / id
        print(f"Side for {id} trees: {side:.6f}")
        print(f"Score for {id} trees: {score:.6f}")
        plot_results(side, trees, id, out_path=args.out, dpi=args.dpi, show=show)
