"""
Santa 2025 Metric
For each N-tree configuration, calculate the bounding square divided by N.
Final score is the sum of the scores across all configurations.

A scaling factor is used to maintain reasonably precise floating point
calculations in the shapley (v 2.1.2) library.
"""

import argparse
from datetime import datetime
from decimal import Decimal, getcontext

import pandas as pd
from shapely import affinity, touches
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

# Decimal precision and scaling factor
getcontext().prec = 25
scale_factor = Decimal("1e18")


class ParticipantVisibleError(Exception):
    pass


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


def score(submissions: list[pd.DataFrame]) -> tuple[pd.DataFrame, Decimal]:
    # remove the leading 's' from submissions
    data_cols = ["x", "y", "deg"]
    submissions = [submission.astype(str) for submission in submissions]

    for submission in submissions:
        for c in data_cols:
            if not submission[c].str.startswith("s").all():
                raise ParticipantVisibleError(
                    f"Value(s) in column {c} found without `s` prefix."
                )
            submission[c] = submission[c].str[1:]

    result = []
    total_score = Decimal("0")

    for num_trees in range(1, 201):
        best_score = Decimal("1e100")
        best_i = -1

        for i, submission in enumerate(submissions):
            # Create tree objects from the submission values
            placed_trees = []
            mask = submission["id"].str.startswith(f"{num_trees:03d}_")
            df = submission[mask]

            for _, row in df.iterrows():
                placed_trees.append(ChristmasTree(row["x"], row["y"], row["deg"]))

            # Check for collisions using neighborhood search
            all_polygons = [p.polygon for p in placed_trees]
            r_tree = STRtree(all_polygons)

            # Checking for collisions
            for j, poly in enumerate(all_polygons):
                indices = r_tree.query(poly)
                for index in indices:
                    if index == j:  # don't check against self
                        continue
                    if poly.intersects(all_polygons[index]) and not poly.touches(
                        all_polygons[index]
                    ):
                        raise ParticipantVisibleError(
                            f"Overlapping trees in group {num_trees}"
                        )

            # Calculate score for the group
            bounds = unary_union(all_polygons).bounds
            # Use the largest edge of the bounding rectangle to make a square boulding box
            side_length_scaled = max(bounds[2] - bounds[0], bounds[3] - bounds[1])

            group_score = (
                (Decimal(side_length_scaled) ** 2)
                / (scale_factor**2)
                / Decimal(num_trees)
            )

            if group_score < best_score:
                best_score = group_score
                best_i = i

        print(
            f"Best score for {num_trees} trees: {best_score} from submission {best_i}"
        )

        total_score += best_score

        submission = submissions[best_i]

        for _, row in submission[mask].iterrows():
            result.append(
                {
                    "id": row["id"],
                    "x": f"s{row['x']}",
                    "y": f"s{row['y']}",
                    "deg": f"s{row['deg']}",
                }
            )

    print(f"Total score: {total_score}")

    return pd.DataFrame(result, columns=submission.columns), total_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="入力するCSVファイル（複数可）")
    # 出力ファイル（-o / --output で指定）
    parser.add_argument("-o", "--output", help="出力CSVファイル")
    args = parser.parse_args()

    dataframes = []

    for file in args.files:
        df = pd.read_csv(file)
        dataframes.append(df)

    merged_df, total_score = score(dataframes)

    if args.output:
        output_path = args.output
    else:
        now = datetime.now()
        date_str = now.strftime("%Y%m%d")
        time_str = now.strftime("%H%M")
        score_str = str(float(total_score))
        output_path = f"data/merged_{date_str}_{time_str}_{score_str}.csv"

    merged_df.to_csv(output_path, index=False)
