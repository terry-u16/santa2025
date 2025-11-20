import argparse
import random
import shutil
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+", help="入力するCSVファイル（複数可）")
args = parser.parse_args()
iteration = 0

while True:
    print(f"[Iteration {iteration}]")
    iteration += 1
    file = random.choice(args.files)
    print(f"Selected file: {file}")

    shutil.copy(file, "data/submission.csv")
    subprocess.run(["cargo", "run", "--release"])
    subprocess.run(["uv", "run", "py/merge.py", "data/submission.csv", "data/merged.csv"])
    subprocess.run(["uv", "run", "py/metric.py", "-f", "data/merged.csv"])
