"""Run the supplied evaluator and save its task-level table as CSV."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        str(root / "CS5494_evaluate.py"),
        "--dataset",
        str(root / "dataset.zip"),
        "--predictions",
        str(args.predictions),
    ]
    command += (
        ["--test"]
        if args.split == "test"
        else ["--validation-split", str(root / "CS5494_train_val_split.csv")]
    )
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    print(result.stdout, end="")
    rows = list(csv.DictReader(result.stdout.splitlines()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["Task", "Correct", "Total", "Accuracy"]
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
