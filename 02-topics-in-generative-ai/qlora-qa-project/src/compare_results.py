"""Combine method-level metric and runtime artifacts into one report table."""

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation")
    parser.add_argument("--methods", nargs="+", default=["baseline", "nshot"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    artifacts = args.artifacts_dir or root / "artifacts"
    rows = []
    for method in args.methods:
        metrics_path = artifacts / f"metrics_{method}_{args.split}.csv"
        runtime_path = artifacts / f"runtime_{method}_{args.split}.json"
        metrics = {
            row["Task"]: float(row["Accuracy"])
            for row in csv.DictReader(metrics_path.open(encoding="utf-8-sig"))
        }
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "method": method,
                "qa_accuracy": metrics["qa"],
                "rag_accuracy": metrics["rag"],
                "math_accuracy": metrics["math"],
                "overall_accuracy": metrics["overall"],
                "wall_time_sec": runtime["wall_time_sec"],
                "mean_sec_per_sample": runtime["mean_sec_per_sample"],
                "max_peak_gpu_memory_mb": runtime["max_peak_gpu_memory_mb"],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
