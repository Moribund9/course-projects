"""Create a review sheet of correct and incorrect validation predictions."""

import argparse
import csv
import importlib.util
import io
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=6)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "course_eval", root / "CS5494_evaluate.py"
    )
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    with (
        zipfile.ZipFile(root / "dataset.zip") as archive,
        archive.open("train.csv") as raw,
    ):
        refs = {
            row["Sample_id"]: row
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
        }
    with (root / "CS5494_train_val_split.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        val_ids = {
            row["Sample_id"]
            for row in csv.DictReader(stream)
            if row["Split"] == "validation"
        }
    with args.predictions.open(encoding="utf-8-sig", newline="") as stream:
        predictions = {
            row["Sample_id"]: row["Answer"] for row in csv.DictReader(stream)
        }
    rows = []
    for task in ("qa", "rag", "math"):
        candidates = []
        for sample_id in sorted(val_ids):
            ref = refs[sample_id]
            if ref["Task"] != task or sample_id not in predictions:
                continue
            pred = predictions[sample_id]
            correct = evaluator.matches(task, pred, ref)
            candidates.append(
                {
                    "Sample_id": sample_id,
                    "Task": task,
                    "Correct": correct,
                    "Question": ref["Question"],
                    "Context": ref.get("Context", ""),
                    "Reference": ref["Answer"],
                    "Prediction": pred,
                    "Error_type": "",
                    "Analysis": "",
                    "Improvement": "",
                }
            )
        wrong = [row for row in candidates if not row["Correct"]]
        right = [row for row in candidates if row["Correct"]]
        half = max(1, args.per_task // 2)
        rows.extend(wrong[:half] + right[: args.per_task - half])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} review rows to {args.output}")


if __name__ == "__main__":
    main()
