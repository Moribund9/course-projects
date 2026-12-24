"""Compare saved test predictions with the supplied scoring rule."""

import argparse
import csv
import sys
import zipfile
from pathlib import Path


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    directory = parser.parse_args().artifacts_dir
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from CS5494_evaluate import archive_csv, index_csv, matches

    methods = ("baseline", "nshot", "lora")
    predictions = {}
    for method in methods:
        with (directory / f"predictions_{method}_test.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            predictions[method] = index_csv(stream, ("Sample_id", "Answer"))
    with zipfile.ZipFile(root / "dataset.zip") as archive:
        items = archive_csv(archive, "test.csv", ("Sample_id", "Task", "Question"))
        refs = archive_csv(
            archive, "test_answer.csv", ("Sample_id", "Answer", "Accepted_answers")
        )
    if any(rows.keys() != items.keys() for rows in (*predictions.values(), refs)):
        raise ValueError(
            "Test predictions and references must contain exactly the same IDs"
        )

    correct = {
        method: {
            item_id: matches(
                row["Task"], predictions[method][item_id]["Answer"], refs[item_id]
            )
            for item_id, row in items.items()
        }
        for method in methods
    }
    comparisons, examples = [], []
    for method in methods[1:]:
        for task in ("qa", "rag", "math", "overall"):
            ids = sorted(
                item_id
                for item_id, row in items.items()
                if task in (row["Task"], "overall")
            )
            gains = [
                i for i in ids if correct[method][i] and not correct["baseline"][i]
            ]
            losses = [
                i for i in ids if correct["baseline"][i] and not correct[method][i]
            ]
            both_right = sum(correct["baseline"][i] and correct[method][i] for i in ids)
            comparisons.append(
                {
                    "method": method,
                    "task": task,
                    "total": len(ids),
                    "both_correct": both_right,
                    "fixed_by_method": len(gains),
                    "regressed": len(losses),
                    "both_incorrect": len(ids) - both_right - len(gains) - len(losses),
                    "net_change_pp": round(
                        100 * (len(gains) - len(losses)) / len(ids), 2
                    ),
                }
            )
            if task == "overall":
                continue
            for outcome, examples_ids in (("fixed", gains), ("regressed", losses)):
                for item_id in examples_ids[:1]:
                    examples.append(
                        {
                            "method": method,
                            "task": task,
                            "outcome": outcome,
                            "Sample_id": item_id,
                            "Question": items[item_id]["Question"],
                            "Reference": refs[item_id]["Answer"],
                            "Baseline": predictions["baseline"][item_id]["Answer"],
                            "Prediction": predictions[method][item_id]["Answer"],
                        }
                    )
    write_csv(directory / "paired_changes_test.csv", comparisons)
    if examples:
        write_csv(directory / "paired_cases_test.csv", examples)


if __name__ == "__main__":
    main()
