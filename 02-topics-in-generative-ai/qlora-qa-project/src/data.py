"""Safe dataset access for CS5494; test answers are never exposed here."""

from __future__ import annotations

import csv
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

TASKS = ("qa", "rag", "math")


def _read_archive_csv(data_zip: str | Path, member: str) -> list[dict[str, str]]:
    with zipfile.ZipFile(data_zip) as archive, archive.open(member) as raw:
        return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))


def _split_assignments(split_csv: str | Path) -> dict[str, str]:
    with Path(split_csv).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assignments = {row["Sample_id"]: row["Split"] for row in rows}
    if len(assignments) != len(rows):
        raise ValueError("Duplicate Sample_id in split CSV")
    return assignments


def load_train_split(
    data_zip: str | Path, split_csv: str | Path, split: str
) -> list[dict[str, str]]:
    if split not in {"train", "validation"}:
        raise ValueError("split must be 'train' or 'validation'")
    rows = _read_archive_csv(data_zip, "train.csv")
    assignments = _split_assignments(split_csv)
    if {row["Sample_id"] for row in rows} != set(assignments):
        raise ValueError("Split CSV IDs do not exactly match train.csv")
    return [row for row in rows if assignments[row["Sample_id"]] == split]


def load_test(data_zip: str | Path) -> list[dict[str, str]]:
    return _read_archive_csv(data_zip, "test.csv")


def load_inference_split(
    data_zip: str | Path, split_csv: str | Path, split: str
) -> list[dict[str, str]]:
    return (
        load_test(data_zip)
        if split == "test"
        else load_train_split(data_zip, split_csv, split)
    )


def stratified_sample(rows: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    """Select a deterministic task-balanced smoke-test subset."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    buckets = {task: [row for row in rows if row["Task"] == task] for task in TASKS}
    selected: list[dict[str, str]] = []
    index = 0
    while len(selected) < min(limit, len(rows)):
        progressed = False
        for task in TASKS:
            if index < len(buckets[task]) and len(selected) < limit:
                selected.append(buckets[task][index])
                progressed = True
        if not progressed:
            break
        index += 1
    return selected


def choose_fixed_demonstrations(
    rows: list[dict[str, str]], per_task: int, seed: int
) -> dict:
    rng = random.Random(seed)
    bank = {}
    for task in TASKS:
        candidates = [row for row in rows if row["Task"] == task]
        rng.shuffle(candidates)
        chosen = sorted(candidates[:per_task], key=lambda row: row["Sample_id"])
        bank[task] = [
            {
                key: row.get(key, "")
                for key in ("Sample_id", "Task", "Question", "Context", "Answer")
            }
            for row in chosen
        ]
    return bank


def save_demonstrations(bank: dict, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_dataset(data_zip: str | Path, split_csv: str | Path) -> dict:
    train = load_train_split(data_zip, split_csv, "train")
    validation = load_train_split(data_zip, split_csv, "validation")
    test = load_test(data_zip)
    return {
        "train": len(train),
        "validation": len(validation),
        "test": len(test),
        "train_tasks": dict(Counter(row["Task"] for row in train)),
        "validation_tasks": dict(Counter(row["Task"] for row in validation)),
        "test_tasks": dict(Counter(row["Task"] for row in test)),
    }
