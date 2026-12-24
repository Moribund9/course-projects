"""CPU-only smoke test for the data split and prompt construction.

This does not download a model. It verifies the parts that should be checked
locally before opening a GPU Colab runtime.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path


def read_rows(archive: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    with archive.open(name) as raw:
        return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))


def build_prompt(
    row: dict[str, str], demonstrations: list[dict[str, str]] | None = None
) -> str:
    task = row["Task"]
    if task == "rag":
        instruction = "Answer using only the supplied context. If it is insufficient, output UNANSWERABLE."
    elif task == "math":
        instruction = "Solve the problem and output only the final numerical answer."
    else:
        instruction = "Answer the question concisely."
    parts = [f"System: {instruction}"]
    for demo in demonstrations or []:
        parts.append(
            f"Example question: {demo['Question']}\nExample answer: {demo['Answer']}"
        )
    parts.append(
        f"Question: {row['Question']}\nContext: {row.get('Context', '') or ''}\nAnswer:"
    )
    return "\n\n".join(parts)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = root / "dataset.zip"
    split_path = root / "CS5494_train_val_split.csv"
    with zipfile.ZipFile(dataset) as archive:
        train = read_rows(archive, "train.csv")
    with split_path.open(encoding="utf-8-sig", newline="") as stream:
        split = list(csv.DictReader(stream))

    train_ids = {row["Sample_id"] for row in train}
    split_ids = {row["Sample_id"] for row in split}
    assert train_ids == split_ids, "split IDs must exactly match train IDs"
    assert len(train) == 9067 and len(split) == 9067
    assert {row["Split"] for row in split} == {"train", "validation"}

    by_id = {row["Sample_id"]: row for row in train}
    validation = [
        by_id[row["Sample_id"]] for row in split if row["Split"] == "validation"
    ]
    assert len(validation) == 907
    prompt = build_prompt(validation[0])
    assert "Question:" in prompt and "Answer:" in prompt
    assert all(row["Task"] in {"qa", "rag", "math"} for row in train)

    print(
        json.dumps(
            {
                "train": len(train),
                "validation": len(validation),
                "prompt_preview": prompt[:240],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
