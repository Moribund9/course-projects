import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import (
    choose_fixed_demonstrations,
    load_train_split,
    stratified_sample,
    validate_dataset,
)
from inference import clean_answer
from prompts import build_user_prompt


def test_dataset_counts():
    summary = validate_dataset(
        ROOT / "dataset.zip", ROOT / "CS5494_train_val_split.csv"
    )
    assert summary["train"] == 8160
    assert summary["validation"] == 907
    assert summary["test"] == 1007


def test_demonstrations_are_reproducible_and_train_only():
    rows = load_train_split(
        ROOT / "dataset.zip", ROOT / "CS5494_train_val_split.csv", "train"
    )
    first = choose_fixed_demonstrations(rows, 2, 42)
    second = choose_fixed_demonstrations(rows, 2, 42)
    assert first == second
    assert all(len(first[task]) == 2 for task in ("qa", "rag", "math"))


def test_rag_prompt_contains_guardrail():
    row = {"Task": "rag", "Question": "What?", "Context": "A passage."}
    prompt = build_user_prompt(row)
    assert "UNANSWERABLE" in prompt and "A passage." in prompt
    assert "shortest answer span" in prompt


def test_math_prompt_requires_arithmetic_check():
    row = {"Task": "math", "Question": "What is 2 + 2?", "Context": ""}
    prompt = build_user_prompt(row)
    assert "check the arithmetic" in prompt
    assert "one compact equation" in prompt
    assert "FINAL: <number>" in prompt


def test_smoke_sample_covers_all_tasks():
    rows = load_train_split(
        ROOT / "dataset.zip", ROOT / "CS5494_train_val_split.csv", "validation"
    )
    sample = stratified_sample(rows, 3)
    assert {row["Task"] for row in sample} == {"qa", "rag", "math"}


def test_answer_wrapper_cleanup():
    assert clean_answer("Final answer: Ethiopia") == "Ethiopia"
    assert clean_answer("<think>hidden</think>\n6") == "6"
    assert clean_answer("200*5=1000\nFINAL: 6600", "math") == "6600"
    assert clean_answer("INIT: 2+2 FINAL: 4", "math") == "4"
