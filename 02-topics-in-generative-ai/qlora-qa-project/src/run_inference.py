"""CLI for baseline, n-shot and LoRA-adapter inference."""

import argparse
import json
from pathlib import Path

import yaml

from data import (
    choose_fixed_demonstrations,
    load_inference_split,
    load_train_split,
    save_demonstrations,
    stratified_sample,
)
from inference import load_model, run_inference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method", choices=("baseline", "nshot", "lora"), required=True
    )
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--model-revision", help="Override the configured model revision"
    )
    parser.add_argument("--adapter")
    args = parser.parse_args()
    if (args.method == "lora") != (args.adapter is not None):
        parser.error("--adapter is required for LoRA inference only")
    root = Path(__file__).resolve().parents[1]
    config_path = args.config or root / "configs" / (
        "nshot.yaml" if args.method == "nshot" else "baseline.yaml"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_zip = root / config.get("data_zip", "dataset.zip")
    split_csv = root / config.get("split_csv", "CS5494_train_val_split.csv")
    artifacts = args.output_dir or root / config.get("output_dir", "artifacts")
    rows = load_inference_split(data_zip, split_csv, args.split)
    if args.limit:
        rows = stratified_sample(rows, args.limit)
    examples = None
    if args.method == "nshot":
        train_rows = load_train_split(data_zip, split_csv, "train")
        examples = choose_fixed_demonstrations(
            train_rows,
            int(config.get("num_demonstrations", 2)),
            int(config.get("seed", 42)),
        )
        save_demonstrations(examples, artifacts / "prompt_examples.json")
    tokenizer, model = load_model(
        config.get("model_id", "Qwen/Qwen3-0.6B"),
        args.model_revision or config.get("model_revision", "main"),
        bool(config.get("load_in_4bit", True)),
        args.adapter,
        bool(config.get("local_files_only", False)),
    )
    suffix = f"_{args.limit}" if args.limit else ""
    name = f"{args.method}_{args.split}{suffix}"
    summary = run_inference(
        rows,
        tokenizer,
        model,
        args.method,
        artifacts / f"predictions_{name}.csv",
        artifacts / f"debug_{name}.csv",
        examples,
        None,
        int(config.get("max_input_tokens", 2048)),
        int(config.get("max_new_tokens", 64)),
        int(config.get("max_new_tokens_math", 128)),
    )
    (artifacts / f"runtime_{name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
