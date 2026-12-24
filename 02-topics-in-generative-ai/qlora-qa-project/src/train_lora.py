"""QLoRA supervised fine-tuning on the fixed CS5494 training split."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import time
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "artifacts" / ".matplotlib"),
)

import matplotlib.pyplot as plt
import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_callback import PrinterCallback

from data import load_train_split
from prompts import SYSTEM_PROMPT, build_user_prompt


class LiveTrainingProgress(TrainerCallback):
    """Send machine-readable updates to the notebook at the configured log interval."""

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.perf_counter()
        self.emit(state, {})

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.emit(state, logs)

    def emit(self, state, logs):
        elapsed = time.perf_counter() - self.started
        step = state.global_step
        payload = {
            "step": step,
            "total_steps": state.max_steps,
            "elapsed_sec": elapsed,
            "eta_sec": elapsed / step * (state.max_steps - step) if step else None,
            "loss": logs.get("loss"),
            "learning_rate": logs.get("learning_rate"),
        }
        print("CS5494_PROGRESS " + json.dumps(payload), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--run-dir", type=Path, help="New directory for this run's artifacts"
    )
    parser.add_argument("--live-progress", action="store_true")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        help="Use a small value for the first smoke training run",
    )
    args = parser.parse_args()
    if args.max_train_samples is not None and args.max_train_samples < 1:
        parser.error("--max-train-samples must be positive")
    root = Path(__file__).resolve().parents[1]
    config_path = args.config or root / "configs" / "lora.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        parser.error(
            "CUDA GPU required. Select the cs5494 GPU kernel or a Colab GPU runtime."
        )
    artifacts = root / cfg.get("output_dir", "artifacts")
    if args.run_dir is not None:
        artifacts = args.run_dir.resolve()
        artifacts.mkdir(parents=True, exist_ok=False)
        (artifacts / "run_config.yaml").write_text(
            yaml.safe_dump({**cfg, "max_train_samples": args.max_train_samples}),
            encoding="utf-8",
        )
    adapter_name = cfg.get("adapter_dir", "lora_adapter")
    if args.max_train_samples:
        adapter_name = f"{adapter_name}_smoke_{args.max_train_samples}"
    adapter_dir = artifacts / adapter_name
    adapter_dir.mkdir(parents=True, exist_ok=True)
    rows = load_train_split(
        root / cfg.get("data_zip", "dataset.zip"),
        root / cfg.get("split_csv", "CS5494_train_val_split.csv"),
        "train",
    )
    if args.max_train_samples:
        rows = rows[: args.max_train_samples]

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"],
        revision=cfg.get("model_revision", "main"),
        trust_remote_code=True,
        use_fast=True,
        local_files_only=bool(cfg.get("local_files_only", False)),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        revision=cfg.get("model_revision", "main"),
        quantization_config=quant,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=bool(cfg.get("local_files_only", False)),
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(cfg["lora_r"]),
            lora_alpha=int(cfg["lora_alpha"]),
            lora_dropout=float(cfg["lora_dropout"]),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=cfg.get("target_modules", "all-linear"),
        ),
    )
    model.print_trainable_parameters()

    max_length = int(cfg.get("max_length", 1024))

    def tokenize(row: dict) -> dict:
        prompt_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(row)},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
        answer_text = row["Answer"] + (tokenizer.eos_token or "")
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + answer_ids)[:max_length]
        answer_start = min(len(prompt_ids), len(input_ids))
        labels = [-100] * answer_start + input_ids[answer_start:]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    dataset = Dataset.from_list(rows).map(
        tokenize, remove_columns=list(rows[0]), desc="Tokenizing"
    )

    def collate(features: list[dict]) -> dict:
        length = max(len(item["input_ids"]) for item in features)
        input_ids, attention_mask, labels = [], [], []
        for item in features:
            pad = length - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [tokenizer.pad_token_id] * pad)
            attention_mask.append(item["attention_mask"] + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }

    argument_values = {
        "output_dir": str(adapter_dir / "checkpoints"),
        "num_train_epochs": float(cfg.get("num_train_epochs", 1)),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 16)),
        "learning_rate": float(cfg.get("learning_rate", 2e-4)),
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.03)),
        "logging_steps": 1
        if args.live_progress and args.max_train_samples
        else int(cfg.get("logging_steps", 10)),
        "logging_first_step": args.live_progress,
        "disable_tqdm": args.live_progress or None,
        "save_strategy": "steps",
        "save_steps": int(cfg.get("save_steps", 100)),
        "save_total_limit": 2,
        "report_to": "none",
        "seed": int(cfg.get("seed", 42)),
        "gradient_checkpointing": True,
        "remove_unused_columns": False,
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
    }
    supported = inspect.signature(TrainingArguments.__init__).parameters
    training_args = TrainingArguments(
        **{key: value for key, value in argument_values.items() if key in supported}
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=dataset, data_collator=collate
    )
    if args.live_progress:
        trainer.remove_callback(PrinterCallback)
        trainer.add_callback(LiveTrainingProgress())
    started = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - started
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    logs = [row for row in trainer.state.log_history if "loss" in row]
    with (artifacts / "training_log.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        fields = sorted({key for row in logs for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(logs)
    if logs:
        plt.figure(figsize=(7, 4))
        plt.plot(
            [row.get("step", i) for i, row in enumerate(logs)],
            [row["loss"] for row in logs],
        )
        plt.xlabel("Training step")
        plt.ylabel("Loss")
        plt.title("QLoRA training loss")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(artifacts / "loss_curve.png", dpi=180)
        plt.close()
    summary = {
        "train_samples": len(rows),
        "optimizer_steps": trainer.state.global_step,
        "runtime_sec": round(elapsed, 2),
        "train_loss": result.training_loss,
        "adapter_dir": str(adapter_dir),
        "max_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
    }
    (artifacts / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
