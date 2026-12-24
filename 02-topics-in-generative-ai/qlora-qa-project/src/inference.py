"""Reusable model loading and inference utilities."""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from prompts import build_messages


def clean_answer(text: str, task: str | None = None) -> str:
    """Remove harmless chat wrappers while preserving answer content."""
    text = text.strip()
    text = re.sub(r"^<think>.*?</think>\s*", "", text, flags=re.DOTALL | re.IGNORECASE)
    if task == "math":
        final_matches = re.findall(r"FINAL\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
        if final_matches:
            return final_matches[-1].strip().rstrip(".!?")
    text = re.sub(r"^(?:final\s+answer|answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def load_model(
    model_id: str,
    revision: str = "main",
    load_in_4bit: bool = True,
    adapter_path: str | None = None,
    local_files_only: bool = False,
):
    kwargs = {"revision": revision, "device_map": "auto", "trust_remote_code": True}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16,
        )
    else:
        kwargs["torch_dtype"] = "auto"
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=True,
        use_fast=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs["local_files_only"] = local_files_only
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return tokenizer, model


def generate_answer(
    tokenizer,
    model,
    row,
    examples=None,
    max_input_tokens=2048,
    max_new_tokens=64,
    max_new_tokens_math=128,
) -> dict:
    messages = build_messages(row, examples)
    try:
        # Qwen3 enables chain-of-thought by default. The project requires a
        # short final answer, so keep hidden reasoning out of predictions.
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        # Other chat templates may not expose the Qwen3-specific argument.
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_input_tokens
    ).to(model.device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    output_budget = max_new_tokens_math if row["Task"] == "math" else max_new_tokens
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=output_budget,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    generated = output[0, inputs["input_ids"].shape[1] :]
    raw_answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return {
        "Answer": clean_answer(raw_answer, row["Task"]),
        "Raw_answer": raw_answer,
        "runtime_sec": elapsed,
        "input_tokens": int(inputs["input_ids"].shape[1]),
        "output_tokens": int(generated.shape[0]),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2)
        if torch.cuda.is_available()
        else 0.0,
    }


def run_inference(
    rows,
    tokenizer,
    model,
    method,
    output_csv,
    debug_csv,
    examples_by_task=None,
    limit=None,
    max_input_tokens=2048,
    max_new_tokens=64,
    max_new_tokens_math=128,
) -> dict:
    selected = rows[:limit] if limit else rows
    if not selected:
        raise ValueError("No rows selected for inference")
    output_path, debug_path = Path(output_csv), Path(debug_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    debug_rows, started = [], time.perf_counter()
    for index, row in enumerate(selected, 1):
        examples = (
            (examples_by_task or {}).get(row["Task"], []) if method == "nshot" else []
        )
        result = generate_answer(
            tokenizer,
            model,
            row,
            examples,
            max_input_tokens,
            max_new_tokens,
            max_new_tokens_math,
        )
        debug_rows.append(
            {"Sample_id": row["Sample_id"], "Task": row["Task"], **result}
        )
        if index == 1 or index % 25 == 0 or index == len(selected):
            print(
                f"[{index}/{len(selected)}] {row['Sample_id']} {row['Task']} -> {result['Answer']!r}"
            )
    wall_time = time.perf_counter() - started
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Sample_id", "Answer"])
        writer.writeheader()
        writer.writerows(
            {"Sample_id": row["Sample_id"], "Answer": row["Answer"]}
            for row in debug_rows
        )
    with debug_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(debug_rows[0]))
        writer.writeheader()
        writer.writerows(debug_rows)
    generation_time = sum(row["runtime_sec"] for row in debug_rows)
    summary = {
        "method": method,
        "rows": len(debug_rows),
        "wall_time_sec": round(wall_time, 3),
        "generation_time_sec": round(generation_time, 3),
        "mean_sec_per_sample": round(generation_time / len(debug_rows), 4),
        "max_peak_gpu_memory_mb": max(row["peak_gpu_memory_mb"] for row in debug_rows),
        "output_csv": str(output_path),
    }
    print(json.dumps(summary, indent=2))
    return summary
