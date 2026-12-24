"""Package the local frozen baseline implementation for Colab verification."""

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path


root = Path(__file__).resolve().parents[1]
evaluation = root / "artifacts/notebook_runs/qlora_20261117_165831_212020/evaluation"
manifest = json.loads((evaluation / "evaluation_manifest.json").read_text(encoding="utf-8-sig"))
sources = {name: (root / "src" / f"{name}.py").read_text(encoding="utf-8")
           for name in ("prompts", "inference")}
for name, source in sources.items():
    key = f"src/{name}.py"
    if hashlib.sha256(source.encode()).hexdigest() != manifest["sha256"][key]:
        raise ValueError(f"Frozen source mismatch: {key}")
with zipfile.ZipFile(root / "dataset.zip") as archive:
    with archive.open("test.csv") as stream:
        rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
samples = [next(row for row in rows if row["Task"] == task)
           for task in ("qa", "rag", "math")]


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        compile(source, "<colab-cell>", "exec")
        result.update(execution_count=None, outputs=[])
    return result


setup = """import importlib.util
import sys
import torch
print('Python:', sys.version)
print('CUDA:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('Dependencies:', {name: importlib.util.find_spec(name) is not None
                         for name in ('transformers', 'accelerate', 'bitsandbytes')})
assert torch.cuda.is_available(), 'Select a GPU runtime before model loading.'
"""
install = """# Run if the environment check reports missing dependencies.
import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                       'transformers', 'accelerate', 'bitsandbytes', 'sentencepiece'])
"""
inference = (
    "import csv, hashlib, json, sys, time, types\n"
    "from pathlib import Path\n"
    "from datetime import datetime, timezone\n"
    f"SOURCES = {sources!r}\n"
    "for name, source in SOURCES.items():\n"
    "    module = types.ModuleType(name)\n"
    "    sys.modules[name] = module\n"
    "    exec(compile(source, name + '.py', 'exec'), module.__dict__)\n"
    "from inference import load_model, generate_answer\n"
    f"MODEL = {manifest['model_id']!r}\n"
    f"REVISION = {manifest['model_revision']!r}\n"
    f"SAMPLES = {samples!r}\n"
    "print('Loading frozen baseline:', MODEL, REVISION, flush=True)\n"
    "tokenizer, model = load_model(MODEL, revision=REVISION, load_in_4bit=True, local_files_only=False)\n"
    "assert not model.training\n"
    "print('MODEL LOADED SUCCESSFULLY | 4-bit NF4 | frozen weights', flush=True)\n"
    "results = []\n"
    "for row in SAMPLES:\n"
    "    answer = generate_answer(tokenizer, model, row, max_input_tokens=2048, max_new_tokens=64, max_new_tokens_math=128)\n"
    "    results.append({'Sample_id': row['Sample_id'], 'Task': row['Task'], **answer})\n"
    "    print(row['Sample_id'], row['Task'], '| question:', row['Question'], '| prediction:', answer['Answer'], flush=True)\n"
    "out = Path('/content/cs5494_baseline_verification')\n"
    "out.mkdir(exist_ok=True)\n"
    "with (out/'predictions_baseline_smoke.csv').open('w', newline='', encoding='utf-8') as stream:\n"
    "    writer = csv.DictWriter(stream, fieldnames=['Sample_id','Answer'])\n"
    "    writer.writeheader()\n"
    "    writer.writerows({key: item[key] for key in writer.fieldnames} for item in results)\n"
    "provenance = {'model': MODEL, 'revision': REVISION, 'gpu': torch.cuda.get_device_name(0),\n"
    "              'utc': datetime.now(timezone.utc).isoformat(), 'results': results,\n"
    "              'source_sha256': {k: hashlib.sha256(v.encode()).hexdigest() for k,v in SOURCES.items()}}\n"
    "(out/'verification.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')\n"
    "print('BASELINE VERIFICATION COMPLETE | 3/3 task types | CSV and provenance saved', flush=True)\n"
)
notebook = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"accelerator": "GPU", "colab": {"name": "CS5494_baseline_colab_verification.ipynb"},
                 "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "cells": [
        cell("markdown", "# CS5494 frozen baseline verification\n\nGenerated from the local frozen experiment implementation. Run on a Colab GPU. The model, revision, 4-bit loading, prompts, decoding and answer parser match the formal local baseline. Three embedded test inputs cover QA, RAG and math. This smoke run records execution evidence, not a replacement for the 1,007-item formal evaluation. Test references are excluded.\n"),
        cell("code", setup),
        cell("code", install),
        cell("code", inference),
        cell("markdown", "## Retain execution evidence\n\nSave the notebook with its outputs. Capture the Colab page showing GPU identity, successful model loading and predictions. The CSV and verification JSON are in /content/cs5494_baseline_verification.\n"),
    ],
}
output = root / "notebooks/CS5494_baseline_colab_verification.ipynb"
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
print(output)
