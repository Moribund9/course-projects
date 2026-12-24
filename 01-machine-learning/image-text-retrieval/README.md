# Image-Text Retrieval and Compositional Matching

## Overview

This project studies image-text retrieval and compositional matching with OpenCLIP ViT-B/32. It contains a zero-shot retrieval smoke test, Winoground evaluation utilities, COCO order hard-negative fine-tuning, and an InfoNCE control run.

## Repository layout

```text
image-text-retrieval/
├── README.md
├── notebooks/                  # six recorded experiment notebooks
├── results/                   # compact CSV/JSON summaries, no datasets or weights
├── docs/                      # project scope and artifact manifest
└── docs/project-scope.md           # original local reproduction notes
```

## Reproduction prerequisites

The repository intentionally excludes COCO images, ARO data, Winoground images, model weights and checkpoints. Download or cache them separately, then set:

```powershell
$env:CS5489_PROJECT_ROOT = (Get-Location).Path
$env:CS5489_COCO_ROOT = 'C:\path\to\coco'
$env:CS5489_ARO_ROOT = 'C:\path\to\vision-language-models-are-bows'
```

Install the main dependencies with a compatible CUDA build of PyTorch, then:

```bash
pip install open_clip_torch transformers datasets huggingface-hub pandas numpy scikit-learn matplotlib spacy tqdm easydict
python -m spacy download en_core_web_sm
```

Winoground is a research-use dataset and may require Hugging Face access approval. Keep the access token in the environment, never in a notebook or commit.

## Experiments

- `01_clip_smoke_test.ipynb` checks model loading and embedding extraction.
- `02_clip_retrieval_functions.ipynb` demonstrates image-to-text ranking.
- `03_winoground_zero_shot_baseline.ipynb` evaluates text, image and group scores with a fixed split.
- `04_m2_hard_negative_finetune.ipynb` trains on COCO order hard negatives.
- `05_post_m2_experiments.ipynb` generates EDA, probe, prompt and feature evidence.
- `06_m2_infonce_control.ipynb` runs the matched InfoNCE control and Winoground development evaluation.

## Recorded results

The compact result files under `results/` record the saved run configuration and metrics. The hard-negative run used 5,000 COCO images, 5 seeds, 5 epochs and ViT-B/32. Mean internal validation accuracy increased from 0.7700 to 0.8048.

## Publication checklist

Before publishing, confirm that no dataset files, model weights, Hugging Face token, local absolute paths or restricted images are included.

