# Course Projects Portfolio

This repository contains selected coursework implementations, experiments, reports, and reproducibility materials from three courses.

## Repository structure

- 01-machine-learning/
  - image-text-retrieval/ CLIP-based image-text retrieval and hard-negative training
  - sms-classification/ SMS spam classification experiments
  - mlp-and-optimizers/ MLP implementation and optimizer experiments
- 02-topics-in-generative-ai/
  - generative-models/ autoregressive models, FVSBN, MADE, and GAN experiments
  - qlora-qa-project/ QLoRA adaptation and evaluation for mixed question-answering tasks
- 03-vision-and-image/
  - instance-search/ local-feature and deep-feature instance retrieval
  - stereo-refinement/ boundary-aware stereo refinement and fusion
  - spatial-denoising/ spatially varying noise estimation and image restoration

Each project directory contains its own README with the problem definition, method, implementation details, experiment protocol, results, and usage instructions.

## Selected results

- Image-text retrieval hard-negative training improved internal validation accuracy from 0.7700 to 0.8048 across five seeds.
- QLoRA evaluation improved overall accuracy from 33.66% to 39.62% and RAG accuracy from 48.29% to 66.29%.
- Stereo refinement reached 23.62 dB full-image PSNR compared with 22.87 dB for the SGBM + WLS baseline.
- Instance retrieval achieved mAP@10 of 0.98 with SIFT and 1.00 with the ResNet feature pipeline.

## Reproducibility

1. Enter the relevant project directory.
2. Follow its README and environment file.
3. Run the documented scripts or notebooks.
4. Compare outputs with the tracked result summaries and tables.

Datasets, downloaded model weights, checkpoints, caches, and other generated files are excluded from this repository. Configuration files, source code, notebooks, reports, and compact result summaries are included so that the project workflows remain inspectable.

## Notes

These materials are organized for technical review and reproducibility. Course-specific requirements and experiment limitations are documented inside the corresponding project directories.
