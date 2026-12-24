# Spatially Varying Noise Image Denoising

## Overview

This project studies how spatial noise maps affect image restoration under synthetic and real-camera noise. It compares FFDNet, DnCNN-B, DRUNet and BM3D on BSD68, Set12 and PolyU.

## Structure

- Root Python files run evaluation, robustness checks, extension experiments and example export.
- `docs/` contains the experiment protocol, evidence brief and extension results.
- `results/report-main-table.md` contains the main quantitative table.
- `assets/` contains selected report figures.

Datasets, model weights, local dependency bundles and generated caches are excluded. See the included protocol files for data preparation and reproduction commands.

## Recorded result

On BSD68 cosine noise, the aligned local noise map improved mean PSNR over a global RMS map by 2.53 dB at amplitude 0.4 and 4.42 dB at amplitude 0.7. These values apply to the documented synthetic conditions and should not be generalized beyond the tested settings.
