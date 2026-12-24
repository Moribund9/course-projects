# Boundary-Aware Stereo Refinement with Visibility-Guided Fusion

## Overview

This project estimates dense left-view disparity from rectified stereo pairs. It compares SGBM, confidence fusion, propagation priors, a PyTorch residual refiner and a visibility-guided blend with WLS.

## Structure

- `stereo_assignment/` contains data preparation, matching, propagation, refinement, training and metrics code.
- `results/` contains compact PSNR and region tables. Stereo images and checkpoints are excluded.
- `assets/` contains selected pipeline and error visualizations.
- `REPORT.md` records the method, experimental protocol, ablations and limitations.

## Reproduction

Install the dependencies in `requirements.txt`, provide the course Middlebury-style data under the path documented in `ASSIGNMENT_REQUIREMENTS.md`, then run the `stereo_assignment` command shown there. The public-ready copy does not include image data, trained weights or submission archives.

## Recorded result

The visibility-guided blend reached 23.62 dB mean full-image PSNR on Art, Dolls and Reindeer, compared with 22.87 dB for SGBM + WLS. The six-scene holdout and out-of-view RMSE analysis are reported in `REPORT.md`.

