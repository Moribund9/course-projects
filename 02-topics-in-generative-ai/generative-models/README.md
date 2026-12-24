# Generative Models on MNIST

This project implements three generators on MNIST.

- Fully Visible Sigmoid Belief Network (FVSBN) on binarized images
- Masked Autoregressive model (MADE) on binarized images
- DCGAN-style convolutional GAN on original grayscale images

The `src/` directory contains model implementations and `scripts/` contains training, sampling, diversity evaluation and report-asset utilities. Datasets, checkpoints and generated artifacts are intentionally excluded. Use the commands in `README-source.md` and `docs/RESULTS_SUMMARY.md` after installing the environment.
