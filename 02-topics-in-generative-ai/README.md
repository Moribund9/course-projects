# Topics in Generative AI Projects

This directory contains coursework on neural generative models and parameter-efficient adaptation of instruction models.

## Projects

### Generative models on MNIST

The `generative-models/` project implements and compares three model families

- Fully Visible Sigmoid Belief Network (FVSBN) on binarized MNIST
- Masked Autoregressive model (MADE) on binarized MNIST
- DCGAN-style convolutional GAN on grayscale MNIST

The project includes model implementations, training and sampling scripts, diversity evaluation, report-asset generation, environment definitions, and experiment summaries.

### QLoRA for mixed QA, RAG, and math tasks

The `qlora-qa-project/` project evaluates a quantized instruction model on short question answering, context-grounded retrieval-augmented generation, and numerical math tasks. It includes zero-shot and few-shot baselines, QLoRA supervised fine-tuning, prediction parsing, task-level scoring, runtime logging, and error analysis.

The recorded test comparison contains 1,007 examples. Overall accuracy is 33.66% for the zero-shot baseline and 39.62% after QLoRA. RAG accuracy increases from 48.29% to 66.29%.

## Reproduction notes

Follow the README and environment files in each project directory. Course data, access tokens, adapter weights, checkpoints, and caches are excluded. Configure credentials and data locations through environment variables or local configuration files that are not committed.
