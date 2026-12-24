# Report guide aligned with the marking scheme

The assignment report is marked out of 100. The section plan below maps directly to the rubric and is designed to make the evidence easy to find.

## 1. Introduction (5 marks)

Briefly introduce the three tasks and explain the difference between:

- a fully visible sigmoid belief network;
- a neural autoregressive model;
- a GAN.

State that the first two use binarized MNIST while the GAN uses original MNIST intensities.

## 2. Methods (45 marks)

This is the largest section. For every model include:

- data source, preprocessing, image shape, and train-set size;
- mathematical factorization or adversarial objective;
- architecture diagram or a precise layer table;
- parameter counts;
- optimizer, learning rate, batch size, epochs, and random seed;
- how sampling works at inference time;
- why the design is appropriate for this task.

### FVSBN

Explain the factorization

```text
p(x) = product_i Bernoulli(x_i ; sigmoid(b_i + sum_{j<i} W_ij x_j))
```

and the strictly lower-triangular mask. Explain that pixels are sampled from left to right in raster order.

### MADE autoregressive model

Explain the masked hidden layers and why the output for pixel `i` cannot depend on pixels `i` or later. Describe the sequential sampling loop and the use of binary cross entropy.

### GAN

Describe the convolutional generator, convolutional discriminator, latent dimension, tanh image output, BCE-with-logits loss, alternating updates, and why original (non-binarized) MNIST is used. Report whether mode collapse is visible in the sample grids. The code also retains an MLP baseline (`--architecture mlp`) for an optional architecture ablation.

## 3. Experiments and results (20 marks)

Include figures/tables rather than only prose:

- final sample grids for all three models;
- training loss curves;
- GAN fixed-noise progress grid, with rows labelled by epoch (`scripts/build_gan_progress_grid.py`);
- dataset sizes and preprocessing table;
- hyperparameter table;
- training and inference runtime table;
- transparent sample-diversity statistics from `scripts/evaluate_sample_diversity.py`;
- ablation summary from `outputs/figures/ablation_summary.png`;
- MADE temperature comparison from `outputs/figures/made_temperature_comparison.png`;
- reproducibility table from `outputs/reproducibility_table.md`;
- analysis of image quality, diversity, artifacts, and failure cases.

For the highest score, include at least one controlled hyperparameter comparison and one ablation. Examples:

- 5,000 vs 10,000 binarized training images;
- MADE hidden size 128 vs 256;
- GAN with dropout vs without dropout;
- 10 vs 30 GAN epochs;
- removing the lower-triangular mask as a negative control (to show why autoregressive masking matters).

Keep the training subset and all settings fixed while changing one variable at a time. Report the result, not just the attempted setting.

## 4. Code (20 marks)

The marker should be able to run the linked folder. Include:

- a working link to code and data;
- the exact commands from `README.md`;
- dependency versions or environment file;
- clear comments for key components;
- evidence that the runtime is feasible;
- clean separation between data loading, models, training, sampling, and plotting.

Missing run instructions cause a `-20` penalty; badly written code can also receive `-20`.

## 5. Discussion and conclusion (5 marks)

Compare the models and reflect on:

- sample quality and diversity;
- the cost of sequential sampling in FVSBN/MADE;
- GAN stability and mode collapse;
- what worked, what did not, and what you would change next.

Tie conclusions to the actual curves and images.

## 6. Other (5 marks)

Polish that can impress the marker includes:

- LaTeX-quality equations and consistent captions;
- readable architecture diagrams;
- concise reproducibility table;
- fixed-noise GAN progress grid;
- useful ablation analysis;
- fast and well-organized code.

## Recommended final commands

The stronger settings are intentionally different for the three models:

```bash
python -m src.fvsbn --max-samples 10000 --epochs 30 --temperature 0.8 --device auto
python -m src.autoregressive --max-samples 10000 --epochs 50 --hidden 512 --temperature 0.8 --device auto
python -m src.gan --architecture dcgan --max-samples 20000 --epochs 30 --device auto
python scripts/plot_training_metrics.py
python scripts/build_gan_progress_grid.py
python scripts/evaluate_sample_diversity.py
```

The `temperature` value affects only sequential sampling, not training. State it in the report because it affects visual sharpness.

For the temperature ablation, use `scripts/compare_sampling_temperatures.py` so that all three grids come from the same trained checkpoint. Discuss the trade-off: lower temperature usually suppresses isolated pixel noise but may reduce sample diversity.

The additional 80-epoch MADE run and the recommended 60,000-image/50-epoch DCGAN run are optional final optimizations. If used, report their actual device and runtime; keep the previous 10,000/50 MADE and 20,000/30 DCGAN results as baselines for a fair comparison.

For GAN loss interpretation, do not expect both curves to decrease. Generator and discriminator losses compete: a rising or oscillating discriminator loss can mean the generator is becoming harder to distinguish, while a persistently strong discriminator together with repetitive samples suggests limited generator diversity. Always interpret the curves together with the fixed-noise sample grid.

## Appendix checklist

- student ID and name for every member;
- exact dataset sizes;
- hardware and selected device;
- Python/PyTorch versions;
- exact run commands;
- code/data link;
- note that the submitted shared folder is frozen after submission.

