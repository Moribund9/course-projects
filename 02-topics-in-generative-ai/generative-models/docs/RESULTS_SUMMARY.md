# Latest optimized run: report notes

This file records the latest verified artifacts so the report can cite exact settings instead of relying on memory.

## Settings and runtime

| Model | Data | Epochs | Hidden / architecture | Sampling temperature | Device | Training time |
|---|---:|---:|---|---:|---|---:|
| FVSBN | 10,000 binarized images | 30 | strictly lower-triangular pixel dependency | 0.8 | MPS | 6.81 s |
| MADE | 10,000 binarized images | 80 | two masked hidden layers, 512 units | 0.8 | MPS | 20.67 s |
| DCGAN | 20,000 original MNIST images | 30 | convolutional generator/discriminator | n/a | MPS | 192.85 s |

The final DCGAN command has now been completed with 20,000 original images and 30 epochs. The earlier 10,000-image/15-epoch run is retained as an architecture/early-training comparison. An additional 60,000-image/50-epoch DCGAN run was also completed: training time was about 1,062 s, G loss ended at about 2.46, and D loss at about 0.50. It produced recognizable digits but did not clearly improve diversity over the 20,000/30 baseline; later samples still show repeated styles. The optimized MADE was trained for 80 epochs; temperature 0.8 was selected for the final grid after comparing 1.0, 0.8, and 0.7 on the same checkpoint.

The optimized 80-epoch MADE run was rerun successfully on MPS and the top-level history, checkpoint, sample grid, runtime table, and derived figures now refer to that run. The DCGAN 60,000/50 run was also verified on MPS.

## Observed learning curves

- FVSBN BCE decreases smoothly from approximately 0.519 to 0.197.
- MADE BCE decreases smoothly from approximately 0.542 to 0.113 after 80 epochs and is the better likelihood fit of the two binarized models.
- DCGAN generator loss is adversarial and non-monotonic (`4.486 → 1.912`); discriminator loss settles after an initial transient rather than diverging (`0.097 → 0.629`).
- In the 60,000/50 DCGAN run, G loss decreases overall from about 3.08 to 2.46 but fluctuates, while D loss remains around 0.45–0.67. This is a plausible adversarial equilibrium pattern, not a conventional monotonic optimization curve.

Do not compare the absolute magnitude of GAN loss to BCE as if they were the same metric. Use the separate panels in `outputs/figures/loss_and_runtime.png`.

## Qualitative result interpretation

- FVSBN produces diverse but noisy binary samples, which is expected from a simple pixel-wise dependency model.
- MADE produces sharper strokes than the earlier 20-epoch/256-hidden baseline, but isolated pixel noise remains and should be discussed as a limitation of raster-scan Bernoulli sampling.
- DCGAN produces more varied and recognizable digit-like images than the previous MLP baseline. Early samples are noise, and later samples develop strokes. The final grid should still be inspected for class imbalance and mode collapse rather than described as perfect.

## Completed ablations

- MADE hidden=256, 20 epochs: final BCE approximately 0.202.
- MADE hidden=512, 50 epochs: final BCE approximately 0.128; the sample grid is visibly sharper.
- FVSBN 5,000 images, 20 epochs: final BCE approximately 0.277.
- FVSBN 10,000 images, 30 epochs: final BCE approximately 0.197; the larger dataset gives a better fit.
- MLP GAN and DCGAN were both run for 15 epochs on 10,000 original images. The DCGAN grid is visibly more structured and diverse, so it is the preferred final architecture.
- The final DCGAN run used 20,000 images and 30 epochs. It produces recognizable digits with broader variation, although some styles remain more frequent than others; discuss this as mild mode-collapse risk rather than claiming perfect coverage.

## Fair ablation interpretation

The corrected comparisons now hold epochs fixed:

- FVSBN: 5,000 vs 10,000 images, both at 30 epochs; final BCE is approximately 0.247 vs 0.197.
- MADE: hidden=256 vs hidden=512, both at 50 epochs; final BCE is approximately 0.154 vs 0.128.
- GAN: MLP vs DCGAN, both at 10,000 images and 15 epochs; the DCGAN samples are visibly more structured and diverse.

## Diversity diagnostic

`outputs/histories/sample_diversity.json` reports the mean pairwise pixel L1 distance for the 20-image grids. This is a transparent diagnostic, not a substitute for FID or a classifier-based score. Use it together with the sample grids and state its limitation.

## Report evidence files

- `outputs/figures/loss_and_runtime.png`
- `outputs/figures/gan_progress_5x4.png`
- `outputs/samples/fvsbn/final_grid.png`
- `outputs/samples/autoregressive/final_grid.png`
- `outputs/samples/gan/final_grid.png`
- `outputs/histories/fvsbn.json`
- `outputs/histories/autoregressive.json`
- `outputs/histories/gan.json`
- `outputs/histories/sample_diversity.json`
- `outputs/figures/ablation_summary.png`
- `outputs/figures/made_temperature_comparison.png`
- `outputs/reproducibility_table.md`

