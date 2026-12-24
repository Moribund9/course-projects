# Vision and Image Projects

This directory contains coursework on visual retrieval, stereo disparity refinement, and image restoration under spatially varying noise.

## Projects

### Instance search

The `instance-search/` project retrieves 50 query instances from a gallery of 28,493 images. It compares SIFT and RootSIFT matching with ratio tests, RANSAC homography verification, and a ResNet-50 regional descriptor pipeline with multi-scale windows.

Recorded results are mAP@10 = 0.98 for SIFT and mAP@10 = 1.00 for the ResNet-50 regional pipeline.

### Boundary-aware stereo refinement

The `stereo-refinement/` project estimates dense disparity from rectified stereo pairs. It combines SGBM and WLS baselines with confidence fusion, disparity propagation, a PyTorch residual refiner, and visibility-guided blending.

On the documented Art, Dolls, and Reindeer scenes, the visibility-guided method reaches 23.62 dB mean full-image PSNR compared with 22.87 dB for the SGBM + WLS baseline. Holdout, ablation, and out-of-view analyses are included in the project reports.

### Spatially varying noise image denoising

The `spatial-denoising/` project studies the effect of spatial noise maps on restoration using BSD68, Set12, and PolyU. It compares FFDNet, DnCNN-B, DRUNet, and BM3D under synthetic and real-camera noise conditions.

Under the documented BSD68 cosine-noise setup, an aligned local noise map improves mean PSNR over a global RMS map by 2.53 dB at amplitude 0.4 and 4.42 dB at amplitude 0.7.

## Reproduction notes

Each project contains its own protocol, dependencies, scripts, and compact result summaries. Image datasets, pretrained weights, and generated caches are excluded. Follow the project-specific instructions and provide data through local configuration or environment variables.
