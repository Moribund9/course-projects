# Instance Search with SIFT and Deep Region Descriptors

## Overview

This project retrieves 50 query instances from a gallery of 28,493 images. It compares classical local-feature matching with deep regional descriptors and produces ranked lists plus localization visualizations.

## Methods

- SIFT/RootSIFT descriptors, ratio test, RANSAC homography verification and geometric re-scoring
- ResNet-50 ImageNet-1K V2 global/region descriptors with multi-scale sliding windows
- Max-similarity pooling for instance-level ranking and predicted query boxes

## Results

- SIFT mAP@10: 0.98, P@10: 0.954
- ResNet-50 regional retrieval mAP@10: 1.00, P@10: 1.00

The gallery and query images are excluded. Place the course data in the paths described by `config.example.json`, then run `smoke_test.py` and `search.py`. The `results/` directory contains compact evaluation summaries and `assets/` contains selected report visualizations.
