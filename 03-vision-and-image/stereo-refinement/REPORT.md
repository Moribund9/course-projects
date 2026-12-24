CS5187 Vision and Image · Assignment 2

# Boundary-Aware Stereo Refinement with Visibility-Guided Fusion

**Project author** · personal identifiers removed for public repository

## Abstract

A stereo matcher must sometimes assign a disparity even though the corresponding point is hidden or lies outside the right image. I start from semi-global block matching and propagate reliable disparities into weakly supported regions. A small convolutional network learns how much of the propagated estimate to retain at each pixel. The final prediction blends this refined result with a weighted least-squares estimate using the predicted right-image coordinate. Across Art, Dolls and Reindeer, the resulting maps averaged 23.62 dB in full-image PSNR, compared with 22.87 dB for the weighted least-squares baseline. Learning the propagation weight raised mean PSNR by 0.20 dB in a three-seed comparison on six additional scenes. On those same scenes, equal blending of the two final candidates performed better than visibility-guided blending. The experiments distinguish the benefit of learning how to use a propagated disparity from the effect of weighting the two final estimates near the image boundary.

## 1. Introduction

The assignment requires a dense left-view disparity map from two rectified images. Corresponding points lie on the same row, so the disparity is their horizontal coordinate difference, **d = xL − xR**, in pixels. The inputs are `view1.png` and `view5.png`. The result is aligned with `view1.png` and compared with `disp1.png` at the original resolution.

A patch on a smooth surface may match several locations along a row. Near a depth discontinuity, part of a patch may be visible in one camera only. There is also a simple geometric failure case. A left pixel with coordinate *x* and disparity *d* has no corresponding sample within the right image if *x − d* is negative. A dense estimator needs a fallback in each case, but the available evidence differs. For instance, bringing forward a reliable disparity can help on a broad uniform surface and carry the wrong disparity across a foreground edge.

The method uses two decisions at different points in the pipeline. Inside the learned refiner, a per-pixel gate controls how much a disparity propagated from elsewhere in the image can change the estimate. At the output, a separate geometric rule controls how much of the refined map to use near the right-view boundary. A fixed-gate refiner tests the first decision, and a fixed 50:50 blend tests the second.

## 2. Related Work

Semi-global matching aggregates matching costs along multiple paths to encourage spatially coherent disparities [1]. The implementation here uses OpenCV's semi-global block matching (SGBM) [2]. OpenCV also provides a confidence-weighted least-squares (WLS) filter that uses the left image to guide disparity smoothing [3]. WLS is a useful comparison because it already addresses weak matches and discontinuities through post-processing. The project retains it as one of the two final estimates.

RAFT-Stereo uses recurrent updates with a multilevel architecture to refine a stereo disparity field [4]. I use the authors' pretrained SceneFlow checkpoint as a separate comparison [5]. It provides a reference for how much accuracy a stronger learned matcher can deliver on these stereo pairs.

## 3. Method

![Overview of the submitted stereo refinement pipeline.](results/figures/method-pipeline.png)

**Figure 1.** The pipeline first builds two-scale confidence evidence, then carries reliable disparities across low-support regions. The refiner learns a local correction and a gate for the propagated candidate. The final visibility rule blends this output with WLS using the estimated right-image coordinate.

### 3.1 Initial disparities and confidence

The color SGBM baseline uses 256 disparity candidates at full resolution and a 5 × 5 block. Images are padded on the left before matching so that the disparity search does not discard an entire strip of the original image. After cropping the padding, a match is marked invalid if its disparity is negative or its right-image coordinate is outside the frame. The baseline fills gaps along each row using the smaller disparity from the nearest available match on either side. This favors the background when the gap falls beside a foreground object.

The refinement branch runs forward and reverse matching at full and half resolution. It uses 128 candidates at half resolution and rescales the resulting disparities by the width ratio when returning to the original grid. For a valid forward match, let *eLR* be its absolute disagreement with the reverse disparity sampled at the projected coordinate. Let *eRGB* be the mean absolute color difference after warping the right image, normalized to [0, 1] and averaged in a 3 × 3 neighborhood. The confidence is

$$c = exp(−eLR / 2 − 4eRGB).  (1)$$

A match without a valid reverse sample has zero confidence. At each pixel, the full- and half-resolution estimates are weighted by twice the full-resolution confidence and by the half-resolution confidence, respectively. If they differ by at most 3 px, the output is their weighted mean. Otherwise, the candidate with the greater weight is used. If both confidences are below 0.05, the full-resolution estimate is kept. The resulting disparity is denoted *d0*.

### 3.2 Propagation and learned correction

A scale can support *d0* only if its disparity agrees with *d0* within 3 px. The larger of the two qualifying confidences gives the seed confidence *c0*. A pixel with *c0* ≥ 0.30 can seed propagation, with initial cost 8(1 − *c0*). The cost of a step between neighboring pixels *p* and *q* is one plus 20 times their mean absolute RGB difference on a 0–1 scale. A sweep along rows followed by columns proposes one path to each pixel. A second sweep in the opposite axis order proposes another. The least-cost path gives the propagated disparity *dp* and its total cost *C*. A candidate can therefore arrive from beyond the local network's receptive field.

The prior's support *s* is greatest when the original match is weak, the propagation path is cheap, and *dp* projects the pixel outside the right view. In the following expression, *clip* limits its argument to [0, 1]. The border risk *b* and the support are zero when no finite path is available.

$$b = clip((dp − x) / 32),     s = clip(1 − c0 / 0.30) × exp(−C / 128) × (0.35 + 0.65b).  (2)$$

The refiner, called V2, takes 13 channels. They are *d0*, the two candidate offsets from *d0*, two confidence maps, two reprojection errors, the left RGB image, the propagated offset, *s*, and *b*. Disparities and offsets are normalized by 255 at the network input. Four 3 × 3 layers use 24 channels, SiLU activations and dilations of 1, 2, 4 and 8. A final 3 × 3 layer returns the local correction logit *u* and gate logit *g*. Disparities in the output equation are in pixel units.

$$dV = d0 + s × sigmoid(g) × (dp − d0) + 32 × tanh(u).  (3)$$

The 33 × 33 receptive field sets the spatial extent of the learned correction. Propagation supplies a longer-range candidate whose influence the network can reduce. The matched fixed-gate control uses the same network and trains the local correction while holding the gate coefficient at 0.5.

### 3.3 Visibility-guided blending

The classical branch applies OpenCV's WLS filter [3] to the left and right SGBM disparities with λ = 8,000 and color sigma = 1.5. Let *dW* and *dVq* be the 8-bit encodings of the WLS and V2 estimates. The final blend uses the horizontal coordinate *x − dW* estimated by WLS.

$$w = α × clip((x − dW) / 16),     dH = dW + w × (dVq − dW).  (4)$$

WLS supplies the output when the estimated coordinate is zero or negative. The V2 weight then rises linearly until the coordinate reaches 16 px, after which the weight remains at α. The ramp avoids an abrupt change at the frame boundary. An estimate inside the frame may still belong to an occluded surface. The fixed 50:50 comparison sets *w* to 0.5 everywhere. I compared α values of 0.25, 0.50, 0.75 and 1.00 on the validation split and kept 0.50. The scores at 0.50 and 0.75 were only 0.0022 dB apart (21.3111 and 21.3089 dB).

## 4. Experimental Setup

### 4.1 Data and model selection

**Table 1.** Scene assignments. The six-scene holdout was used only for evaluation.

| Role | Middlebury scenes |
| --- | --- |
| Training, 2006 | Aloe, Baby1, Bowling1, Cloth1, Flowerpots, Lampshade1, Midd1, Monopoly |
| Validation, 2006 | Plastic, Rocks1, Wood1 |
| Holdout, 2005 and 2006 | Books, Laundry, Moebius, Baby2, Bowling2, Cloth2 |
| Course evaluation, 2005 | Art, Dolls, Reindeer |

The Middlebury 2005 and 2006 stereo collections were released alongside work by Hirschmüller and Scharstein [6]. Table 1 lists the scenes used from these releases [7], [8]. The refiner was trained with AdamW at a learning rate of 0.0003 for 20 epochs of 100 updates, with eight patches per update. Each patch has a 128 × 128 supervised center and a 16-pixel context on every side. The training loss averages squared disparity error over known pixels after dividing the pixel error by 32. Each run retains the checkpoint with the lowest average known-pixel MSE across the three validation scenes. The submitted model uses epoch 20 from seed 42. The six holdout scenes were excluded from training, checkpoint selection and blend-weight selection. RAFT-Stereo was evaluated on the same input pairs at their native resolution with 32 recurrent updates and no project fine-tuning.

### 4.2 PSNR and regional errors

Predictions are clipped to [0, 255], rounded and saved as one-channel PNGs. In the full-resolution Middlebury 2005 and 2006 references, intensity equals disparity in pixels and zero denotes unknown disparity [7], [8]. Scores are computed from the saved PNG pixel values, with PSNR equal to 10 log10(255² / MSE). The main table reports both full-image PSNR and known-pixel PSNR, the latter computed only where the reference is positive. The mean of the scene PSNR values is used for the full-image summary. For checkpoint selection, known-pixel MSE is averaged across scenes before conversion to dB.

For the regional analysis, I use the reference coordinate *x − dGT* to identify known pixels outside the right view. After inference, I pool squared errors across those pixels and take the square root of their mean. This uses the reference disparity only for scoring.

## 5. Results

### 5.1 Assignment scenes and external holdout

![Full-image PSNR comparison on the official scenes and the six-scene holdout.](results/figures/psnr-comparison.png)

**Figure 2.** The left panel reports the saved-PNG PSNR for each official scene. The right panel compares the official mean with the holdout mean. The holdout exposes the trade-off between the submitted visibility rule and equal blending.

**Table 2.** Official-scene PSNR in dB. Each scene cell gives full-image / known-pixel PSNR. The final column is the arithmetic mean of the full-image scores.

| Method | Art | Dolls | Reindeer | Mean full |
| --- | ---: | ---: | ---: | ---: |
| SGBM | 19.49 / 20.14 | 21.16 / 23.08 | 22.38 / 24.37 | 21.01 |
| Two-scale confidence fusion | 19.42 / 20.06 | 21.22 / 23.19 | 22.17 / 24.14 | 20.94 |
| Local residual refiner (V1) | 19.91 / 20.62 | 21.80 / 24.04 | 22.46 / 24.53 | 21.39 |
| Fixed propagation prior | 20.23 / 21.03 | 21.88 / 24.29 | 22.72 / 25.06 | 21.61 |
| Propagation and learned refiner (V2) | 21.21 / 22.21 | 22.55 / 25.45 | 23.30 / 26.04 | 22.35 |
| SGBM + WLS | 22.16 / 23.58 | 23.84 / 28.99 | 22.63 / 25.13 | 22.87 |
| Fixed 50:50 blend | 22.98 / 24.66 | 23.80 / 28.58 | 23.59 / 26.78 | 23.45 |
| **Visibility-guided blend** | **22.82 / 24.45** | **24.43 / 30.94** | **23.62 / 26.89** | **23.62** |
| RAFT-Stereo (SceneFlow weights) | 26.78 / 33.10 | 24.14 / 29.48 | 26.45 / 37.45 | 25.79 |

The visibility-guided blend improved on WLS on all three assignment images. Reindeer showed the largest full-image increase, at 0.99 dB. The fixed blend had the best project result on Art, and RAFT-Stereo led on Art and Reindeer. Dolls was the only scene on which the visibility-guided blend outscored RAFT-Stereo, by 0.28 dB in full-image PSNR.

**Table 3.** Blending and generalization. Out-of-view RMSE is pooled across the assignment scenes. The holdout column averages six full-image PSNR values.

| Method | Holdout PSNR (dB) | Assignment out-of-view RMSE (px) |
| --- | ---: | ---: |
| SGBM + WLS | 21.01 | 22.32 |
| V2 | 21.18 | 36.55 |
| Fixed 50:50 blend | 21.77 | 23.97 |
| **Visibility-guided blend** | **21.56** | **21.50** |
| RAFT-Stereo (SceneFlow weights) | 24.70 | 16.13 |

The final rule reduced the assignment's out-of-view RMSE by 2.47 px relative to the fixed blend. In the six-scene holdout it lost 0.21 dB in full-image PSNR and its out-of-view RMSE rose from 32.13 px to 33.65 px. The result on the assignment images therefore depends on how the two estimates behave in a particular set of scenes.

### 5.2 Which input and propagation choices helped?

The validation PSNR for V1 was 18.80 dB when the network saw RGB and the fused estimate. Adding the two scale offsets raised it to 18.84 dB. Adding the confidence and reprojection maps raised it to 19.11 dB. All three variants start from the same confidence-weighted fusion, so this comparison measures the effect of making these features explicit in the CNN input.

On the six-scene holdout, adding fixed propagation increased mean full-image PSNR from 20.17 to 20.73 dB with unit spatial cost and to 20.68 dB with color-aware cost. The two pooled out-of-view RMSE values were 50.13 and 50.94 px, respectively, compared with 58.38 px without propagation. Propagation improved both measures. The color penalty scored slightly worse than the simpler unit cost.

### 5.3 Learned versus fixed propagation weights

The paired comparison holds the input channels, network architecture, initialization within each seed, patch sequence and training budget constant. Both models learn the local residual. Each checkpoint is selected on the same three validation scenes, then evaluated on the six-scene holdout. Table 4 gives the differences from the fixed-gate run for each seed.

**Table 4.** Learned minus fixed propagation gate. Positive PSNR and negative RMSE differences indicate improvement.

| Seed | Validation ΔPSNR (dB) | Holdout ΔPSNR (dB) | Holdout Δout-of-view RMSE (px) |
| --- | ---: | ---: | ---: |
| 42 | −0.02 | +0.25 | −1.77 |
| 137 | +0.28 | +0.23 | −2.62 |
| 2026 | −0.19 | +0.13 | −0.76 |
| **Mean paired change** | **+0.02** | **+0.20** | **−1.72** |

The full-image PSNR and out-of-view RMSE improved for all three seeds on the holdout. Only one seed improved validation PSNR, where the mean change was +0.02 dB. The runs share the same scenes, so the three pairs measure sensitivity to training seed on these particular splits.

### 5.4 Error maps near disparity boundaries

The crops were selected after inspecting the error maps. On Reindeer, blending narrows the two components' error bands around the edge. On Art, blending increases error along an edge that WLS alone estimates accurately.

![Reindeer crop showing lower error around a disparity edge.](results/figures/hybrid-gain.png)

**Figure 3. Reindeer.** On known pixels whose reference matches lie inside the right image, crop RMSE was 8.27 px for WLS, 8.09 px for V2 and 3.02 px for the visibility-guided blend.

![Art crop showing an edge where WLS yields lower error.](results/figures/hybrid-failure.png)

**Figure 4. Art.** Under the same mask, crop RMSE was 2.78 px for WLS, 16.91 px for V2 and 8.56 px for the visibility-guided blend. Both figures show disparity on a shared 0–255 px scale. Absolute error is displayed up to 32 px. Purple denotes unknown reference disparity.

## 6. Discussion

The visibility-guided blend reached 21.50 px RMSE across 411,992 known out-of-view pixels on the assignment scenes (Table 3). At in-bounds disparity edges, it scored 23.32 px RMSE and the fixed blend scored 23.28 px. Here an edge pixel has a fully known 5 × 5 reference neighborhood spanning at least 8 px of disparity. The two blends differ only where WLS projects the pixel less than 16 px from the right image's left border or beyond it.

I tested three rules with frozen RAFT-Stereo weights and scored each on separate confirmation scenes after selection. The low-texture test used six public training scenes from Middlebury Eval3 at quarter resolution [9]. Eval3 draws mainly on the 2014 structured-light captures [10].

**Table 5.** Follow-up tests with RAFT-Stereo. The final column gives the change in mean full-image PSNR against native-resolution RAFT on the named split.

| Candidate | Confirmation split | ΔPSNR (dB) |
| --- | --- | ---: |
| Confidence blend with WLS and V2 | Six-scene holdout | −0.010 |
| Protected 1.25× inference | Seven additional Middlebury 2006 scenes | −0.356 |
| Low-texture protection | Six quarter-resolution Eval3 scenes | +0.031 |

Confidence fusion raised known-pixel PSNR by 0.074 dB, while full-image PSNR declined. Protected 1.25× inference kept native-resolution RAFT near the frame boundary. In a selected smooth crop from Midd2, it raised in-bounds RMSE from 4.58 to 34.27 px. The low-texture rule used grayscale variation and disagreement between scales to decide when to retain the native estimate. Its known-pixel PSNR fell by 0.121 dB and low-texture RMSE rose by 0.44 px, with a marked regression on Vintage. All three candidates fell short of the prespecified 0.05 dB minimum full-image gain.

## 7. Conclusion

Learning the propagation weight reduced out-of-view error for each seed on the six-scene holdout. The right-coordinate blend improved PSNR over WLS on all three assignment images, while equal blending did better on the holdout. The Art and Midd2 errors show the limits of a frame-boundary rule when the wrong match lies inside the image.

## References

[1] H. Hirschmüller, “Stereo processing by semiglobal matching and mutual information,” *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 30, no. 2, pp. 328–341, Feb. 2008. [10.1109/TPAMI.2007.1166](https://doi.org/10.1109/TPAMI.2007.1166)

[2] OpenCV, “cv::StereoSGBM Class Reference,” *OpenCV 4.13.0 Documentation*. [Online](https://docs.opencv.org/4.13.0/d2/d85/classcv_1_1StereoSGBM.html)

[3] OpenCV, “Disparity map post-filtering,” *OpenCV 4.13.0 Documentation*. [Online](https://docs.opencv.org/4.13.0/d3/d14/tutorial_ximgproc_disparity_filtering.html)

[4] L. Lipson, Z. Teed, and J. Deng, “RAFT-Stereo: Multilevel recurrent field transforms for stereo matching,” in *Proc. Int. Conf. 3D Vision (3DV)*, 2021, pp. 218–227. [10.1109/3DV53792.2021.00032](https://doi.org/10.1109/3DV53792.2021.00032)

[5] L. Lipson, Z. Teed, and J. Deng, *RAFT-Stereo source code and pretrained models*, GitHub, commit 6e93ed2. [Repository](https://github.com/princeton-vl/RAFT-Stereo/tree/6e93ed2169bd858dbb43033988563f3b0bb49506)

[6] H. Hirschmüller and D. Scharstein, “Evaluation of cost functions for stereo matching,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2007, pp. 1–8. [10.1109/CVPR.2007.383248](https://doi.org/10.1109/CVPR.2007.383248)

[7] Middlebury College, “2005 Stereo datasets with ground truth,” *Middlebury Stereo Vision*. [Dataset](https://vision.middlebury.edu/stereo/data/scenes2005/)

[8] Middlebury College, “2006 Stereo datasets with ground truth,” *Middlebury Stereo Vision*. [Dataset](https://vision.middlebury.edu/stereo/data/scenes2006/)

[9] D. Scharstein and H. Hirschmüller, “Middlebury Stereo Evaluation, Version 3,” *Middlebury Stereo Vision*. [Benchmark](https://vision.middlebury.edu/stereo/submit3/)

[10] D. Scharstein, H. Hirschmüller, Y. Kitajima, G. Krathwohl, N. Nešić, X. Wang, and P. Westling, “High-resolution stereo datasets with subpixel-accurate ground truth,” in *Proc. German Conf. Pattern Recognit. (GCPR)*, 2014, pp. 31–42. [10.1007/978-3-319-11752-2_3](https://doi.org/10.1007/978-3-319-11752-2_3)

**Assistance disclosure.** OpenAI Codex assisted with implementation, evaluation and report editing. The student ran the training jobs.

