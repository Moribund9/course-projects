# Assignment 2 · 第二轮实验

本页记录第二轮 V2 实验。后续强基线、六场景留出结果和当前提交候选见 [扩展实验记录](EXPERIMENTS_EXTENDED.md)。

## 目标和对照

V1 已在官方场景达到 21.39 dB 的平均全图 PSNR，比单尺度 SGBM 高 0.38 dB。三组图上，对应点落在右图视野外的已知像素占总像素约 9.0%，贡献了 V1 全图平方误差的 39.0%。第二轮检验两个问题。置信度和重投影误差能否解释 V1 的收益？从远处可靠匹配传播视差能否改善视野外区域？

| 对照 | 新输入或处理 | 要回答的问题 |
| --- | --- | --- |
| `rgb-only` | 给 CNN 左图 RGB 和融合视差，其余通道置零 | 基本的残差 CNN 能做到什么程度 |
| `no-confidence` | 在上一行基础上加回两个尺度相对融合图的视差差值 | 显式双尺度候选能增加多少收益 |
| `full`（V1，已训练） | 再加回两尺度的匹配置信度与重投影误差 | 这四张证据图在 CNN 端是否有增益 |
| `boundary-prior`（无需训练） | 边缘感知传播，按预设权重混合到融合视差 | 单独使用传播先验有多少收益 |
| `boundary`（V2） | 基于 V1 证据，加上传播候选、先验强度、越界风险，用 CNN 学习混合权重和局部修正 | 可学习的传播权重是否进一步降低误差 |

前三个 CNN 使用同一初始权重、网络尺寸、数据划分、裁剪采样、损失、优化器、训练预算和 seed 42。融合作为共同起点已经用过置信度，因此这组消融衡量的是**额外显式输入 CNN 的证据**。V2 有三个额外输入通道和一个额外输出通道。与 V1 的比较衡量 V2 整体改进。V2 与固定先验的比较衡量训练带来的额外收益。

## V2 方法

1. 以融合视差为起点。某尺度与融合结果的差值不超过 3 像素时，其置信度才可用于支持这个像素。支持置信度达到 0.30 的像素作为传播种子，种子初始代价为 `8 × (1 − confidence)`。
2. 在左图的行和列上传播种子，分别计算先水平后垂直及先垂直后水平两类路径。每跨一个像素，代价为 `1 + 20 × mean(abs(RGB_a − RGB_b))`，RGB 已归一化至 0–1。选择累计代价较低的种子视差。较强颜色边缘提高跨边界传播的代价。
3. 候选视差超过当前横坐标时，右图对应点可能越界。将超出量除以 32 并截断到 0–1 得到风险 `r`。先验强度为 `clip(1 − c/0.30, 0, 1) × exp(−C/128) × (0.35 + 0.65r)`，其中 `c` 是局部置信度，`C` 是传播代价。可靠像素的先验强度为零。固定先验使用一半先验强度作为混合权重。V2 用 Sigmoid 输出学习在 0 至先验强度之间的混合权重，并保留 ±32 像素的局部残差。其第 0 轮输出与固定先验相同。

训练和推理中的先验只依赖左右图产生的特征。真值用于外部训练的监督和独立评估。局部残差的感受野仍是 33 × 33，传播候选可来自更远位置。

## 1. 手动训练

当前机器已准备好 11 份边界特征，约 847 MiB，目录为 `data/cache-boundary/`。迁移到新机器时，在原始外部 ZIP 已就位的情况下运行 `python -m stereo_assignment prepare --with-boundary`。

```powershell
conda activate cs5187
cd D:\Projects\VisionAndImage\Assignment\assignment2
python -m stereo_assignment train --variant rgb-only --device cuda --epochs 20 --seed 42 --run runs/ablation-rgb
python -m stereo_assignment train --variant no-confidence --device cuda --epochs 20 --seed 42 --run runs/ablation-no-confidence
python -m stereo_assignment train --variant boundary --device cuda --epochs 20 --seed 42 --run runs/boundary-v2
```

每条命令默认每轮 100 步、batch size 为 8、裁剪尺寸为 128。每个运行目录都有 `metrics.csv`、`settings.json` 和 `best.pt`。V1 已有的 `runs/refiner/best.pt` 可直接复用。若需要重跑某组，在 `--run` 中使用新的目录名。

## 2. 在外部验证集比较

```powershell
python -m stereo_assignment evaluate --split validation --method refined --device cuda --checkpoint runs/ablation-rgb/best.pt
python -m stereo_assignment evaluate --split validation --method refined --device cuda --checkpoint runs/ablation-no-confidence/best.pt
python -m stereo_assignment evaluate --split validation --method refined --device cuda --checkpoint runs/boundary-v2/best.pt
```

三条验证命令已跑完。选模指标 `PSNR from mean scene known-pixel MSE` 先分别计算各场景有效像素 MSE，再平均并换算为 PSNR，也是保存 `best.pt` 的口径。右视野外 RMSE 取自 `regions.csv` 的 `pooled,outside_right_view` 行。完整结果在 `results/validation/`。

| 方法 | 外部主指标（dB） | 右视野外 RMSE（px） |
| --- | ---: | ---: |
| 双尺度融合 | 17.9833 | 36.73 |
| V1，已有检查点 | 19.1125 | 31.00 |
| 固定边界先验，第 0 轮 V2 | 19.0911 | 31.20 |
| RGB + 融合视差 | 18.7951 | 32.45 |
| 无显式置信度与重投影误差 | 18.8433 | 31.65 |
| V2，训练后 | **20.2885** | **25.92** |

增加显式双尺度视差候选带来 0.05 dB，随后增加置信度和重投影误差带来 0.27 dB。V2 比 V1 高 1.18 dB，比固定先验高 1.20 dB。以该外部验证结果固定第 20 轮 V2 为提交版本，随后评估官方三组。

## 3. 固定方案后评估官方三组

官方三组已评估，以下命令可用于复现。权重记录了训练变体，推理时自动选择对应输入。

```powershell
python -m stereo_assignment evaluate --method refined --device cuda --checkpoint runs/refiner/best.pt --output results/official-comparison/v1
python -m stereo_assignment evaluate --method boundary-prior --output results/official-comparison/boundary-prior
python -m stereo_assignment evaluate --method refined --device cuda --checkpoint runs/boundary-v2/best.pt --output results/official-comparison/v2
```

| 方法 | Art 全图 PSNR（dB） | Dolls 全图 PSNR（dB） | Reindeer 全图 PSNR（dB） | 三场景平均（dB） | 右视野外 RMSE（px） |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 19.91 | 21.80 | 22.46 | 21.39 | 46.04 |
| 固定先验 | 20.23 | 21.88 | 22.72 | 21.61 | 42.38 |
| V2 | **21.21** | **22.55** | **23.30** | **22.35** | **36.55** |

V2 比 V1 的平均全图 PSNR 高 0.96 dB，右视野外 RMSE 降低 20.6%。该区域的 MAE 为 19.83 像素，高于固定先验的 18.13 像素。结论应同时报告这两个误差指标。

`psnr.csv` 保持全图与有效像素两种 PSNR。`regions.csv` 包含逐场景和 `pooled` 汇总的 MAE、RMSE 与 PSNR。汇总行将区域内像素一起计算。

- `outside_right_view` 是真值已知且 `x − d < 0` 的像素。它覆盖右视野外区域。
- `in_bounds_near_disparity_edge` 是其余已知像素中，图像范围内的 5 × 5 邻域真值均已知且视差跨度至少 8 像素的像素。
- `other_known` 是其余已知像素。`unknown_reference` 单独报告数量。

报告的官方局部图已生成。[Art 改善示例](results/figures/official-gain.png)和 [Reindeer 退化示例](results/figures/official-failure.png)均为观察到误差差异后选出的示例。定量结论按完整场景计算。

```powershell
python -m stereo_assignment compare --scene Art --roi 0 600 240 145 --result V1=results/official-comparison/v1 --result "Fixed prior=results/official-comparison/boundary-prior" --result V2=results/official-comparison/v2 --output results/figures/official-gain.png
python -m stereo_assignment compare --scene Reindeer --roi 0 0 240 145 --result V1=results/official-comparison/v1 --result "Fixed prior=results/official-comparison/boundary-prior" --result V2=results/official-comparison/v2 --output results/figures/official-failure.png
```

所有视差图的显示范围固定在 0–255 像素，误差图显示 0–32 像素，超过 32 的误差统一显示在色条上限。紫色标记真值未知区域。训练前的外部验证示例在 `results/validation/figures/`。`plastic-left-gain.png` 是固定先验相对融合改善明显的局部，`plastic-left.png` 展示了先验引入局部误差的区域。定量结论按完整场景计算。

以下命令用于复现本轮仅用 V2 的打包流程。项目最终候选的打包命令见 [扩展实验记录](EXPERIMENTS_EXTENDED.md)。

```powershell
python -m stereo_assignment package --results results/official-comparison/v2 --report report.pdf --output submission.zip
```
