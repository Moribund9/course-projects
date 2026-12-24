# Assignment 2 · 强基线、泛化与门控消融

## 已完成的补充实验

本轮增加了三种证据。SGBM + WLS 提供更强的经典对照。六个留出场景检验外部泛化。三个随机种子的同架构固定门控对照用于识别 V2 的学习门控贡献。

### 实验划分

- 原有八个 Middlebury 2006 训练场景与三个验证场景保持原划分。
- 留出集固定为 Books、Laundry、Moebius（2005）以及 Baby2、Bowling2、Cloth2（2006）。初始候选 Computer、Drumsticks 和 Dwarves 的公开 ZIP 只有左右图，读取真值时即被排除。六组均在跑分前确定，均未参与训练或模型选择。[Middlebury 2005 FullSize](https://vision.middlebury.edu/stereo/data/scenes2005/FullSize/zip-2views/) · [Middlebury 2006 FullSize](https://vision.middlebury.edu/stereo/data/scenes2006/FullSize/zip-2views/)
- 官方测试仍是 Art、Dolls、Reindeer。以下是已看过 V2 成绩之后的补充评估。混合权重只用原外部验证集选择。随后评估官方三组与六组留出图像。

### 强基线与最终候选

OpenCV WLS 对 SGBM 左右视差进行置信度加权的边缘保持滤波。参数为 `lambda=8000` 和 `sigmaColor=1.5`。WLS 与 V2 的 8 位预测分别记为 `d_W` 和 `d_V`。混合版估计 WLS 对应点在右图的坐标 `x − d_W`，使用 `w = α × clip((x − d_W)/16, 0, 1)` 并输出 `d_W + w × (d_V − d_W)`。右坐标越界时采用 WLS，右坐标达到 16 像素时用满额的 V2 权重。这个规则不能判别所有右图范围内的遮挡。固定 50:50 对照在每个位置都使用同一权重。[OpenCV WLS 参考流程](https://docs.opencv.org/4.13.0/d3/d14/tutorial_ximgproc_disparity_filtering.html)

验证网格为 `α ∈ {0.25, 0.50, 0.75, 1.00}`，过渡宽度固定为 16 像素。外部验证选模指标按场景平均有效像素 MSE 后换算成 PSNR。可见性混合的 0.50 与 0.75 分别为 21.3111 与 21.3089 dB，选择 0.50。两者十分接近。

| 方法 | 外部验证选模 PSNR（dB） | 六场景留出平均全图 PSNR（dB） | 六场景留出选模口径 PSNR（dB） | 官方平均全图 PSNR（dB） | 官方右视野外 RMSE（px） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单尺度 SGBM | — | 20.08 | 21.54 | 21.01 | — |
| SGBM + WLS | 19.71 | 21.01 | 23.97 | 22.87 | 22.32 |
| V2 | 20.29 | 21.18 | 23.75 | 22.35 | 36.55 |
| 固定 50:50 混合 | 21.20 | **21.77** | **25.50** | 23.45 | 23.97 |
| 可见性混合 | **21.31** | 21.56 | 25.21 | **23.62** | **21.50** |

| 官方场景 | WLS 全图 / 有效（dB） | 固定混合全图 / 有效（dB） | 可见性混合全图 / 有效（dB） |
| --- | ---: | ---: | ---: |
| Art | 22.16 / 23.58 | 22.98 / 24.66 | 22.82 / 24.45 |
| Dolls | 23.84 / 28.99 | 23.80 / 28.58 | 24.43 / 30.94 |
| Reindeer | 22.63 / 25.13 | 23.59 / 26.78 | 23.62 / 26.89 |

可见性混合比 WLS 的官方平均全图 PSNR 高 **0.75 dB**，三张均有收益，比原始 SGBM 高 **2.61 dB**。固定混合在留出集上更高，且该集的视野外 RMSE 为 32.13 px，可见性混合为 33.65 px。对可见性规则的优势应限定到实际改善的集合与指标。当前提交候选是用外部验证选定的可见性混合，使用原有 V2 第 20 轮、seed 42 的检查点。候选评分可从 `results/hybrid/psnr.csv` 与 `regions.csv` 复算。

### 区分传播、颜色代价与学习门控

| 方法 | 六场景留出平均全图 PSNR（dB） | 六场景右视野外 RMSE（px） |
| --- | ---: | ---: |
| 双尺度融合 | 20.17 | 58.38 |
| 固定传播，单位空间代价 | 20.73 | 50.13 |
| 固定传播，颜色边缘代价 | 20.68 | 50.94 |
| V1 | 20.60 | 52.81 |
| V2 | 21.18 | 44.42 |

两个固定传播方法均优于不传播的融合。颜色代价的固定版本在留出集上略低于单位空间代价版本，因此暂时不把颜色代价本身写成收益来源。V2 在六个留出场景中有五个的全图 PSNR 高于 V1，Baby2 从 24.24 降到 23.84 dB。图像和分数均在 `results/holdout/`。

[Reindeer 改善示例](results/figures/hybrid-gain.png)中，已知且真值右坐标在图内的像素，局部 RMSE 为 WLS 8.27、V2 8.09、可见性混合 3.02 px。[Art 退化示例](results/figures/hybrid-failure.png)中，同一范围的局部 RMSE 为 2.78、16.91、8.56 px。两张图均在看过误差图后选出，用于解释局部现象。

## 固定与可学习门控的三种子对照

`boundary-fixed` 与 `boundary` 共享 13 通道输入、CNN 主体、双通道输出、初始化、样本、优化器和训练预算。固定版把混合系数设为 0.5，仍训练局部残差分支，保留相同形状的门控输出层。这样对照只移除门控对预测的影响。原来的 `runs/boundary-v2` 用于 seed 42 的学习版。五次补训均已完成，三个种子对应的检查点按原验证集各自选择。

| Seed | 最佳轮次 学习 / 固定 | 验证选模 PSNR 学习 / 固定（dB） | 留出平均全图 PSNR 学习 / 固定（dB） | 留出右视野外 RMSE 学习 / 固定（px） |
| --- | ---: | ---: | ---: | ---: |
| 42 | 20 / 10 | 20.29 / 20.31 | 21.18 / 20.92 | 44.42 / 46.19 |
| 137 | 15 / 15 | 20.45 / 20.17 | 21.28 / 21.05 | 43.26 / 45.87 |
| 2026 | 20 / 16 | 19.85 / 20.05 | 21.18 / 21.05 | 45.18 / 45.95 |

学习门控在验证集上只赢了一个种子，平均成对差为 +0.02 dB，范围 −0.19 至 +0.28 dB。在六场景留出集上，三对全图 PSNR 均有提升，平均 +0.20 dB，范围 +0.13 至 +0.25 dB，右视野外 RMSE 平均降低 1.72 px。收益的稳定性取决于数据划分。逐场景结果位于 `results/gate-study/holdout/`，seed 42 的学习版沿用 `results/holdout/boundary/`。

以下是已完成训练的复现入口。

```powershell
conda activate cs5187
cd D:\Projects\VisionAndImage\Assignment\assignment2
.\train_gate_study.ps1
```

逐条运行时，使用下面相同的配置。每次训练的 `--run` 都是独立目录。

```powershell
python -m stereo_assignment train --variant boundary-fixed --seed 42 --device cuda --epochs 20 --run runs/gate-fixed-42
python -m stereo_assignment train --variant boundary --seed 137 --device cuda --epochs 20 --run runs/gate-learned-137
python -m stereo_assignment train --variant boundary-fixed --seed 137 --device cuda --epochs 20 --run runs/gate-fixed-137
python -m stereo_assignment train --variant boundary --seed 2026 --device cuda --epochs 20 --run runs/gate-learned-2026
python -m stereo_assignment train --variant boundary-fixed --seed 2026 --device cuda --epochs 20 --run runs/gate-fixed-2026
```

每组在相同外部验证集上选择各自的 `best.pt`，然后用相同检查点评估六个留出场景。新增种子用于稳健性检查，已有官方提交候选沿用此前固定的选择规程。

单个固定门控检查点的验证及留出命令如下。其他种子更换相应检查点和输出目录。

```powershell
python -m stereo_assignment evaluate --split validation --method refined --device cuda --checkpoint runs/gate-fixed-42/best.pt --output results/gate-study/validation/fixed-42
python -m stereo_assignment evaluate --split holdout --method refined --device cuda --checkpoint runs/gate-fixed-42/best.pt --output results/gate-study/holdout/fixed-42
```

## 复现可见性混合及提交

本机的 contrib 已安装在 `data/reference-opencv`，供评估时临时加载。新机器可参照 README 安装。正式训练使用原 `cs5187` 环境和原特征缓存。

```powershell
$oldPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Resolve-Path data/reference-opencv).Path
    python -m stereo_assignment evaluate --method hybrid --device cuda --checkpoint runs/boundary-v2/best.pt
} finally {
    $env:PYTHONPATH = $oldPythonPath
}
python -m stereo_assignment package --results results/hybrid --report report.pdf --output submission.zip
```

## RAFT-Stereo 深度基线

已使用本机正在运行的 FlClash 本地代理，从作者 Google Drive 下载 SceneFlow 检查点。文件为 `data/reference-raft-stereo/raftstereo-sceneflow.pth`，大小 44,617,876 字节，SHA-256 为 `ba75bdcb379b4c3942d1e714565d0e66e6b2450a3da8129f54073302d67e0a6d`。上游源码固定到提交 `6e93ed2169bd858dbb43033988563f3b0bb49506`。从作者目录选用 SceneFlow 预训练权重，未对 Middlebury 或课程图像做微调。[作者 SceneFlow 检查点](https://drive.google.com/file/d/1WqCGS2DikrBE8Ax0Z52pTtyCLvkt8lR5/view) · [固定的源码版本](https://github.com/princeton-vl/RAFT-Stereo/tree/6e93ed2169bd858dbb43033988563f3b0bb49506)

推理经 `weights_only=True` 加载权重，在原图尺寸上执行 32 次迭代，使用纯 PyTorch 的 `reg` 相关性实现。输入补齐到 32 的倍数，输出去掉填充并反转水平流方向，转成与本项目相同的 8 位视差。比较使用同一 PSNR 和分区评估。

| 方法 | 原验证集选模 PSNR（dB） | 六场景留出平均全图 PSNR（dB） | 官方平均全图 PSNR（dB） | 官方右视野外 RMSE（px） |
| --- | ---: | ---: | ---: | ---: |
| 可见性混合 | 21.31 | 21.56 | 23.62 | 21.50 |
| RAFT-Stereo (SceneFlow) | **34.88** | **24.70** | **25.79** | **16.13** |

| 官方场景 | RAFT-Stereo 全图 PSNR（dB） | RAFT-Stereo 有效像素 PSNR（dB） |
| --- | ---: | ---: |
| Art | 26.78 | 33.10 |
| Dolls | 24.14 | 29.48 |
| Reindeer | 26.45 | 37.45 |

RAFT-Stereo 在官方平均全图 PSNR 上领先本项目可见性混合 2.17 dB。可见性混合在 Dolls 上高 0.28 dB。报告将 RAFT-Stereo 归为独立的外部预训练对照，项目的自主方法仍以可见性混合的结果报告。12 张输出 PNG 的 PSNR 均已复算。结果在 `results/raft-stereo/`、`results/validation/raft-stereo/` 和 `results/holdout/raft-stereo/`。

后续冻结 RAFT 的融合实验在六场景留出集上小幅提高了有效像素 PSNR，但全图 PSNR 低于原始 RAFT，未达到预定晋级条件。当前提交方案保持为 WLS + V2 可见性混合。[冻结 RAFT 融合实验](RAFT_FUSION_EXPERIMENT.md)

多尺度 RAFT 补充实验中，学习门控的 12 轮均未通过验证约束。验证集胜出的 1.25 倍边界保护候选在七个新增确认场景上全图平均下降 0.36 dB。当前自主提交候选仍为 WLS + V2 可见性混合。[多尺度实验和失效图](RAFT_MULTISCALE_EXPERIMENT.md)

最后一轮在六个独立的 Middlebury Eval3 场景检验低纹理保护。相对原尺寸 RAFT，平均全图 PSNR 提高 0.03 dB，有效像素 PSNR 下降 0.12 dB，低纹理 RMSE 增加 0.44 px。该规则未通过预设条件，报告可用它说明开发集的收益在新场景上的适用范围。[低纹理实验、结果与复现](RAFT_LOW_TEXTURE_EXPERIMENT.md)

Canvas 公告标签页在此前复查时未能读取。已核实的作业正文只确认四项权重，优秀档阈值未核实。[Canvas 作业](https://canvas.cityu.edu.hk/courses/70588/assignments/327893)
