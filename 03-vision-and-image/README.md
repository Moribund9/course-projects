# Vision and Image Projects

源目录：`D:\Projects\VisionAndImage`

## 1. Instance Search with SIFT and Deep Region Descriptors

### 项目内容

在 28,493 张 gallery 图像中检索 50 个 query 实例，比较传统局部特征和深度区域描述子：

- SIFT + RootSIFT + ratio test + RANSAC homography
- ResNet-50 ImageNet-1K V2 多尺度滑窗区域描述子
- 区域相似度 max pooling、候选定位和 top-10 可视化

### 已记录结果

- SIFT：mAP@10 = 0.98，P@10 = 0.954
- ResNet-50 deep retrieval：mAP@10 = 1.00，P@10 = 1.00
- 每种方法输出完整 rank list、相似度矩阵、manifest 和 top-10 可视化

### 简历版本

> 面向实例检索任务，在 28,493 张 gallery 图像和 50 个 query 上实现并比较 SIFT/RootSIFT 几何验证与 ResNet-50 多尺度区域检索；通过 RANSAC、区域 max pooling 和候选框定位生成完整 rank list，ResNet-50 方法 mAP@10 达到 1.00。

## 2. Boundary-Aware Stereo Refinement with Visibility-Guided Fusion

### 项目内容

从 OpenCV SGBM 和 WLS 基线出发，构建双尺度置信度融合、视差传播、PyTorch 残差校正和可见性感知融合流程，并用 RAFT-Stereo 作为外部对照。

### 已记录结果

- 官方 Art、Dolls、Reindeer 三场景平均 full-image PSNR：23.62 dB
- SGBM + WLS baseline：22.87 dB
- 六场景 holdout 上，学习传播权重相对固定门控平均提升 0.20 dB
- 官方场景 out-of-view RMSE：21.50 px
- 结果包含消融、三随机种子对照、误差图和 holdout 分析

### 简历版本

> 设计边界感知立体匹配精修管线，融合 SGBM/WLS、双尺度置信度、颜色边缘感知视差传播和 PyTorch CNN 门控；在 Art、Dolls、Reindeer 三场景上取得 23.62 dB 平均 PSNR，高于 SGBM + WLS 的 22.87 dB，并通过多种子 holdout 验证泛化表现。

## 3. Spatially Varying Noise Image Denoising

### 项目内容

在 BSD68、Set12 和 PolyU 数据上研究空间不均匀噪声图对图像恢复的影响，比较 FFDNet、DnCNN-B、DRUNet、BM3D 和不同噪声图条件。

### 已记录结果

- 比较噪声图对齐、平移和强度估计误差
- BSD68 余弦噪声振幅 0.4 时，真实局部噪声图相对全局 RMS 的平均 PSNR 提升 2.53 dB
- 振幅 0.7 时提升 4.42 dB
- 记录配对 bootstrap 区间、跨种子结果和失败案例

### 简历版本

> 在 BSD68、Set12 和 PolyU 上研究空间不均匀噪声图对图像去噪的影响，比较 FFDNet、DnCNN-B、DRUNet 和 BM3D；通过噪声图错位、强度误估和跨种子配对实验量化对齐误差，在 BSD68 余弦噪声条件下真实局部噪声图相对全局 RMS 的 PSNR 提升最高达 4.42 dB。
