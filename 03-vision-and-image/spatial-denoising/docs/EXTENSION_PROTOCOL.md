# 跨强度、跨模型和真实相机实验

在首轮 FFDNet 空间噪声实验的 RMS 25 条件之外，改变整体强度、换用另一种去噪网络，并用真实相机裁剪检验局部估计。 [教师评分标准](https://www.cs.cityu.edu.hk/~dapengwu/courses/CS5187f26/project.html)

| 补测 | 样本和条件 | 主要对照 |
|---|---|---|
| 整体噪声强度 | BSD68 全 68 张，沿用 5187、5188、5189。余弦振幅 0.4、0.7，新增空间噪声 RMS 15、35，结合原有 RMS 25 | FFDNet 的同模型对照，以及盲 DnCNN-B。按本组相同输入比较 |
| 跨去噪模型 | BSD68 全 68 张、三种子，原有 RMS 25 的余弦、阶跃两档。另在种子 5187 的均匀噪声 15、25、50 上核对 DRUNet 的量级 | 已发表的 DRUNet 与 FFDNet 共享带噪输入、噪声图和评估。分别对比各自的全图 RMS、事后最优标量和错位模式 |
| 真实相机噪声 | PolyU 官方仓库的 100 对 512×512 裁剪，共覆盖五种相机和 30 个拍摄组。对带噪图与多帧平均参考分别转换为灰度亮度 | 同一个 Haar-MAD 局部图及其全局常数送入 FFDNet、DRUNet。另列直接得分、DnCNN-B 以及用全局估计值的 BM3D |

## 合成数据与计算

- 与主实验共享相同的干净图、种子、空间场形状、相位和标准正态样本。新强度只改变 σ 图的全图 RMS。
- 错位用 0、6.25%、12.5%、18.75%、25%、50% 六个共用点。每个模型的网格参照独立在相同的 σ = 5、7.5、…、50 上，用参考图挑选 PSNR 最高的常数。已知 RMS 均在网格上。RMS 35 强空间变化组在上界产生较多最优值，故两档 RMS 35 另将候选扩到 75（步长仍为 2.5），再取合并网格中最优，单独汇报。统计单位为图像，先平均种子，随后做 10,000 次逐项配对 bootstrap。均匀噪声核对只报绝对指标。
- DRUNet 使用 DPIR 作者的模型结构和 KAIR 的灰度权重。将噪声 σ 图按像素除以 255 后作为模型第二个输入通道。输入在右、下复制填充至 8 的倍数，推理后裁回原图。原始主实验及真实相机实验用 FP32。DRUNet 的合成全量补测用 FP16，并与 FP32 前缀做数值核对。2,966 条重叠成绩的整图 PSNR 最大差 0.0067 dB。一处近并列的最优标量从 35 变为 37.5，整图得分相差约 0.001 dB，该例区域差约 0.24 与 0.27 dB。不同模型的架构和训练皆不同，跨模型比较采用整图 PSNR 验证现象是否重现。

## 真实相机对照

- 以作者同一文件名前缀的 `_real.JPG` 和 `_mean.JPG` 为一对。下载树 SHA 为 `3af0f2646b267a00446fe4b7113a15e67bc80b4e`。200 个文件的字节长度和 Git blob SHA 均逐个核对。
- 灰度采用 `Y' = 0.299 R' + 0.587 G' + 0.114 B'`，对解码后的 JPEG 显示值直接转为浮点并除以 255。形成标准化灰度实验，结果单位与原论文 RGB 榜单不同。参考图只在所有预测完成后读入并计分。相机实验不假设可获得每像素真值噪声图。
- 从文件名去掉裁剪编号得到拍摄组，先平均每组中的裁剪分数，再令 30 个拍摄组等权。置信区间以拍摄组为抽样单位。各相机下组数不均，按设备表只作描述。
- 真实照片中的残差可能含颜色变换、JPEG 压缩或其他噪声。相机实验单独说明在真实成像扰动下实际收益有多大。因无真值噪声图，此部分用于评估估计输入的去噪性能。

## 原始结果与复现入口

| 结果目录 | 命令 |
|---|---|
| `results/extension-power/` | `conda run --no-capture-output -n cs5187 python evaluate_extension.py --suite power --output results/extension-power` |
| `results/extension-power-tail/` | `conda run --no-capture-output -n cs5187 python evaluate_extension.py --suite power-tail --batch 8 --output results/extension-power-tail` |
| `results/extension-drunet-fp16/` | `conda run --no-capture-output -n cs5187 python evaluate_extension.py --suite drunet --precision fp16 --batch 12 --output results/extension-drunet-fp16` |
| `results/extension-camera/` | `conda run --no-capture-output -n cs5187 python evaluate_camera.py --output results/extension-camera` |

`results/extension-drunet/` 保留 FP32 性能与精度校验所需的部分记录。正式跨模型数字仅聚合 FP16 全量目录。执行 `python prepare_extension.py` 后可从原始 CSV 得到成对汇总表及跨强度与架构图，以及相机配对差图。

[DRUNet／DPIR 论文](https://arxiv.org/abs/2008.13751) · [作者模型代码](https://github.com/cszn/DPIR) · [KAIR 官方权重](https://github.com/cszn/KAIR/releases/tag/v1.0) · [PolyU 数据说明](https://github.com/csjunxu/PolyU-Real-World-Noisy-Images-Dataset)
