# CS5187 Assignment 2 · 立体匹配

2026/27 学年 A 学期。Canvas 显示截止时间为 **2026 年 12 月 4 日 16:00（香港时间，与北京时间相同）**，作业可见至当天 23:59。总分 100 分。[Canvas 作业页](https://canvas.cityu.edu.hk/courses/70588/assignments/327893)

## 任务和数据

1. 用 Python、C++ 或 MATLAB 写一个程序，对给定的三个场景分别读取左图 `view1.png` 和右图 `view5.png`，输出与左图对齐的逐像素视差图。图像对已校正，对应点沿同一行搜索。以左图为参考时，正视差表示 `d = x_left - x_right`。
2. 用每个场景的 `disp1.png` 作为真值，计算预测视差图的峰值信噪比（PSNR，dB）。Canvas 说明 PSNR 越高越好。
3. Canvas 允许基于深度学习的方法，也允许用外部数据预训练。作业页列出了若干 OpenCV 函数作为提示。可以直接对给定的已校正图像做立体匹配。

| 官方场景 | 图像宽 × 高 | 文件 |
| --- | --- | --- |
| Art | 1390 × 1110 | `view1.png`、`view5.png`、`disp1.png` |
| Dolls | 1390 × 1110 | 同上 |
| Reindeer | 1342 × 1110 | 同上 |

已下载并检查全部九个 PNG。左、右图为三通道，真值为单通道 8 位 PNG。Middlebury 2005 原始数据说明中，FullSize 的灰度值等于像素视差，0 表示真值未知。这三组作业数据使用全尺寸图像。[课程数据文件夹](https://drive.google.com/drive/folders/1pdDkFpa59m4A02pLkUqI1H2Zb_GerLkK) · [Middlebury 2005 数据说明](https://vision.middlebury.edu/stereo/data/scenes2005/)

## 提交格式和评分

把以下材料打成 **一个 ZIP**，上传到 Canvas Assignment 2。Canvas 界面还显示可提交文本，但作业正文明确要求上传 ZIP。

| ZIP 内容 | 权重 | 作业要求 |
| --- | ---: | --- |
| 估计视差图及 PSNR 结果 | 30% | 三张程序生成的左视差图，以及对应的 PSNR 结果 |
| 源代码 | 20% | 提供实现程序的源代码 |
| 报告的学术写作 | 25% | 报告共 1–6 页，简明介绍并分析方法 |
| 报告中体现的方法创新性 | 25% | 方法创新性计入报告评分 |

已核实的作业页未公开优秀档描述、PSNR 分数线或三场景的汇总方式，也未指定报告扩展名、ZIP 名称、视差输出名、PSNR 文件名或评分掩码。课程公告未能核实。报告采用 PDF，目录采用本项目的打包格式。

```text
submission.zip
├── results/
│   ├── Art.png
│   ├── Dolls.png
│   ├── Reindeer.png
│   └── psnr.csv
├── stereo_assignment/
├── README.md
├── requirements.txt
└── report.pdf
```

## 以优秀为目标的验收清单

以下是按四项权重制定的项目验收标准。

- **视差图及 PSNR（30%）**　输出三张原图尺寸的单通道 8 位视差 PNG，灰度对应像素视差。用最终保存的 PNG 与真值逐像素计算 PSNR，每个场景各报一项。主表按普通 8 位全图 PSNR 计算（峰值 255）。另报 `disp1 > 0` 的 PSNR，注明该口径排除了 Middlebury 的未知真值。
- **源代码（20%）**　助教可按 README 中的命令运行程序，配置清晰，并能复现三个 PNG 和 PSNR 表。推理只使用左右图及已有模型配置或权重。真值用于最终评估。
- **学术写作（25%）**　报告交代任务、数据、视差编码、方法、运行设置和 PSNR 口径。用并排图和逐场景结果解释边界、遮挡、弱纹理等典型成功和失败情况。标注外部数据、方法和代码来源。
- **方法创新性（25%）**　从一个清楚的基线出发，针对具体失败模式设计改进。用同一评估口径报告基线、改进方法及关键消融。写清自己的实现与已有方法各自贡献，按实际结果说明增益和退化。

PSNR 使用 `10 * log10(255^2 / MSE)`。差值计算使用浮点数，避免 8 位整数溢出。MSE 为 0 时，PSNR 为正无穷。[Canvas 引用的 MATLAB PSNR 文档](https://www.mathworks.com/help/vision/ref/psnr.html)
