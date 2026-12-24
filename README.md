# Course Projects Portfolio

张茹月本学期课程项目整理仓库，按三门课程组织。当前版本依据 `D:\Projects` 下的实际代码、Notebook、报告和实验结果编写。项目源文件尚未复制到本目录，也没有上传到 GitHub。

## 课程项目总览

| 课程 | 主要项目 | 可展示的能力 | 本地源目录 |
|---|---|---|---|
| Machine Learning | 图文检索与组合匹配、hard-negative 微调、SMS 分类、MLP 与优化器实验 | CLIP、InfoNCE、对比学习、实验设计、分类与优化算法 | `D:\Projects\Machine Learning` |
| Topics in Generative AI | FVSBN、MADE、DCGAN；混合问答生成模型 baseline、n-shot、QLoRA | 生成模型、采样、训练管线、Prompt、QLoRA、评测与误差分析 | `D:\Projects\Topics_in_Generative_AI` |
| Vision and Image | 实例检索、边界感知立体匹配、空间不均匀噪声去噪 | SIFT、ResNet 特征、SGBM、PyTorch CNN、RAFT 对照、图像恢复 | `D:\Projects\VisionAndImage` |

## 推荐的项目目录

```text
01-machine-learning/
├── README.md
├── image-text-retrieval/       # group_coursework
├── sms-classification/         # Assignment 1
└── mlp-and-optimizers/         # Assignment 2

02-topics-in-generative-ai/
├── README.md
├── generative-models/          # Assignment
└── qlora-qa-project/           # Project

03-vision-and-image/
├── README.md
├── instance-search/            # Assignment 1
├── stereo-refinement/          # Assignment 2
└── spatial-denoising/          # Project-Spatial-Denoising
```

## 适合简历优先展示的项目

1. **Boundary-Aware Stereo Refinement with Visibility-Guided Fusion**
   - PyTorch CNN、SGBM、WLS、视差传播和边界感知融合
   - 官方三场景平均 full-image PSNR 23.62 dB，优于 SGBM + WLS 的 22.87 dB
   - 六场景 holdout 上，学习传播权重使 PSNR 相对固定门控平均提升 0.20 dB

2. **混合问答任务上的 QLoRA 生成模型适配**
   - 覆盖 QA、RAG 和 math 三类任务
   - 使用 Qwen2.5-3B-Instruct、4-bit NF4 和 QLoRA
   - 正式测试集 overall 从 zero-shot baseline 的 33.66% 提升到 39.62%，RAG 从 48.29% 提升到 66.29%

3. **Image-Text Retrieval and Compositional Matching**
   - 基于 CLIP ViT-B/32 进行 COCO 图文检索和 hard-negative 训练
   - 5 个随机种子，内部验证 accuracy 从 0.7700 提升到 0.8048
   - 额外保留 InfoNCE control 和 Winoground development 评测，展示实验对照能力

4. **Instance Search with SIFT and Deep Region Descriptors**
   - 在 28,493 张 gallery 图像和 50 个 query 上比较 SIFT 与 ResNet-50 多尺度区域检索
   - SIFT mAP@10 为 0.98，ResNet-50 区域检索 mAP@10 为 1.00

## GitHub 整理规则

- 不上传课程原始数据集、模型权重、缓存、API Key 或本地绝对路径
- 将结果表、必要截图和最小可运行代码放入项目目录
- 每个项目 README 必须写清楚目标、个人贡献、技术栈、运行命令、数据来源和真实结果
- 课程报告可以放入 `docs/`，但不把包含个人信息的提交文件直接公开
- 对 Winoground、COCO、Middlebury、BSD68、Set12、PolyU 等数据集在 README 中保留来源和使用限制

## 当前本地整理状态

- [x] 根据 `D:\Projects` 确认三门课程和项目范围
- [x] 建立课程级目录和 README
- [x] 提取项目技术栈、实验设置和可核验结果
- [ ] 复制经过筛选的源码到本地仓库目录
- [ ] 为每个项目补充截图和精简运行示例
- [ ] 清理大文件、数据集和权重
- [ ] 将项目成果同步到简历
- [ ] 用户确认后再创建或上传 GitHub 仓库
