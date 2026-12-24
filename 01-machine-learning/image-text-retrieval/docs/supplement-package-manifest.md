# Report supplement package manifest

这个压缩包提供给 Report 同学使用。数字来自已经保存的实验记录，文件没有重新训练模型。

## 包内文件

- `code-student-supplement-reply.md`：逐条回答 `代码数据内容待提供.md` 的 5 个问题。
- `report-audit-and-supplement-2026-11-24.md`：rubric 风险和报告修改建议。
- `eda5_within_item_length_difference_discrete.png`：替换报告 EDA 5 的离散柱状图。
- `plot_eda5_discrete.py`：生成 EDA 5 的代码，固定 development split，结果为差值 0 有 299 项、差值 1 有 1 项。
- `m2_ablation.csv`：M2 五种子 COCO 内部验证记录。
- `m2_run_summary.json`：M2 配置、环境和聚合结果。
- `m2_training_history.csv`：M2 每个 seed、每个 epoch 的训练记录。
- `m2_training_manifest.csv`：5,000 张 COCO 图像的固定 manifest。
- `infonce_coco.csv`：InfoNCE-only control 的五种子 COCO 记录。
- `winoground_dev_main.csv`：CLIP、InfoNCE、InfoNCE+margin 的 development 主结果。
- `winoground_dev_paired.csv`：InfoNCE 和 margin 对照的配对差值及区间。
- `winoground_dev_per_item.csv`：development item-level 结果。
- `protocol.json`：InfoNCE-only control 的配置和环境记录。
- `05_post_m2_experiments.ipynb`：聚类、搜索、R5 消融和最终评估的源 notebook，供重算缺失的聚类明细。

## 可以直接写进报告的已保存数字

- M2 COCO 内部验证：77.00% → 80.48%。
- InfoNCE-only COCO 内部验证平均为 61.76%。
- Formal holdout 的 R5 消融：完整融合 9.0%，移除 R5 11.0%，差值 -2.0 pp。
- M2 matched holdout Group difference：-6.00 pp，95% 区间 [-13.00, 0.00]。
- M2 Vanilla holdout difference：-6.82 pp，95% 区间 [-18.18, 4.55]。
- InfoNCE-only development Group：9.00%，原始 CLIP 7.67%。
- InfoNCE+margin development Group：8.53%。

## 仍未独立保存的项目

- PCA/KMeans 最终选中的 `k` 的独立文本记录。
- 每个 cluster 的完整样本数、Group Score 和区间表。
- 每个字段的 missingness、duplicate caption pair 和 duplicate row 完整清单。
- R5 独立 elapsed-time measurement。
- 干净环境从头 Run All 的完整成功记录。

这些项目可以通过重新运行 05 notebook 的对应代码重算，但当前压缩包不把重算结果伪装成原始已保存证据。
