# CS5489 小组项目 · 第一步：问题定义与要求存档（V2 · 已明确版）

> **状态**：只完成「第一步：把任务理解清楚 / 定义目标」。**未写实现方案、未写实现代码**。
> **用途**：后续会清理上下文，本文件是「第一步问题定义」的落盘记录，不依赖聊天记录。
> ⚠️ **优先级**：交付形态与编码骨架以 `CS5489_第三步_系统骨架_单IPYNB.md` 为准 —— **交付物 = 2 份源文件：1 个 IPYNB（全部代码 + 引导词/必要文字 + 每函数参数注释 + 图表与证据输出）+ 1 份单独撰写的专属 Report（report 不写在 ipynb 里）**。旧版「所有代码 + report 都在 notebook 内」的说法已作废。本文件及第二步文档中的 `results/*.csv`、`configs/*.yaml`、`README.md`、`ProjectGroup_[...]_Code.zip` 等路径**已被覆盖**，仅作「证据的逻辑名称」保留。
> 版本：V1 2026-11-10 初稿 → **V2 2026-11-10 依用户澄清锁定**。
> 两份 PDF 已实读（48 页 + 18 页），见 B3；题面两处超链接目标已确认，见 B4。

---

## 0. 已锁定的决策（用户 2026-11-10 明确给出，不再存疑）

| # | 原先的不确定项 | **已锁定结论** |
| --- | --- | --- |
| 1 | 课程是否规定必须用的数据集 / baseline 数量 / 指标阈值 | **没有规定**。唯一达标线 = **达到 Rubric 的最高分（满分档）**，不是达到某个分数阈值。 |
| 2 | 「分析 & 比较」的判定 | **每个提升模块都不能白提出来，必须有逻辑闭环**（假设 → 依据 → 量化预期 → 实测 → 成立/证伪归因）。详见 B6。 |
| 3 | 是否做 Winoground 微调 | **要做**（原为可选项，现升级为**必做**）。gated 数据集授权由本项目自行解决，见 B5.3。 |
| 4 | 预训练模型版本 / 算力 / 是否允许联网下载权重 | 课程**不规定**，由本项目**自行确定**，且必须**以「达到最高标准 / 最高分数」为唯一依据**。已在 B5 给出确定结果。 |
| 5 | 题面两处超链接的真实 URL | **就是用户给的两份 PDF**：`2103.00020v1.pdf`（CLIP）、`2204.03162v2.pdf`（Winoground）。已读，见 B3；对应 arXiv URL 见 B4。此项由**用户明确确认**，不再标注为推断。 |

> 补充：用户表示无需再就上述事项提问，直接执行。剩余需现场核验的事项见 B8（不是「待用户回答」，是「执行时自己核对」）。

---

## A. 第一步输出（4 项，已按锁定结论收紧）

### 1. 最终交付物

**必做**
- Canvas 三个独立入口：**单份 PDF 最终报告**、**最终展示 + 代码**、**Project Group Contribution Statement**（December 1st 11:59 PM 前；年份未标注）。
- 一个可运行的**双向**跨模态检索系统：自然语言 → 图像、图像 → 语言。
- 报告内必须包含：**contrastive pre-training 的概念分析 + 它如何工作**。
- **Winoground 微调**（已升级为必做），并给出「微调前 vs 微调后」的可核验对比。
- 每个提升模块的**逻辑闭环**记录（B6）。

**达标线**：`CS5489_新Rubric评分表与PNG文字导出.md` 表 A **13 项全部满分档 = 100/100**、图 2 表 **15/15**，且所有 threshold 均满足；**任一项降档即未达最高标准**。

**官方评分侧重**：`we focus more on the analysis & comparison instead of high results` —— 高数值本身不等于达标，**分析与比较 + 闭环证据**才是。

**明确排除**：不从头训练基础模型（`you are not asked to train a foundation model from scratch`）。

### 2. 核心目标

用**预训练视觉-语言共享表征空间**（= CLIP，见 B4）完成双向检索；把**对比预训练为何能把两个模态对齐**讲清楚；在 Winoground 这类组合性困难集上做微调改进；以**满分档 Rubric 的证据链**和**每个模块的逻辑闭环**证明结论，而不是靠单点高分。

### 3. 什么叫完成

- 三个 Canvas 入口按时、合规上传（报告=单个 PDF）。
- 双向检索可运行、结果可复现、代码可核验。
- 报告含对比预训练原理说明 + 分析与比较（含结论边界、失败案例）。
- **Winoground 微调已做**，并有微调前后 + 消融 + 至少 1 个被证伪假设。
- **13 项 Rubric 全部落满分档**；所有「提升模块」都有 B6 闭环，无「白提出来」的模块。
- 未从头训练基础模型。

### 4. 最容易翻车的风险点（按严重程度）

1. **模块白提出来**：加了一堆方法/特征/微调技巧，却没有假设、没有量化预期、没有消融、没有事后结论 → 直接丢 C06/C07/C08/C10 的满分档。
2. **Winoground 反噬**：它只有 **400 例**、是**评测/probing 集**、图像受 **Getty 研究用途许可**约束；在它上面微调极易过拟合 / 训练-测试污染，且一旦把测试集当训练集，C02 直接 0 分。
3. **gated 授权卡住**：HF `facebook/winoground` 需账号 + 接受「仅研究用途」条款 + Access Token；未提前办理会阻塞必做项。
4. **刷分代替分析**：只报最好 checkpoint 的单个数字，违背官方「重分析与比较」。
5. **越界**：真的去从头训练基础模型（题面排除）。
6. **漏一半任务**：只做 text→image，漏掉 image→text；或只讲用法、不讲对比预训练机制。
7. **把同一模型换权重当「方法族/新方法」**：CLIP 的 ViT-B/32 → ViT-L/14 属于同族规模变化，不能算 Rubric 的 ≥5 方法族 / ≥2 个课堂外新方法。
8. **提交事故**：三入口漏交、报告拆多文件、逾期、代码包塞大权重/大数据集、`here` / `announcement` 链接目标仍未知。
9. **许可与合规**：Getty 图像再分发、token 硬编码、把论文 Table 3 的数字当自己的实验结果。

---

## B. 关键要求存档（上下文清理后给下一轮 AI 读）

### B1. 题目原文（逐字，勿改）

```
[Multi-Modal] Image Retrieval with Natural Language

Build a system that searches for images based on natural language descriptions. You main task is to utilize a pre-trained vision-language common representation (feature) spaceLinks to an external site. for cross-modal retrieval, i.e., using language to retrieve image or use image to retrieve language. Note, you are not asked to train a foundation model from scratch by yourself. Instead, you should analyze the concept of contrastive pre-training and explain how it works. Then, you can choose to finetune your model on some specific or challenging datasets such as winogroundLinks to an external site. to improve the performance.
```

> `Links to an external site.` 是 Canvas 给外链自动加的后缀，非锚文本。两处锚文本为 `pre-trained vision-language common representation (feature) space` 与 `winoground`。
> 注：题面写 `you can choose to`（可选），但**用户已明确升级为必做**，以「0. 已锁定决策 #3」为准。

### B3. 两份 PDF 已实读（深读结果，含精确章节引用）

| 本地文件 | 论文 | 页数 | 与题目的关系 |
| --- | --- | --- | --- |
| `2103.00020v1.pdf` | Radford et al., **Learning Transferable Visual Models From Natural Language Supervision**（CLIP, ICML 2021），48 页 | 48 | 题面第一个链接的目标；「预训练视觉-语言共享表征空间」与「对比预训练」的**原始出处** |
| `2204.03162v2.pdf` | Thrush, Jiang, Bartolo, Singh, Williams, Kiela, Ross, **Winoground: Probing Vision and Language Models for Visio-Linguistic Compositionality**（CVPR 2022），18 页 | 18 | 题面第二个链接的目标；要微调的困难数据集 |

**B3.1 CLIP 必须讲清的机制（报告必做项，原文要点）**
- **§2.3 Selecting an Efficient Pre-Training Method**：预训练任务 = 预测哪条 caption 配哪张图。给一批 **N 个真实 (image, text) 对**，CLIP 要在 **N×N** 种配对里判断哪些真实发生；联合训练图像/文本编码器，**最大化 N 个真实配对的 cosine 相似度、最小化 N²−N 个错误配对**，对相似度优化**对称交叉熵损失**；该目标源出 N-pair loss、由 **InfoNCE** 推广。Figure 3 给出核心伪代码。
- 实现细节（同节）：从零训练（不用 ImageNet 初始化）、**只做线性投影**到多模态嵌入空间、**可学习温度参数 τ**、不做非线性投影、不做文本变换。
- **§2.2 / 摘要**：4 亿网络图文对（WIT）；zero-shot 通过自然语言引用已学视觉概念实现；**§3.1** 指出 **prompt engineering and ensembling** 会显著改善 zero-shot。
- **§2.4 Choosing and Scaling a Model**：ResNet 系列 RN50 / RN101 / RN50x4 / RN50x16 / RN50x64；ViT 系列 **ViT-B/32、ViT-B/16、ViT-L/14**；全部训练 **32 epochs**，Adam + 解耦权重衰减 + cosine 学习率；超参先在 1 epoch 的 RN50 上用 grid/random/manual search 确定。
- **§6 Limitations**：zero-shot CLIP 在专门/复杂/抽象任务上**很弱**（EuroSAT、RESISC45、PatchCamelyon、CLEVRCounts、GTSRB、KITTI Distance 等）；§5 另有 data overlap 分析。
- 论文自述权重发布于 `https://github.com/OpenAI/CLIP`；仓库 `clip/clip.py` 的 `_MODELS` 共 9 个 checkpoint：`RN50, RN101, RN50x4, RN50x16, RN50x64, ViT-B/32, ViT-B/16, ViT-L/14, ViT-L/14@336px`，**每个下载 URL 内含 SHA256**（可直接用于完整性核验，对应 Rubric C09/C13）。
- 官方 API：`clip.available_models()` / `clip.load(name)` / `clip.tokenize(text, context_length=77)` / `model.encode_image()` / `model.encode_text()` / `model(image, text)`（返回 cosine 相似度 × 100 的 logits）。**77 token 上下文长度**须在报告中说明。

**B3.2 Winoground 必须知道的事实（微调必做项的风险依据）**
- **§3.1 Dataset**：2 图 + 2 caption 正确配对，两条 caption **词/词素集合相同、仅顺序不同**；专家手工标注 + 细粒度 tags；作者明确其为**评测/probing 集**（"We aim for Winoground to serve as a useful evaluation set"）。
- 规模：**400 examples / 1600 图文对（800 正确 + 800 错误）/ 800 张唯一图 + 800 条唯一 caption**。
- **许可**：论文原文 "We have secured a license from **Getty Images** to distribute images **for research purposes**" → 仅研究用途、**不得公开再分发**。
- **§3.2 Metrics**：`text score`（给图选对 caption）、`image score`（给 caption 选对图）、`group score`（四个分数关系同时成立才算对）。
- **§5 / Table 3**：Random Chance = **25.00 / 25.00 / 16.67**；MTurk Human = **89.50 / 88.50 / 85.50**；**CLIP (ViT-B/32) = 30.75 / 10.50 / 8.00**；FLAVA、ViLT、UNITER、VinVL、VSE++、VSRN 等基线同表。论文结论：**所有被测模型都不比随机好多少**（`none of them do much better than chance`）。group score 随机值 16.67% 的推导见 HF 数据卡 FAQ（4/24 = 1/6）。
- **§6.1 / Common failure modes**：多数模型在同一图像系列上 group score 为 0；解释是视觉编码器难以区分高度相似的图像，模型**退回到单模态先验**（"fall back on their unimodal priors"）；**§2** 指出非结构化 **bag-of-words 模型在 Winoground 上理论上不可能做好**（因词集完全相同）——这正是「组合性」难点，也是本项目最值得分析的现象。
- 数据集入口：`https://huggingface.co/datasets/facebook/winoground`；**gated**（需 HF 账号 + 接受「solely for research purposes」+ Access Token），数据卡给出 `load_dataset('facebook/winoground', use_auth_token=...)`。


### B5. 自定资源与模型基线（课程不规定 → 本项目确定；依据 = 达到 Rubric 最高分）

> 全部为**本项目自定**，不是课程要求。若实际环境与之不符，必须在报告 §Setup 记录差异并说明对结果的影响（对应 C02 / C09）。

**B5.1 预训练模型版本（已确定）**
- **主干 = CLIP**（题目链接即 `2103.00020v1.pdf`），权重取自 `openai/CLIP` 官方 9 个 checkpoint。
- 确定至少使用 **`ViT-B/32`（主，轻量、可跑 ≥5 种子）、`ViT-B/16`、`ViT-L/14`、`RN50`（CNN backbone 对照）** 四个；如需上限另加 `ViT-L/14@336px`。每个 checkpoint 的 **名称 + 下载 URL + SHA256** 必须写进 README 与结果表。
- ⚠️ **同一 CLIP 的不同 checkpoint 不算不同「方法族」**。为让 C01（≥5 方法族）与 C06（≥2 个课堂外新方法）拿满分，另确定引入：**≥2 个课堂外对比式/多任务 VLM 家族**（如 OpenCLIP/SigLIP 一族、BLIP 或 FLAVA 一族），以及 **≥1 个非神经简单基线**（多数类 / 随机 / bag-of-words 词袋）。
- Winoground 论文 **Table 3** 已给出 CLIP、FLAVA、ViLT、UNITER、VinVL、VSE++、VSRN 的 text/image/group 分数，可作为**外部对照基线**（须标注「来自论文，非本实验实测」，不得冒充自己的结果）。

**B5.2 算力与权重下载（已确定）**
- **算力基线**：单机 **1×GPU（≥16GB 显存）/ 8 核 CPU / 32GB RAM / ≥20GB 空闲磁盘**；**不重训 4 亿对**；只做推理 + 轻量微调（线性探针 / 投影头 / 少量 epoch / 冻结主干等），保证全部实验可在数小时内重跑 → 才能满足 C02 的 ≥5 种子、C01 的消融、C13 的一键复现。
- **联网下载权重：允许且必须**（课程未禁止）。要求：固定版本/commit、记录 SHA256 与下载 URL、本地缓存到 `weights/`、README 给出下载命令与离线回退路径。
- ⚠️ 截图明确 `Do NOT include large datasets in your zip file`：**大权重不要打包进提交 zip**；权重是否属于「大文件」需在 Canvas 核对（B8）。

**B5.3 Winoground 微调与 gated 授权（必做，已确定路径）**
- 必做：在 Winoground 上做微调改进，并与**未微调的同版本 CLIP** 在同一协议下对比（这是关闭 C06/C08/C10 闭环的关键）。
- 授权：提前注册 HF 账号 → 在数据集页接受「仅研究用途」条款 → 生成 Access Token → 用 `use_auth_token` 加载；**token 不得硬编码进代码/提交包**（用环境变量）。
- **防污染（最高优先级）**：Winoground 是 400 例评测集。微调必须自行划分 train/val/test 或使用固定 split，并**声明 test 只用 1 次**；报告需写明微调样本数、是否与其他评测集重叠、以及「微调后提升是否只来自记忆这 400 例」。
- 合规：Getty 图像**仅限研究用途**，报告/幻灯片中展示图像须标注来源与许可，**不得把图像或数据集打包进提交物**。

### B6. 逻辑闭环规范（用户明确：每个提升模块都不能白提出来）

**「提升模块」定义**：任何新增方法、新特征表示、新 prompt 策略、新损失/训练技巧、数据增强、微调策略、模型家族、索引/重排模块等。

**每个模块必须留下 6 段闭环记录**（缺任一段 = 「白提出来」= 该模块不计入满分档）：
1. **假设**：一句话可证伪命题（例：「加入词序敏感特征能提升 Winoground 的 group score，因为两条 caption 词集相同」）。
2. **依据**：≥1 条引用，优先两篇 PDF 的**章节/表/页码**（如 CLIP §2.3、§6；Winoground §3.2、Table 3、§6.1）。
3. **量化预期**：写清在**哪个指标 / 哪个数据切片 / 哪个 tag** 上预期改善多少量级。
4. **实测**：同一协议下的数值（含 mean±std / 95% CI / ≥5 种子），与**未加该模块的基线**对照 + **消融**。
5. **归因**：结论成立或证伪；不成立必须给原因（如「视觉编码器难以区分相似图，模型退回单模态先验」）。
6. **去留决策**：保留 / 丢弃该模块，并写入报告独立小节 + `results/<module>_ablation.csv`。

**全局要求**：至少 **1 个被证伪的假设**被完整记录（Rubric C08 满分档、S01「show where the method does not help」、S02「排除替代假设」）。
**对应 Rubric**：C06 / C07 / C08 / C09 / C10 / C12 的满分档；对应 `references/` 中 S01、S02、S08、S19。

### B7. 达标判据与文件索引

- **唯一达标线**：`CS5489_新Rubric评分表与PNG文字导出.md` 表 A 13 项全部满分档（100/100）+ 图 2 表 15/15；所有 threshold 满足；任一降档即未达标。
- 评分表与两张 PNG 全文：`CS5489_新Rubric评分表与PNG文字导出.md`（末尾附「好/风险/差」判档速查）。
- **方案比较与选型 + 满分细化**：`CS5489_第二步_方案比较与选型.md`（已选定 **方案 A：CLIP 主干 + 多方法族对比 + 冻结主干的轻量微调**；不选 B 全参微调、不选 C 不微调）。文件后段 V2 增补含「满分差距审计」「方案 A 逐项细化规格」「13 份平台调研来源」。
- 30 份「经验评价」外部定义 + 本地快照：`references/`（`00_来源索引.md`、`sources.json`）。
- 13 份平台调研资料（X / GitHub / HF / arXiv / ACL / CVF / OpenReview）：`references/platform_research/`（`00_平台调研索引.md`），**不计入 30 份核心口径**。
- 「做得好 / 有风险 / 做得不好」逐项判档：**本文件 C 节**（详细版）；Rubric 文件末尾亦附速查表。


---

## C. 做得好 / 有风险 / 做得不好（逐项判档，对照 Rubric 满分档）

> 判档规则：从满分档往下核对，**该档所有条件全部满足才给分**。「有风险」= 常见灰区，通常导致**降一档**；「做得不好」= 落到 5/3/0 分档。

| Rubric 条目 | ✅ 做得好（= 满分档） | ⚠️ 有风险（易被降档） | ❌ 做得不好（低档/0 分） |
| --- | --- | --- | --- |
| **C01 Methods (15)** | ≥5 个不同**方法族** × 每族 ≥3 组超参；简单基线 + 同等调参预算的强基线；统一划分/指标；`results/main_table.csv`；≥1 次消融 | 把 CLIP 只换 checkpoint（ViT-B/32→ViT-L/14）当成 5 个族；基线没同等调优；只报单次最佳；消融无对照 | 只跑 1 个模型；或只在文字里说「试了很多方法」而无主结果表 → 5 / 0 分 |
| **C02 Setup (10)** | 调参前锁定划分（比例/seed/分层）；k=5 或 10 CV；嵌套 CV 或「test 集只用 1 次」声明；全部预处理在 `Pipeline` 内按折 fit；≥5 种子 + mean±std + 95% CI；配对检验；记录搜索范围/运行次数/算力 | 把 Winoground 400 例既当微调训练集又当测试集（污染）；反复用 test 选 checkpoint/prompt；在全量数据上先归一化；不同模型用不同划分；把论文 Table 3 数字当自己结果 | 在训练集上训练并在同一训练集上测试；或完全没有验证概念 → 0 分 |
| **C03 Features (10)** | ≥4 种表示（原始 caption / prompt 模板集 / 词序或句法敏感表示 / 图像 patch 或区域特征 / 降维表示）；同一模型同一 CV 对照；逐组消融；重要性解释；说明 77-token 截断 | 只换几个 prompt 措辞就自称 4 种表示；图文表示不在同一协议下比较；未说明截断与模板影响 | 只用题目给定的原始特征，无任何变换/构造 → 0 分 |
| **C04 DimRed/Clustering (5)** | PCA/UMAP/t-SNE 或 KMeans 真正参与分析；写明解释方差比 / silhouette / k 搜索；可视化；用于解释误判簇或作为特征并给出性能对比 | 只贴一张 CLIP embedding 散点图，无参数依据、无结论、不接入后续分析 | 未做，或只有图无分析 → 0 分 |
| **C05 EDA (5)** | ≥6 张 EDA 图（caption 词长/词序交换类型、tag 分布、图像尺寸、相似图对、类别/缺失、离群点）；数据质量清单（400 例 / 1600 对 / 800 唯一图）；每图 ≥1 条可执行结论；记录 gated 授权状态 | 把 Getty 图像直接贴进公开仓库/报告而不标来源与许可；只画词云无结论；未说明 gated 与许可 | 无 EDA 图，只有 `head()` / `describe()` 文本 → 0 分 |
| **C06 Extra Method (10)** | ≥2 个**课堂外**新 VLM 家族（如 OpenCLIP/SigLIP 一族、BLIP/FLAVA 一族），标 arXiv ID 与版本；同等调参预算；写明适用假设与失效情形；每个都有 B6 闭环 | 「新方法」其实只是 CLIP 换 backbone；新方法只在 Winoground 上跑、没有统一协议；新增模块无消融（白提出来） | 没有课堂外新方法 → 0 分 |
| **C07 Extra Features (5)** | ≥1 个新增表示（词序/依存三元组、场景图、交换 caption 造 hard negative 等），公式 + 可复现代码；消融给出增量数值与显著性；说明成本 | 新特征只在训练切片有效；用 Winoground 的交换规则造特征又在同一批样本上评测（泄漏）；不可一键重算 | 无新表示，或只在文字里提过、无法复现 → 0 分 |
| **C08 Justification (5)** | 每模块 5 段式（假设→引用依据→量化预期→实测数值→成立/证伪归因），且引用到两篇 PDF 的章节/表；≥1 个被证伪假设；独立小节 | 理由只有「论文里效果好」；引用不给章节/页码；预期不量化，事后无法判断真伪；无被证伪假设 | 完全没有解释为什么试这些方法 → 0 分 |
| **C09 Descriptions (9)** | 全链条 + why + 复现命令；每个超参范围与最终值；依赖/版本/seed/算力/运行时间；Limitations；图表逐点解读；**准确讲清 CLIP §2.3 的 N×N 配对、对称交叉熵、InfoNCE、线性投影、可学习温度、4 亿对**，并区分「论文预训练」与「本项目微调」 | 把 CLIP 论文段落整段抄成「我们的做法」；未区分预训练与微调；checkpoint 版本/SHA256、gated 授权、Getty 许可未记录 | 一行式描述、缺复现命令；或主要靠代码注释 → 5 / 3 / 0 分 |
| **C10 Discussion (3)** | ≥3 条带数字的洞察（如 group score 从 8.00→X、text 与 image 分差、按 tag 切片）；≥10 个误判样本人工归类；讨论「退回单模态先验」「bag-of-words 不可能做好」（Winoground §2/§6.1）；局限 + 下一步可证伪实验 | 只复述「CLIP 接近随机」而无自己的数据；只报平均不按 tag 切片；微调后指标略涨就宣称「解决了组合性」；不谈 16.67% 随机基线 | 无讨论或只重复结果表 → 0 分 |
| **C11 Figures (3)** | ≥4 张自制图（相似度矩阵、text/image/group score 对比 + 误差棒、按 tag 分组表现、消融曲线、检索示例）；轴名/单位/图例/CI/编号 caption/正文引用；色盲友好 | 直接贴论文 Figure/Table 截图；Getty 图像未标来源/许可；默认样式、无误差棒、图在视频里看不清 | 有图但模糊无标签，或直接贴控制台输出 → 1 / 0 分 |
| **C12 / P Presentation (15)** | ≤5 分钟；8 段时间轴齐全；每个结论指向具体数字/图；含 ≥1 个反直觉发现（例：「微调提升 text score 但 group score 未涨」）；含局限与成员贡献；组号、`"Group X: Y"`、Panopto 嵌入全部合规 | 只念结果不谈洞察；超时；图不清；未提 group score 与随机基线 16.67%；未说明 gated / Getty 许可；未标注成员贡献 | 只描述方法与结果、缺洞察 → 10 分；骨架式、无方法/实验协议 → 5 分；未交 → 0 分 |
| **C13 Code (5)** | 单 `ProjectGroup_[YourGroupNumber]_Code.zip`；README 三项（数据 URL / 预处理命令 / 文件夹结构）+ 依赖 + seed + checkpoint SHA256 + ≥3 个 sanity check + 一条命令复现主表；token 用环境变量；不含大数据集/大权重 | 权重打包导致 zip 过大（违反 `Do NOT include large datasets`）；未固定 checkpoint 版本导致数值不可复现；HF token 硬编码 | 无代码或无法运行 → 0 分 |
| **全局 · 逻辑闭环**（横跨 C06/C07/C08/C10） | 每个提升模块都有 B6 的 6 段记录 + 消融表 + 去留决策；至少 1 个被证伪假设；无「白提出来」的模块 | 模块清单很长但只有少数有消融；把「加了个模块」当成贡献，却无量化前后对比；证伪结果被删掉只留好结果 | 模块无假设、无依据、无实测、无结论 → C06/C07/C08 直接降档，C10 归 0 |

---