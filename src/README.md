# `src/` — SIMIL v2 核心源码与 CLI 说明

统一入口是 [`run.py`](run.py)。在项目根目录使用 `python -m src.run` 或 `python src/run.py`。运行参数见 [`run_config.json`](run_config.json)，模型参数见 [`config.json`](config.json)。路径默认相对于项目根目录解析。

| 需要查找的内容 | 位置 |
|---|---|
| 命令行、数据、模型、训练与评估 | [核心模块](#core) |
| 第三阶段 MIL | [`mil/`](mil/) |
| 多种子批处理、旧命令迁移与复评 | [统一入口](#runner) |
| 已发布权重与实验结果 | [`output/weight/`](../output/weight/) 和 [`output/result/`](../output/result/) |

普通单次运行默认使用 `Health/Seen`。评估时，`--weights` 只指定权重目录。切换数据集时也要用 `--input` 指定测试文件，或用 `--config` 选择相应配置。

---

## 1. 环境与快速开始

在项目根目录下运行，先按[安装说明](../README.md#installation)创建 Python 3.11 环境并安装[项目依赖](../requirements.txt)。以下命令沿用当前环境，也可以通过 `PYTHON_EXECUTABLE` 指定解释器。

```bash
PY="${PYTHON_EXECUTABLE:-python}"
"$PY" -m src.run --help

# 1) 评估已发布的 Health/Seen seed 42 SIMIL v2 权重
"$PY" -m src.run evaluate --device cuda:0 --weights output/weight/SIMIL/Health/Seen/seed_42 --mode MIL

# 2) 同时评估三阶段模型（Instance_only, Instance_and_bag, MIL）
"$PY" -m src.run evaluate --device cuda:0 --weights output/weight/SIMIL/Health/Seen/seed_42 --mode all

# 3) 对自定义配对 TSV 文件批量推理（输出新增 <mode>_probability 列）
"$PY" -m src.run predict --device cuda:0 --mode MIL \
  --weights output/weight/SIMIL/Health/Seen/seed_42 \
  --input your_pairs.tsv --output predictions.tsv

# 4) 从零顺序训练全部三阶段模型（写入新输出目录，不覆盖发布权重）
"$PY" -m src.run train --device cuda:0 --mode all --output outputs/my_simil_v2_run

# 5) 仅从已有 Stage-2 权重复训 SIMIL v2 Stage-3（MIL）
"$PY" -m src.run train --device cuda:0 --mode MIL \
  --base-checkpoint output/weight/SIMIL/Health/Seen/seed_42/Instance_and_bag.pt \
  --output outputs/my_stage3_run
```

---

## 2. 三阶段工作流与 SIMIL v2 架构

| 阶段 (`mode`) | 监督信号与训练策略 | 默认超参（`config.json`） | 输出权重文件名 |
|---|---|---|---|
| **Stage 1 (`Instance_only`)** | 仅精确配对样本（singleton）BCE 监督；随机初始化 `AnchorMotifMILModel`。 | 20 epochs，AdamW `lr=1.5e-4`，warmup 3 | `Instance_only.pt` |
| **Stage 2 (`Instance_and_bag`)** | 独立随机初始化，单配对 BCE + 正负肽袋门控注意力 BCE + R-Drop 对称 KL 一致性。 | 50 epochs，AdamW `lr=3e-4`，`bag_head_weight=1.0`，`dropout_consistency_weight=1.0` | `Instance_and_bag.pt` |
| **Stage 3 (`MIL`, SIMIL v2)** | 继承同种子 `Instance_and_bag.pt` 底座 + 当轮训练集拟合的 `PeptideKernel` + L2 归一化 `TransferHead`；每轮通过 10 次 MC Dropout 综合实例预测概率与归一化袋注意力（减 1 倍标准差惩罚），从阳性训练袋筛选 Top 8% 高置信伪阳性配对，经 SAM 锐度感知极小化与 R-Drop 联合微调。 | 8 rounds × 4 epochs，`mc_draws=10`，`top_percent=8`，`base_temperature=2.0`，`lr=1e-4`，`pseudo_fractions=[0.035, 0.035, 0.025, 0.015]`，`mil_init=null` | `MIL.pt` |

### SIMIL v2 Stage-3 核心前向公式（`src/mil/model.py`）

给定 Stage-2 骨干输出的配对表征 $\mathbf{e} \in \mathbb{R}^{256}$ 与底座实例 logit $z_{\text{base}}$：
1. **温度软化与球面迁移残差（`TransferHead`）**：
   $$z_{\text{neural}} = \frac{z_{\text{base}}}{\tau} + 8 \cdot \mathbf{w}_{\text{ro}}^\top \operatorname{normalize}(\operatorname{MLP}(\mathbf{e})), \quad \tau = 2.0$$
   其中 `transfer_projection` 为 `LayerNorm(256) → Linear(256, 96) → GELU → Linear(96, 64)`，L2 归一化后经无偏置线性层 `transfer_readout(64, 1)` 输出。
2. **表位条件白化球面核校准（`PeptideKernel`）**：
   训练启动时 `src/mil/kernel_init.py` 利用 Stage-2 编码器与当前训练集各已知表位正负样本，经协方差白化（ridge `0.002`）与球面 Lloyd 聚类拟合类条件原型中心；推理时仅当输入肽段严格匹配训练集中受支持表位（exact token match）才叠加核证据调制，**对未见表位（Unseen）自动恒等直通（零调制）**。

---

## 3. 输入数据格式

- **配对表（`train` / `validation` / `test` / `predict --input`）**：支持制表符分隔 TSV。
  - **训练/验证/评估**：需包含 `CDR3`、`Epitope`、`Label`（或 `label`）3 列（亦兼容含 `PairID`、`Source`、`Split` 的 6 列文件）；`predict` 仅需 `CDR3` 和 `Epitope`。
  - 序列要求：1–34 个标准 20 种氨基酸字符（自动去空格转大写；`forward_pairs` 要求肽段长度 ≤ 15）。
- **多肽袋表（`bags`）**：需包含 `CDR3`、`Epitope_candidates`（或 `Epitope`，候选肽段以英文逗号 `,` 分隔）以及 `BagLabel`（或 `Label` / `label`，`0` 或 `1`）。

---

<a id="core"></a>
## 4. 核心模块

| 文件 | 职责说明 |
|---|---|
| [`__init__.py`](__init__.py) | 包初始化标识 |
| [`run.py`](run.py) | 单次命令转发、多种子调度、检查与导出 |
| [`run_config.json`](run_config.json) | 设备、种子、数据与输出目录、MIL 复评精度 |
| [`__main__.py`](__main__.py) | CLI 入口（`train` / `evaluate` / `predict` 子命令、文件锁、阶段调度） |
| [`config.json`](config.json) | SIMIL v2 默认超参数、数据路径（默认 `Health/Seen`）与权重路径（`mil_init: null`） |
| [`data.py`](data.py) | TSV 解析（兼容 3 列与历史多列）、基于 SHA-256 的规范 `PairID`/`BagID`、张量打包与 `PackedBags` |
| [`model.py`](model.py) | Stage 1/2 模型 `AnchorMotifMILModel`：词表编码 `VOCAB`、`EndAwareEncoder`（Conv1d motif3/5 + Transformer）、`MaskedCrossBlock` 双向交叉注意力、`tcr_slots`/`peptide_slots` 对齐、门控注意力 `GatedAttention` |
| [`losses.py`](losses.py) | 实例 BCE、袋级注意力 BCE 及双向对称 KL 散度（R-Drop `binary_symmetric_kl`） |
| [`train.py`](train.py) | 配置读取、Stage 1 和 Stage 2 训练循环、批次采样、EMA 与学习率调度 |
| [`evaluate.py`](evaluate.py) | `load_model`（按 `stage` 加载 `AnchorMotifMILModel` 或 `MILModel`）、`probabilities` 推理与 `score_table` 指标计算 |
| [`utils.py`](utils.py) | 模式别名兼容、随机流隔离 `isolated_rng`、`file_sha256`、`seed_for` 确定性种子派生 |

### 第三阶段 MIL

| 文件 | 职责说明 |
|---|---|
| [`mil/__init__.py`](mil/__init__.py) | MIL 子包入口 |
| [`mil/model.py`](mil/model.py) | SIMIL v2 Stage-3 `MILModel` 与 `PeptideKernel` |
| [`mil/kernel_init.py`](mil/kernel_init.py) | 基于 Stage-2 编码器与训练单配对的表位白化球面原型聚类（`fit_kernel`） |
| [`mil/selection.py`](mil/selection.py) | 10 次 MC Dropout 前向打分与归一化袋内注意力计算（`score_members`）及置信度减标准差双排序伪标签筛选（`select_members`） |
| [`mil/training.py`](mil/training.py) | 自迭代多轮筛选–微调（`train_mil`）、SAM 锐度感知优化器两步扰动及断点轮次校验 |

<a id="runner"></a>
## 5. 统一入口

| 原入口 | 迁移后的命令 |
|---|---|
| `run_current.sh` | `python -m src.run train`、`evaluate`、`predict`，保留原参数 |
| `run_health_unseen.py` | `python -m src.run batch --dataset Health --split Unseen` |
| `run_random.py` | `python -m src.run batch --dataset Random` |

`batch` 默认训练全部三个阶段并导出预测。**只检查输入时加 `--check`，只复评已有权重时加 `--evaluate`。** 两个选项互斥。复评不读取训练袋，也不会启动训练。

```bash
python -m src.run batch --help
python -m src.run batch --dataset Random --check
python -m src.run batch --dataset Health --split Seen --evaluate --seeds 42
python -m src.run batch --dataset Random --split Unseen --evaluate --output outputs/recheck
```

### 配置与路径

- `--run-config` 选择运行配置，默认使用 [run_config.json](run_config.json)。`--config` 选择模型配置，默认读取运行配置的 `model_config`。命令行显式给出的种子列表和设备优先。
- `device` 为 `auto` 时，批处理优先使用 CUDA，否则使用 CPU。`seeds` 默认为 42 至 46，可用 `--seeds 42 43` 指定子集。
- `datasets` 按数据集配置。划分下的同名参数优先，路径中的 `{split}` 会替换成 `Seen` 或 `Unseen`。Health 默认跑 Unseen，Random 默认跑两个划分。
- `data_dir` 下按划分读取配对表。`bags` 指定各划分的训练袋文件。Random/Unseen 使用 [data/Random/Unseen/bags.tsv](../data/Random/Unseen/bags.tsv)，与 Seen 分开，详见[数据说明](../data/Random/README.md)。Random/Seen 使用共享采样计划，`shared_bag_seed` 保留原有的袋采样顺序。
- `runs_dir` 存放每次训练的新目录和每个种子的配置。`results_dir` 接收预测表，`export_weights_dir` 可选，用于额外导出权重。重复训练会更新同一导出目录下同名的结果，请按需分开目录。
- `weights_dir` 是批量复评的权重来源，下设 `seed_42` 等子目录。Health/Unseen 的三阶段权重位于[正式权重目录](../output/weight/SIMIL/Health/Unseen/)。复评默认输出全部阶段，可用 `--mode MIL` 限定阶段。`--output` 指定指标目录，文件写入 `<目录>/<数据集>/<划分>/seed_<种子>.json`。
- 单次运行继续支持 `python -m src`。统一入口兼容旧版 `evaluate --checkpoint`、`evaluate --output <运行目录>` 和仅带 `--output` 的训练命令。单次评估写指标时请同时指定 `--mode` 或 `--weights`，以区分记录指标的 JSON 文件和旧版运行目录。

### 复评精度

`mil_precision` 决定 MIL 推理精度，`mil_precision_by_seed` 可对指定种子覆盖。批量复评和训练后的预测导出均使用这些设置。单次 `evaluate` 和 `predict` 可通过 `--mil-precision` 选择，默认 `checkpoint`。这些选项不改变训练过程或前两个阶段的推理。

| 设置 | 行为 | 默认用途 |
|---|---|---|
| `checkpoint` | 沿用权重中的混合精度配置，使用 PyTorch sigmoid | Random/Unseen |
| `numpy_tf32` | 关闭 BF16 自动混合精度，允许矩阵乘法使用 TF32，使用 NumPy 计算概率 | Random/Seen 和 Health 的种子 43 至 46 |
| `numpy_fp32` | 在上一项基础上关闭矩阵乘法的 TF32，保留 cuDNN 设置 | Health 两个划分的种子 42 |

本地核验用了两套环境。Health 和 Random/Seen 使用 PyTorch 2.12.0+cu130，Random/Unseen 使用 2.6.0+cu124。若需逐项对齐历史指标，请分别在对应环境中用 `--split` 选择划分。`PYTHON_EXECUTABLE` 可指定要使用的 Python 解释器。
