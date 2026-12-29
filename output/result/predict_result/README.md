# 预测结果

方法对比数据按数据集或任务存放在 [methods_compare](methods_compare/) 下。在下列三个目录中，可以按方法名直接打开 TSV 文件。

| 目录 | 每个方法文件包含的结果 |
|---|---|
| [Health](methods_compare/Health/) | Health 正式测试集的逐样本预测。 |
| [Random](methods_compare/Random/) | Random 正式测试集的逐样本预测。 |
| [deconvolution](methods_compare/deconvolution/) | Health/Seen、种子 42 的解卷积预测，每种方法各有 53,720 个候选评分。 |

七种基线分别为 ERGO-II、MINT、PanPep、T-SCAPE、UniPMT、UnifyImmun 和 deepAntigen。`SIMIL.tsv` 是最终 MIL 阶段。`SIMIL_Instance_only.tsv` 和 `SIMIL_Instance_and_bag.tsv` 是两个中间阶段。

## 查找一次测试预测

例如，[Health 下的 MINT.tsv](methods_compare/Health/MINT.tsv) 包含 Seen、Unseen 两个划分以及种子 42–46 的逐样本结果。按 `evaluation_split` 和 `seed` 筛选即可定位一次运行。`Label` 是真实标签，`Probability` 是预测概率。原表中的 `Split` 表示样本来自测试集。两个 SIMIL 中间阶段的测试表收录 Seen 数据。

Health、Random 各目录的 `runs/` 保存逐次运行的原始 TSV，`receipts/` 保存原运行记录，`PHATE/` 保存 Seen 的坐标、概率和类别。正式测试集共 180 份原始 TSV，合计 1,951,710 条预测。

## 解卷积和其他预测

解卷积目录中每种方法一张表，含袋编号、候选编号、序列、真实标签和预测概率。可在[逐候选对照表](methods_compare/deconvolution/predictions_by_candidate.tsv)中横向比较全部方法。`runs/` 保存原始评分数组及其运行记录，`shared/` 保存候选表、真值和测试行号映射。

[单细胞预测](single_cell/)包含配对概率和克隆型分类（SIMIL v2 代表聚类种子为 `seed_44`）。[案例预测](case_study/)包含 7N1F 的接触分数、模型排名和概率。

[文件清单](manifest.tsv) 记录归档路径、任务、方法、划分、种子、适用的行数和 SHA-256。归档路径相对本目录，来源和运行记录中的相对路径从项目根目录计算。
