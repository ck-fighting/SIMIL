# 预测结果

方法对比数据按数据集或任务存放在 [methods_compare](methods_compare/) 下：

| 目录 | 包含的结果 |
|---|---|
| [Health](methods_compare/Health/) | Health 正式测试集的逐次运行预测，按 `runs/{Seen,Unseen}/<方法>/seed_{42..46}.tsv` 存放。 |
| [Random](methods_compare/Random/) | Random 正式测试集的逐次运行预测，按 `runs/{Seen,Unseen}/<方法>/seed_{42..46}.tsv` 存放。 |
| [deconvolution](methods_compare/deconvolution/) | Health/Seen、种子 42–46 的 5 种子解卷积预测，每种方法各有 268,600 个候选评分（每粒种子 53,720 个）。 |

七种基线分别为 ERGO-II、MINT、PanPep、T-SCAPE、UniPMT、UnifyImmun 和 deepAntigen。SIMIL 包含最终阶段 `MIL` 以及两个中间阶段 `Instance_only` 和 `Instance_and_bag`。

## 查找一次测试预测

- **Health / Random**：直接在 [Health/runs](methods_compare/Health/runs/) 或 [Random/runs](methods_compare/Random/runs/) 下按 `Seen` 或 `Unseen` → 方法名 → `seed_42.tsv` 至 `seed_46.tsv` 打开对应文件（SIMIL 位于 `SIMIL/{MIL,Instance_only,Instance_and_bag}/`）。每份文件包含 `CDR3`、`Epitope`、`Label`、`PairID`、`Source`、`Split`、`Probability` 七列。

## 解卷积和其他预测

- 解卷积目录提供单份测试输入表 [deconvolution_bags.tsv](methods_compare/deconvolution/deconvolution_bags.tsv)（5,372 个袋、53,720 条候选配对及真实标签，不含预测分数）；每种方法另有一张表（`SIMIL.tsv` 为最终 MIL 阶段，`SIMIL_Instance_only.tsv` 与 `SIMIL_Instance_and_bag.tsv` 为两个中间阶段），含种子、袋编号、候选编号、序列、真实标签和预测概率，也可在 [逐候选对照表](methods_compare/deconvolution/predictions_by_candidate.tsv) 中横向比较全部方法。
- [单细胞预测](single_cell/) 包含克隆型表位预测（[clonotype_predictions.tsv](single_cell/clonotype_predictions.tsv)）、配对结合概率（[pair_scores.tsv](single_cell/pair_scores.tsv)）及供体-表位汇总点（[cohort_triplet_points.tsv](single_cell/cohort_triplet_points.tsv)）。
- [案例预测](case_study/7N1F/) 包含 7N1F 的残基接触分数（[contact_scores.tsv](case_study/7N1F/contact_scores.tsv)）和展示突变体的模型排名与概率（[displayed_case_predictions.tsv](case_study/7N1F/displayed_case_predictions.tsv)）。
