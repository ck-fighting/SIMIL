# Random 数据固定划分

## Unseen 按表位划分（v2 修复版：分内配对消除跨分区 CDR3 标签倒挂）

正样本逐行沿用 `data/Health/Unseen` 的对应分区，保留 `CDR3`、`Epitope`、`label` 三列及正例相对顺序。负样本严格沿用 `data/Random/Seen` 的 1:1 配方（50% 共享表位随机错配 + 50% UniRef50 负例），但改为**严格分内配对**（不再直接继承 `Random/Seen` 中的跨分区负例配对），从而彻底修复旧版中约 82.8% 的跨分区 CDR3 标签倒挂问题（修复后 `test_pos_in_train_neg` / `test_neg_in_train_pos` 均降至对称的 3.15%，`CDR3-only` 线性 AUC 由 `0.2809` 恢复至 `0.5000`）。

| 文件 | 正例 | Random 负例（50% 错配 + 50% UniRef50） | 总配对数 | 正例表位数 | 全部表位数 |
|---|---:|---:|---:|---:|---:|
| [Unseen/train.tsv](Unseen/train.tsv) | 43,358 | 43,358 | 86,716 | 601 | 22,280 |
| [Unseen/validation.tsv](Unseen/validation.tsv) | 5,420 | 5,420 | 10,840 | 75 | 2,785 |
| [Unseen/test.tsv](Unseen/test.tsv) | 5,421 | 5,421 | 10,842 | 75 | 2,786 |

任意两个分区的完整表位和配对交集均为空（`train/val/test` 间 CDR3 交集分别为 170 / 161 / 39 条，与 `Health/Unseen` 正样本一致）。

正式训练使用的 [Unseen/bags.tsv](Unseen/bags.tsv) 包含 108,306 个袋，包括 54,153 个 MIRA 阳性袋、27,076 个池互斥 MIRA 错配阴性袋和 27,077 个仅限训练集的 UniRef50 阴性袋。该文件保留了原始训练输入的全部五列。[划分清单](Unseen/split_manifest.json) 中的 `bags_sha256` 对应当前文件，`previous_three_column_bags_sha256` 对应旧三列版。

使用已发布权重和 `Unseen/test.tsv` 复评无需读取袋文件。[复评记录](../../output/others/random_unseen_recheck/verification.json)显示，旧批处理脚本使用的 `Seen/bags.tsv` 与 Unseen 验证集、测试集分别有 7 个和 10 个表位重叠，无法沿用正式实验的未见表位划分。

## Seen 按 CDR3 划分

沿用历史 `random_match_inherited_cdr3_v1`，随机种子 20261104，按完整 CDR3 分组，比例约 8:1:1。同一 CDR3 全部进入同一分区，阳性配对继承历史 `dual_head_mil/data` 的分区归属。

合并单配对数据与 VDJdb，去掉 24 个跨来源重复阳性，共 108,422 条配对。负例沿用历史数据，包含随机错配与 UniRef50 片段，不重新抽样。

| 文件 | 总数 | 正例 | 负例 |
|---|---:|---:|---:|
| train.tsv | 86,732 | 43,357 | 43,375 |
| validation.tsv | 10,845 | 5,421 | 5,424 |
| test.tsv | 10,845 | 5,421 | 5,424 |

三份数据之间完整 CDR3 和配对均无重叠；允许 peptide 重叠。该历史划分只包含实例，不包含 bags。

文件恢复自 `/home/dataset-local/CDR3_SIMIL/outputs/esm2_cross_attention/splits/Random_match/`，当前三张配对 TSV 保留历史文件的配对、标签和行顺序。历史目录中的 `split_manifest.json` 记录原始协议、计数和 SHA-256。当前 `Seen/bags.tsv` 按袋存放，每个 `Epitope` 单元格包含原顺序的逗号分隔候选列表，`label` 作用于整袋。
