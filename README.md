# SIMIL

**Self-Iterative Multiple-Instance Learning (SIMIL)** predicts whether a T-cell receptor (TCR) binds a SARS-CoV-2 peptide. SIMIL learns from individually labeled TCR–peptide pairs (*singletons*) and from groups of candidate peptides tested against one TCR (*bags*). Each bag has one label for the entire group.

## Installation

Run the commands below from the repository root on Linux x86-64. The [requirements](requirements.txt) include PyTorch 2.9.1 with CUDA 12.9 and the Python packages for analysis and figure export. An NVIDIA GPU is recommended for training.

```bash
conda create -n simil python=3.11 -y
conda activate simil
python -m pip install -r requirements.txt
python -m pip check
```

## Quick start

### Evaluate a checkpoint

Evaluate the final model on the **Health / Seen** test set using seed 42. This prints the test metrics without starting training.

```bash
python -m src.run batch --dataset Health --split Seen --seeds 42 --evaluate --mode MIL
```

Both [Health](data/Health/) and [Random](data/Random/) support two splits. **Seen** allows peptides to appear in both training and test sets. **Unseen** holds out test peptides from training. Omit `--seeds 42` to evaluate all five seeds (42–46).

### Predict individual pairs

This example uses the same checkpoint and precision as the evaluation above. To score your own pairs, pass a tab-separated file with `CDR3` and `Epitope` columns to `--input`. The output keeps the input columns and adds `MIL_probability`.

```bash
python -m src.run predict --mode MIL --mil-precision numpy_fp32 \
  --weights output/weight/SIMIL/Health/Seen/seed_42 \
  --input data/Health/Seen/test.tsv --output predictions.tsv
```

### Train from scratch

```bash
python -m src.run batch --dataset Health --split Seen --seeds 42
```

Add `--check` to validate inputs without training. [run_config.json](src/run_config.json) sets dataset paths, seeds and output directories. [config.json](src/config.json) sets model and training parameters. See the [CLI guide](src/README.md) for all options.

## Benchmark results

The table shows the mean ± standard deviation of SIMIL v2 test scores across seeds 42–46.

| Dataset | Split | ROC-AUC | PR-AUC |
| --- | --- | ---: | ---: |
| Health | Seen | 0.8119 ± 0.0014 | 0.8234 ± 0.0016 |
| Health | Unseen | 0.7101 ± 0.0033 | 0.7153 ± 0.0031 |
| Random | Seen | 0.8596 ± 0.0013 | 0.8390 ± 0.0021 |
| Random | Unseen | 0.7163 ± 0.0048 | 0.6435 ± 0.0143 |

[Full benchmark table](output/result/Table/Fig%202-3/Fig%202-3.xlsx) · [Predictions](output/result/predict_result/) · [Checkpoints](output/weight/SIMIL/) · [Figures](output/result/Figure/)

## Model overview

1. **Joint pre-training** (`Instance_and_bag`) learns from singletons and bags together. Gated attention combines the candidate pairs into a single representation for each bag.
2. **Iterative fine-tuning** (`MIL`) selects high-confidence pairs from positive bags and fine-tunes the model on these pairs alongside the labeled singletons.

The training command also runs `Instance_only`, an independent baseline trained on singletons alone.

![SIMIL workflow showing joint pre-training, the TCR–peptide interaction encoder, gated attention pooling and iterative fine-tuning](docs/simil-workflow.png)
