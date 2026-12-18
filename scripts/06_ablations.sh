#!/bin/bash
# Ablations (Section 4.3): repulsion (Table 4.4), number of generated questions (Table 4.5), hyperparameters (Fig. 4.2).
set -e; cd "$(dirname "$0")/.."; source scripts/common.sh
for DS in $DATASETS; do for S in $SEEDS; do
  # w/o repulsion: the same configuration with neg_mode none
  train_gate $DS $S results/contrastive_norepel --neg_mode none
  # nested subsets K = 1, 2, 5, 10 with a fixed calibration set
  [ "$S" = 0 ] && $PY -m scripts.analysis.build_qsize_subsets --dataset $DS
  for K in 1 2 5 10; do
    train_gate $DS $S results/contrastive_qsize/qn$K --qgen_cache_dir results/dataset_qgen_subset_fixedval/$DS/train_qn$K \
      --val_qgen_cache_dir results/dataset_qgen_subset_fixedval/$DS/val_fixed
  done
done; done
$PY -m scripts.analysis.ablation_tables
# one-at-a-time sweeps around the selected configuration (HotpotQA, 2WikiMultiHopQA)
for DS in $(echo $DATASETS | tr ' ' '\n' | grep -xE 'hotpotqa|2wiki'); do for S in $SEEDS; do
  for T in 0.05 0.07 0.15 0.2 0.3; do train_gate $DS $S results/contrastive_hparam --temperature $T; done
  for A in 0.5 1.0 4.0 8.0 16.0; do train_gate $DS $S results/contrastive_hparam --repel_alpha $A; done
  for D in -0.3 -0.2 -0.1 0.1 0.2; do train_gate $DS $S results/contrastive_hparam --repel_margin $D; done
done; done
$PY scripts/plots/plot_hparam.py              # -> figures/hparam_sensitivity.{png,pdf}
