#!/bin/bash
# Configuration selection with seed 0 (Section 4.1.4, Appendix A.5): one configuration per method, shared across
# the four datasets, chosen by the mean F1 on the generated calibration questions.
set -e; cd "$(dirname "$0")/.."; source scripts/common.sh
# contrastive gate: 108-configuration grid -> results/contrastive_grid/val_f1_mean4.csv
$PY -m scripts.analysis.contrastive_grid --datasets $DATASETS --seeds 0
$PY -m scripts.analysis.contrastive_grid --phase report
# K-means / GMM (summary-center variants need vLLM for Qwen3-8B summaries)
export BASELINE_SEED=0
$PY -m scripts.analysis.baseline_grid --phase fit --family kmeans --datasets $DATASETS
$PY -m scripts.analysis.baseline_grid --phase fit --family gmm --datasets $DATASETS
$PY -m scripts.analysis.baseline_grid --phase labels --datasets $DATASETS
$PY -m scripts.analysis.baseline_grid --phase summarize
$PY -m scripts.analysis.baseline_grid --phase score
# one-class grid (170 configurations per dataset, random_state 0) -> results/oneclass_seed0
for DS in $DATASETS; do DATASET=$DS RS=0 bash scripts/oneclass_grid.sh; done
$PY -m scripts.analysis.baseline_grid --phase oneclass
$PY -m scripts.analysis.baseline_grid --phase select   # -> results/baseline_grid_s0/selected.csv
