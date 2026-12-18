#!/bin/bash
# Selected configurations with train seeds 0-4, Table 4.1 / Table A.7 and the larger-corpus check (Section 4.2.4).
set -e; cd "$(dirname "$0")/.."; source scripts/common.sh
for DS in $DATASETS; do for S in $SEEDS; do
  [ -f "$(ckpt $DS $S)_metrics.json" ] || train_gate $DS $S results/contrastive_seeds
done; done
$PY -m scripts.analysis.baseline_seeds --phase kmeans
$PY -m scripts.analysis.baseline_seeds --phase gmm_labels
$PY -m scripts.analysis.baseline_seeds --phase gmm_summarize      # vLLM (Qwen3-8B)
$PY -m scripts.analysis.baseline_seeds --phase gmm_score
$PY -m scripts.analysis.baseline_seeds --phase oneclass
$PY -m scripts.analysis.detection_eval --phase table              # -> results/tables/table4_1.csv
$PY -m scripts.analysis.detection_eval --phase distractor         # -> results/tables/distractor.csv
