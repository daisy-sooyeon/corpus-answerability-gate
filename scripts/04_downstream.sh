#!/bin/bash
# Downstream RAG at U80 (Section 4.2.2): Figure 4.1 and Table 4.2. Needs a GPU (vLLM).
# Contrastive gate = train seed 0 checkpoint; retrieval-score gate = gold-only pool. Masking rule: overlap.
set -e; cd "$(dirname "$0")/.."; source scripts/common.sh
$PY -m scripts.analysis.u80_thresholds        # -> results/u80/thresholds.json, results/u80/skip.csv (Table 4.2)
for DS in $DATASETS; do for M in $MODELS; do
  $PY -m src.main --dataset $DS --model $M --output_dir results/downstream/ungated
  $PY -m src.main --dataset $DS --model $M --output_dir results/downstream/rs_gold_u80 \
    --gate retrieval_score --retrieval_score_pool gold --gate_threshold "$(th rs_gold/$DS)"
  $PY -m src.main --dataset $DS --model $M --output_dir results/downstream/ours_u80 \
    --gate contrastive --gate_ckpt "$(ckpt $DS 0)" --gate_threshold "$(th ours/$DS/ts0)"
done; done
for P in ungated rs_gold_u80 ours_u80; do $PY -m src.evaluation.analyze_results --results_dir results/downstream/$P; done
$PY scripts/plots/plot_downstream.py          # -> figures/downstream_u80.{png,pdf}
