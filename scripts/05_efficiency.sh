#!/bin/bash
# Computational cost (Section 4.2.3): index size, end-to-end runtime (Table 4.3) and CPU training time.
# Run the latency measurements with no other job on the GPU.
set -e; cd "$(dirname "$0")/.."; source scripts/common.sh
$PY -m scripts.analysis.efficiency --phase index
for DS in $DATASETS; do for M in $MODELS; do
  $PY -m src.main --dataset $DS --model $M --output_dir results/latency/ungated
  $PY -m src.main --dataset $DS --model $M --output_dir results/latency/rs_gold \
    --gate retrieval_score --retrieval_score_pool gold --gate_threshold "$(th rs_gold/$DS)"
  $PY -m src.main --dataset $DS --model $M --output_dir results/latency/ours \
    --gate contrastive --gate_ckpt "$(ckpt $DS 0)" --gate_threshold "$(th ours/$DS/ts0)"
done; done
$PY -m scripts.analysis.efficiency --phase latency
# CPU training time (seed 0; embeddings are cached by the earlier steps)
for DS in $DATASETS; do CUDA_VISIBLE_DEVICES= train_gate $DS 0 results/cpu_train_time; done
$PY -m scripts.analysis.efficiency --phase cputime
