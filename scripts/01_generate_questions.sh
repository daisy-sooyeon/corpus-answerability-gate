#!/bin/bash
# Section 4.1.2: corpus-derived questions (Qwen3-8B, 10 answerable + 10 unsupported per gold passage).
# Writes results/dataset/qgen_{dataset}.json and qgen_{dataset}_unans_filtered.json. Needs a GPU (vLLM).
set -e; cd "$(dirname "$0")/.."; source scripts/common.sh
[ -f data/bioasq/bioasq_factoid.jsonl ] || $PY -m scripts.data.fetch_bioasq_factoid
for DS in $DATASETS; do
  $PY -m src.generate_questions --dataset $DS --qgen_model Qwen/Qwen3-8B --n_questions ${N_QUESTIONS:-10} \
    --sim_threshold 0.9 --qgen_cache_dir results/dataset
done
