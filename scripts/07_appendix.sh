#!/bin/bash
# Appendix A.1 (downstream retrievers), A.2 (threshold calibration), A.3 (closed-book).
set -e; cd "$(dirname "$0")/.."; source scripts/common.sh
# A.1: ungated runs with each retriever; mxbai reuses the ungated run of scripts/04_downstream.sh
mkdir -p results/retriever_backbone
[ -e results/retriever_backbone/mxbai ] || ln -s ../downstream/ungated results/retriever_backbone/mxbai
for RT in "bge:dense:BAAI/bge-large-en-v1.5" "e5:dense:intfloat/e5-large-v2" \
          "contriever:dense:facebook/contriever" "bm25:bm25:"; do
  IFS=: read -r NAME BACKEND MODEL <<< "$RT"
  for DS in $DATASETS; do for M in $MODELS; do
    $PY -m src.main --dataset $DS --model $M --output_dir results/retriever_backbone/$NAME \
      --retriever_backend $BACKEND ${MODEL:+--retriever_model $MODEL}
  done; done
  $PY -m src.evaluation.analyze_results --results_dir results/retriever_backbone/$NAME
done
$PY -m scripts.analysis.retriever_backbones   # -> results/tables/table_a1_retrievers.csv
# A.2
$PY -m scripts.analysis.threshold_sensitivity # -> results/tables/threshold_sensitivity.csv
# A.3: closed-book answers on all 1,000 questions per dataset
for M in $MODELS; do
  $PY -m src.closed_book_eval --datasets $DATASETS --model $M --sample_size 1000 --output_dir results/closed_book
done
$PY -m src.evaluation.analyze_results --results_dir results/closed_book
