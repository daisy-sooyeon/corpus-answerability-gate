#!/bin/bash
# Synthetic-label audit (Section 5.1) with two LLM judges.
set -e; cd "$(dirname "$0")/.."; source scripts/common.sh
$PY -m scripts.analysis.label_audit --phase prep
$PY -m scripts.analysis.label_audit --phase judge --judge meta-llama/Llama-3.1-8B-Instruct
$PY -m scripts.analysis.label_audit --phase judge --judge google/gemma-2-9b-it
$PY -m scripts.analysis.label_audit --phase report    # -> results/label_audit/audit_summary.csv
