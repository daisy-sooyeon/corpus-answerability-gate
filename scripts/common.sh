# Shared settings for the pipeline scripts (sourced). Run everything from the repository root.
# Environment overrides: DATASETS, MODELS, SEEDS, N_QUESTIONS, VLLM_CONFIG (vLLM settings file, e.g. a lower
# gpu_memory_utilization), SMOKE=1 (quick end-to-end test: tiny selection grids).
PY="${PYTHON:-python}"
DATASETS="${DATASETS:-hotpotqa musique 2wiki bioasq_factoid}"
MODELS="${MODELS:-Qwen/Qwen3-4B Qwen/Qwen3-8B google/gemma-3-4b-it meta-llama/Llama-3.1-8B-Instruct}"
export DATASETS SEEDS="${SEEDS:-0 1 2 3 4}"
export SEEDS
ENC=mixedbread-ai/mxbai-embed-large-v1
TAG=infonce_d128_t0.1_e40_q_repel_a2m0   # selected configuration (Section 4.1.4)
# train the contrastive gate: train_gate <dataset> <train_seed> <output_dir> [extra src.contrastive args]
train_gate() {
  local ds=$1 ts=$2 out=$3; shift 3
  $PY -m src.contrastive --dataset "$ds" --qgen_cache_dir results/dataset --sample_size 1000 --seed 2024 \
    --train_seed "$ts" --proj_dim 128 --temperature 0.1 --epochs 40 --lr 1e-4 --n_hard_negs 32 \
    --neg_mode q_repel --repel_alpha 2.0 --repel_margin 0.0 --val_ratio 0.2 --encoder_model $ENC \
    --output_dir "$out" --tag_extra "sp2024_ts${ts}" "$@"
}
ckpt() { echo "results/contrastive_seeds/$1/${TAG}_sp2024_ts${2:-0}_origeval_v20/contrastive_$1"; }
th() { $PY -c "import json; print(json.load(open('results/u80/thresholds.json'))['$1'])"; }
