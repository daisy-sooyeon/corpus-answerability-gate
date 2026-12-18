#!/bin/bash
# One-class search space (Table A.5, 170 configurations) with random_state RS (paper: 0 for selection).
# Output: results/oneclass_seed${RS}/{dataset}/{tag}/
# Usage: DATASET=hotpotqa RS=0 bash scripts/oneclass_grid.sh
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"

export PYTORCH_ALLOC_CONF=expandable_segments:True

DATASET="${DATASET:?set DATASET}"
RS="${RS:-0}"
SAMPLE_SIZE=1000
ENCODER_MODEL="mixedbread-ai/mxbai-embed-large-v1"
QGEN_CACHE_DIR="results/dataset"
SEED=2024
OUTPUT_DIR="results/oneclass_seed${RS}"

_skip_or_run() {
    local TAG="$1"; shift
    local METRICS="$OUTPUT_DIR/$DATASET/${TAG}/oneclass_${DATASET}_metrics.json"
    if [ -f "$METRICS" ]; then echo "  [SKIP] $TAG"; return 0; fi
    echo "  -> $TAG"
    $PYTHON -m src.oneclass \
        --dataset "$DATASET" --encoder_model "$ENCODER_MODEL" \
        --qgen_cache_dir "$QGEN_CACHE_DIR" --indist_source qgen \
        --sample_size $SAMPLE_SIZE --seed $SEED \
        --output_dir "$OUTPUT_DIR" \
        --val_ratio 0.2 --random_state $RS \
        "$@"
}

if [ "${SMOKE:-0}" = 1 ]; then  # quick end-to-end test: the selected configuration only
    _skip_or_run "cc_mahalanobis_qgen_n1_r0.20_pca256_origeval_v20" --method cc_mahalanobis \
        --tag_extra r0.20_pca256 --n_clusters_ratio 0.20 --pca_n_components 256
    exit 0
fi

echo "=== One-class grid search: $DATASET ==="
echo "Mahalanobis(8) + cc_mahal(8) + OC-SVM(40) + IForest(24) + DeepSVDD(90) = 170 configs"
echo ""

# ── 1. Mahalanobis ─────────────────────────────────────────────────────────────
# NORMALIZES × PCA_DIMS = 2 × 4 = 8
echo "--- Mahalanobis ---"
NORMALIZES=(1 0)
PCA_DIMS=(0 64 128 256)

for NORM in "${NORMALIZES[@]}"; do
    NORM_TAG=$([ "$NORM" = "1" ] && echo "n1" || echo "n0")
    NO_NORM_FLAG=$([ "$NORM" = "1" ] && echo "" || echo "--no_normalize")
    for PCA in "${PCA_DIMS[@]}"; do
        if [ "$PCA" = "0" ]; then
            EXTRA_TAG=""; PCA_FLAG=""
        else
            EXTRA_TAG="pca${PCA}"; PCA_FLAG="--pca_n_components $PCA"
        fi
        TAG="mahalanobis_qgen_${NORM_TAG}${EXTRA_TAG:+_$EXTRA_TAG}_origeval_v20"
        _skip_or_run "$TAG" --method mahalanobis --tag_extra "$EXTRA_TAG" $NO_NORM_FLAG $PCA_FLAG
    done
done

# ── 2. cc_mahalanobis ──────────────────────────────────────────────────────────
# RATIOS × PCA_DIMS = 4 × 2 = 8
echo ""
echo "--- cc_mahalanobis ---"
RATIOS=(0.02 0.05 0.10 0.20)
CCM_PCA_DIMS=(0 256)

for RATIO in "${RATIOS[@]}"; do
    for PCA in "${CCM_PCA_DIMS[@]}"; do
        if [ "$PCA" = "0" ]; then
            EXTRA_TAG="r${RATIO}"; PCA_FLAG=""
        else
            EXTRA_TAG="r${RATIO}_pca${PCA}"; PCA_FLAG="--pca_n_components $PCA"
        fi
        TAG="cc_mahalanobis_qgen_n1_${EXTRA_TAG}_origeval_v20"
        _skip_or_run "$TAG" --method cc_mahalanobis --tag_extra "$EXTRA_TAG" \
            --n_clusters_ratio $RATIO $PCA_FLAG
    done
done

# ── 3. OC-SVM ──────────────────────────────────────────────────────────────────
# NORMALIZES × NUS × GAMMAS = 2 × 5 × 4 = 40
echo ""
echo "--- OC-SVM ---"
NUS=(0.05 0.1 0.2 0.3 0.5)
GAMMAS=(scale auto 0.1 1.0)

for NORM in "${NORMALIZES[@]}"; do
    NORM_TAG=$([ "$NORM" = "1" ] && echo "n1" || echo "n0")
    NO_NORM_FLAG=$([ "$NORM" = "1" ] && echo "" || echo "--no_normalize")
    for NU in "${NUS[@]}"; do
        for GAMMA in "${GAMMAS[@]}"; do
            EXTRA_TAG="nu${NU}_g${GAMMA}"
            TAG="ocsvm_qgen_${NORM_TAG}_${EXTRA_TAG}_origeval_v20"
            _skip_or_run "$TAG" --method ocsvm --tag_extra "$EXTRA_TAG" $NO_NORM_FLAG \
                --nu $NU --gamma $GAMMA
        done
    done
done

# ── 4. Isolation Forest ────────────────────────────────────────────────────────
# N_ESTIMATORS × CONTAMINATIONS × MAX_FEATURES = 4 × 3 × 2 = 24
echo ""
echo "--- Isolation Forest ---"
N_ESTIMATORS=(100 200 500 1000)
CONTAMINATIONS=(0.05 0.1 0.2)
MAX_FEATURES=(1.0 0.5)

for N_EST in "${N_ESTIMATORS[@]}"; do
    for CONT in "${CONTAMINATIONS[@]}"; do
        for MF in "${MAX_FEATURES[@]}"; do
            if [ "$MF" = "1.0" ]; then
                EXTRA_TAG="n${N_EST}_c${CONT}"; MF_FLAG=""
            else
                EXTRA_TAG="n${N_EST}_c${CONT}_mf${MF}"; MF_FLAG="--max_features $MF"
            fi
            TAG="iforest_qgen_n1_${EXTRA_TAG}_origeval_v20"
            _skip_or_run "$TAG" --method iforest --tag_extra "$EXTRA_TAG" \
                --n_estimators $N_EST --contamination $CONT $MF_FLAG
        done
    done
done

# ── 5. Deep SVDD ───────────────────────────────────────────────────────────────
# ARCH_CONFIGS × LRS × DROPOUTS × WEIGHT_DECAYS = 5 × 3 × 3 × 2 = 90
# ARCH_CONFIGS: "hidden_dims... epochs" (the last element is the number of epochs)
# weight decay: "0.0" keeps the src.oneclass default (1e-6); the other value is 1e-4
echo ""
echo "--- Deep SVDD ---"
ARCH_CONFIGS=(
    "256 50"
    "512 128 50"
    "1024 256 100"
    "2048 512 128 100"
    "1024 512 128 64 150"
)
LRS=(1e-3 5e-4 1e-4)
DROPOUTS=(0.0 0.1 0.2)
WEIGHT_DECAYS=(0.0 1e-4)

for AC in "${ARCH_CONFIGS[@]}"; do
    read -ra PARTS <<< "$AC"
    N=${#PARTS[@]}
    EPOCHS="${PARTS[$((N-1))]}"
    HIDDEN_ARR=("${PARTS[@]:0:$((N-1))}")
    HIDDEN_TAG=$(IFS=_; echo "${HIDDEN_ARR[*]}")
    HIDDEN_STR="${HIDDEN_ARR[*]}"
    for LR in "${LRS[@]}"; do
        for DROPOUT in "${DROPOUTS[@]}"; do
            for WD in "${WEIGHT_DECAYS[@]}"; do
                if [ "$WD" = "0.0" ]; then
                    EXTRA_TAG="h${HIDDEN_TAG}_e${EPOCHS}_lr${LR}_d${DROPOUT}"; WD_FLAG=""
                else
                    EXTRA_TAG="h${HIDDEN_TAG}_e${EPOCHS}_lr${LR}_d${DROPOUT}_wd${WD}"; WD_FLAG="--svdd_wd $WD"
                fi
                TAG="deep_svdd_qgen_n1_${EXTRA_TAG}_origeval_v20"
                _skip_or_run "$TAG" --method deep_svdd --tag_extra "$EXTRA_TAG" \
                    --svdd_hidden_dims $HIDDEN_STR \
                    --svdd_epochs $EPOCHS \
                    --svdd_lr $LR \
                    --svdd_dropout $DROPOUT \
                    $WD_FLAG
            done
        done
    done
done

echo ""
echo "[$DATASET] One-class grid search done → $OUTPUT_DIR/$DATASET/"
