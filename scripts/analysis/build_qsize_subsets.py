"""
Nested training subsets for the corpus-derived question-size ablation (Section 4.3.2, Table 4.5).

  1) The full generated pool is split exactly as build_qgen_splits does (dedup -> drop unsupported questions
     that also appear as answerable -> seeded shuffle -> 80:20). The 20% calibration part (val_fixed) is shared
     by every K.
  2) Within the 80% training part, every question is assigned to its most similar gold passage (capacity 10 per
     passage, best-first) and the K most similar questions per passage form train_qn{K}, K in {1, 2, 5, 10};
     the subsets are nested.
src/contrastive.py --qgen_cache_dir .../train_qn{K} --val_qgen_cache_dir .../val_fixed trains on a subset with
the fixed calibration set.

Usage: python -m scripts.analysis.build_qsize_subsets --dataset hotpotqa
"""
import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.loader import get_loader_and_mode
from src.data.modifier import ContextModifier
from src.eval_sets import gold_passages_from_samples, encode_cached

SOURCE_CACHE_DIR = "results/dataset"
OUTPUT_ROOT = "results/dataset_qgen_subset_fixedval"
ENCODER_MODEL = "mixedbread-ai/mxbai-embed-large-v1"
SAMPLE_SIZE = 1000
KS = (1, 2, 5, 10)
SEED = 2024        # split seed (as in src/contrastive.py)
VAL_RATIO = 0.2


def _dedup_split(items: list[str], seed: int, val_ratio: float) -> tuple[list[str], list[str]]:
    """Same dedup -> shuffle(seed) -> split as build_qgen_splits(ratios=(1-val_ratio, val_ratio, 0)),
    including the independent int() truncation of n_tr and n_va."""
    uniq = list(dict.fromkeys(items))
    random.Random(seed).shuffle(uniq)
    n = len(uniq)
    n_tr = int(n * (1.0 - val_ratio))
    n_va = int(n * val_ratio)
    return uniq[:n_tr], uniq[n_tr:n_tr + n_va]


def _group_by_nearest_passage(q_embs: np.ndarray, p_embs: np.ndarray,
                               capacity: int = 10) -> list[list[int]]:
    """Capacity-constrained best-first assignment of questions to their most similar passage."""
    Q, P = q_embs.shape[0], p_embs.shape[0]
    sims = q_embs @ p_embs.T
    order = np.argsort(-sims, axis=None)
    q_idx_all = (order // P).tolist()
    p_idx_all = (order % P).tolist()

    assigned_q = [-1] * Q
    cap_left = [capacity] * P
    n_assigned = 0
    for qi, pi in zip(q_idx_all, p_idx_all):
        if assigned_q[qi] != -1 or cap_left[pi] <= 0:
            continue
        assigned_q[qi] = pi
        cap_left[pi] -= 1
        n_assigned += 1
        if n_assigned == Q:
            break

    groups: list[list[int]] = [[] for _ in range(P)]
    for qi in range(Q):
        pi = assigned_q[qi]
        if pi != -1:
            groups[pi].append(qi)
    for pi in range(P):
        groups[pi].sort(key=lambda qi: -sims[qi, pi])
    n_dropped = Q - n_assigned
    if n_dropped:
        print(f"  [warn] {n_dropped}/{Q} questions dropped (capacity exhausted)")
    return groups


def build(dataset: str):
    loader_fn, mode = get_loader_and_mode(dataset)
    samples = loader_fn(SAMPLE_SIZE)
    samples = ContextModifier(samples, removal_ratio=0.2, seed=42, mode=mode).modify()
    gold_passages = gold_passages_from_samples(samples)
    print(f"[{dataset}] gold_passages={len(gold_passages)}")

    ans_path = os.path.join(SOURCE_CACHE_DIR, f"qgen_{dataset}.json")
    unans_path = os.path.join(SOURCE_CACHE_DIR, f"qgen_{dataset}_unans_filtered.json")
    with open(ans_path) as f:
        ans_questions_raw = json.load(f)
    with open(unans_path) as f:
        unans_questions_raw = json.load(f)

    # ── 1) fixed calibration set, in exactly the order of build_qgen_splits (seeds: seed, seed+1);
    # the cross-class dedup must happen before the split or the split boundary moves.
    ans_uniq = list(dict.fromkeys(ans_questions_raw))
    unans_uniq = list(dict.fromkeys(unans_questions_raw))
    ans_set = set(ans_uniq)
    unans_uniq = [q for q in unans_uniq if q not in ans_set]

    ans_train_full, ans_val = _dedup_split(ans_uniq, SEED, VAL_RATIO)
    unans_train_full, unans_val = _dedup_split(unans_uniq, SEED + 1, VAL_RATIO)

    print(f"[{dataset}] train_full: ans={len(ans_train_full)} unans={len(unans_train_full)}  "
          f"val (fixed): ans={len(ans_val)} unans={len(unans_val)}")

    val_dir = os.path.join(OUTPUT_ROOT, dataset, "val_fixed")
    os.makedirs(val_dir, exist_ok=True)
    with open(os.path.join(val_dir, f"qgen_{dataset}.json"), "w") as f:
        json.dump(ans_val, f, ensure_ascii=False, indent=2)
    with open(os.path.join(val_dir, f"qgen_{dataset}_unans_filtered.json"), "w") as f:
        json.dump(unans_val, f, ensure_ascii=False, indent=2)
    print(f"[{dataset}] fixed calibration set -> {val_dir}")

    # ── 2) nested K subsets inside the training part only ─────────────────────
    p_embs = encode_cached(gold_passages, ENCODER_MODEL,
                            f"qgensubset_goldp_{dataset}_n{len(gold_passages)}", normalize=True)
    ans_embs = encode_cached(ans_train_full, ENCODER_MODEL,
                              f"qgensubset_fixedval_ans_train_{dataset}_n{len(ans_train_full)}",
                              normalize=True)
    unans_embs = encode_cached(unans_train_full, ENCODER_MODEL,
                                f"qgensubset_fixedval_unans_train_{dataset}_n{len(unans_train_full)}",
                                normalize=True)

    ans_groups = _group_by_nearest_passage(ans_embs, p_embs)
    unans_groups = _group_by_nearest_passage(unans_embs, p_embs)

    ans_sizes = [len(g) for g in ans_groups]
    unans_sizes = [len(g) for g in unans_groups]
    print(f"[{dataset}] train ans per-passage:   min={min(ans_sizes)} max={max(ans_sizes)} "
          f"mean={np.mean(ans_sizes):.2f}")
    print(f"[{dataset}] train unans per-passage: min={min(unans_sizes)} max={max(unans_sizes)} "
          f"mean={np.mean(unans_sizes):.2f}")

    for k in KS:
        ans_subset = [ans_train_full[qi] for g in ans_groups for qi in g[:k]]
        unans_subset = [unans_train_full[qi] for g in unans_groups for qi in g[:k]]
        out_dir = os.path.join(OUTPUT_ROOT, dataset, f"train_qn{k}")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"qgen_{dataset}.json"), "w") as f:
            json.dump(ans_subset, f, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, f"qgen_{dataset}_unans_filtered.json"), "w") as f:
            json.dump(unans_subset, f, ensure_ascii=False, indent=2)
        print(f"[{dataset}] train_qn{k}: ans={len(ans_subset)}  unans={len(unans_subset)} → {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True,
                    choices=["hotpotqa", "musique", "2wiki", "bioasq_factoid"])
    args = p.parse_args()
    build(args.dataset)


if __name__ == "__main__":
    main()
