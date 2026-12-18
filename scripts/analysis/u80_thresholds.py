"""
U80 operating point (Section 3.4) and skip ratios (Table 4.2).

U80 = the smallest threshold whose unanswerable recall on the calibration questions is >= 80%
(skip rule: score < threshold). With the calibration scores sorted, this is the value just above
the ceil(0.8 n)-th score.
  Contrastive gate : calibration split (seed 2024, 20%) unsupported questions; one threshold per train seed.
  Retrieval score  : all generated unsupported questions (the retrieval-score gate has no training split);
                     score = max mxbai cosine to the gold-only pool.
Output
  results/u80/thresholds.json : {"ours/{ds}/ts{s}": th, "rs_gold/{ds}": th}
  results/u80/skip.csv        : test skip ratio / unanswerable recall per dataset and train seed (Table 4.2)

Usage: python -m scripts.analysis.u80_thresholds
"""
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.loader import get_loader_and_mode
from src.data.modifier import ContextModifier
from src.eval_sets import build_qgen_splits, encode_cached, load_qgen
from src.retrieval.retriever import gold_pool_from_samples

ENC = "mixedbread-ai/mxbai-embed-large-v1"
DATASETS = os.environ.get("DATASETS", "hotpotqa musique 2wiki bioasq_factoid").split()
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0 1 2 3 4").split()]
CKPT = "results/contrastive_seeds/{ds}/infonce_d128_t0.1_e40_q_repel_a2m0_sp2024_ts{s}_origeval_v20/contrastive_{ds}"
OUT = "results/u80"


def exact_th(unans_scores, pct=80):
    s = np.sort(np.asarray(unans_scores, dtype=np.float32))
    k = math.ceil(pct / 100 * len(s))
    return float(np.nextafter(s[k - 1], np.float32(np.inf)))


def main():
    from src.retrieval.answerability_classifier import AnswerabilityGate
    os.makedirs(OUT, exist_ok=True)
    ths, rows = {}, []
    for ds in DATASETS:
        loader, mode = get_loader_and_mode(ds)
        samples = ContextModifier(loader(1000), removal_ratio=0.2, seed=42, mode=mode).modify()
        test_q = [s.question for s in samples]
        y = np.array([s.context_removed for s in samples])

        _, unans = load_qgen("results/dataset", ds)
        uq = encode_cached(unans, ENC, f"u80_qgen_unans_{ds}_n{len(unans)}")
        pool = gold_pool_from_samples(samples)
        pe = encode_cached(pool, ENC, f"u80_rs_gold_pool_{ds}_n{len(pool)}")
        sc = np.concatenate([(uq[i:i + 4096] @ pe.T).max(1) for i in range(0, len(uq), 4096)])
        ths[f"rs_gold/{ds}"] = exact_th(sc)

        _, val, _ = build_qgen_splits(ds, cache_dir="results/dataset", seed=2024, ratios=(0.8, 0.2, 0.0))
        val_unans = [q for q, l in zip(val.queries, val.labels) if l == 1]
        for s in SEEDS:
            gate = AnswerabilityGate(encoder_model=ENC).load(CKPT.format(ds=ds, s=s))
            th = exact_th(gate.scores(val_unans))
            skip = gate.scores(test_q) < th
            ths[f"ours/{ds}/ts{s}"] = th
            rows.append({"dataset": ds, "seed": s, "threshold": th, "skip": float(skip.mean()),
                         "unans_recall": float(skip[y].mean()), "ans_skip": float(skip[~y].mean())})
            print(f"[u80] {ds:15s} ts{s} th={th:.4f} skip {skip.mean() * 100:.1f}%", flush=True)
            del gate
    json.dump(ths, open(f"{OUT}/thresholds.json", "w"), indent=2)
    with open(f"{OUT}/skip.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for ds in DATASETS + ["mean"]:
        sk = [r["skip"] for r in rows if ds == "mean" or r["dataset"] == ds]
        if ds == "mean":
            per_seed = [np.mean([r["skip"] for r in rows if r["seed"] == s]) for s in SEEDS]
            print(f"Table 4.2 average: {np.mean(per_seed) * 100:.1f} ± {np.std(per_seed, ddof=1) if len(per_seed) > 1 else 0 * 100:.1f}")
        else:
            print(f"Table 4.2 {ds:15s}: {np.mean(sk) * 100:.1f} ± {np.std(sk, ddof=1) if len(sk) > 1 else 0 * 100:.1f}")


if __name__ == "__main__":
    main()
