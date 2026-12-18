"""
Answerability-detection results: Table 4.1 / Table A.7 and the larger-corpus robustness check (Section 4.2.4).

--phase table
  Contrastive (ours): five checkpoints of the selected configuration (train seeds 0-4), metrics written by
                      src.contrastive (calibration balanced-accuracy threshold) -> mean +- std.
  K-means / GMM / one-class: results/baseline_seeds (scripts.analysis.baseline_seeds) -> mean +- std.
  Retrieval score   : score = max mxbai cosine between the query and the gold-only pool (no masking);
                      threshold = calibration balanced accuracy on the generated calibration split.
  -> results/tables/table4_1.csv

--phase distractor
  The candidate pool is expanded with the benchmark distractor passages (fractions 0, 0.25, 0.5, 1.0 of all
  distractors, fixed order); the gates are not retrained and only the thresholds are recalibrated on the
  calibration split (balanced accuracy). The contrastive gate projects the added passages with its passage head.
  BioASQ-Factoid has no distractors.  -> results/tables/distractor.csv

Usage:
  python -m scripts.analysis.detection_eval --phase table
  python -m scripts.analysis.detection_eval --phase distractor
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.loader import get_loader_and_mode
from src.data.modifier import ContextModifier
from src.eval_sets import build_qgen_splits, compute_metrics, encode_cached, gold_passages_from_samples, \
    sweep_threshold, _l2norm

ENC = "mixedbread-ai/mxbai-embed-large-v1"
DATASETS = os.environ.get("DATASETS", "hotpotqa musique 2wiki bioasq_factoid").split()
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0 1 2 3 4").split()]
TAG = "infonce_d128_t0.1_e40_q_repel_a2m0"
CKPT = "results/contrastive_seeds/{ds}/" + TAG + "_sp2024_ts{s}_origeval_v20/contrastive_{ds}"
FRACS = [0.0, 0.25, 0.5, 1.0]
OUT = "results/tables"


def _ms(v):
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f}±{v.std(ddof=1) if len(v) > 1 else 0:.3f}"


def _data(ds):
    loader, mode = get_loader_and_mode(ds)
    samples = ContextModifier(loader(1000), removal_ratio=0.2, seed=42, mode=mode).modify()
    gold = list(dict.fromkeys(gold_passages_from_samples(samples)))
    gset = set(gold)
    distract = [p for p in dict.fromkeys(p.text.strip() for s in samples for p in s.context if p.text.strip())
                if p not in gset]
    y = np.array([1 if s.context_removed else 0 for s in samples])
    _, val, _ = build_qgen_splits(ds, cache_dir="results/dataset", seed=2024, ratios=(0.8, 0.2, 0.0))
    q_raw = encode_cached([s.question for s in samples], ENC, f"eval_original_{ds}_n1000_s42", normalize=False)
    v_raw = encode_cached(val.queries, ENC, f"oneclass_trackBval_v20_{ds}_n{len(val.queries)}_s2024", normalize=False)
    g_raw = encode_cached(gold, ENC, f"contrastive_p_corpus_{ds}_n{len(gold)}", normalize=False)
    return y, np.array(val.labels), q_raw, v_raw, g_raw, distract


def _ood(Q, P):
    return -(Q @ P.T).max(1)  # higher = more likely unanswerable


def _eval(s_test, y, s_val, y_val):
    th, _ = sweep_threshold(s_val, y_val, metric="balanced_acc")
    return compute_metrics(s_test, y, threshold=th)


def phase_table():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds in DATASETS:
        y, y_val, q_raw, v_raw, g_raw, _ = _data(ds)
        P = _l2norm(g_raw)
        m = _eval(_ood(_l2norm(q_raw), P), y, _ood(_l2norm(v_raw), P), y_val)
        rows.append({"method": "Retrieval score", "dataset": ds, "f1": f"{m['f1']:.3f}", "ba": f"{m['balanced_acc']:.3f}"})
        ours = [json.load(open(CKPT.format(ds=ds, s=s) + "_metrics.json"))["original"] for s in SEEDS]
        rows.append({"method": "Contrastive (ours)", "dataset": ds,
                     "f1": _ms([o["f1"] for o in ours]), "ba": _ms([o["balanced_acc"] for o in ours])})
        for fam, name in (("kmeans", "K-means"), ("gmm", "GMM"), ("oneclass", "One-class")):
            rs = [json.load(open(f)) for f in sorted(glob.glob(f"results/baseline_seeds/{fam}_{ds}_s[0-9].json"))]
            if rs:
                rows.append({"method": name, "dataset": ds, "f1": _ms([r["test_f1"] for r in rs]),
                             "ba": _ms([r["test_ba"] for r in rs])})
    with open(f"{OUT}/table4_1.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['method']:20s} {r['dataset']:15s} F1 {r['f1']:12s} BA {r['ba']}")


def phase_distractor():
    import torch
    import torch.nn.functional as F
    from src.contrastive import AnswerabilityContrastive

    def proj(module, x):
        with torch.no_grad():
            return F.normalize(module(torch.tensor(x, dtype=torch.float32)), dim=-1).numpy()

    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds in [d for d in DATASETS if d != "bioasq_factoid"]:
        y, y_val, q_raw, v_raw, g_raw, distract = _data(ds)
        d_raw = encode_cached(distract, ENC, f"distractor_only_{ds}_n{len(distract)}", normalize=False)
        order = np.random.default_rng(0).permutation(len(distract))
        models = []
        for s in SEEDS:
            clf = AnswerabilityContrastive().load(CKPT.format(ds=ds, s=s))
            models.append((proj(clf.q_proj, q_raw), proj(clf.q_proj, v_raw), proj(clf.p_proj, g_raw),
                           proj(clf.p_proj, d_raw)))
        for frac in FRACS:
            sel = order[: int(round(frac * len(distract)))]
            P = _l2norm(np.vstack([g_raw, d_raw[sel]]))
            rs = _eval(_ood(_l2norm(q_raw), P), y, _ood(_l2norm(v_raw), P), y_val)
            ours = [_eval(_ood(zq, np.vstack([zg, zd[sel]])), y, _ood(zv, np.vstack([zg, zd[sel]])), y_val)
                    for zq, zv, zg, zd in models]
            rows.append({"dataset": ds, "distractor_frac": frac, "corpus_size": len(g_raw) + len(sel),
                         "corpus_x": round((len(g_raw) + len(sel)) / len(g_raw), 2),
                         "ours_f1": _ms([o["f1"] for o in ours]), "rs_f1": f"{rs['f1']:.3f}",
                         "ours_auroc": _ms([o["auroc"] for o in ours]), "rs_auroc": f"{rs['auroc']:.3f}"})
            print(rows[-1])
    with open(f"{OUT}/distractor.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["table", "distractor"])
    a = ap.parse_args()
    {"table": phase_table, "distractor": phase_distractor}[a.phase]()
