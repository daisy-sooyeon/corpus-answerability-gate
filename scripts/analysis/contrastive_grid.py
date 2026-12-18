"""
Configuration selection for the contrastive gate (Section 4.1.4).

Trains every configuration of the grid below with train seed 0 (or several seeds) on each dataset and
selects the single configuration with the highest calibration-split F1 averaged over the four datasets.
  grid  : d in {128, 256}, tau in {0.05, 0.07, 0.1}, epochs in {20, 40}, alpha in {0.5, 1, 2},
          margin in {0, 0.1, 0.2}  (108 configurations)
  fixed : InfoNCE + q_repel, hidden 512, lr 1e-4, weight decay 1e-6, batch 256, 32 unanswerable
          questions per step
  data  : generated questions in results/dataset, split seed 2024 (80:20); test = 1,000 questions (seed 42)
  threshold: calibration balanced accuracy (val F1 / test metrics are reported at this threshold)
No checkpoints are written (one JSON per run): results/contrastive_grid/{ds}/{tag}_ts{seed}.json
Selected configuration (paper): infonce_d128_t0.1_e40_q_repel_a2m0.

Usage:
  python -m scripts.analysis.contrastive_grid --datasets hotpotqa --seeds 0
  python -m scripts.analysis.contrastive_grid --phase report
"""
import argparse
import csv
import gc
import glob
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

DATASETS = os.environ.get("DATASETS", "hotpotqa musique 2wiki bioasq_factoid").split()
OUT = "results/contrastive_grid"
GRID = list(itertools.product([128, 256], [0.05, 0.07, 0.1], [20, 40], [0.5, 1.0, 2.0], [0.0, 0.1, 0.2]))
if os.environ.get("SMOKE") == "1":  # quick end-to-end test: two configurations only
    GRID = [(128, 0.1, 40, 2.0, 0.0), (256, 0.1, 40, 2.0, 0.0)]
SELECTED = "infonce_d128_t0.1_e40_q_repel_a2m0"
ENC = "mixedbread-ai/mxbai-embed-large-v1"


def _tag(d, t, e, a, m):
    return f"infonce_d{d}_t{t:g}_e{e}_q_repel_a{a:g}m{m:g}"


def _data(ds):
    from src.data.loader import get_loader_and_mode
    from src.data.modifier import ContextModifier
    from src.eval_sets import build_qgen_splits, encode_cached, gold_passages_from_samples
    train, val, _ = build_qgen_splits(ds, cache_dir="results/dataset", seed=2024, ratios=(0.8, 0.2, 0.0))
    q_texts = [q for q, l in zip(train.queries, train.labels) if l == 0]
    hn_texts = [q for q, l in zip(train.queries, train.labels) if l == 1]
    loader, mode = get_loader_and_mode(ds)
    samples = ContextModifier(loader(1000), removal_ratio=0.2, seed=42, mode=mode).modify()
    p_texts = list(dict.fromkeys(gold_passages_from_samples(samples)))
    keys = {"q_cache_key": f"contrastive_q_trainsplit_{ds}_n{len(q_texts)}_s2024",
            "p_cache_key": f"contrastive_p_corpus_{ds}_n{len(p_texts)}",
            "hn_cache_key": f"contrastive_hn_trainsplit_{ds}_n{len(hn_texts)}_s2024"}
    v_raw = encode_cached(val.queries, ENC, f"oneclass_trackBval_v20_{ds}_n{len(val.queries)}_s2024", normalize=False)
    tq = [s.question for s in samples]
    t_raw = encode_cached(tq, ENC, f"eval_original_{ds}_n{len(tq)}_s42", normalize=False)
    return (q_texts, p_texts, hn_texts, keys, v_raw, np.array(val.labels),
            t_raw, np.array([1 if s.context_removed else 0 for s in samples]))


def run(datasets, seeds):
    from sklearn.metrics import roc_auc_score
    from src.contrastive import AnswerabilityContrastive
    from src.eval_sets import compute_metrics, sweep_threshold
    for ds in datasets:
        os.makedirs(f"{OUT}/{ds}", exist_ok=True)
        q_texts, p_texts, hn_texts, keys, v_raw, y_val, t_raw, y_test = _data(ds)
        t0, n = time.time(), 0
        for s in seeds:
            for d, t, e, a, m in GRID:
                tag = _tag(d, t, e, a, m)
                path = f"{OUT}/{ds}/{tag}_ts{s}.json"
                if os.path.exists(path):
                    continue
                clf = AnswerabilityContrastive(proj_dim=d, hidden_dim=512, temperature=t,
                                               neg_mode="q_repel", repel_alpha=a, repel_margin=m)
                clf.fit(q_texts, p_texts, hn_texts, **keys, epochs=e, lr=1e-4, weight_decay=1e-6,
                        batch_size=256, n_hard_negs=32, train_seed=s)
                s_val = clf._ood_scores_from_embs(v_raw)
                th, _ = sweep_threshold(s_val, y_val, metric="balanced_acc")
                mv = compute_metrics(s_val, y_val, threshold=th)
                mt = compute_metrics(clf._ood_scores_from_embs(t_raw), y_test, threshold=th)
                row = {"dataset": ds, "tag": tag, "seed": s, "threshold": float(th),
                       "val_f1": mv["f1"], "val_ba": mv["balanced_acc"], "val_auroc": roc_auc_score(y_val, s_val),
                       **{f"test_{k}": mt[k] for k in ("f1", "balanced_acc", "auroc", "recall", "precision")}}
                json.dump(row, open(path, "w"))
                n += 1
                print(f"[grid] {ds} ts{s} {tag:40s} val F1 {mv['f1']:.4f} test F1 {mt['f1']:.4f} "
                      f"({(time.time() - t0) / n:.1f}s/run)", flush=True)
                del clf
                gc.collect()


def report():
    rows = [json.load(open(f)) for f in glob.glob(f"{OUT}/*/*.json")]
    tags = [_tag(*g) for g in GRID]
    V = {(r["dataset"], r["tag"], r["seed"]): r for r in rows}
    complete = [s for s in sorted({r["seed"] for r in rows})
                if all((ds, tg, s) in V for ds in DATASETS for tg in tags)]
    print(f"{len(rows)} runs; seeds with the full grid on all datasets: {complete}")
    out = []
    for tg in tags:
        per = {s: np.mean([V[(ds, tg, s)]["val_f1"] for ds in DATASETS]) for s in complete}
        out.append({"tag": tg, **{f"val_f1_mean4_ts{s}": round(per[s], 4) for s in complete}})
    for s in complete:
        rank = sorted(out, key=lambda r: -r[f"val_f1_mean4_ts{s}"])
        print(f"seed {s}: selected {rank[0]['tag']} (mean val F1 {rank[0][f'val_f1_mean4_ts{s}']}); "
              f"{SELECTED} rank {[r['tag'] for r in rank].index(SELECTED) + 1}")
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/val_f1_mean4.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="run", choices=["run", "report"])
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args()
    run(a.datasets, a.seeds) if a.phase == "run" else report()
