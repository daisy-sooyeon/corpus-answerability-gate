"""
Threshold-calibration sensitivity (Appendix A.2, Table A.2).

The five trained gates (selected configuration, train seeds 0-4) are kept fixed; thresholds are chosen on the
calibration split as
  U30 / U50 / U80 : smallest threshold with calibration unanswerable recall >= 30 / 50 / 80 %
  BA-opt          : the calibration balanced-accuracy threshold stored in the checkpoint, scored exactly as in
                    Table 4.1 (src.contrastive on the cached test embeddings)
and test recall (R_U), F1 and balanced accuracy are reported as five-seed means.
Output: results/tables/threshold_sensitivity.csv

Usage: python -m scripts.analysis.threshold_sensitivity
"""
import csv
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.analysis.u80_thresholds import CKPT, DATASETS, ENC, SEEDS, exact_th
from src.data.loader import get_loader_and_mode
from src.data.modifier import ContextModifier
from src.eval_sets import build_qgen_splits, encode_cached

MODES = ["U30", "U50", "U80", "BA-opt"]


def _m(skip, y):
    tp, fp = int((skip & y).sum()), int((skip & ~y).sum())
    fn, tn = int((~skip & y).sum()), int((~skip & ~y).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"recall": r, "f1": 2 * p * r / max(p + r, 1e-9), "ba": (r + tn / max(tn + fp, 1)) / 2}


def main():
    from src.contrastive import AnswerabilityContrastive
    from src.retrieval.answerability_classifier import AnswerabilityGate
    os.makedirs("results/tables", exist_ok=True)
    rows = []
    for ds in DATASETS:
        loader, mode = get_loader_and_mode(ds)
        samples = ContextModifier(loader(1000), removal_ratio=0.2, seed=42, mode=mode).modify()
        y = np.array([s.context_removed for s in samples])
        _, val, _ = build_qgen_splits(ds, cache_dir="results/dataset", seed=2024, ratios=(0.8, 0.2, 0.0))
        vu = [q for q, l in zip(val.queries, val.labels) if l == 1]
        for s in SEEDS:
            gate = AnswerabilityGate(encoder_model=ENC).load(CKPT.format(ds=ds, s=s))
            sv = np.asarray(gate.scores(vu), dtype=np.float32)
            st = np.asarray(gate.scores([x.question for x in samples]), dtype=np.float32)
            for pct in (30, 50, 80):
                rows.append({"dataset": ds, "seed": s, "mode": f"U{pct}", **_m(st < exact_th(sv, pct), y)})
            del gate
            c = AnswerabilityContrastive().load(CKPT.format(ds=ds, s=s))
            q_raw = encode_cached([x.question for x in samples], ENC, f"eval_original_{ds}_n1000_s42", normalize=False)
            rows.append({"dataset": ds, "seed": s, "mode": "BA-opt", **_m(c._ood_scores_from_embs(q_raw) >= c.threshold, y)})
    summ = []
    for ds in DATASETS:
        for mode in MODES:
            rs = [r for r in rows if r["dataset"] == ds and r["mode"] == mode]
            summ.append({"dataset": ds, "mode": mode,
                         **{k: round(100 * float(np.mean([r[k] for r in rs])), 1) for k in ("recall", "f1", "ba")}})
            print(summ[-1])
    with open("results/tables/threshold_sensitivity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)


if __name__ == "__main__":
    main()
