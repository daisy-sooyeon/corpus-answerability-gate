"""
Ablation tables (Section 4.3), five-seed mean +- std of the unanswerable-class test F1.

  Table 4.4 (repulsion): full objective (results/contrastive_seeds, neg_mode q_repel) vs. w/o repulsion
                         (results/contrastive_norepel, neg_mode none, same configuration otherwise).
  Table 4.5 (question size): results/contrastive_qsize/qn{K}, K in {1, 2, 5, 10}.
Output: results/tables/table4_4_repulsion.csv, results/tables/table4_5_qsize.csv

Usage: python -m scripts.analysis.ablation_tables
"""
import csv
import glob
import json
import os

import numpy as np

DATASETS = os.environ.get("DATASETS", "hotpotqa 2wiki musique bioasq_factoid").split()
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0 1 2 3 4").split()]
FULL = "infonce_d128_t0.1_e40_q_repel_a2m0"
NONE = "infonce_d128_t0.1_e40_none"


def _f1(pattern):
    v = [json.load(open(f))["original"]["f1"] for f in sorted(glob.glob(pattern))]
    assert len(v) == len(SEEDS), (pattern, len(v))
    return f"{np.mean(v):.3f}±{np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"


def main():
    os.makedirs("results/tables", exist_ok=True)
    m = lambda root, tag, ds: f"{root}/{ds}/{tag}_sp2024_ts[0-9]_origeval_v20/contrastive_{ds}_metrics.json"
    rep = [{"dataset": ds, "full": _f1(m("results/contrastive_seeds", FULL, ds)),
            "wo_repulsion": _f1(m("results/contrastive_norepel", NONE, ds))} for ds in DATASETS]
    qs = [{"dataset": ds, **{f"K={k}": _f1(m(f"results/contrastive_qsize/qn{k}", FULL, ds)) for k in (1, 2, 5, 10)}}
          for ds in DATASETS]
    for name, rows in (("table4_4_repulsion", rep), ("table4_5_qsize", qs)):
        with open(f"results/tables/{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(name, r)


if __name__ == "__main__":
    main()
