"""
Selected K-means / GMM / one-class baselines with seeds 0-4 (Table 4.1, Table A.7: mean +- std).

Selected configurations (scripts.analysis.baseline_grid, seed-0 grid, mean calibration F1):
  K-means   : kmeans_qspace_r0.20 - training-split answerable questions, k = 0.20 N, max cosine to centers
  GMM       : gmm_qspace_spherical_r0.20_summary - spherical GMM on the same data; centers = Qwen3-8B
              summary embeddings (5 sampled questions per component); max cosine
  One-class : cc_mahalanobis_qgen_n1_r0.20_pca256 - src.oneclass (PCA 256 + K-means 0.20 + shared Sigma)
What seed s changes:
  K-means   : MiniBatchKMeans random_state
  GMM       : GaussianMixture random_state and the question sampling random.Random(s) for the summaries
              (Qwen3-8B at temperature 0, so identical samples give identical summaries)
  One-class : PCA / MiniBatchKMeans random_state (--random_state)
Seed 0 reuses the seed-0 grid fits. Test = 1,000 questions (seed 42); threshold = calibration balanced accuracy.

Usage:
  python -m scripts.analysis.baseline_seeds --phase kmeans
  python -m scripts.analysis.baseline_seeds --phase gmm_labels
  python -m scripts.analysis.baseline_seeds --phase gmm_summarize   # GPU (vLLM, Qwen3-8B)
  python -m scripts.analysis.baseline_seeds --phase gmm_score
  python -m scripts.analysis.baseline_seeds --phase oneclass
  python -m scripts.analysis.baseline_seeds --phase report
"""
import argparse
import csv
import glob
import json
import os
import pickle
import random
import subprocess
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.analysis.baseline_grid import DATASETS, ENC, _data, _metrics, _sweep_ba
from src.eval_sets import encode_cached
from src.retrieval.answerability_classifier import _fit_gmm, _fit_kmeans

OUT = "results/baseline_seeds"
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0 1 2 3 4").split()]
RATIO = 0.20
GMM_COV = "spherical"
S0 = "results/baseline_grid_s0"
ONECLASS_ROOT = "results/oneclass_seed{s}"  # seed 0 = grid run; seeds 1-4 = selected configuration only
ONECLASS_TAG = "cc_mahalanobis_qgen_n1_r0.20_pca256_origeval_v20"


def _save(fam, ds, s, k, s_val, y_val, s_test, y_test, th=None):
    th = _sweep_ba(s_val, y_val) if th is None else th
    v, t = _metrics(s_val, y_val, th), _metrics(s_test, y_test, th)
    row = {"family": fam, "dataset": ds, "seed": s, "k": k, "threshold": th,
           **{f"val_{a}": round(b, 4) for a, b in v.items()}, **{f"test_{a}": round(b, 4) for a, b in t.items()}}
    json.dump(row, open(f"{OUT}/{fam}_{ds}_s{s}.json", "w"))
    print(f"[{fam}] {ds:15s} seed {s} k={k} th={th:.4g} val F1 {v['f1']:.4f} | test F1 {t['f1']:.4f} "
          f"BA {t['ba']:.4f} AUROC {t['auroc']:.4f}", flush=True)


def phase_kmeans(datasets):
    for ds in datasets:
        q_test, y_test, _, q_tr, q_val, y_val, tr_ans = _data(ds)
        k = max(10, int(len(q_tr) * RATIO))
        for s in SEEDS:
            if os.path.exists(f"{OUT}/kmeans_{ds}_s{s}.json"):
                continue
            c = _fit_kmeans(q_tr, k, random_state=s).cluster_centers_.astype(np.float32)
            c /= np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-9, None)
            _save("kmeans", ds, s, k, (q_val @ c.T).max(1), y_val, (q_test @ c.T).max(1), y_test)


def phase_gmm_labels(datasets):
    for ds in datasets:
        _, _, _, q_tr, _, _, tr_ans = _data(ds)
        k = max(10, int(len(q_tr) * RATIO))
        r0 = json.load(open(f"{S0}/gmm_{ds}_gmm_qspace_{GMM_COV}_r0.20_summary.json"))
        json.dump({**r0, "family": "gmm", "seed": 0}, open(f"{OUT}/gmm_{ds}_s0.json", "w"))
        for s in SEEDS[1:]:
            path = f"{OUT}/_gmm_labels/{ds}_s{s}.pkl"
            if os.path.exists(path):
                continue
            labels = _fit_gmm(q_tr, k, GMM_COV, random_state=s).predict(q_tr)
            pickle.dump({"dataset": ds, "seed": s, "labels": labels}, open(path, "wb"))
            print(f"[gmm_labels] {ds} seed {s} clusters={len(set(labels.tolist()))}", flush=True)


def _prompts(texts, labels, seed):  # as in baseline_grid, with sampling seed s
    from src.retrieval.cluster_summarizer import PROMPT_TEMPLATE, _truncate_words
    rng = random.Random(seed)
    out = []
    for lab in sorted(set(labels.tolist()) - {-1}):
        ct = [t for t, l in zip(texts, labels) if l == lab]
        smp = rng.sample(ct, min(5, len(ct)))
        out.append((lab, PROMPT_TEMPLATE.format(samples="\n".join(f"- {_truncate_words(x, max_words=80)}"
                                                                  for x in smp))))
    return out


def phase_gmm_summarize():
    from scripts.analysis.baseline_grid import _texts
    from src.models.vllm_client import VLLMClient
    from src.retrieval.cluster_summarizer import _clean
    jobs = []
    for f in sorted(glob.glob(f"{OUT}/_gmm_labels/*.pkl")):
        if os.path.exists(f.replace(".pkl", "_summ.json")):
            continue
        d = pickle.load(open(f, "rb"))
        jobs.append((f, _prompts(_texts(d["dataset"], "qspace"), d["labels"], d["seed"])))
    print(f"[summarize] {len(jobs)} configs, {sum(len(p) for _, p in jobs)} prompts", flush=True)
    if not jobs:
        return
    client = VLLMClient("Qwen/Qwen3-8B", config_path=os.environ.get("VLLM_CONFIG", "configs/inference_config.yaml"))
    for f, ps in jobs:  # saved per configuration (resumable)
        texts, _ = client.generate_batch([p for _, p in ps])
        json.dump({str(lab): _clean(t) for (lab, _), t in zip(ps, texts)},
                  open(f.replace(".pkl", "_summ.json"), "w"), ensure_ascii=False)
        print(f"[summarize] {os.path.basename(f)} done", flush=True)


def phase_gmm_score():
    for f in sorted(glob.glob(f"{OUT}/_gmm_labels/*_summ.json")):
        d = pickle.load(open(f.replace("_summ.json", ".pkl"), "rb"))
        ds, s = d["dataset"], d["seed"]
        if os.path.exists(f"{OUT}/gmm_{ds}_s{s}.json"):
            continue
        q_test, y_test, _, _, q_val, y_val, _ = _data(ds)
        summ = json.load(open(f))
        texts = [summ[k] for k in sorted(summ, key=int)]
        C = encode_cached(texts, ENC, f"clfsumm_seeds_{ds}_gmm_qspace_{GMM_COV}_r0.20_s{s}_n{len(texts)}")
        _save("gmm", ds, s, len(texts), (q_val @ C.T).max(1), y_val, (q_test @ C.T).max(1), y_test)


def phase_oneclass(datasets):
    from src.oneclass import AnswerabilityOneClass
    for ds in datasets:
        q_test, y_test, _, _, q_val, y_val, _ = _data(ds)
        for s in SEEDS:
            if os.path.exists(f"{OUT}/oneclass_{ds}_s{s}.json"):
                continue
            d = f"{ONECLASS_ROOT.format(s=s)}/{ds}/{ONECLASS_TAG}"
            if not os.path.exists(f"{d}/oneclass_{ds}_meta.json"):
                subprocess.run([sys.executable, "-m", "src.oneclass", "--dataset", ds, "--encoder_model", ENC,
                                "--qgen_cache_dir", "results/dataset", "--indist_source", "qgen",
                                "--sample_size", "1000", "--seed", "2024", "--output_dir", ONECLASS_ROOT.format(s=s),
                                "--val_ratio", "0.2",
                                "--method", "cc_mahalanobis", "--n_clusters_ratio", str(RATIO),
                                "--pca_n_components", "256", "--random_state", str(s),
                                "--tag_extra", "r0.20_pca256"], check=True)
            oc = AnswerabilityOneClass().load(f"{d}/oneclass_{ds}")
            # oneclass ood score: higher = unanswerable -> negate for _metrics (higher = answerable)
            ref = json.load(open(f"{d}/oneclass_{ds}_metrics.json"))
            from src.data.loader import get_loader_and_mode
            from src.data.modifier import ContextModifier
            loader, mode = get_loader_and_mode(ds)
            qs = [x.question for x in ContextModifier(loader(1000), removal_ratio=0.2, seed=42, mode=mode).modify()]
            st = oc.ood_scores(qs, f"eval_original_{ds}_n{len(qs)}_s42")
            from src.eval_sets import build_qgen_splits
            _, va, _ = build_qgen_splits(ds, cache_dir="results/dataset", seed=2024, ratios=(0.8, 0.2, 0.0))
            sv = oc.ood_scores(va.queries, f"oneclass_trackBval_v20_{ds}_n{len(va.queries)}_s2024")
            _save("oneclass", ds, s, oc.cc_n_clusters_, -sv, y_val, -st, y_test, th=-oc.threshold)
            print(f"   stored test F1 {ref.get('original', ref).get('f1')}", flush=True)


def phase_report():
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/*_s[0-9].json"))]
    summ = []
    for fam in ("kmeans", "gmm", "oneclass"):
        for ds in DATASETS:
            rs = [r for r in rows if r["family"] == fam and r["dataset"] == ds]
            if not rs:
                continue
            summ.append({"family": fam, "dataset": ds, "n_seeds": len(rs), **{
                m: f"{np.mean([r['test_' + m] for r in rs]):.3f}±{np.std([r['test_' + m] for r in rs], ddof=1) if len(rs) > 1 else 0:.3f}"
                for m in ("f1", "ba", "auroc")}})
    with open(f"{OUT}/summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    for r in summ:
        print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["kmeans", "gmm_labels", "gmm_summarize", "gmm_score", "oneclass", "report"])
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    a = ap.parse_args()
    os.makedirs(f"{OUT}/_gmm_labels", exist_ok=True)
    {"kmeans": lambda: phase_kmeans(a.datasets), "gmm_labels": lambda: phase_gmm_labels(a.datasets),
     "gmm_summarize": phase_gmm_summarize, "gmm_score": phase_gmm_score,
     "oneclass": lambda: phase_oneclass(a.datasets), "report": phase_report}[a.phase]()
