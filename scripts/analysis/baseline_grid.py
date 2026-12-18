"""
Configuration selection for the K-means, GMM and one-class baselines (Section 4.1.5, Appendix A.5).

Every configuration is fitted with random_state = BASELINE_SEED (paper: 0) and evaluated on the
calibration split of the generated questions (seed 2024, 80:20); the threshold maximizes calibration
balanced accuracy (0.01 sweep). For each family one configuration shared across the four datasets is
selected by the mean calibration F1 (ties: mean calibration AUROC).

  K-means : view in {passage, question (qspace)}, ratio r in {0.02, 0.05, 0.10, 0.20}
            (+ PCA {64, 128, 256} and LLM-summary-center variants);
            score = max cosine to the L2-normalized centers.
  GMM     : view in {passage, qspace}, covariance in {diag, spherical} (+ full on passages),
            ratio r (+ BIC-selected size and summary-center variants);
            native score = max posterior responsibility; summary variants use max cosine to the
            Qwen3-8B summary embeddings of 5 sampled questions per component (Appendix A.5.2).
  One-class: the src.oneclass grid (scripts/02_select_configs.sh), collected from results/oneclass_seed{S}.
k = max(10, int(r * N)). Selected (paper): kmeans_qspace_r0.20, gmm_qspace_spherical_r0.20_summary,
cc_mahalanobis_qgen_n1_r0.20_pca256.

Usage:
  python -m scripts.analysis.baseline_grid --phase fit --family kmeans   # CPU
  python -m scripts.analysis.baseline_grid --phase fit --family gmm      # CPU (full covariance is slow)
  python -m scripts.analysis.baseline_grid --phase labels                # cluster labels for summary variants
  python -m scripts.analysis.baseline_grid --phase summarize             # GPU (vLLM, Qwen3-8B)
  python -m scripts.analysis.baseline_grid --phase score
  python -m scripts.analysis.baseline_grid --phase oneclass
  python -m scripts.analysis.baseline_grid --phase select
"""
import argparse
import csv
import glob
import json
import os
import pickle
import random
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.loader import get_loader_and_mode
from src.data.modifier import ContextModifier
from src.eval_sets import build_qgen_splits, encode_cached
from src.retrieval.answerability_classifier import _fit_gmm, _fit_kmeans, _fit_pca
from src.retrieval.cluster_summarizer import PROMPT_TEMPLATE, _clean, _truncate_words

ENC = "mixedbread-ai/mxbai-embed-large-v1"
DATASETS = os.environ.get("DATASETS", "hotpotqa musique 2wiki bioasq_factoid").split()
RATIOS = [0.02, 0.05, 0.10, 0.20]
COVS = ("diag", "spherical")
SEED = int(os.environ.get("BASELINE_SEED", 0))
OUT = f"results/baseline_grid_s{SEED}"
LAB = f"{OUT}/_summary_labels"
ONECLASS_DIR = f"results/oneclass_seed{SEED}"


# ── shared data / metrics ──────────────────────────────────────────────────────

def _data(ds):
    """(test emb, test labels [1 = unanswerable], gold-passage emb, train-question emb, val emb, val labels,
    train questions); all embeddings L2-normalized."""
    loader, mode = get_loader_and_mode(ds)
    samples = ContextModifier(loader(1000), removal_ratio=0.2, seed=42, mode=mode).modify()
    y_test = np.array([1 if s.context_removed else 0 for s in samples])
    q_test = encode_cached([s.question for s in samples], ENC, f"eval_original_{ds}_n1000_s42")
    gold = [p.text for s in samples if not s.context_removed for p in s.context if p.is_supporting and p.text.strip()]
    g = encode_cached(gold, ENC, f"clf_goldpass_{ds}_n{len(gold)}")
    tr, va, _ = build_qgen_splits(ds, cache_dir="results/dataset", seed=2024, ratios=(0.8, 0.2, 0.0))
    tr_ans = [q for q, l in zip(tr.queries, tr.labels) if l == 0]
    q_tr = encode_cached(tr_ans, ENC, f"contrastive_q_trainsplit_{ds}_n{len(tr_ans)}_s2024")
    q_val = encode_cached(va.queries, ENC, f"oneclass_trackBval_v20_{ds}_n{len(va.queries)}_s2024")
    return q_test, y_test, g, q_tr, q_val, np.array(va.labels), tr_ans


def _metrics(score, y_unans, th):
    """score: higher = more answerable; predicted unanswerable = score < th."""
    pred = score < th
    y = y_unans.astype(bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    p, r, ra = tp / max(tp + fp, 1), tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {"f1": 2 * p * r / max(p + r, 1e-9), "ba": (r + ra) / 2, "auroc": roc_auc_score(y, -score),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _sweep_ba(score, y_unans):
    best_th, best = 0.0, -1.0
    for th in np.arange(0.0, 1.01, 0.01):
        ba = _metrics(score, y_unans, th)["ba"]
        if ba > best:
            best, best_th = ba, float(th)
    return best_th


def _save(fam, ds, tag, k, s_val, y_val, s_test, y_test):
    th = _sweep_ba(s_val, y_val)
    v, t = _metrics(s_val, y_val, th), _metrics(s_test, y_test, th)
    row = {"family": fam, "dataset": ds, "tag": tag, "k": k, "threshold": th,
           **{f"val_{a}": round(b, 4) for a, b in v.items()}, **{f"test_{a}": round(b, 4) for a, b in t.items()}}
    json.dump(row, open(f"{OUT}/{fam}_{ds}_{tag}.json", "w"))
    print(f"[{fam}] {ds:15s} {tag:40s} k={k:5d} th={th:.2f} val F1 {v['f1']:.4f} | test F1 {t['f1']:.4f}",
          flush=True)


def _tag(kind, opt, r, summ=False):
    return f"{kind}{'' if opt is None else '_' + str(opt)}{'' if r is None else f'_r{r:.2f}'}{'_summary' if summ else ''}"


def _fit_gmm_bic(embs, covariance_type, max_components=100, step=5, random_state=42):
    """GMM size chosen by minimum BIC over 2..max_components (step 5)."""
    from sklearn.mixture import GaussianMixture
    rng = list(range(2, max_components + 1, step)) + ([max_components] if (max_components - 2) % step else [])
    best, best_bic = None, np.inf
    for n in rng:
        gmm = GaussianMixture(n_components=min(n, len(embs)), covariance_type=covariance_type,
                              random_state=random_state, max_iter=100).fit(embs)
        bic = gmm.bic(embs)
        if bic < best_bic:
            best, best_bic = gmm, bic
    return best


def _configs(summ):
    """(family, kind, option, ratio)"""
    if os.environ.get("SMOKE") == "1":  # quick end-to-end test: the selected configurations only
        return [("kmeans", "kmeans_qspace", None, 0.20), ("gmm", "gmm_qspace", "spherical", 0.20)]
    cs = [("kmeans", "kmeans", None, r) for r in RATIOS] + [("kmeans", "kmeans_qspace", None, r) for r in RATIOS]
    cs += [("kmeans", k, p, r) for k in ("kmeans_pca", "kmeans_pca_qspace") for p in (64, 128, 256) for r in RATIOS]
    cs += [("gmm", f"gmm{sp}", c, r) for sp in ("", "_qspace") for c in COVS for r in RATIOS]
    cs += [("gmm", "gmm_bic", c, None) for c in COVS] + [("gmm", "gmm_bic_qspace", c, None) for c in COVS]
    # full covariance only on passages (question-space full GMMs are infeasible in 1,024 dims)
    cs += [("gmm", "gmm", "full", r) for r in RATIOS] + [("gmm", "gmm_bic", "full", None)]
    return cs


def _fit_one(fam, kind, opt, r, X):
    pca = None
    if fam == "kmeans":
        if "pca" in kind:
            pca = _fit_pca(X, opt, random_state=SEED)
        Xf = pca.transform(X).astype(np.float32) if pca else X
        km = _fit_kmeans(Xf, max(10, int(len(X) * r)), random_state=SEED)
        c = km.cluster_centers_.astype(np.float32)
        c /= np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-9, None)
        score = lambda E: ((pca.transform(E).astype(np.float32) if pca else E) @ c.T).max(1)
        return km.labels_, pca, score
    gmm = (_fit_gmm_bic(X, opt, random_state=SEED) if "bic" in kind
           else _fit_gmm(X, max(10, int(len(X) * r)), opt, random_state=SEED))
    return gmm.predict(X), None, lambda E: gmm.predict_proba(E).max(1)


# ── phases ─────────────────────────────────────────────────────────────────────

def phase_fit(family, datasets):
    """Native-score configurations (no LLM)."""
    os.makedirs(OUT, exist_ok=True)
    for ds in datasets:
        q_test, y_test, g, q_tr, q_val, y_val, _ = _data(ds)
        for fam, kind, opt, r in _configs(False):
            tag = _tag(kind, opt, r)
            if fam != family or os.path.exists(f"{OUT}/{fam}_{ds}_{tag}.json"):
                continue
            labels, _, score = _fit_one(fam, kind, opt, r, q_tr if "qspace" in kind else g)
            _save(fam, ds, tag, len(set(labels.tolist())), score(q_val), y_val, score(q_test), y_test)


def _texts(ds, kind):
    if kind == "qspace":
        tr, _, _ = build_qgen_splits(ds, cache_dir="results/dataset", seed=2024, ratios=(0.8, 0.2, 0.0))
        return [q for q, l in zip(tr.queries, tr.labels) if l == 0]
    loader, mode = get_loader_and_mode(ds)
    samples = ContextModifier(loader(1000), removal_ratio=0.2, seed=42, mode=mode).modify()
    return [p.text for s in samples if not s.context_removed for p in s.context if p.is_supporting and p.text.strip()]


def phase_labels(datasets):
    """Cluster labels of the summary-center variants (same fits as the native ones)."""
    os.makedirs(LAB, exist_ok=True)
    for ds in datasets:
        _, _, g, q_tr, _, _, _ = _data(ds)
        for fam, kind, opt, r in _configs(True):
            tag = _tag(kind, opt, r, True)
            path = f"{LAB}/{ds}_{tag}.pkl"
            if os.path.exists(path) or kind in ("gmm_bic_qspace",) and opt == "full":
                continue
            labels, pca, _ = _fit_one(fam, kind, opt, r, q_tr if "qspace" in kind else g)
            pickle.dump({"family": fam, "dataset": ds, "tag": tag, "labels": labels, "pca": pca,
                         "texts_kind": "qspace" if "qspace" in kind else "passage"}, open(path, "wb"))
            print(f"[labels] {ds:15s} {tag:40s} clusters={len(set(labels.tolist()))}", flush=True)


def _prompts(texts, labels, seed):
    """5 sampled members per cluster (random.Random(seed), labels in ascending order), 80 words each."""
    rng = random.Random(seed)
    out = []
    for lab in sorted(set(labels.tolist()) - {-1}):
        members = [t for t, l in zip(texts, labels) if l == lab]
        smp = rng.sample(members, min(5, len(members)))
        out.append((lab, PROMPT_TEMPLATE.format(samples="\n".join(f"- {_truncate_words(s, max_words=80)}"
                                                                  for s in smp))))
    return out


def phase_summarize():
    from src.models.vllm_client import VLLMClient
    jobs, tcache = [], {}
    for f in sorted(glob.glob(f"{LAB}/*.pkl")):
        if os.path.exists(f.replace(".pkl", "_summ.json")):
            continue
        d = pickle.load(open(f, "rb"))
        key = (d["dataset"], d["texts_kind"])
        tcache.setdefault(key, _texts(*key))
        jobs.append((f, _prompts(tcache[key], d["labels"], SEED)))
    print(f"[summarize] {len(jobs)} configs, {sum(len(p) for _, p in jobs)} prompts", flush=True)
    if not jobs:
        return
    client = VLLMClient("Qwen/Qwen3-8B", config_path=os.environ.get("VLLM_CONFIG", "configs/inference_config.yaml"))
    for f, ps in jobs:  # saved per configuration so an interrupted run can resume
        texts, _ = client.generate_batch([p for _, p in ps])
        json.dump({str(lab): _clean(t) for (lab, _), t in zip(ps, texts)},
                  open(f.replace(".pkl", "_summ.json"), "w"), ensure_ascii=False)


def phase_score():
    data = {}
    for f in sorted(glob.glob(f"{LAB}/*_summ.json")):
        d = pickle.load(open(f.replace("_summ.json", ".pkl"), "rb"))
        ds, tag, fam = d["dataset"], d["tag"], d["family"]
        if os.path.exists(f"{OUT}/{fam}_{ds}_{tag}.json"):
            continue
        if ds not in data:
            q_test, y_test, _, _, q_val, y_val, _ = _data(ds)
            data[ds] = (q_test, y_test, q_val, y_val)
        q_test, y_test, q_val, y_val = data[ds]
        summ = json.load(open(f))
        texts = [summ[k] for k in sorted(summ, key=int)]
        C = encode_cached(texts, ENC, f"clfsumm_{ds}_{tag}_s{SEED}_n{len(texts)}")
        pca = d["pca"]
        if pca is not None:  # summary embeddings are mapped into the same PCA space
            C = pca.transform(C).astype(np.float32)
        score = lambda E: ((pca.transform(E).astype(np.float32) if pca is not None else E) @ C.T).max(1)
        _save(fam, ds, tag, len(texts), score(q_val), y_val, score(q_test), y_test)


def phase_oneclass():
    """Collect the src.oneclass grid (thresholds were calibrated by src.oneclass on the same split)."""
    from src.eval_sets import compute_metrics
    from src.oneclass import AnswerabilityOneClass
    os.makedirs(OUT, exist_ok=True)
    for ds in DATASETS:
        _, va, _ = build_qgen_splits(ds, cache_dir="results/dataset", seed=2024, ratios=(0.8, 0.2, 0.0))
        y_val = np.array(va.labels)
        vkey = f"oneclass_trackBval_v20_{ds}_n{len(va.queries)}_s2024"
        for d in sorted(glob.glob(f"{ONECLASS_DIR}/{ds}/*_origeval_v20")):
            tag = os.path.basename(d).removesuffix("_origeval_v20")
            path, mf = f"{OUT}/oneclass_{ds}_{tag}.json", f"{d}/oneclass_{ds}_metrics.json"
            if os.path.exists(path) or not os.path.exists(mf):
                continue
            clf = AnswerabilityOneClass().load(f"{d}/oneclass_{ds}")
            s_val = clf.ood_scores(va.queries, vkey)
            m = compute_metrics(s_val, y_val, threshold=clf.threshold)
            t = json.load(open(mf))["original"]
            row = {"family": "oneclass", "dataset": ds, "tag": tag, "threshold": clf.threshold,
                   "val_f1": round(m["f1"], 4), "val_auroc": round(m["auroc"], 4),
                   "test_f1": t["f1"], "test_ba": t["balanced_acc"], "test_auroc": t["auroc"]}
            json.dump(row, open(path, "w"))
            print(f"[oneclass] {ds:15s} {tag:60s} val F1 {row['val_f1']:.4f} | test F1 {row['test_f1']:.4f}", flush=True)


def phase_select():
    rows = [json.load(open(f)) for f in glob.glob(f"{OUT}/*.json")]
    out = []
    for fam in ("kmeans", "gmm", "oneclass"):
        tags = {}
        for r in rows:
            if r["family"] == fam:
                tags.setdefault(r["tag"], {})[r["dataset"]] = r
        full = {t: v for t, v in tags.items() if len(v) == len(DATASETS)}
        if not full:
            print(f"[select] {fam}: no configuration covers all datasets yet")
            continue
        key = lambda t: (np.mean([full[t][d]["val_f1"] for d in DATASETS]),
                         np.mean([full[t][d]["val_auroc"] for d in DATASETS]))
        best = max(full, key=key)
        print(f"[select] {fam}: {len(full)} configs; selected {best} (mean val F1 {key(best)[0]:.4f})")
        for d in DATASETS:
            r = full[best][d]
            out.append({"family": fam, "config": best, "dataset": d, "mean_val_f1": round(key(best)[0], 4),
                        "val_f1": r["val_f1"], "test_f1": r["test_f1"], "test_ba": r["test_ba"],
                        "test_auroc": r["test_auroc"]})
    with open(f"{OUT}/selected.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"[Saved] {OUT}/selected.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["fit", "labels", "summarize", "score", "oneclass", "select"])
    ap.add_argument("--family", choices=["kmeans", "gmm"])
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    a = ap.parse_args()
    {"fit": lambda: phase_fit(a.family, a.datasets), "labels": lambda: phase_labels(a.datasets),
     "summarize": phase_summarize, "score": phase_score, "oneclass": phase_oneclass,
     "select": phase_select}[a.phase]()
