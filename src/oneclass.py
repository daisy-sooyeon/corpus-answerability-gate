"""
One-class baselines (Section 4.1.5, Appendix A.5.3).

- Fitting uses only answerable embeddings (generated answerable questions of the training split, or
  the gold passages with --indist_source corpus); generated unsupported questions are used only for
  threshold calibration on the calibration split.
- Test = the original 1,000 benchmark questions (200 corpus-unanswerable).

Methods (--method):
    mahalanobis     mu, Sigma^-1 (Ledoit-Wolf). ood = sqrt((x-mu)^T Sigma^-1 (x-mu)).
    cc_mahalanobis  class-conditional Mahalanobis (Lee et al., 2018): K-means clusters, one shared
                    Ledoit-Wolf covariance of the cluster-centered embeddings; ood = min_c distance.
    ocsvm           OneClassSVM(rbf). ood = -decision_function.
    iforest         IsolationForest. ood = -score_samples.
    deep_svdd       small bias-free MLP head; ood = ||f(x) - c||^2.

Usage:
    python -m src.oneclass --dataset hotpotqa --method mahalanobis \\
        --indist_source qgen --qgen_cache_dir results/dataset \\
        --output_dir results/oneclass
"""
import argparse
import gc
import json
import os
import sys
import time
from typing import Optional

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.eval_sets import (
    DEFAULT_ENCODER, DEFAULT_QGEN_CACHE_DIR,
    EvalSplit,
    build_qgen_splits,
    compute_metrics, sweep_threshold,
    encode_cached, gold_passages_from_samples, load_qgen, _l2norm,
)


METHODS = ("mahalanobis", "cc_mahalanobis", "ocsvm", "iforest", "deep_svdd")


# ── Deep SVDD head (bias-free) ────────────────────────────────────────────────

def _make_svdd_head(in_dim: int, hidden_dims: list[int], dropout: float = 0.0):
    import torch.nn as nn
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers += [
            nn.Linear(prev, h, bias=False),            # no bias (avoids the constant solution)
            nn.LayerNorm(h, elementwise_affine=False), # no learnable affine
            nn.SiLU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    return nn.Sequential(*layers)


# ──────────────────────────────────────────────────────────────────────────────
# Classifier
# ──────────────────────────────────────────────────────────────────────────────

class AnswerabilityOneClass:
    def __init__(self, method: str = "mahalanobis",
                 encoder_model: str = DEFAULT_ENCODER,
                 normalize: bool = True,
                 pca_n_components: Optional[int] = None,
                 random_state: int = 42):
        assert method in METHODS, f"method must be one of {METHODS}"
        self.method = method
        self.random_state = random_state      # PCA / cc_mahalanobis K-means / ocsvm subsample / iforest / deep_svdd
        self.encoder_model = encoder_model
        self.normalize = normalize
        self.pca_n_components = pca_n_components
        self.pca_model = None                 # sklearn PCA
        self.threshold: float = 0.0
        # method-specific state
        self.mean_: Optional[np.ndarray] = None
        self.cov_inv_: Optional[np.ndarray] = None
        # cc_mahalanobis: class-conditional Mahalanobis (Lee et al., 2018)
        self.cc_means_: Optional[np.ndarray] = None    # (K, dim)
        self.cc_cov_inv_: Optional[np.ndarray] = None  # shared (dim, dim)
        self.cc_n_clusters_: Optional[int] = None
        self.model_ = None                   # ocsvm / iforest
        self.head_ = None                    # deep_svdd torch module
        self.center_: Optional[np.ndarray] = None
        self.svdd_hidden_dims: list[int] = []

    # ── Embedding helper ──────────────────────────────────────────────────────
    def _embed(self, texts: list[str], cache_key: str,
               batch_size: int = 32) -> np.ndarray:
        return encode_cached(texts, self.encoder_model, cache_key,
                             batch_size=batch_size, normalize=self.normalize)

    # ── Fit ───────────────────────────────────────────────────────────────────
    def fit(self, indist_texts: list[str], fit_cache_key: str, **kwargs) -> None:
        print(f"[OneClass:{self.method}] Embedding {len(indist_texts)} in-dist texts...")
        embs = self._embed(indist_texts, fit_cache_key).astype(np.float32)
        # optional PCA before fitting
        if self.pca_n_components is not None:
            from sklearn.decomposition import PCA
            n_comp = min(self.pca_n_components, embs.shape[0], embs.shape[1])
            self.pca_model = PCA(n_components=n_comp, random_state=self.random_state).fit(embs)
            embs = self.pca_model.transform(embs).astype(np.float32)
            print(f"[OneClass:{self.method}] PCA: {n_comp}dim "
                  f"(explained_var={self.pca_model.explained_variance_ratio_.sum():.3f})")
        print(f"[OneClass:{self.method}] in-dist shape={embs.shape}")
        if self.method == "mahalanobis":
            self._fit_mahalanobis(embs, **kwargs)
        elif self.method == "cc_mahalanobis":
            self._fit_cc_mahalanobis(embs, **kwargs)
        elif self.method == "ocsvm":
            self._fit_ocsvm(embs, **kwargs)
        elif self.method == "iforest":
            self._fit_iforest(embs, **kwargs)
        elif self.method == "deep_svdd":
            self._fit_deep_svdd(embs, **kwargs)

    def _fit_mahalanobis(self, embs: np.ndarray) -> None:
        from sklearn.covariance import LedoitWolf
        self.mean_ = embs.mean(axis=0).astype(np.float64)
        cov = LedoitWolf().fit(embs).covariance_
        # pinv for safety
        self.cov_inv_ = np.linalg.pinv(cov).astype(np.float64)
        print(f"[OneClass:mahalanobis] fitted (dim={embs.shape[1]}).")

    def _fit_cc_mahalanobis(self, embs: np.ndarray, n_clusters: int = None,
                            n_clusters_ratio: float = 0.05) -> None:
        """
        Class-conditional Mahalanobis (Lee et al., 2018):
          - MiniBatch K-means (n_init 3, batch 256) splits the answerable embeddings into K clusters
          - per-cluster means mu_c
          - one shared covariance Sigma (Ledoit-Wolf) of the cluster-centered embeddings
          - OOD score = min_c sqrt((x-mu_c)^T Sigma^-1 (x-mu_c))
        A shared Sigma keeps the estimate stable in 1,024 dimensions.
        """
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.covariance import LedoitWolf
        if n_clusters is None:
            n_clusters = max(2, int(len(embs) * n_clusters_ratio))
        n_clusters = min(n_clusters, len(embs))
        print(f"[OneClass:cc_mahalanobis] KMeans n_clusters={n_clusters} ...")
        km = MiniBatchKMeans(n_clusters=n_clusters, random_state=self.random_state,
                             n_init=3, batch_size=256)
        labels = km.fit_predict(embs)
        # Per-cluster means
        dim = embs.shape[1]
        means = np.zeros((n_clusters, dim), dtype=np.float64)
        for c in range(n_clusters):
            mask = labels == c
            if mask.sum() > 0:
                means[c] = embs[mask].mean(axis=0)
        # pooled within-cluster deviations -> shared covariance
        diffs = (embs - means[labels]).astype(np.float64)
        pooled_cov = LedoitWolf().fit(diffs).covariance_
        self.cc_means_ = means
        self.cc_cov_inv_ = np.linalg.pinv(pooled_cov).astype(np.float64)
        self.cc_n_clusters_ = int(n_clusters)
        print(f"[OneClass:cc_mahalanobis] fitted (K={n_clusters}, shared Σ, dim={dim}).")

    def _fit_ocsvm(self, embs: np.ndarray, nu: float = 0.1,
                   gamma: str = "scale", n_subsample: int = 8000) -> None:
        from sklearn.svm import OneClassSVM
        if len(embs) > n_subsample:
            idx = np.random.RandomState(self.random_state).choice(len(embs), n_subsample, replace=False)
            embs = embs[idx]
            print(f"[OneClass:ocsvm] subsampled to {len(embs)}")
        self.model_ = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)
        self.model_.fit(embs)
        print(f"[OneClass:ocsvm] fitted (nu={nu}, gamma={gamma}, n_sv={self.model_.support_.size}).")

    def _fit_iforest(self, embs: np.ndarray, n_estimators: int = 200,
                     max_samples: str | int = "auto", contamination: float = 0.1,
                     max_features: float = 1.0, bootstrap: bool = False) -> None:
        from sklearn.ensemble import IsolationForest
        self.model_ = IsolationForest(
            n_estimators=n_estimators, max_samples=max_samples,
            contamination=contamination, max_features=max_features,
            bootstrap=bootstrap,
            random_state=self.random_state, n_jobs=-1,
        )
        self.model_.fit(embs)
        print(f"[OneClass:iforest] fitted (n_estimators={n_estimators}, "
              f"max_samples={max_samples}, max_features={max_features}).")

    def _fit_deep_svdd(self, embs: np.ndarray, hidden_dims: list[int] = None,
                       epochs: int = 30, lr: float = 1e-3,
                       weight_decay: float = 1e-6, batch_size: int = 256,
                       dropout: float = 0.0) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        if hidden_dims is None:
            hidden_dims = [512, 128]
        self.svdd_hidden_dims = list(hidden_dims)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(self.random_state)  # fixes head initialization and shuffle order
        self.head_ = _make_svdd_head(embs.shape[1], hidden_dims, dropout).to(device)
        X = torch.tensor(embs, dtype=torch.float32, device=device)

        # center = mean output before training; tiny coordinates are pushed away from 0
        self.head_.eval()
        with torch.no_grad():
            z0 = self.head_(X)
            c = z0.mean(dim=0)
            c = torch.where(c.abs() < 1e-2, torch.full_like(c, 1e-2) * c.sign().clamp(min=-1, max=1), c)
            self.center_ = c.detach().cpu().numpy().astype(np.float32)

        loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=True)
        opt = torch.optim.Adam(self.head_.parameters(), lr=lr, weight_decay=weight_decay)
        c_t = torch.tensor(self.center_, dtype=torch.float32, device=device)

        self.head_.train()
        for ep in range(1, epochs + 1):
            tot = 0.0
            for (xb,) in loader:
                opt.zero_grad()
                z = self.head_(xb)
                loss = ((z - c_t) ** 2).sum(dim=1).mean()
                loss.backward()
                opt.step()
                tot += loss.item()
            print(f"[OneClass:deep_svdd] Epoch {ep}/{epochs} loss={tot / max(len(loader),1):.4f}")
        self.head_.eval()

    # ── Score / threshold ─────────────────────────────────────────────────────
    def _ood_scores_from_embs(self, embs: np.ndarray) -> np.ndarray:
        # same PCA as in fit
        if self.pca_model is not None:
            embs = self.pca_model.transform(embs).astype(np.float32)
        if self.method == "mahalanobis":
            diff = (embs - self.mean_).astype(np.float64)
            sq = np.einsum("ij,jk,ik->i", diff, self.cov_inv_, diff)
            return np.sqrt(np.maximum(sq, 0.0)).astype(np.float64)
        if self.method == "cc_mahalanobis":
            # min_c Mahalanobis(x, mu_c, Sigma^-1) for each query
            x = embs.astype(np.float64)
            min_d = np.full(len(x), np.inf, dtype=np.float64)
            for mu in self.cc_means_:
                diff = x - mu
                weighted = diff @ self.cc_cov_inv_
                d_sq = (diff * weighted).sum(axis=1)
                d = np.sqrt(np.maximum(d_sq, 0.0))
                np.minimum(min_d, d, out=min_d)
            return min_d
        if self.method == "ocsvm":
            return (-self.model_.decision_function(embs)).astype(np.float64)
        if self.method == "iforest":
            return (-self.model_.score_samples(embs)).astype(np.float64)
        if self.method == "deep_svdd":
            import torch
            device = next(self.head_.parameters()).device
            with torch.no_grad():
                z = self.head_(torch.tensor(embs, dtype=torch.float32, device=device)).cpu().numpy()
            return ((z - self.center_) ** 2).sum(axis=1).astype(np.float64)
        raise ValueError(self.method)

    def ood_scores(self, texts: list[str], cache_key: str) -> np.ndarray:
        embs = self._embed(texts, cache_key).astype(np.float32)
        return self._ood_scores_from_embs(embs)

    def predict(self, query: str) -> tuple[bool, float]:
        s = float(self.ood_scores([query], cache_key=f"oneclass_predict_{hash(query)}")[0])
        return bool(s >= self.threshold), s

    def calibrate_threshold(self, val_texts: list[str], val_labels: list[int],
                            val_cache_key: str, metric: str = "balanced_acc"
                            ) -> float:
        scores = self.ood_scores(val_texts, val_cache_key)
        th, score = sweep_threshold(scores, np.asarray(val_labels), metric=metric)
        self.threshold = th
        print(f"[OneClass:{self.method}] threshold={th:.6g}  {metric}={score:.4f}")
        return th

    # ── Evaluate on an EvalSplit ─────────────────────────────────────────────
    def evaluate_split(self, split: EvalSplit, cache_key: str,
                       prefix: str = "Test") -> dict:
        scores = self.ood_scores(split.queries, cache_key)
        m = compute_metrics(scores, split.labels, threshold=self.threshold)
        print(f"[{prefix}:{split.name}] AUROC={m['auroc']:.4f}  AUPRC={m['auprc']:.4f}  "
              f"F1={m['f1']:.4f}  BA={m['balanced_acc']:.4f}  "
              f"Recall={m['recall']:.4f}  Precision={m['precision']:.4f}  "
              f"th={m['threshold']:.6g}")
        return m

    # ── Save / Load ───────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        meta = {
            "method": self.method,
            "encoder_model": self.encoder_model,
            "normalize": self.normalize,
            "pca_n_components": self.pca_n_components,
            "cc_n_clusters": self.cc_n_clusters_,
            "threshold": self.threshold,
            "svdd_hidden_dims": self.svdd_hidden_dims,
        }
        if self.method == "deep_svdd":
            import torch
            torch.save({
                "meta": meta,
                "head_state_dict": self.head_.state_dict() if self.head_ is not None else None,
                "center": self.center_,
                "input_dim": (next(self.head_.parameters()).shape[1]
                              if self.head_ is not None else None),
            }, path + ".pt")
            print(f"[OneClass] Saved → {path}.pt")
        else:
            import joblib
            payload = {"meta": meta}
            if self.method == "mahalanobis":
                payload.update({"mean": self.mean_, "cov_inv": self.cov_inv_})
            elif self.method == "cc_mahalanobis":
                payload.update({"cc_means": self.cc_means_,
                                "cc_cov_inv": self.cc_cov_inv_})
            elif self.method in ("ocsvm", "iforest"):
                payload["model"] = self.model_
            if self.pca_model is not None:
                payload["pca_model"] = self.pca_model
            joblib.dump(payload, path + ".joblib")
            print(f"[OneClass] Saved → {path}.joblib")
        with open(path + "_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, path: str) -> "AnswerabilityOneClass":
        if os.path.exists(path + ".pt"):
            import torch
            ckpt = torch.load(path + ".pt", map_location="cpu", weights_only=False)
            meta = ckpt["meta"]
            self.method = meta["method"]
            self.encoder_model = meta["encoder_model"]
            self.normalize = meta["normalize"]
            self.threshold = meta["threshold"]
            self.svdd_hidden_dims = meta.get("svdd_hidden_dims", [])
            if self.method == "deep_svdd":
                in_dim = ckpt["input_dim"] or 1024
                sd = ckpt["head_state_dict"]
                # heads trained with dropout>0 have shifted layer indices (Dropout has no parameters)
                has_dropout = sd is not None and len(self.svdd_hidden_dims) > 1 and "3.weight" not in sd
                self.head_ = _make_svdd_head(in_dim, self.svdd_hidden_dims, 0.1 if has_dropout else 0.0)
                if sd is not None:
                    self.head_.load_state_dict(ckpt["head_state_dict"])
                self.head_.eval()
                self.center_ = ckpt["center"]
        else:
            import joblib
            payload = joblib.load(path + ".joblib")
            meta = payload["meta"]
            self.method = meta["method"]
            self.encoder_model = meta["encoder_model"]
            self.normalize = meta["normalize"]
            self.threshold = meta["threshold"]
            if self.method == "mahalanobis":
                self.mean_ = payload["mean"]
                self.cov_inv_ = payload["cov_inv"]
            elif self.method == "cc_mahalanobis":
                self.cc_means_ = payload["cc_means"]
                self.cc_cov_inv_ = payload["cc_cov_inv"]
                self.cc_n_clusters_ = meta.get("cc_n_clusters")
            elif self.method in ("ocsvm", "iforest"):
                self.model_ = payload["model"]
            if "pca_model" in payload:
                self.pca_model = payload["pca_model"]
                self.pca_n_components = meta.get("pca_n_components")
        return self


# ──────────────────────────────────────────────────────────────────────────────
# in-distribution data
# ──────────────────────────────────────────────────────────────────────────────

def _load_indist(source: str, dataset: str, qgen_cache_dir: str,
                 sample_size: int, seed: int = 2024,
                 ratios: tuple[float, float, float] = (0.8, 0.2, 0.0)
                 ) -> tuple[list[str], str]:
    """
    source='qgen'   : answerable generated questions of the training split (calibration split held out).
    source='corpus' : gold passages of the target corpus.
    Returns (texts, cache_key).
    """
    if source == "qgen":
        train, _, _ = build_qgen_splits(dataset, cache_dir=qgen_cache_dir, seed=seed,
                                    ratios=ratios)
        ans = [q for q, l in zip(train.queries, train.labels) if l == 0]
        return ans, f"oneclass_indist_qgen_trainsplit_{dataset}_n{len(ans)}_s{seed}"
    if source == "corpus":
        from src.data.modifier import ContextModifier
        from src.data.loader import get_loader_and_mode
        loader_fn, mode = get_loader_and_mode(dataset)
        samples = loader_fn(sample_size)
        samples = ContextModifier(samples, removal_ratio=0.2, seed=42, mode=mode).modify()
        corpus = gold_passages_from_samples(samples)
        return corpus, f"oneclass_indist_corpus_{dataset}_n{len(corpus)}"
    raise ValueError(f"Unknown indist_source: {source}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _tag(method: str, indist_source: str, normalize: bool, extra: str = "") -> str:
    parts = [method, indist_source, "n1" if normalize else "n0"]
    if extra:
        parts.append(extra)
    return "_".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True,
                   choices=["hotpotqa", "musique", "2wiki",
                            "bioasq_factoid"])
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--encoder_model", default=DEFAULT_ENCODER)
    p.add_argument("--qgen_cache_dir", default=DEFAULT_QGEN_CACHE_DIR)
    p.add_argument("--indist_source", default="qgen", choices=["qgen", "corpus"])
    p.add_argument("--sample_size", type=int, default=1000)
    p.add_argument("--no_normalize", action="store_true",
                   help="disable L2 normalization of the embeddings")
    p.add_argument("--pca_n_components", type=int, default=None,
                   help="PCA dimension before fitting")
    p.add_argument("--n_clusters", type=int, default=None,
                   help="cc_mahalanobis: fixed K (default: ratio)")
    p.add_argument("--n_clusters_ratio", type=float, default=0.05,
                   help="cc_mahalanobis: K = max(2, n_indist * ratio)")
    # ocsvm
    p.add_argument("--nu", type=float, default=0.1)
    p.add_argument("--gamma", default="scale")
    p.add_argument("--ocsvm_subsample", type=int, default=8000)
    # iforest
    p.add_argument("--n_estimators", type=int, default=200)
    p.add_argument("--contamination", type=float, default=0.1)
    p.add_argument("--max_samples", default="auto",
                   help="iforest: int, float in [0,1] or 'auto'")
    p.add_argument("--max_features", type=float, default=1.0,
                   help="iforest: feature fraction per tree")
    p.add_argument("--bootstrap", action="store_true",
                   help="iforest: bootstrap sampling")
    # deep_svdd
    p.add_argument("--svdd_hidden_dims", type=int, nargs="+", default=[512, 128])
    p.add_argument("--svdd_epochs", type=int, default=30)
    p.add_argument("--svdd_lr", type=float, default=1e-3)
    p.add_argument("--svdd_wd", type=float, default=1e-6)
    p.add_argument("--svdd_batch_size", type=int, default=256)
    p.add_argument("--svdd_dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--random_state", type=int, default=42,
                   help="random_state of PCA / K-means / OCSVM subsample / iforest / Deep SVDD "
                        "(paper: grid with seed 0, five seeds 0-4 for the selected configuration)")
    p.add_argument("--output_dir", default="results/oneclass")
    p.add_argument("--tag_extra", default="")
    p.add_argument("--val_ratio", type=float, default=0.2, help="calibration split ratio")
    args = p.parse_args()

    normalize = not args.no_normalize
    tag = _tag(args.method, args.indist_source, normalize, args.tag_extra)
    tag = f"{tag}_origeval_v{int(args.val_ratio*100)}"
    out_dir = os.path.join(args.output_dir, args.dataset, tag)
    os.makedirs(out_dir, exist_ok=True)

    ratios = (1.0 - args.val_ratio, args.val_ratio, 0.0)

    print(f"=== One-class: dataset={args.dataset}  method={args.method}  "
          f"indist={args.indist_source}  normalize={normalize}  "
          f"ratios={ratios}  out={out_dir} ===")

    t_total_start = time.perf_counter()
    t_load_start = time.perf_counter()

    # ── 1) fit on answerable data ───────────────────────────────────────────
    indist_texts, fit_cache_key = _load_indist(
        args.indist_source, args.dataset, args.qgen_cache_dir,
        args.sample_size, seed=args.seed, ratios=ratios,
    )
    t_load_data_sec = time.perf_counter() - t_load_start

    t_fit_start = time.perf_counter()
    clf = AnswerabilityOneClass(method=args.method,
                                encoder_model=args.encoder_model,
                                normalize=normalize,
                                pca_n_components=args.pca_n_components,
                                random_state=args.random_state)
    fit_kwargs = {}
    if args.method == "cc_mahalanobis":
        fit_kwargs = {"n_clusters": args.n_clusters,
                      "n_clusters_ratio": args.n_clusters_ratio}
    if args.method == "ocsvm":
        # gamma: 'scale' / 'auto' or a number
        gamma_val = args.gamma
        if isinstance(gamma_val, str) and gamma_val not in ("auto", "scale"):
            try:
                gamma_val = float(gamma_val)
            except ValueError:
                pass
        fit_kwargs = {"nu": args.nu, "gamma": gamma_val,
                      "n_subsample": args.ocsvm_subsample}
    elif args.method == "iforest":
        # max_samples: 'auto' | int | float
        ms = args.max_samples
        try:
            ms_val = int(ms)
        except ValueError:
            try:
                ms_val = float(ms)
                if ms_val > 1.0: ms_val = int(ms_val)
            except ValueError:
                ms_val = ms  # 'auto'
        fit_kwargs = {"n_estimators": args.n_estimators,
                      "contamination": args.contamination,
                      "max_samples": ms_val,
                      "max_features": args.max_features,
                      "bootstrap": args.bootstrap}
    elif args.method == "deep_svdd":
        fit_kwargs = {"hidden_dims": args.svdd_hidden_dims,
                      "epochs": args.svdd_epochs, "lr": args.svdd_lr,
                      "weight_decay": args.svdd_wd,
                      "batch_size": args.svdd_batch_size,
                      "dropout": args.svdd_dropout}
    clf.fit(indist_texts, fit_cache_key, **fit_kwargs)

    # ── 2) threshold on the calibration split (balanced accuracy) ──────────
    _, val, _ = build_qgen_splits(args.dataset, cache_dir=args.qgen_cache_dir, seed=args.seed, ratios=ratios)
    val_cache_key = f"oneclass_trackBval_v{int(args.val_ratio*100)}_{args.dataset}_n{len(val.queries)}_s{args.seed}"
    clf.calibrate_threshold(val.queries, val.labels, val_cache_key=val_cache_key)
    t_clf_fit_sec = time.perf_counter() - t_fit_start

    # ── 3) test on the original benchmark questions ─────────────────────────
    from src.data.loader import get_loader_and_mode
    from src.data.modifier import ContextModifier
    loader_fn, mode = get_loader_and_mode(args.dataset)
    samples = ContextModifier(loader_fn(args.sample_size), removal_ratio=0.2, seed=42, mode=mode).modify()
    queries = [s.question for s in samples]
    labels = [1 if s.context_removed else 0 for s in samples]
    t_predict_start = time.perf_counter()
    m_orig = clf.evaluate_split(EvalSplit(name=f"original_{args.dataset}", queries=queries, labels=labels),
                                cache_key=f"eval_original_{args.dataset}_n{len(queries)}_s42", prefix="Original")
    t_clf_predict_sec = time.perf_counter() - t_predict_start

    clf.save(os.path.join(out_dir, f"oneclass_{args.dataset}"))
    metrics = {
        "method": args.method, "dataset": args.dataset, "indist_source": args.indist_source,
        "normalize": normalize, "tag": tag, "fit_kwargs": fit_kwargs, "val_ratio": args.val_ratio,
        "n_test": len(queries), "n_unans": int(sum(labels)), "original": m_orig,
        "timing": {
            "load_data_sec": round(t_load_data_sec, 3),
            "clf_fit_sec": round(t_clf_fit_sec, 3),
            "clf_predict_total_sec": round(t_clf_predict_sec, 3),
            "total_sec": round(time.perf_counter() - t_total_start, 3),
        },
    }
    with open(os.path.join(out_dir, f"oneclass_{args.dataset}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"=== DONE: AUROC={m_orig['auroc']}  BA={m_orig['balanced_acc']}  F1={m_orig['f1']} ===")
    gc.collect()


if __name__ == "__main__":
    main()
