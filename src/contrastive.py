"""
Contrastive answerability gate (Section 3.2-3.3).

Training
  1) Pair every generated answerable question with its source passage. The questions were generated
     from gold passages, so the passage with the highest raw cosine similarity is used as the
     positive (pseudo-positive matching, Section 4.1.4).
  2) Freeze the encoder and train two projection heads q_proj / p_proj (1024 -> proj_dim).
  3) Symmetric InfoNCE over in-batch pairs; pairs sharing a passage are masked out of the
     denominator (Eq. 3.6-3.9). With neg_mode="q_repel", generated corpus-unanswerable questions
     are projected with q_proj and pushed away from the batch passages (Eq. 3.10-3.11).
  4) After training, the projected gold passages are cached as prototypes (Eq. 3.12).

Inference (query only)
  score(q) = max_p cos(q_proj(E(q)), prototype_p)   (Eq. 3.13); ood = -score.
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
    DEFAULT_ENCODER, DEFAULT_QGEN_CACHE_DIR, EvalSplit,
    build_qgen_splits, compute_metrics, encode_cached, gold_passages_from_samples,
    load_qgen, sweep_threshold, _l2norm,
)


def _make_proj(in_dim: int, hidden: int, out_dim: int):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(in_dim, hidden, bias=False),
        nn.LayerNorm(hidden, elementwise_affine=False),
        nn.SiLU(),
        nn.Linear(hidden, out_dim, bias=False),
    )


class AnswerabilityContrastive:
    """
    neg_mode:
      - "q_repel": InfoNCE + repulsion of corpus-unanswerable questions (full objective).
      - "none":    InfoNCE with in-batch negatives only ("w/o repulsion", Table 4.4).
    scoring:
      - "cosine":      max cosine similarity to the cached passage prototypes (used in the paper).
      - "mahalanobis": class-conditional Mahalanobis distance difference in the q_proj space
                       (part of the search space in Table A.6).
    """

    def __init__(self, encoder_model: str = DEFAULT_ENCODER,
                 proj_dim: int = 128,
                 hidden_dim: int = 512,
                 temperature: float = 0.1,
                 neg_mode: str = "q_repel",
                 repel_alpha: float = 2.0,
                 repel_margin: float = 0.0,
                 scoring: str = "cosine"):
        assert neg_mode in ("q_repel", "none"), f"unknown neg_mode: {neg_mode}"
        assert scoring in ("cosine", "mahalanobis"), f"unknown scoring: {scoring}"
        self.encoder_model = encoder_model
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.neg_mode = neg_mode
        self.repel_alpha = repel_alpha
        self.repel_margin = repel_margin
        self.scoring = scoring
        self.threshold: float = 0.0
        self.q_proj = None
        self.p_proj = None
        self.prototypes_: Optional[np.ndarray] = None
        self.input_dim_: Optional[int] = None
        # Mahalanobis scoring only (filled by fit)
        self.mahal_mu_ans: Optional[np.ndarray] = None
        self.mahal_mu_unans: Optional[np.ndarray] = None
        self.mahal_cov_ans_inv: Optional[np.ndarray] = None
        self.mahal_cov_unans_inv: Optional[np.ndarray] = None

    def _embed(self, texts: list[str], cache_key: str, batch_size: int = 32) -> np.ndarray:
        # raw (unnormalized) encoder embeddings are the projection-head input
        return encode_cached(texts, self.encoder_model, cache_key,
                             batch_size=batch_size, normalize=False)

    @staticmethod
    def _recover_positive_indices(q_embs: np.ndarray, p_embs_norm: np.ndarray) -> np.ndarray:
        """Index of the nearest passage (raw cosine argmax) for every query."""
        return (_l2norm(q_embs) @ p_embs_norm.T).argmax(axis=1)

    def fit(self, q_texts: list[str], p_texts: list[str],
            hard_neg_texts: list[str] | None,
            q_cache_key: str, p_cache_key: str, hn_cache_key: str | None,
            epochs: int = 40, lr: float = 1e-4, weight_decay: float = 1e-6,
            batch_size: int = 256, n_hard_negs: int = 32,
            train_seed: int | None = None) -> None:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Contrastive] Embedding {len(q_texts)} queries + {len(p_texts)} passages"
              + (f" + {len(hard_neg_texts)} unanswerable questions" if hard_neg_texts else "") + " ...")
        q_raw = self._embed(q_texts, q_cache_key)
        p_raw = self._embed(p_texts, p_cache_key)
        p_norm = _l2norm(p_raw.copy())
        hn_raw = self._embed(hard_neg_texts, hn_cache_key) if (hard_neg_texts and hn_cache_key) \
            else np.zeros((0, p_raw.shape[1]), dtype=np.float32)
        self.input_dim_ = p_raw.shape[1]

        pos_idx = self._recover_positive_indices(q_raw, p_norm)
        print(f"[Contrastive] positive pairs recovered; unique positive passages = "
              f"{len(set(pos_idx.tolist()))} / {len(p_texts)}")

        q_t = torch.tensor(q_raw, dtype=torch.float32, device=device)
        p_t = torch.tensor(p_raw, dtype=torch.float32, device=device)
        hn_t = torch.tensor(hn_raw, dtype=torch.float32, device=device) if hn_raw.shape[0] > 0 else None
        pos_idx_t = torch.tensor(pos_idx, dtype=torch.long, device=device)

        # train_seed fixes the projection initialization, the shuffle order and the sampling of
        # unanswerable questions (the paper uses train seeds 0-4).
        if train_seed is not None:
            torch.manual_seed(train_seed)
            torch.cuda.manual_seed_all(train_seed)
        self.q_proj = _make_proj(self.input_dim_, self.hidden_dim, self.proj_dim).to(device)
        self.p_proj = _make_proj(self.input_dim_, self.hidden_dim, self.proj_dim).to(device)
        opt = torch.optim.Adam(list(self.q_proj.parameters()) + list(self.p_proj.parameters()),
                               lr=lr, weight_decay=weight_decay)

        gen = torch.Generator().manual_seed(train_seed) if train_seed is not None else None
        loader = DataLoader(TensorDataset(torch.arange(q_t.shape[0])),
                            batch_size=batch_size, shuffle=True, drop_last=True, generator=gen)
        rng = np.random.default_rng(2024 if train_seed is None else train_seed)

        for ep in range(1, epochs + 1):
            tot, tot_info, tot_repel, nb = 0.0, 0.0, 0.0, 0
            self.q_proj.train(); self.p_proj.train()
            for (qi_b,) in loader:
                qi = qi_b.to(device)
                pi = pos_idx_t[qi]
                qb, pb = q_t[qi], p_t[pi]
                B = qi.shape[0]
                target = torch.arange(B, device=device)

                # Several generated questions share a passage, so a batch can hold the same passage
                # more than once. Off-diagonal pairs with the same passage id are excluded from the
                # denominator (Eq. 3.6) instead of being treated as negatives.
                same_passage_mask = pi.unsqueeze(1) == pi.unsqueeze(0)
                same_passage_mask.fill_diagonal_(False)

                zq = F.normalize(self.q_proj(qb), dim=-1)
                zp = F.normalize(self.p_proj(pb), dim=-1)
                logits_q2p = ((zq @ zp.T) / self.temperature).masked_fill(same_passage_mask, float("-inf"))
                logits_p2q = ((zp @ zq.T) / self.temperature).masked_fill(same_passage_mask, float("-inf"))
                l_info = 0.5 * (F.cross_entropy(logits_q2p, target) + F.cross_entropy(logits_p2q, target))

                if self.neg_mode == "q_repel" and hn_t is not None and n_hard_negs > 0:
                    # Eq. 3.10: n_hard_negs unanswerable questions sampled with replacement; each is
                    # penalized when its max cosine to the batch passages exceeds the margin.
                    hn_idx = rng.integers(0, hn_t.shape[0], size=n_hard_negs)
                    zq_unans = F.normalize(self.q_proj(hn_t[hn_idx]), dim=-1)
                    max_cos = (zq_unans @ zp.T).max(dim=1).values
                    l_repel = F.relu(max_cos - self.repel_margin).mean()
                    loss = l_info + self.repel_alpha * l_repel
                    l_repel_val = float(l_repel.item())
                else:
                    loss, l_repel_val = l_info, 0.0

                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.item())
                tot_info += float(l_info.item())
                tot_repel += l_repel_val
                nb += 1
            print(f"[Contrastive] Epoch {ep}/{epochs}  loss={tot / max(nb, 1):.4f}  "
                  f"info={tot_info / max(nb, 1):.4f}  repel={tot_repel / max(nb, 1):.4f}")

        # cache the prototype set = projected (unique) positive passages
        unique_p_idx = sorted(set(int(i) for i in pos_idx.tolist())) or list(range(len(p_texts)))
        self.q_proj.eval(); self.p_proj.eval()
        with torch.no_grad():
            zp_all = F.normalize(self.p_proj(p_t[torch.tensor(unique_p_idx, device=device)]), dim=-1)
        self.prototypes_ = zp_all.cpu().numpy().astype(np.float32)
        print(f"[Contrastive] prototypes cached: {self.prototypes_.shape}")

        if self.scoring == "mahalanobis":
            if hn_t is None or hn_t.shape[0] == 0:
                print("[Contrastive] WARNING: no unanswerable data; falling back to cosine scoring.")
                self.scoring = "cosine"
            else:
                self._fit_mahalanobis(q_t, hn_t)

    # ── Mahalanobis scoring (search-space option, Table A.6) ────────────────
    def _fit_mahalanobis(self, q_ans_t, q_unans_t, reg: float = 1e-4) -> None:
        import torch
        import torch.nn.functional as F
        device = next(self.q_proj.parameters()).device
        with torch.no_grad():
            z_ans = F.normalize(self.q_proj(q_ans_t.to(device)), dim=-1).cpu().numpy().astype(np.float64)
            z_unans = F.normalize(self.q_proj(q_unans_t.to(device)), dim=-1).cpu().numpy().astype(np.float64)
        D = z_ans.shape[1]
        self.mahal_mu_ans = z_ans.mean(axis=0).astype(np.float32)
        self.mahal_mu_unans = z_unans.mean(axis=0).astype(np.float32)
        self.mahal_cov_ans_inv = np.linalg.inv(np.cov(z_ans, rowvar=False) + reg * np.eye(D)).astype(np.float32)
        self.mahal_cov_unans_inv = np.linalg.inv(np.cov(z_unans, rowvar=False) + reg * np.eye(D)).astype(np.float32)

    @staticmethod
    def _mahal_dist(z: np.ndarray, mu: np.ndarray, cov_inv: np.ndarray) -> np.ndarray:
        d = z - mu
        return np.sqrt(np.einsum("nd,de,ne->n", d, cov_inv, d))

    def _ood_scores_mahal(self, q_raw: np.ndarray) -> np.ndarray:
        """ood = d_M(q, mu_ans) - d_M(q, mu_unans); higher = more likely unanswerable."""
        import torch
        import torch.nn.functional as F
        device = next(self.q_proj.parameters()).device
        with torch.no_grad():
            z = F.normalize(self.q_proj(torch.tensor(q_raw, dtype=torch.float32, device=device)), dim=-1)
        z = z.cpu().numpy().astype(np.float64)
        d_ans = self._mahal_dist(z, self.mahal_mu_ans.astype(np.float64), self.mahal_cov_ans_inv.astype(np.float64))
        d_unans = self._mahal_dist(z, self.mahal_mu_unans.astype(np.float64),
                                   self.mahal_cov_unans_inv.astype(np.float64))
        return d_ans - d_unans

    # ── Scoring ─────────────────────────────────────────────────────────────
    def _ood_scores_from_embs(self, q_raw: np.ndarray) -> np.ndarray:
        if self.scoring == "mahalanobis":
            return self._ood_scores_mahal(q_raw)
        import torch
        import torch.nn.functional as F
        device = next(self.q_proj.parameters()).device
        with torch.no_grad():
            zq = F.normalize(self.q_proj(torch.tensor(q_raw, dtype=torch.float32, device=device)), dim=-1)
        sims = zq.cpu().numpy() @ self.prototypes_.T
        return (-sims.max(axis=1)).astype(np.float64)

    def ood_scores(self, texts: list[str], cache_key: str) -> np.ndarray:
        return self._ood_scores_from_embs(self._embed(texts, cache_key))

    def calibrate_threshold(self, val_texts: list[str], val_labels: list[int],
                            val_cache_key: str, metric: str = "balanced_acc") -> float:
        th, score = sweep_threshold(self.ood_scores(val_texts, val_cache_key),
                                    np.asarray(val_labels), metric=metric)
        self.threshold = th
        print(f"[Contrastive] threshold={th:.6g}  {metric}={score:.4f}")
        return th

    def evaluate_split(self, split: EvalSplit, cache_key: str, prefix: str = "Test") -> dict:
        m = compute_metrics(self.ood_scores(split.queries, cache_key), split.labels, threshold=self.threshold)
        print(f"[{prefix}:{split.name}] AUROC={m['auroc']:.4f}  AUPRC={m['auprc']:.4f}  "
              f"F1={m['f1']:.4f}  BA={m['balanced_acc']:.4f}  "
              f"Recall={m['recall']:.4f}  Precision={m['precision']:.4f}  th={m['threshold']:.6g}")
        return m

    # ── Save / load ─────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        import torch
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        meta = {
            "encoder_model": self.encoder_model, "proj_dim": self.proj_dim, "hidden_dim": self.hidden_dim,
            "temperature": self.temperature, "loss": "infonce", "neg_mode": self.neg_mode,
            "repel_alpha": self.repel_alpha, "repel_margin": self.repel_margin,
            "threshold": self.threshold, "input_dim": self.input_dim_, "scoring": self.scoring,
        }
        ckpt = {
            "meta": meta,
            "q_proj_state": self.q_proj.state_dict() if self.q_proj is not None else None,
            "p_proj_state": self.p_proj.state_dict() if self.p_proj is not None else None,
            "prototypes": self.prototypes_,
        }
        if self.scoring == "mahalanobis":
            ckpt.update(mahal_mu_ans=self.mahal_mu_ans, mahal_mu_unans=self.mahal_mu_unans,
                        mahal_cov_ans_inv=self.mahal_cov_ans_inv, mahal_cov_unans_inv=self.mahal_cov_unans_inv)
        torch.save(ckpt, path + ".pt")
        with open(path + "_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[Contrastive] Saved -> {path}.pt")

    def load(self, path: str) -> "AnswerabilityContrastive":
        import torch
        # our own checkpoint format (numpy arrays inside), hence weights_only=False
        ckpt = torch.load(path + ".pt", map_location="cpu", weights_only=False)
        meta = ckpt["meta"]
        self.encoder_model = meta["encoder_model"]
        self.proj_dim, self.hidden_dim = meta["proj_dim"], meta["hidden_dim"]
        self.temperature = meta["temperature"]
        self.neg_mode = meta.get("neg_mode", "q_repel")
        self.repel_alpha = meta.get("repel_alpha", 1.0)
        self.repel_margin = meta.get("repel_margin", 0.0)
        self.threshold = meta["threshold"]
        self.input_dim_ = meta["input_dim"]
        self.scoring = meta.get("scoring", "cosine")
        self.q_proj = _make_proj(self.input_dim_, self.hidden_dim, self.proj_dim)
        self.p_proj = _make_proj(self.input_dim_, self.hidden_dim, self.proj_dim)
        if ckpt["q_proj_state"] is not None:
            self.q_proj.load_state_dict(ckpt["q_proj_state"])
            self.p_proj.load_state_dict(ckpt["p_proj_state"])
        self.q_proj.eval(); self.p_proj.eval()
        self.prototypes_ = ckpt["prototypes"]
        if self.scoring == "mahalanobis":
            for k in ("mahal_mu_ans", "mahal_mu_unans", "mahal_cov_ans_inv", "mahal_cov_unans_inv"):
                setattr(self, k, ckpt[k])
        return self


def _tag(proj_dim: int, temperature: float, epochs: int, neg_mode: str = "q_repel",
         repel_alpha: float = 2.0, repel_margin: float = 0.0, scoring: str = "cosine",
         extra: str = "") -> str:
    """Run name, e.g. infonce_d128_t0.1_e40_q_repel_a2m0 (the final configuration)."""
    parts = ["infonce", f"d{proj_dim}", f"t{temperature:g}", f"e{epochs}", neg_mode]
    if neg_mode == "q_repel":
        parts.append(f"a{repel_alpha:g}m{repel_margin:g}")
    if scoring == "mahalanobis":
        parts.append("mahal")
    if extra:
        parts.append(extra)
    return "_".join(parts)


def main():
    p = argparse.ArgumentParser(description="Train and evaluate the contrastive answerability gate.")
    p.add_argument("--dataset", required=True, choices=["hotpotqa", "musique", "2wiki", "bioasq_factoid"])
    p.add_argument("--encoder_model", default=DEFAULT_ENCODER)
    p.add_argument("--qgen_cache_dir", default=DEFAULT_QGEN_CACHE_DIR)
    p.add_argument("--sample_size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2024, help="seed of the generated-question train/calibration split")
    p.add_argument("--train_seed", type=int, default=None,
                   help="training RNG seed (initialization, shuffle, unanswerable sampling); paper: 0-4")
    # model (defaults = final configuration, Section 4.1.4)
    p.add_argument("--proj_dim", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--neg_mode", choices=["q_repel", "none"], default="q_repel",
                   help="q_repel = full objective; none = w/o repulsion")
    p.add_argument("--repel_alpha", type=float, default=2.0)
    p.add_argument("--repel_margin", type=float, default=0.0)
    p.add_argument("--scoring", choices=["cosine", "mahalanobis"], default="cosine")
    # training
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--n_hard_negs", type=int, default=32,
                   help="unanswerable questions sampled per step for the repulsion term")
    p.add_argument("--val_ratio", type=float, default=0.2, help="calibration split ratio")
    p.add_argument("--val_qgen_cache_dir", type=str, default=None,
                   help="use this directory as a fixed calibration set and the whole --qgen_cache_dir as "
                        "training data (question-size ablation, Table 4.5)")
    p.add_argument("--output_dir", default="results/contrastive")
    p.add_argument("--tag_extra", default="")
    args = p.parse_args()

    tag = _tag(args.proj_dim, args.temperature, args.epochs, neg_mode=args.neg_mode,
               repel_alpha=args.repel_alpha, repel_margin=args.repel_margin,
               scoring=args.scoring, extra=args.tag_extra)
    tag = f"{tag}_origeval_v{int(args.val_ratio * 100)}"
    out_dir = os.path.join(args.output_dir, args.dataset, tag)
    os.makedirs(out_dir, exist_ok=True)
    ratios = (1.0 - args.val_ratio, args.val_ratio, 0.0)
    print(f"=== Contrastive: dataset={args.dataset} d{args.proj_dim} tau{args.temperature} ep{args.epochs} "
          f"neg_mode={args.neg_mode} alpha={args.repel_alpha} margin={args.repel_margin} out={out_dir} ===")

    t_total_start = time.perf_counter()
    # ── 1) data ────────────────────────────────────────────────────────────
    if args.val_qgen_cache_dir:
        # Table 4.5: nested training subsets with one fixed calibration set (no re-splitting)
        train_ans, train_unans = load_qgen(args.qgen_cache_dir, args.dataset, unans_variant="filtered")
        val_ans, val_unans = load_qgen(args.val_qgen_cache_dir, args.dataset, unans_variant="filtered")
        q_texts = list(dict.fromkeys(train_ans))
        hn_texts = list(dict.fromkeys(train_unans))
        val_a, val_u = list(dict.fromkeys(val_ans)), list(dict.fromkeys(val_unans))
        val = EvalSplit(name=f"qgen_{args.dataset}_val_fixed", queries=val_a + val_u,
                        labels=[0] * len(val_a) + [1] * len(val_u))
    else:
        train, val, _ = build_qgen_splits(args.dataset, cache_dir=args.qgen_cache_dir,
                                          seed=args.seed, ratios=ratios)
        q_texts = [q for q, l in zip(train.queries, train.labels) if l == 0]
        hn_texts = [q for q, l in zip(train.queries, train.labels) if l == 1]

    # corpus = gold passages of the 800 answerable test instances (Section 4.1.1)
    from src.data.loader import get_loader_and_mode
    from src.data.modifier import ContextModifier
    loader_fn, mode = get_loader_and_mode(args.dataset)
    samples = ContextModifier(loader_fn(args.sample_size), removal_ratio=0.2, seed=42, mode=mode).modify()
    # Order-preserving dedup: multi-hop datasets reuse the same gold passage across questions
    # (MuSiQue: 1,227 unique of 2,124). Without it, two copies of one passage could get different
    # indices and the same-passage mask would miss them.
    p_texts = list(dict.fromkeys(gold_passages_from_samples(samples)))

    q_key = f"contrastive_q_trainsplit_{args.dataset}_n{len(q_texts)}_s{args.seed}"
    p_key = f"contrastive_p_corpus_{args.dataset}_n{len(p_texts)}"
    hn_key = f"contrastive_hn_trainsplit_{args.dataset}_n{len(hn_texts)}_s{args.seed}" if hn_texts else None
    t_load_data_sec = time.perf_counter() - t_total_start

    # ── 2) fit + calibrate (val balanced accuracy, as in Table 4.1) ───────
    t_fit_start = time.perf_counter()
    clf = AnswerabilityContrastive(encoder_model=args.encoder_model, proj_dim=args.proj_dim,
                                   hidden_dim=args.hidden_dim, temperature=args.temperature,
                                   neg_mode=args.neg_mode, repel_alpha=args.repel_alpha,
                                   repel_margin=args.repel_margin, scoring=args.scoring)
    clf.fit(q_texts, p_texts, hn_texts, q_cache_key=q_key, p_cache_key=p_key, hn_cache_key=hn_key,
            epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, n_hard_negs=args.n_hard_negs, train_seed=args.train_seed)
    val_key = f"oneclass_trackBval_v{int(args.val_ratio * 100)}_{args.dataset}_n{len(val.queries)}_s{args.seed}"
    clf.calibrate_threshold(val.queries, val.labels, val_cache_key=val_key)
    t_clf_fit_sec = time.perf_counter() - t_fit_start

    # ── 3) test on the original 1,000 benchmark questions ──────────────────
    queries = [s.question for s in samples]
    labels = [1 if s.context_removed else 0 for s in samples]
    t_predict_start = time.perf_counter()
    m_orig = clf.evaluate_split(EvalSplit(name=f"original_{args.dataset}", queries=queries, labels=labels),
                                cache_key=f"eval_original_{args.dataset}_n{len(queries)}_s42", prefix="Original")
    t_clf_predict_sec = time.perf_counter() - t_predict_start

    clf.save(os.path.join(out_dir, f"contrastive_{args.dataset}"))
    metrics = {
        "method": "contrastive", "dataset": args.dataset, "proj_dim": args.proj_dim,
        "hidden_dim": args.hidden_dim, "temperature": args.temperature, "epochs": args.epochs,
        "neg_mode": args.neg_mode, "repel_alpha": args.repel_alpha, "repel_margin": args.repel_margin,
        "tag": tag, "seed": args.seed, "train_seed": args.train_seed, "val_ratio": args.val_ratio,
        "n_test": len(queries), "n_unans": int(sum(labels)), "original": m_orig,
        "timing": {
            "load_data_sec": round(t_load_data_sec, 3),
            "clf_fit_sec": round(t_clf_fit_sec, 3),
            "clf_predict_total_sec": round(t_clf_predict_sec, 3),
            "total_sec": round(time.perf_counter() - t_total_start, 3),
        },
    }
    with open(os.path.join(out_dir, f"contrastive_{args.dataset}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"=== DONE: AUROC={m_orig['auroc']}  BA={m_orig['balanced_acc']}  F1={m_orig['f1']} ===")
    gc.collect()


if __name__ == "__main__":
    main()
