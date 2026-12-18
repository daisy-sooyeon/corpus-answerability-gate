"""
Evaluation splits and shared metrics.

Label convention (all modules):
    1 = corpus-unanswerable (positive class), 0 = corpus-answerable.
    ood_score: higher = more likely unanswerable.

Shared helpers: load_qgen, gold_passages_from_samples, build_qgen_splits,
compute_metrics, sweep_threshold, encode_cached, _l2norm.
"""
import json
import os
import random
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

DEFAULT_QGEN_CACHE_DIR = "results/dataset"
DEFAULT_ENCODER = "mixedbread-ai/mxbai-embed-large-v1"
# on-disk embedding cache; override with EMB_CACHE_DIR
EMB_CACHE_DIR = os.environ.get("EMB_CACHE_DIR", "results/emb_cache")


def load_qgen(cache_dir: str, dataset: str, unans_variant: str = "filtered") -> Tuple[list[str], list[str]]:
    """Return (answerable, unanswerable) generated questions from qgen_{dataset}[_unans_filtered].json."""
    suffix = "_unans_filtered" if unans_variant == "filtered" else "_unans"
    with open(os.path.join(cache_dir, f"qgen_{dataset}.json")) as f:
        ans = json.load(f)
    with open(os.path.join(cache_dir, f"qgen_{dataset}{suffix}.json")) as f:
        unans = json.load(f)
    if ans and isinstance(ans[0], dict):
        ans = [d["question"] for d in ans if d.get("label", 0) == 0]
    if unans and isinstance(unans[0], dict):
        unans = [d["question"] for d in unans if d.get("label", 1) == 1]
    return ans, unans


def gold_passages_from_samples(samples) -> list[str]:
    """Supporting passages of the answerable instances = the target corpus (Section 4.1.1)."""
    return [p.text for s in samples if not s.context_removed
            for p in s.context if p.is_supporting and p.text.strip()]


@dataclass
class EvalSplit:
    name: str
    queries: list[str]
    labels: list[int]  # 1 = unanswerable, 0 = answerable
    corpus: Optional[list[str]] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        assert len(self.queries) == len(self.labels), "queries/labels length mismatch"


def build_qgen_splits(dataset: str, cache_dir: str = DEFAULT_QGEN_CACHE_DIR, seed: int = 2024,
                      ratios: Tuple[float, float, float] = (0.8, 0.2, 0.0),
                      unans_variant: str = "filtered") -> Tuple[EvalSplit, EvalSplit, EvalSplit]:
    """
    Deterministic split of the generated questions (answerable = 0, unanswerable = 1).
      1) drop duplicates within each class;
      2) drop unanswerable questions whose text also appears as an answerable question;
      3) shuffle each class with its own seed and cut by `ratios` (paper: 80:20 train/calibration).
    Fitting uses only the training split; the calibration split is used only for thresholds.
    """
    ans, unans = load_qgen(cache_dir, dataset, unans_variant=unans_variant)
    ans_uniq = list(dict.fromkeys(ans))
    ans_set = set(ans_uniq)
    unans_uniq = [q for q in dict.fromkeys(unans) if q not in ans_set]
    random.Random(seed).shuffle(ans_uniq)
    random.Random(seed + 1).shuffle(unans_uniq)

    def _split(xs: list[str]):
        n_tr, n_va = int(len(xs) * ratios[0]), int(len(xs) * ratios[1])
        return xs[:n_tr], xs[n_tr:n_tr + n_va], xs[n_tr + n_va:]

    a_tr, a_va, a_te = _split(ans_uniq)
    u_tr, u_va, u_te = _split(unans_uniq)

    def _mk(a: list[str], u: list[str], split: str) -> EvalSplit:
        return EvalSplit(name=f"qgen_{dataset}_{split}", queries=a + u, labels=[0] * len(a) + [1] * len(u),
                         meta={"n_in": len(a), "n_ood": len(u), "split": split, "dataset": dataset})

    return _mk(a_tr, u_tr, "train"), _mk(a_va, u_va, "val"), _mk(a_te, u_te, "test")


def compute_metrics(ood_scores, labels, threshold: Optional[float] = None) -> dict:
    """Unanswerable-class metrics (Section 4.1.3); threshold=None -> balanced-accuracy sweep."""
    scores = np.asarray(ood_scores, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    both = len(set(y.tolist())) == 2
    auroc = float(roc_auc_score(y, scores)) if both else float("nan")
    auprc = float(average_precision_score(y, scores)) if both else float("nan")
    if threshold is None:
        threshold, _ = sweep_threshold(scores, y, metric="balanced_acc")
    preds = (scores >= threshold).astype(int)
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    return {
        "auroc": round(auroc, 4), "auprc": round(auprc, 4),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y, preds)), 4),
        "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "threshold": float(threshold),
    }


def sweep_threshold(scores: np.ndarray, labels: np.ndarray, metric: str = "balanced_acc",
                    n_candidates: int = 200) -> Tuple[float, float]:
    """Best threshold on a grid: step 0.01 if scores lie in [0, 1], else n_candidates evenly spaced points."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    lo, hi = float(scores.min()), float(scores.max())
    candidates = np.arange(0.0, 1.001, 0.01) if 0.0 <= lo and hi <= 1.0 else np.linspace(lo, hi, n_candidates)
    best_th, best_score = float(candidates[0]), -np.inf
    for th in candidates:
        preds = (scores >= th).astype(int)
        if metric == "balanced_acc":
            score = balanced_accuracy_score(labels, preds)
        elif metric == "f1":
            score = f1_score(labels, preds, zero_division=0)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        if score > best_score:
            best_score, best_th = float(score), float(th)
    return best_th, best_score


def _l2norm(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)


def _best_device() -> str:
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    try:
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        return f"cuda:{free.index(max(free))}"
    except Exception:
        return "cuda:0"


_ENCODER_SINGLETON: dict = {}


def _is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or e.__class__.__name__ in ("OutOfMemoryError", "OOMError")


def _get_encoder(encoder_model: str, force_cpu: bool = False):
    """Load each encoder once; fall back to CPU if it does not fit on the GPU."""
    if encoder_model in _ENCODER_SINGLETON:
        return _ENCODER_SINGLETON[encoder_model]
    from sentence_transformers import SentenceTransformer
    device = "cpu" if force_cpu else _best_device()
    try:
        enc = SentenceTransformer(encoder_model, device=device)
    except Exception as e:
        if device != "cpu" and _is_oom(e):
            print("[encode_cached] encoder GPU load OOM -> CPU")
            enc = SentenceTransformer(encoder_model, device="cpu")
        else:
            raise
    _ENCODER_SINGLETON[encoder_model] = enc
    return enc


def encode_cached(texts: list[str], encoder_model: str, cache_key: str, cache_dir: str = None,
                  batch_size: int = 32, normalize: bool = True) -> np.ndarray:
    """
    Encode with an on-disk .npy cache keyed by (encoder, cache_key); the caller keeps cache_key unique.
    Raw embeddings are stored; L2-normalized on return when normalize=True.
    On CUDA OOM the batch size is halved down to 1, then the CPU is used.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    path = os.path.join(cache_dir or EMB_CACHE_DIR, encoder_model.split("/")[-1], f"{cache_key}.npy")
    if os.path.exists(path):
        embs = np.load(path)
        if embs.shape[0] == len(texts):
            return _l2norm(embs) if normalize else embs
        print(f"[encode_cached] shape mismatch at {path} ({embs.shape[0]} vs {len(texts)}); re-encoding")
    embs = _encode_with_oom_retry(texts, encoder_model, batch_size)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, embs.astype(np.float32))
    return _l2norm(embs) if normalize else embs


def _encode_with_oom_retry(texts: list[str], encoder_model: str, batch_size: int) -> np.ndarray:
    import gc
    import torch
    enc = _get_encoder(encoder_model)
    bs = batch_size
    while bs >= 1:
        try:
            return enc.encode(texts, batch_size=bs, convert_to_numpy=True, show_progress_bar=len(texts) > 200)
        except Exception as e:
            if not _is_oom(e):
                raise
            torch.cuda.empty_cache()
            gc.collect()
            if bs == 1:
                break
            print(f"[encode_cached] OOM at batch_size={bs}, retrying with {max(1, bs // 2)}")
            bs = max(1, bs // 2)
    print("[encode_cached] Falling back to CPU encoder")
    old = _ENCODER_SINGLETON.pop(encoder_model, None)
    if old is not None:
        try:
            old.to("cpu")
        except Exception:
            pass
    del old
    gc.collect()
    torch.cuda.empty_cache()
    from sentence_transformers import SentenceTransformer
    enc_cpu = SentenceTransformer(encoder_model, device="cpu")
    _ENCODER_SINGLETON[encoder_model] = enc_cpu
    return enc_cpu.encode(texts, batch_size=max(1, batch_size // 4), convert_to_numpy=True,
                          show_progress_bar=len(texts) > 200)
