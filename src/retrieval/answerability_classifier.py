"""
Pre-retrieval gate used by the downstream RAG pipeline (src/main.py), plus the clustering helpers
shared by the K-means / GMM baselines.

AnswerabilityGate loads a checkpoint written by src/contrastive.py and scores a query by its maximum
cosine similarity to the cached passage prototypes (Eq. 3.13). Scores follow the "higher = more
answerable" convention; a query is predicted answerable when score >= threshold (Eq. 3.3).
"""
import numpy as np
from typing import List, Tuple
from sentence_transformers import SentenceTransformer


class AnswerabilityGate:
    def __init__(self, encoder_model: str = "mixedbread-ai/mxbai-embed-large-v1"):
        self.encoder = SentenceTransformer(encoder_model, device=_best_device())
        self.q_proj = None
        self.prototypes = None
        self.threshold: float = 0.0
        self.scoring = "cosine"
        self.mahal = None

    def load(self, path: str) -> "AnswerabilityGate":
        """Load {path}.pt from src/contrastive.py. The stored threshold (an ood-score threshold from
        balanced-accuracy calibration) is sign-flipped to this class's convention; pass an explicit
        threshold (e.g. U80) via set_threshold()."""
        import torch
        from src.contrastive import _make_proj
        ckpt = torch.load(path + ".pt", map_location="cpu", weights_only=False)
        meta = ckpt["meta"]
        self.q_proj = _make_proj(meta["input_dim"], meta["hidden_dim"], meta["proj_dim"])
        self.q_proj.load_state_dict(ckpt["q_proj_state"])
        self.q_proj.eval()
        self.prototypes = ckpt["prototypes"]
        self.scoring = meta.get("scoring", "cosine")
        if self.scoring == "mahalanobis":
            self.mahal = {k: ckpt[k].astype(np.float64) for k in
                          ("mahal_mu_ans", "mahal_mu_unans", "mahal_cov_ans_inv", "mahal_cov_unans_inv")}
        self.threshold = -meta["threshold"]
        print(f"[Gate] Loaded {path}.pt ({len(self.prototypes)} prototypes, d={meta['proj_dim']}, "
              f"scoring={self.scoring})")
        return self

    def set_threshold(self, threshold: float) -> None:
        self.threshold = threshold

    def _score(self, embs: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            z = F.normalize(self.q_proj(torch.tensor(embs, dtype=torch.float32)), dim=-1).numpy()
        if self.scoring == "mahalanobis":
            z = z.astype(np.float64)
            dist = lambda mu, ci: np.sqrt(np.maximum(np.einsum("nd,de,ne->n", z - mu, ci, z - mu), 0.0))
            return dist(self.mahal["mahal_mu_unans"], self.mahal["mahal_cov_unans_inv"]) \
                - dist(self.mahal["mahal_mu_ans"], self.mahal["mahal_cov_ans_inv"])
        return (z @ self.prototypes.T).max(axis=1)

    def predict(self, query: str) -> Tuple[bool, float]:
        """(is_answerable, score) for one query (used per query in main.py)."""
        emb = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        score = float(self._score(emb)[0])
        return score >= self.threshold, score

    def scores(self, queries: List[str]) -> np.ndarray:
        """Batched scores (higher = more answerable)."""
        embs = self.encoder.encode(queries, normalize_embeddings=True, convert_to_numpy=True,
                                   show_progress_bar=False)
        return self._score(embs)


# ── helpers shared by the clustering baselines ────────────────────────────────

def _best_device() -> str:
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    return f"cuda:{free.index(max(free))}"


def _fit_pca(embs: np.ndarray, n_components: int, random_state: int = 42):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(n_components, embs.shape[0], embs.shape[1]), random_state=random_state)
    pca.fit(embs)
    return pca


def _fit_kmeans(embs: np.ndarray, n_clusters: int, random_state: int = 42):
    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=min(n_clusters, len(embs)), random_state=random_state, n_init=3)
    km.fit(embs)
    return km


def _fit_gmm(embs: np.ndarray, n_components: int, covariance_type: str, random_state: int = 42):
    from sklearn.mixture import GaussianMixture
    gmm = GaussianMixture(n_components=min(n_components, len(embs)), covariance_type=covariance_type,
                          random_state=random_state, max_iter=100)
    gmm.fit(embs)
    return gmm
