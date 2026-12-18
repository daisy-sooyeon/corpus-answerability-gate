import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util
from typing import List, Optional

# Some dense encoders are trained with asymmetric query/passage instruction
# prefixes; using the wrong (or no) prefix measurably hurts retrieval quality
# for these specific models. mxbai (the default backbone) is used with NO prefix.
#   - e5 (intfloat/e5-*): prefix is mandatory, per the model card.
#   - bge (BAAI/bge-*): query instruction is optional but recommended for
#     v1.5 short-query/long-passage retrieval; passages need no prefix.
_QUERY_PREFIXES = {
    "e5-": "query: ",
    "bge-": "Represent this sentence for searching relevant passages: ",
}
_PASSAGE_PREFIXES = {
    "e5-": "passage: ",
}


def _prefix_for(model_name: str, table: dict) -> str:
    name_lower = model_name.lower()
    for key, prefix in table.items():
        if key in name_lower:
            return prefix
    return ""


def _pick_device() -> str:
    """Auto-detect least-used GPU (shared by every dense retriever backend)."""
    device = "cpu"
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            try:
                free_mems = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
                best_device = free_mems.index(max(free_mems))
                device = f"cuda:{best_device}"
            except Exception:
                device = "cuda:0"
        else:
            device = "cuda:0"
    return device


# Rule for masking the removed gold passages of a corpus-unanswerable question during downstream
# retrieval (set by main.py --ban_rule). "overlap" (used in the paper): a candidate is masked if it is a
# substring of a removed passage (or vice versa) or shares more than 30% of its words with one.
# "strict": substring matches only.
BAN_RULE = "overlap"


def _rank_with_ban_filter(passages: List[str], sorted_indices, scores,
                           banned_texts: List[str], top_k: int):
    """Shared top-k selection + banned-passage filtering logic, used by both
    the dense (cosine) and sparse (BM25) retrievers so the two backends are
    comparable apples-to-apples (identical dedup/ban behavior)."""
    banned_texts = banned_texts or []
    retrieved_passages = []
    top_score = 0.0
    for idx in sorted_indices:
        candidate = passages[idx]

        is_banned = False
        cand_set = set(candidate.lower().split())

        for b_text in banned_texts:
            # 1. Substring exact match
            if b_text in candidate or candidate in b_text:
                is_banned = True
                break

            if BAN_RULE == "strict":
                continue

            # 2. Word overlap (Jaccard-like intersection ratio) to catch sliding windows
            b_set = set(b_text.lower().split())
            if cand_set and b_set:
                intersect = len(cand_set.intersection(b_set))
                overlap_ratio = max(intersect / len(cand_set), intersect / len(b_set))
                if overlap_ratio > 0.3:
                    is_banned = True
                    break

        if not is_banned:
            if not retrieved_passages:  # top score = score of the first non-masked passage
                top_score = float(scores[idx])
            retrieved_passages.append(candidate)
        if len(retrieved_passages) == top_k:
            break

    return retrieved_passages, top_score


class MixedbreadRetriever:
    def __init__(self, passages: List[str], model_name: str = "mixedbread-ai/mxbai-embed-large-v1"):
        device = _pick_device()
        print(f"Loading Retriever {model_name} on {device}...")
        self.model = SentenceTransformer(model_name, device=device)

        self.passages = passages
        self.query_prefix = _prefix_for(model_name, _QUERY_PREFIXES)
        self.passage_prefix = _prefix_for(model_name, _PASSAGE_PREFIXES)

        print(f"Embedding {len(passages)} passages into global pool...")
        embed_inputs = ([self.passage_prefix + p for p in passages]
                         if self.passage_prefix else passages)
        self.corpus_embeddings = self.model.encode(embed_inputs, convert_to_tensor=True, show_progress_bar=True)

    def encode_query(self, query: str):
        query_text = self.query_prefix + query if self.query_prefix else query
        return self.model.encode(query_text, convert_to_tensor=True)

    def sub_index(self, passages: List[str]) -> "MixedbreadRetriever":
        """Index over a subset pool that shares this encoder; embeddings of passages already in the
        global pool are reused and only missing ones are encoded (no second model load)."""
        sub = object.__new__(MixedbreadRetriever)
        sub.model, sub.query_prefix, sub.passage_prefix = self.model, self.query_prefix, self.passage_prefix
        sub.passages = passages
        pos = {p.strip(): i for i, p in enumerate(self.passages)}
        missing = [p for p in passages if p.strip() not in pos]
        new = iter(self.model.encode([self.passage_prefix + p for p in missing], convert_to_tensor=True)
                   if missing else [])
        sub.corpus_embeddings = torch.stack([self.corpus_embeddings[pos[p.strip()]] if p.strip() in pos
                                             else next(new) for p in passages])
        return sub

    def search(self, query: str, top_k: int = 5, banned_texts: List[str] = None, return_top_score: bool = False,
               query_embedding=None):
        if not self.passages:
            return ([], 0.0) if return_top_score else []

        if query_embedding is None:
            query_embedding = self.encode_query(query)

        # Compute cosine similarity between query and all stored passages
        cos_scores = util.cos_sim(query_embedding, self.corpus_embeddings)[0]
        sorted_indices = torch.argsort(cos_scores, descending=True).tolist()

        retrieved_passages, top_score = _rank_with_ban_filter(
            self.passages, sorted_indices, cos_scores, banned_texts, top_k
        )

        if return_top_score:
            return retrieved_passages, top_score
        return retrieved_passages


class BM25Retriever:
    """Sparse lexical retriever (Okapi BM25) — same interface as
    MixedbreadRetriever, usable as a drop-in replacement in main.py.

    Used to test whether the answerability gate's benefit depends on dense
    semantic retrieval specifically, or holds under a completely different
    (term-overlap) retrieval paradigm.
    """

    def __init__(self, passages: List[str], model_name: Optional[str] = None):
        from rank_bm25 import BM25Okapi
        self.passages = passages
        print(f"[BM25Retriever] Indexing {len(passages)} passages...")
        tokenized = [p.lower().split() for p in passages]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str, top_k: int = 5, banned_texts: List[str] = None, return_top_score: bool = False):
        if not self.passages or self.bm25 is None:
            return ([], 0.0) if return_top_score else []

        scores = self.bm25.get_scores(query.lower().split())
        sorted_indices = np.argsort(-scores).tolist()

        retrieved_passages, top_score = _rank_with_ban_filter(
            self.passages, sorted_indices, scores, banned_texts, top_k
        )

        if return_top_score:
            return retrieved_passages, top_score
        return retrieved_passages


def gold_pool_from_samples(samples) -> List[str]:
    """Supporting passages of the answerable samples (stripped, order-preserving dedup).
    The retrieval-score gate is scored on this gold-only pool, the same set as the gate prototypes."""
    return list(dict.fromkeys(
        p.text.strip() for s in samples if not s.context_removed
        for p in s.context if p.is_supporting and p.text.strip()
    ))


def build_retriever(passages: List[str], backend: str = "dense",
                     model_name: str = "mixedbread-ai/mxbai-embed-large-v1"):
    """Factory used by main.py so the retrieval backbone is swappable via a
    single --retriever_backend/--retriever_model flag pair without touching
    call sites (retriever.search(...) has the same signature either way)."""
    if backend == "bm25":
        return BM25Retriever(passages)
    return MixedbreadRetriever(passages, model_name=model_name)
