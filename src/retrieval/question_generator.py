"""
Corpus-derived question generation (Section 4.1.2, prompts in Appendix A.4.1).

For every gold passage the LLM generates answerable questions and candidate unsupported questions.
Questions whose max cosine similarity to an evaluation query is >= sim_threshold (0.9) are dropped,
and unsupported questions that are too similar to the corpus are removed by filter_unanswerable.
vLLM clients are called in batches via generate_batch().
"""

import re
import numpy as np
from typing import List, Optional
from tqdm import tqdm


PROMPT_TEMPLATE = """Given the following passage, generate exactly {n} diverse questions that can be answered using ONLY the information in this passage.

{few_shot_block}Rules:
- Vary question types: factoid (who/what/where/when), causal (why/how), comparison, and multi-step reasoning that connects two or more facts in the passage.
- Each question should sound natural, as a real user might ask it.
- Each question must be fully answerable from the passage alone.
- Vary sentence structure and opening words; avoid repetition.
- Output only the questions, one per line, with no numbering or extra text.

Passage:
{passage}

Questions:"""

UNANSWERABLE_PROMPT_TEMPLATE = """Given the following passage, generate exactly {n} diverse questions that CANNOT be answered using the information in this passage.

{few_shot_block}Rules:
- Questions must look realistic and natural, as if a real user might genuinely ask them.
- Use varied unanswerable strategies:
  * Ask about an entity mentioned in the passage but whose relevant details (date, location, cause, etc.) are absent.
  * Ask a multi-step reasoning question where a necessary connecting fact is missing from the passage.
  * Ask for a comparison or causal relationship between items not discussed together in the passage.
  * Ask about a closely related topic, time period, or person not covered by the passage.
- Avoid trivially off-topic questions; the question should seem plausibly related to the passage subject.
- Output only the questions, one per line, with no numbering or extra text.

Passage:
{passage}

Unanswerable questions:"""


def filter_unanswerable(
    unans_qs: List[str],
    ans_qs: List[str],
    corpus_passages: List[str],
    encoder_model: str = "mixedbread-ai/mxbai-embed-large-v1",
    filter_percentile: float = 20.0,
    return_indices: bool = False,
    cached_encoder=None,
    cached_corpus_embs=None,
    cached_threshold: Optional[float] = None,
) -> List[str]:
    """
    Remove unsupported questions that are too similar to the corpus: the threshold is the
    `filter_percentile`-th percentile (20) of the max corpus similarity of the answerable questions,
    and a question is kept only if its own max corpus similarity is below it.

    Optional caches (None = compute here):
      - cached_encoder:      pre-loaded SentenceTransformer (owned by the caller, not freed here).
      - cached_corpus_embs:  L2-normalized (n_corpus, d) corpus embeddings.
      - cached_threshold:    precomputed percentile threshold.

    return_indices:
      False — return the kept questions
      True  — return (kept_questions, kept_indices)
    """
    import gc
    import torch
    from sentence_transformers import SentenceTransformer

    owns_encoder = cached_encoder is None
    if cached_encoder is not None:
        enc = cached_encoder
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        enc = SentenceTransformer(encoder_model, device=device)

    if cached_corpus_embs is not None:
        corpus_embs = cached_corpus_embs
    else:
        corpus_embs = enc.encode(corpus_passages, batch_size=64,
                                 show_progress_bar=True, convert_to_numpy=True)
        corpus_embs = corpus_embs / (np.linalg.norm(corpus_embs, axis=1, keepdims=True) + 1e-9)

    if cached_threshold is not None:
        threshold = cached_threshold
    else:
        ans_embs  = enc.encode(ans_qs, batch_size=64, convert_to_numpy=True)
        ans_embs  = ans_embs / (np.linalg.norm(ans_embs, axis=1, keepdims=True) + 1e-9)
        threshold = float(np.percentile((ans_embs @ corpus_embs.T).max(axis=1), filter_percentile))

    unans_embs   = enc.encode(unans_qs, batch_size=64,
                              show_progress_bar=(cached_encoder is None),
                              convert_to_numpy=True)
    unans_embs   = unans_embs / (np.linalg.norm(unans_embs, axis=1, keepdims=True) + 1e-9)
    unans_scores = (unans_embs @ corpus_embs.T).max(axis=1)

    kept_indices = [i for i, s in enumerate(unans_scores) if s < threshold]
    kept = [unans_qs[i] for i in kept_indices]
    print(f"[Filter] threshold={threshold:.3f}  "
          f"kept {len(kept)}/{len(unans_qs)}  "
          f"({len(unans_qs) - len(kept)} removed as retrievable from corpus)")

    if owns_encoder:
        del enc
    del unans_embs
    gc.collect()
    if owns_encoder:
        torch.cuda.empty_cache()

    if return_indices:
        return kept, kept_indices
    return kept


def generate_questions(
    passages: List[str],
    client,
    n_questions: int = 3,
    existing_queries: Optional[List[str]] = None,
    sim_threshold: float = 0.9,
    encoder_model: str = "mixedbread-ai/mxbai-embed-large-v1",
    encoder_device: str = "cpu",
    unanswerable: bool = False,
    few_shot_examples: Optional[List[str]] = None,
    return_per_passage: bool = False,
):
    """
    Generate answerable (or unanswerable) questions for every passage and drop those whose max
    cosine similarity to `existing_queries` is >= sim_threshold.

    return_per_passage:
      False — flat List[str]
      True  — List[List[str]] aligned with `passages` (questions kept for each passage)
    """
    # embed the existing (evaluation) queries once for the similarity filter
    existing_embs = None
    encoder = None
    if existing_queries:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(encoder_model, device=encoder_device)
        print(f"[QGen] Encoding {len(existing_queries)} existing queries for dedup check...")
        existing_embs = encoder.encode(
            existing_queries,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    if few_shot_examples:
        few_shot_block = "Here are some example questions to guide the style:\n" + \
                         "\n".join(f"- {q}" for q in few_shot_examples) + "\n\n"
    else:
        few_shot_block = ""

    template = UNANSWERABLE_PROMPT_TEMPLATE if unanswerable else PROMPT_TEMPLATE
    prompts = [
        template.format(passage=p.strip(), n=n_questions, few_shot_block=few_shot_block)
        for p in passages
    ]

    # batched (vLLM) or sequential generation
    if hasattr(client, "generate_batch"):
        print(f"[QGen] Batch generating for {len(prompts)} passages...")
        texts, _ = client.generate_batch(prompts)
    else:
        texts = []
        for prompt in tqdm(prompts, desc="Generating questions", leave=False):
            text, _ = client.generate(prompt)
            texts.append(text)

    # parse + similarity filter (keeps the passage index)
    per_passage_questions: List[List[str]] = []
    n_skipped = 0
    for text in texts:
        lines = [_clean(l) for l in text.strip().splitlines()]
        candidates = [l for l in lines if l][:n_questions]

        if existing_embs is not None and candidates:
            candidates, skipped = _filter_similar(
                candidates, existing_embs, encoder, sim_threshold
            )
            n_skipped += skipped

        per_passage_questions.append(candidates)

    total = sum(len(qs) for qs in per_passage_questions)
    print(f"[QGen] Generated {total} questions from {len(passages)} passages "
          f"(avg {total/max(len(passages),1):.1f} per passage, "
          f"{n_skipped} skipped as too similar to existing queries)")

    if return_per_passage:
        return per_passage_questions
    return [q for qs in per_passage_questions for q in qs]


def _filter_similar(
    candidates: List[str],
    existing_embs: np.ndarray,
    encoder,
    threshold: float,
) -> tuple[List[str], int]:
    cand_embs = encoder.encode(
        candidates,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    sims = cand_embs @ existing_embs.T
    max_sims = sims.max(axis=1)
    kept = [q for q, s in zip(candidates, max_sims) if s < threshold]
    return kept, len(candidates) - len(kept)


def _clean(line: str) -> str:
    line = re.sub(r"^\s*[\d]+[.)]\s*", "", line)
    line = re.sub(r"^\s*[-*]\s*", "", line)
    return line.strip()
