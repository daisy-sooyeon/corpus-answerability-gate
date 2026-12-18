"""
Corpus-derived question generation (Section 4.1.2).

For every gold supporting passage of the 800 corpus-answerable instances, Qwen3-8B generates
`--n_questions` (10) answerable and 10 candidate unsupported questions (prompts: Appendix A.4.1).
  * Similarity filter: a generated question is dropped when its max cosine similarity to an evaluation
    query is >= 0.90 (answerable questions vs. the answerable evaluation queries; unsupported questions
    vs. all evaluation queries).
  * Corpus filter (unsupported only): dropped when its max similarity to the gold passages is >= the
    20th percentile of the max gold-passage similarity of the generated answerable questions.
  * Passages that end up with fewer than n questions are regenerated, up to 5 rounds.
  * Few-shot examples come from a held-out slice of the benchmark (offset = sample_size, seed 123),
    never from the evaluation questions.

Outputs (in --qgen_cache_dir):
  qgen_{dataset}.json                  answerable questions
  qgen_{dataset}_unans_filtered.json   unsupported questions after both filters
  qgen_{dataset}_unans.json            same list (kept for compatibility)
"""
import argparse
import gc
import json
import os
import random

import numpy as np
from dotenv import load_dotenv

from src.data.loader import get_loader_and_mode
from src.data.modifier import ContextModifier

load_dotenv()


def _make_client(model: str, engine: str):
    if engine == "vllm":
        from src.models.vllm_client import VLLMClient
        return VLLMClient(model)
    if engine == "hf":
        from src.models.hf_client import HFClient
        return HFClient(model)
    from src.models.api_client import ClosedAPIClient
    return ClosedAPIClient(model, api_type=engine)


def _replenish(passages, client, n, existing_queries, sim_threshold, encoder_model, unanswerable,
               fewshot_pool, max_iters=5, filter_fn=None):
    """Generate until every passage has n kept questions (or max_iters / saturation)."""
    from src.retrieval.question_generator import generate_questions
    tag = "QGen-Unans" if unanswerable else "QGen-Ans"
    per_passage = [[] for _ in passages]
    seen = set()
    for it in range(max_iters):
        under = [i for i, qs in enumerate(per_passage) if len(qs) < n]
        if not under:
            break
        few_shot = random.Random(42 + it).sample(fewshot_pool, min(2, len(fewshot_pool))) if fewshot_pool else []
        print(f"[{tag}] iter {it + 1}/{max_iters}: {len(under)}/{len(passages)} passages underfilled")
        raw = generate_questions([passages[i] for i in under], client, n_questions=n,
                                 existing_queries=existing_queries, sim_threshold=sim_threshold,
                                 encoder_model=encoder_model, unanswerable=unanswerable,
                                 few_shot_examples=few_shot, return_per_passage=True)
        added = 0
        if not unanswerable:
            for local_i, qs in enumerate(raw):
                p_idx = under[local_i]
                for q in qs:
                    if q in seen:
                        continue
                    if len(per_passage[p_idx]) >= n:
                        break
                    per_passage[p_idx].append(q)
                    seen.add(q)
                    added += 1
        else:
            flat_qs, flat_idx = [], []
            for local_i, qs in enumerate(raw):
                for q in qs:
                    if q not in seen:
                        flat_qs.append(q)
                        flat_idx.append(under[local_i])
                        seen.add(q)
            if not flat_qs:
                print(f"[{tag}] iter {it + 1}: 0 new after dedup, stopping")
                break
            kept = filter_fn(flat_qs) if filter_fn else range(len(flat_qs))
            for ki in kept:
                if len(per_passage[flat_idx[ki]]) < n:
                    per_passage[flat_idx[ki]].append(flat_qs[ki])
                    added += 1
        n_under = sum(1 for qs in per_passage if len(qs) < n)
        print(f"[{tag}] iter {it + 1}: +{added} kept (underfilled {n_under}/{len(passages)})")
        if added == 0:
            print(f"[{tag}] nothing kept, stopping")
            break
    return [q for qs in per_passage for q in qs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hotpotqa", "musique", "2wiki", "bioasq_factoid"])
    ap.add_argument("--sample_size", type=int, default=1000)
    ap.add_argument("--removal_ratio", type=float, default=0.2)
    ap.add_argument("--calibration_sample_size", type=int, default=1000,
                    help="held-out benchmark slice used only for few-shot examples")
    ap.add_argument("--qgen_model", default="Qwen/Qwen3-8B")
    ap.add_argument("--qgen_engine", default="vllm", choices=["vllm", "hf", "openai", "anthropic", "gemini", "deepseek"])
    ap.add_argument("--n_questions", type=int, default=10)
    ap.add_argument("--sim_threshold", type=float, default=0.9)
    ap.add_argument("--filter_percentile", type=float, default=20.0)
    ap.add_argument("--encoder_model", default="mixedbread-ai/mxbai-embed-large-v1")
    ap.add_argument("--qgen_cache_dir", default="results/dataset")
    args = ap.parse_args()

    loader_fn, mode = get_loader_and_mode(args.dataset)
    samples = ContextModifier(loader_fn(args.sample_size), removal_ratio=args.removal_ratio, mode=mode).modify()
    calib = ContextModifier(loader_fn(args.calibration_sample_size, offset=args.sample_size),
                            removal_ratio=args.removal_ratio, seed=123, mode=mode).modify()
    # one entry per supporting passage of every answerable instance (duplicates kept)
    gold_passages = [p.text for s in samples if not s.context_removed
                     for p in s.context if p.is_supporting and p.text.strip()]
    os.makedirs(args.qgen_cache_dir, exist_ok=True)
    ans_path = os.path.join(args.qgen_cache_dir, f"qgen_{args.dataset}.json")
    unans_path = os.path.join(args.qgen_cache_dir, f"qgen_{args.dataset}_unans_filtered.json")
    if os.path.exists(ans_path) and os.path.exists(unans_path):
        print(f"[QGen] {ans_path} and {unans_path} exist; nothing to do.")
        return

    client = _make_client(args.qgen_model, args.qgen_engine)
    if os.path.exists(ans_path):
        ans = json.load(open(ans_path))
    else:
        ans = _replenish(gold_passages, client, args.n_questions,
                         existing_queries=[s.question for s in samples if not s.context_removed],
                         sim_threshold=args.sim_threshold, encoder_model=args.encoder_model, unanswerable=False,
                         fewshot_pool=[s.question for s in calib if not s.context_removed])
        json.dump(ans, open(ans_path, "w"), ensure_ascii=False, indent=2)
        print(f"[QGen] Saved {len(ans)} answerable questions to {ans_path}")

    # corpus filter cache: encoder on CPU when a single GPU is held by vLLM
    import torch
    from sentence_transformers import SentenceTransformer
    from src.retrieval.question_generator import filter_unanswerable
    device = "cpu"
    if torch.cuda.device_count() > 1:
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        device = f"cuda:{free.index(max(free))}"
    enc = SentenceTransformer(args.encoder_model, device=device)
    corpus = enc.encode(gold_passages, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    corpus = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-9)
    a = enc.encode(ans, batch_size=64, convert_to_numpy=True)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    th = float(np.percentile((a @ corpus.T).max(axis=1), args.filter_percentile))
    print(f"[QGen-Unans] corpus-similarity threshold = {th:.3f}")

    def corpus_filter(qs):
        _, kept = filter_unanswerable(qs, ans, gold_passages, args.encoder_model, return_indices=True,
                                      cached_encoder=enc, cached_corpus_embs=corpus, cached_threshold=th)
        return kept

    unans = _replenish(gold_passages, client, args.n_questions,
                       existing_queries=[s.question for s in samples], sim_threshold=args.sim_threshold,
                       encoder_model=args.encoder_model, unanswerable=True,
                       fewshot_pool=[s.question for s in calib if s.context_removed], filter_fn=corpus_filter)
    for path in (unans_path, unans_path.replace("_unans_filtered", "_unans")):
        json.dump(unans, open(path, "w"), ensure_ascii=False, indent=2)
    print(f"[QGen] Saved {len(unans)} unsupported questions to {unans_path}")
    del enc, client
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
