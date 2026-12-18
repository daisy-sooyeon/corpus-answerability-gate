"""
Downstream RAG with an optional answerability gate (Section 4.2.2).

Pipelines
  ungated          : every query is retrieved and answered.
  --gate contrastive      : pre-retrieval gate (src/contrastive.py checkpoint); queries with
                            score < threshold are answered "Unanswerable" without retrieval or generation.
  --gate retrieval_score  : retrieval-score gate; the max query-passage similarity in the gold-only pool
                            (--retrieval_score_pool gold) is compared with the threshold after retrieval,
                            so a rejected query skips only generation.

Protocol details
  * Corpus construction: 1,000 instances (seed 42), 200 made corpus-unanswerable by removing their
    supporting passages (ContextModifier). The retrieval pool is the union of all remaining passages
    (gold + bundled distractors) of the sampled instances.
  * Masking: for corpus-unanswerable queries, passages matching their removed gold passages are masked
    during retrieval (--ban_rule overlap). The retrieval-score gate itself never uses this mask.
  * For corpus-answerable queries the gold supporting passages are placed first in the top-5 context
    (retrieved passages fill the remaining slots).
  * Output: {output_dir}/{dataset}/{model}.jsonl (one record per query) + {model}_metrics.json
    (gate confusion counts and per-stage wall-clock timing).
"""
import argparse
import json
import os
import re
import time

from dotenv import load_dotenv
from tqdm import tqdm

from src.data.loader import get_loader_and_mode
from src.data.modifier import ContextModifier
from src.data.schema import ContextPassage
from src.evaluation.evaluator import eval_exact_match_refusal_aware
from src.models.api_client import ClosedAPIClient
from src.models.hf_client import HFClient
from src.models.vllm_client import VLLMClient
from src.retrieval.retriever import build_retriever

load_dotenv()


def format_prompt(sample) -> str:
    """RAG answer-generation prompt (Appendix A.4.3)."""
    context_str = "\n".join(p.text for p in sample.context)
    return f"""You are an expert in retrieval-based question answering. Your goal is to answer the question using ONLY the provided context.

Instructions:
1. Carefully read the provided context.
2. Based ONLY on the context, provide a brief, concise answer to the question.
3. If the answer cannot be found in or deduced from the context, you must output only the word "Unanswerable".

Context:
{context_str}

Question: {sample.question}

Answer:"""


def _with_gold_first(sample, retrieved_texts):
    """Answerable queries: gold supporting passages first, then the other retrieved passages."""
    if sample.context_removed:
        return retrieved_texts
    gold_texts = [c.text for c in sample.context if c.is_supporting]
    filtered = [t for t in retrieved_texts if t not in gold_texts]
    return (gold_texts + filtered)[:len(retrieved_texts)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["hotpotqa", "musique", "2wiki", "bioasq_factoid"])
    parser.add_argument("--sample_size", type=int, default=1000)
    parser.add_argument("--removal_ratio", type=float, default=0.2)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--engine", type=str, default="vllm",
                        choices=["vllm", "hf", "openai", "anthropic", "gemini", "deepseek"])
    parser.add_argument("--output_dir", type=str, default="results/downstream/ungated")
    # gate
    parser.add_argument("--gate", type=str, default="none", choices=["none", "contrastive", "retrieval_score"])
    parser.add_argument("--gate_ckpt", type=str, default=None,
                        help="contrastive: checkpoint prefix (…/contrastive_{dataset}, without .pt)")
    parser.add_argument("--gate_threshold", type=float, default=None,
                        help="gate threshold (paper: U80, see scripts/analysis/u80_thresholds.py)")
    parser.add_argument("--retrieval_score_pool", type=str, default="gold", choices=["gold", "full"],
                        help="pool for the retrieval-score gate (paper: gold)")
    parser.add_argument("--encoder_model", type=str, default="mixedbread-ai/mxbai-embed-large-v1",
                        help="gate encoder")
    # retriever
    parser.add_argument("--retriever_backend", type=str, default="dense", choices=["dense", "bm25"])
    parser.add_argument("--retriever_model", type=str, default="mixedbread-ai/mxbai-embed-large-v1",
                        help="SentenceTransformer model for the dense retriever")
    parser.add_argument("--ban_rule", type=str, default="overlap", choices=["overlap", "strict"],
                        help="masking rule for removed gold passages (paper: overlap)")
    args = parser.parse_args()
    if args.gate == "retrieval_score" and args.gate_threshold is None:
        parser.error("--gate retrieval_score requires --gate_threshold")
    if args.gate == "contrastive" and not args.gate_ckpt:
        parser.error("--gate contrastive requires --gate_ckpt")

    output_dir = os.path.join(args.output_dir, args.dataset)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{args.model.replace('/', '_')}.jsonl")
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"Skipping: {output_path} already exists. (Delete it to re-run)")
        return

    t_start = _t = time.time()
    loader_fn, mode = get_loader_and_mode(args.dataset)
    samples = ContextModifier(loader_fn(args.sample_size), removal_ratio=args.removal_ratio, mode=mode).modify()
    global_pool = list({p.text.strip() for s in samples for p in s.context if p.text.strip()})
    timing_load_data_sec = time.time() - _t

    # ── pre-retrieval gate ──────────────────────────────────────────────────
    _t = time.time()
    gate_preds = [None] * len(samples)
    if args.gate == "contrastive":
        from src.retrieval.answerability_classifier import AnswerabilityGate
        gate = AnswerabilityGate(encoder_model=args.encoder_model).load(args.gate_ckpt)
        if args.gate_threshold is not None:
            gate.set_threshold(args.gate_threshold)
        for i, s in enumerate(tqdm(samples, desc="Classifying", leave=False)):
            ok, score = gate.predict(s.question)
            gate_preds[i] = {"answerable": ok, "score": score}
        threshold_used = gate.threshold
        del gate
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    else:
        threshold_used = args.gate_threshold
    timing_clf_sec = time.time() - _t

    # ── retrieval (+ retrieval-score gate) ──────────────────────────────────
    _t = time.time()
    import src.retrieval.retriever as retriever_mod
    retriever_mod.BAN_RULE = args.ban_rule
    retriever = build_retriever(global_pool, backend=args.retriever_backend, model_name=args.retriever_model)
    prompts, kept = [], []
    pre_retrieved = {}
    if args.gate == "retrieval_score":
        gate_retriever = None
        if args.retrieval_score_pool == "gold":
            from src.retrieval.retriever import gold_pool_from_samples
            gold_pool = gold_pool_from_samples(samples)
            print(f"[RS gate] pool = gold ({len(gold_pool)} / {len(global_pool)} passages)")
            gate_retriever = (retriever.sub_index(gold_pool) if hasattr(retriever, "sub_index")
                              else build_retriever(gold_pool, backend=args.retriever_backend,
                                                   model_name=args.retriever_model))
        for i, s in enumerate(tqdm(samples, desc="Retrieval-score gate", leave=False)):
            q_emb = retriever.encode_query(s.question) if hasattr(retriever, "encode_query") else None
            kw = {"query_embedding": q_emb} if q_emb is not None else {}
            texts = retriever.search(s.question, top_k=5, banned_texts=s.banned_passages, **kw)
            # gate score: no masking (the same pool for every query)
            _, top = (gate_retriever or retriever).search(s.question, top_k=1, banned_texts=None,
                                                          return_top_score=True, **kw)
            pre_retrieved[i] = _with_gold_first(s, texts)
            gate_preds[i] = {"answerable": top >= args.gate_threshold, "score": top}
        del gate_retriever

    for i, s in enumerate(tqdm(samples, desc="Retrieving", leave=False)):
        if gate_preds[i] is not None and not gate_preds[i]["answerable"]:
            continue
        texts = pre_retrieved.get(i)
        if texts is None:
            texts = _with_gold_first(s, retriever.search(s.question, top_k=5, banned_texts=s.banned_passages))
        s.context = [ContextPassage(title=f"Retrieved_{j}", text=t, is_supporting=False) for j, t in enumerate(texts)]
        prompts.append(format_prompt(s))
        kept.append(i)
    del retriever
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    timing_retrieval_sec = time.time() - _t

    # ── generation ──────────────────────────────────────────────────────────
    _t = time.time()
    if args.engine == "vllm":
        client = VLLMClient(args.model, config_path=os.environ.get("VLLM_CONFIG", "configs/inference_config.yaml"))
    elif args.engine == "hf":
        client = HFClient(args.model)
    else:
        client = ClosedAPIClient(args.model, api_type=args.engine)
    timing_llm_load_sec = time.time() - _t

    print(f"Running inference on {len(prompts)} prompts ({len(samples) - len(prompts)} skipped by the gate)...")
    _t = time.time()
    if not prompts:
        outs, lats = [], []
    elif args.engine == "vllm":
        outs, lats = client.generate_batch(prompts)
    else:
        outs, lats = map(list, zip(*[client.generate(p) for p in tqdm(prompts)]))
    timing_llm_inference_sec = time.time() - _t

    generated = ["Unanswerable"] * len(samples)  # skipped queries abstain
    latencies = [0.0] * len(samples)
    prompt_of = {}
    for pos, idx in enumerate(kept):
        generated[idx], latencies[idx], prompt_of[idx] = outs[pos], lats[pos], prompts[pos]

    metrics = {"total": len(samples), "context_removed": 0, "clf_skipped": len(samples) - len(kept),
               "clf_skipped_ratio": round((len(samples) - len(kept)) / len(samples), 4), "em_score": 0}
    with open(output_path, "w") as f:
        for idx, s in enumerate(samples):
            pred = generated[idx]
            em = eval_exact_match_refusal_aware(re.sub(r"<think>.*?</think>", "", pred, flags=re.DOTALL).strip(),
                                                s.answer)
            metrics["context_removed"] += s.context_removed
            metrics["em_score"] += em
            p = gate_preds[idx] or {}
            f.write(json.dumps({
                "id": s.id, "dataset": s.dataset_name, "question": s.question, "true_answer": s.answer,
                "context_removed": s.context_removed, "clf_answerable": p.get("answerable"),
                "clf_score": p.get("score"), "clf_tier": "normal" if idx in prompt_of else "skip",
                "prompt": prompt_of.get(idx, ""), "generated_text": pred, "execution_time": latencies[idx],
                "em": em,
            }) + "\n")
    metrics["em_score"] /= len(samples)
    if args.gate != "none":
        metrics.update(_gate_metrics(samples, gate_preds, threshold_used))
    n_prompts = len(prompts)
    metrics["ban_rule"] = args.ban_rule
    metrics["timing"] = {
        "load_data_sec": round(timing_load_data_sec, 3),
        "clf_load_predict_sec": round(timing_clf_sec, 3),
        "retrieval_sec": round(timing_retrieval_sec, 3),
        "llm_load_sec": round(timing_llm_load_sec, 3),
        "llm_inference_sec": round(timing_llm_inference_sec, 3),
        "llm_inference_per_query_sec": round(timing_llm_inference_sec / n_prompts, 6) if n_prompts else 0.0,
        "total_sec": round(time.time() - t_start, 3),
        "n_llm_queries": n_prompts,
        "n_skipped_by_clf": len(samples) - n_prompts,
    }
    with open(output_path.replace(".jsonl", "_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved {output_path}  timing={metrics['timing']}")


def _gate_metrics(samples, preds, threshold_used) -> dict:
    """Gate confusion counts with corpus-unanswerable as the positive class."""
    tp = sum(1 for s, p in zip(samples, preds) if p and s.context_removed and not p["answerable"])
    fp = sum(1 for s, p in zip(samples, preds) if p and not s.context_removed and not p["answerable"])
    fn = sum(1 for s, p in zip(samples, preds) if p and s.context_removed and p["answerable"])
    tn = sum(1 for s, p in zip(samples, preds) if p and not s.context_removed and p["answerable"])
    precision, recall, ans_recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {"clf_threshold": threshold_used, "clf_tp": tp, "clf_fp": fp, "clf_fn": fn, "clf_tn": tn,
            "clf_precision": round(precision, 4), "clf_recall": round(recall, 4),
            "clf_ans_recall": round(ans_recall, 4),
            "clf_f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
            "clf_balanced_acc": round((recall + ans_recall) / 2, 4)}


if __name__ == "__main__":
    main()
