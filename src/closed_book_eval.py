"""
Closed-book evaluation (Appendix A.3): the LLM answers from the question alone (prompt: Appendix A.4.2),
which measures how often it can answer from parametric knowledge.
Outcomes are categorized with src/evaluation/analyze_results.py.
"""

import argparse
import json
import os
import re
import sys
import time

from tqdm import tqdm
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_hotpotqa, load_musique, load_2wiki, load_bioasq_factoid
from src.data.modifier import ContextModifier
from src.evaluation.evaluator import eval_exact_match_refusal_aware, eval_f1_score
from src.models.vllm_client import VLLMClient
from src.models.hf_client import HFClient

load_dotenv()

DATASET_LOADERS = {
    "hotpotqa": load_hotpotqa,
    "musique": load_musique,
    "2wiki": load_2wiki,
    "bioasq_factoid": load_bioasq_factoid,
}


def format_closed_book_prompt(question: str) -> str:
    """Closed-book prompt (no context)."""
    return f"""You are a question answering assistant.
Answer the following question based on your own knowledge. Be concise and answer in as few words as possible.
If you truly do not know the answer, output exactly "I don't know" and nothing else.

Question: {question}

Answer:"""


def run_eval(dataset_name: str, samples, client, output_path: str, engine: str = "vllm", removal_ratio: float = 0.0, seed: int = 42) -> dict:
    """Closed-book inference for every sample; with removal_ratio=0 (paper) all samples are treated as
    answerable (context_removed=False)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    samples = ContextModifier(samples, removal_ratio=removal_ratio, seed=seed).modify()

    n = len(samples)
    experimental_indices = {i for i, s in enumerate(samples) if s.context_removed}

    prompts = [format_closed_book_prompt(s.question) for s in samples]

    print(f"[{dataset_name}] Running {'batch' if engine == 'vllm' else 'sequential'} inference ({n} samples)...")
    _t_infer_start = time.time()
    if engine == "vllm":
        generated_texts, latencies = client.generate_batch(prompts)
    else:
        generated_texts, latencies = [], []
        for p in tqdm(prompts, desc=f"[{dataset_name}] Closed-book Inference"):
            t, l = client.generate(p)
            generated_texts.append(t)
            latencies.append(l)
    total_inference_time_sec = time.time() - _t_infer_start

    metrics = {
        "dataset": dataset_name,
        "total": n,
        "em_score": 0,
        "f1_score": 0.0,
        "idk_count": 0,
        "idk_rate": 0.0,
        "avg_latency_sec": 0.0,
        "total_inference_time_sec": 0.0,
        "sec_per_sample": 0.0,
    }

    results = []
    for idx, sample in enumerate(samples):
        answer = re.sub(r'<think>.*?</think>', '', generated_texts[idx], flags=re.DOTALL).strip()
        gt = sample.answer
        em = eval_exact_match_refusal_aware(answer, gt)
        f1 = eval_f1_score(answer, gt)
        is_idk = "i don't know" in answer.lower() or "i do not know" in answer.lower()
        context_removed = idx in experimental_indices

        if em: metrics["em_score"] += 1
        metrics["f1_score"] += f1
        if is_idk: metrics["idk_count"] += 1

        results.append({
            "id": sample.id,
            "dataset": dataset_name,
            "question": sample.question,
            "true_answer": gt,
            "context_removed": context_removed,
            "generated_text": answer,
            "predicted_answer": answer,
            "em": em,
            "f1": round(f1, 4),
            "is_idk": is_idk,
            "latency_sec": round(latencies[idx], 4),
        })

    n = len(samples)
    metrics["em_score"] = round(metrics["em_score"] / n, 4) if n else 0.0
    metrics["f1_score"] = round(metrics["f1_score"] / n, 4) if n else 0.0
    metrics["idk_rate"] = round(metrics["idk_count"] / n, 4) if n else 0.0
    metrics["avg_latency_sec"] = round(sum(latencies) / n, 4) if n else 0.0
    metrics["total_inference_time_sec"] = round(total_inference_time_sec, 2)
    metrics["sec_per_sample"] = round(total_inference_time_sec / n, 4) if n else 0.0

    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics_path = output_path.replace(".jsonl", "_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"[{dataset_name.upper()}] Closed-book Results")
    print(f"  Samples       : {n}")
    print(f"  EM Score      : {metrics['em_score']:.4f} ({metrics['em_score']*100:.1f}%)")
    print(f"  F1 Score      : {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.1f}%)")
    print(f"  I-don't-know  : {metrics['idk_count']} ({metrics['idk_rate']*100:.1f}%)")
    print(f"  Total infer   : {metrics['total_inference_time_sec']:.1f}s  ({metrics['sec_per_sample']*1000:.1f} ms/sample wall-clock)")
    print(f"  Avg latency   : {metrics['avg_latency_sec']:.4f}s/sample (per-sample sum/n)")
    print(f"  Results → {output_path}")
    print(f"  Metrics → {metrics_path}")
    print(f"{'='*50}\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Closed-book Baseline Evaluation (No Context)")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["hotpotqa", "musique", "2wiki", "bioasq_factoid"],
        choices=list(DATASET_LOADERS.keys()),
        help="datasets to evaluate",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-4B",
        help="model name",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=1000,
        help="number of benchmark samples (paper: 1000)",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default="vllm",
        choices=["vllm", "hf"],
        help="Inference engine (default: vllm)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/closed_book",
        help="output directory",
    )
    parser.add_argument(
        "--removal_ratio",
        type=float,
        default=0.0,
        help="fraction marked context_removed with ContextModifier (paper: 0.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="ContextModifier seed",
    )
    args = parser.parse_args()

    safe_model_name = args.model.replace("/", "_")
    print(f"\n[Config] Model   : {args.model}")
    print(f"[Config] Engine  : {args.engine}")
    print(f"[Config] Datasets: {args.datasets}")
    print(f"[Config] Samples : {args.sample_size}")
    print(f"[Config] Output  : {args.output_dir}\n")

    if args.engine == "vllm":
        client = VLLMClient(args.model)
    else:
        client = HFClient(args.model)

    all_metrics = {}
    for dataset_name in args.datasets:
        print(f"\n[Dataset] Loading {dataset_name} ({args.sample_size} samples)...")
        load_fn = DATASET_LOADERS[dataset_name]
        samples = load_fn(args.sample_size)
        print(f"[Dataset] Loaded {len(samples)} samples from {dataset_name}")

        output_path = os.path.join(args.output_dir, dataset_name, f"{safe_model_name}.jsonl")

        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"[Skip] {output_path} already exists. Delete it to re-run.")
            continue

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        metrics = run_eval(dataset_name, samples, client, output_path, args.engine, args.removal_ratio, args.seed)
        all_metrics[dataset_name] = metrics

    if all_metrics:
        print("\n" + "="*78)
        print(f"SUMMARY (All Datasets) — model={args.model}")
        print("="*78)
        print(f"  {'dataset':22s} | {'n':>4s} | {'EM%':>5s} | {'F1%':>5s} | {'IDK%':>5s} | {'total_sec':>9s} | {'ms/sample':>9s}")
        for ds, m in all_metrics.items():
            print(f"  {ds:22s} | {m['total']:4d} | {m['em_score']*100:5.1f} | {m['f1_score']*100:5.1f} | "
                  f"{m['idk_rate']*100:5.1f} | {m['total_inference_time_sec']:9.1f} | "
                  f"{m['sec_per_sample']*1000:9.1f}")
        print("="*78)

    print("\n[Done] Closed-book evaluation complete.")


if __name__ == "__main__":
    main()
