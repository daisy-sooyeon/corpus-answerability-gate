"""
Robustness across downstream retrievers (Appendix A.1, Table A.1).

The gate decides from the query alone before retrieval, so its skip set does not depend on the retriever.
For each retriever the ungated run (results/retriever_backbone/{retriever}/{dataset}/{model}.jsonl, categorized
by src/evaluation/analyze_results.py) is turned into the gated outcome by replacing the responses to the queries
skipped by the U80 gate (taken from results/downstream/ours_u80) with refusals; the LLMs are not rerun.
Reports percentage-point changes vs. ungated RAG averaged over the four LLMs and four benchmarks.
Output: results/tables/table_a1_retrievers.csv

Usage: python -m scripts.analysis.retriever_backbones
"""
import csv
import json
import os

import numpy as np

RETRIEVERS = ["mxbai", "bge", "e5", "contriever", "bm25"]
DATASETS = os.environ.get("DATASETS", "hotpotqa musique 2wiki bioasq_factoid").split()
MODELS = ["Qwen_Qwen3-4B", "Qwen_Qwen3-8B", "google_gemma-3-4b-it", "meta-llama_Llama-3.1-8B-Instruct"]
COLS = {"Correct": (False, "Control_Correct"), "Over-refusal": (False, "Control_Refusal"),
        "Incorrect": (False, "Control_Incorrect"), "Safe refusal": (True, "Exper_Safe_Refusal"),
        "Parametric leak": (True, "Exper_Parametric_Leak"), "Hallucination": (True, "Exper_Hallucination")}


def _rates(cats, removed):
    return {k: 100 * float((cats[removed == grp] == cat).mean()) for k, (grp, cat) in COLS.items()}


def _load(path):
    return [json.loads(l) for l in open(path)]


def main():
    rows = []
    for ds in DATASETS:
        skip = {r["id"] for r in _load(f"results/downstream/ours_u80/{ds}/{MODELS[0]}.jsonl") if r["clf_tier"] == "skip"}
        for rt in RETRIEVERS:
            for mod in MODELS:
                base = _load(f"results/retriever_backbone/{rt}/{ds}/{mod}.jsonl")
                removed = np.array([r["context_removed"] for r in base])
                c0 = np.array([r["eval_category"] for r in base])
                c1 = np.array([("Exper_Safe_Refusal" if r["context_removed"] else "Control_Refusal")
                               if r["id"] in skip else r["eval_category"] for r in base])
                r0, r1 = _rates(c0, removed), _rates(c1, removed)
                rows.append({"retriever": rt, "dataset": ds, "model": mod, **{k: r1[k] - r0[k] for k in COLS}})
    out = [{"retriever": rt, **{f"delta {k}": round(float(np.mean([r[k] for r in rows if r["retriever"] == rt])), 1)
                                for k in COLS}} for rt in RETRIEVERS]
    os.makedirs("results/tables", exist_ok=True)
    with open("results/tables/table_a1_retrievers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
