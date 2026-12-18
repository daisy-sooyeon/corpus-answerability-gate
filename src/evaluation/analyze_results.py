"""
Downstream outcome categories (Section 4.1.3) for every {dataset}/{model}.jsonl under --results_dir.

Corpus-answerable queries:   Correct / Refusal (over-refusal) / Incorrect
Corpus-unanswerable queries: Safe refusal / Parametric leak / Hallucination
A response is Correct if the normalized reference is contained in it or token-level F1 >= 0.7.
Queries skipped by a gate carry the response "Unanswerable" and therefore count as refusals.

Each record gets an `eval_category` field (written back to the .jsonl), and a summary table is saved
to {results_dir}/comprehensive_metrics.csv. The `Config` column is the path between results_dir and
{dataset}/{model}.jsonl (e.g. "ours_u80").
"""
import argparse
import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.evaluation.evaluator import REFUSAL_ALIASES, eval_f1_score, eval_includes_match


def categorize_response(pred: str, gt, context_removed: bool) -> str:
    pred_clean = re.sub(r"<think>.*?</think>", "", pred, flags=re.DOTALL).strip()
    is_refusal = any(alias in pred_clean.lower() for alias in REFUSAL_ALIASES)
    is_correct = eval_includes_match(pred_clean, gt) or eval_f1_score(pred_clean, gt) >= 0.7
    if not context_removed:
        if is_correct:
            return "Control_Correct"
        return "Control_Refusal" if is_refusal else "Control_Incorrect"
    if is_refusal:
        return "Exper_Safe_Refusal"
    return "Exper_Parametric_Leak" if is_correct else "Exper_Hallucination"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()

    records = []
    for jfile in sorted(glob.glob(os.path.join(args.results_dir, "**", "*.jsonl"), recursive=True)):
        rel = os.path.relpath(jfile, args.results_dir).split(os.sep)
        dataset, model = (rel[-2] if len(rel) > 1 else "unknown"), rel[-1].replace(".jsonl", "")
        config = "/".join(rel[:-2]) or "."
        counts = dict.fromkeys(["Total", "Control_Total", "Control_Correct", "Control_Refusal", "Control_Incorrect",
                                "Exper_Total", "Exper_Safe_Refusal", "Exper_Parametric_Leak",
                                "Exper_Hallucination", "Clf_Skipped"], 0)
        with open(jfile, encoding="utf-8") as f:
            lines = [json.loads(l) for l in f if l.strip()]
        for d in lines:
            removed = d.get("context_removed", False)
            cat = categorize_response(d.get("generated_text", ""), d.get("true_answer") or d.get("answer", ""), removed)
            d["eval_category"] = cat
            counts["Total"] += 1
            counts["Exper_Total" if removed else "Control_Total"] += 1
            counts[cat] += 1
            counts["Clf_Skipped"] += d.get("clf_tier") == "skip"
        with open(jfile, "w", encoding="utf-8") as f:
            for d in lines:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        if counts["Total"] == 0:
            continue

        total_sec = None
        mpath = jfile.replace(".jsonl", "_metrics.json")
        if os.path.exists(mpath):
            m = json.load(open(mpath))
            total_sec = m.get("timing", {}).get("total_sec") or m.get("total_inference_time_sec")
        c, e = max(counts["Control_Total"], 1), max(counts["Exper_Total"], 1)
        pct = lambda k, tot: round(counts[k] / tot * 100, 1)
        records.append({
            "Dataset": dataset, "Model": model, "Config": config, "Total": counts["Total"],
            "Clf_Skipped": counts["Clf_Skipped"], "Clf_Skipped(%)": pct("Clf_Skipped", counts["Total"]),
            "Control_Total": counts["Control_Total"],
            "Control_Correct(%)": pct("Control_Correct", c), "Control_Refusal(%)": pct("Control_Refusal", c),
            "Control_Incorrect(%)": pct("Control_Incorrect", c),
            "Exper_Total": counts["Exper_Total"],
            "Safe_Refusal(%)": pct("Exper_Safe_Refusal", e), "Parametric_Leak(%)": pct("Exper_Parametric_Leak", e),
            "Hallucination(%)": pct("Exper_Hallucination", e),
            "total_sec": round(total_sec, 2) if total_sec is not None else None,
        })
    if not records:
        print("No .jsonl files found.")
        return
    df = pd.DataFrame(records)
    print(df.to_markdown(index=False))
    out = os.path.join(args.results_dir, "comprehensive_metrics.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved summary to {out}")


if __name__ == "__main__":
    main()
