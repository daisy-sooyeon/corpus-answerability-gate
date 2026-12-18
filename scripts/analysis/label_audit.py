"""
Synthetic-label audit (Section 5.1, Limitations).

For each dataset, 100 questions are sampled (random.Random(1)) from each of three groups:
  E1_kept_unans : generated unsupported questions (after filtering), labeled unanswerable
  E1_ans_qgen   : generated answerable questions
  E1_real_unans : original test questions made corpus-unanswerable (their removed gold passages are excluded
                  from the evidence: substring duplicates only)
Each question is shown with its mxbai top-5 passages from the gold pool to two LLM judges
(Llama-3.1-8B-Instruct, gemma-2-9b-it; temperature 0), which answer ANSWERABLE or UNANSWERABLE.
The report gives the fraction judged answerable by each judge and by both (Wilson 95% intervals).

Usage:
  python -m scripts.analysis.label_audit --phase prep
  python -m scripts.analysis.label_audit --phase judge --judge meta-llama/Llama-3.1-8B-Instruct
  python -m scripts.analysis.label_audit --phase judge --judge google/gemma-2-9b-it
  python -m scripts.analysis.label_audit --phase report      # -> results/label_audit/audit_summary.csv
"""
import argparse
import csv
import json
import math
import os
import random
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

DATASETS = os.environ.get("DATASETS", "hotpotqa musique 2wiki bioasq_factoid").split()
OUT = "results/label_audit"
ENC = "mixedbread-ai/mxbai-embed-large-v1"
N = 100
GROUPS = ["E1_kept_unans", "E1_ans_qgen", "E1_real_unans"]
ARGS = None

JUDGE_PROMPT = """You are checking whether a question can be answered from a small document collection.

Passages:
{passages}

Question: {question}

Can the question be answered completely and specifically using ONLY the information in the passages above? Combining information from several passages is allowed. Do not use outside knowledge.
Reply in exactly this format:
Verdict: ANSWERABLE or UNANSWERABLE
Answer: <short answer, or N/A>"""


def phase_prep():
    from src.data.loader import get_loader_and_mode
    from src.data.modifier import ContextModifier
    from src.eval_sets import load_qgen
    from src.retrieval.retriever import MixedbreadRetriever
    for ds in ARGS.datasets:
        loader, mode = get_loader_and_mode(ds)
        samples = ContextModifier(loader(1000), removal_ratio=0.2, seed=42, mode=mode).modify()
        gold = list(dict.fromkeys(p.text.strip() for s in samples if not s.context_removed
                                  for p in s.context if p.is_supporting and p.text.strip()))
        ans, unans = load_qgen("results/dataset", ds, unans_variant="filtered")
        rng = random.Random(1)
        items = [{"group": "E1_kept_unans", "question": q} for q in rng.sample(unans, N)]
        items += [{"group": "E1_ans_qgen", "question": q} for q in rng.sample(ans, N)]
        real = [s for s in samples if s.context_removed]
        items += [{"group": "E1_real_unans", "question": s.question, "banned": s.banned_passages,
                   "gold_answer": s.answer} for s in rng.sample(real, min(N, len(real)))]
        ret = MixedbreadRetriever(gold, model_name=ENC)
        for it in items:
            hits = ret.search(it["question"], top_k=25)
            bn = it.get("banned") or []
            it["passages"] = [t for t in hits if not any(b in t or t in b for b in bn)][:5]
        del ret
        os.makedirs(OUT, exist_ok=True)
        json.dump({"items": items}, open(f"{OUT}/items_{ds}.json", "w"), indent=1)
        print(f"[prep] {ds}: {len(items)} items")


def _parse(text):
    m = re.search(r"Verdict:\s*\**\s*(ANSWERABLE|UNANSWERABLE)", text, re.I)
    if m:
        return m.group(1).upper()
    t = text.upper()
    return "UNANSWERABLE" if "UNANSWERABLE" in t else ("ANSWERABLE" if "ANSWERABLE" in t else "PARSE_FAIL")


def phase_judge(judge):
    from vllm import LLM, SamplingParams
    import yaml
    util = yaml.safe_load(open(os.environ.get("VLLM_CONFIG", "configs/inference_config.yaml")))["vllm"]["gpu_memory_utilization"]
    llm = LLM(model=judge, gpu_memory_utilization=util, max_model_len=4096, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=64, seed=0)
    tag = judge.split("/")[-1]
    for ds in ARGS.datasets:
        data = json.load(open(f"{OUT}/items_{ds}.json"))
        msgs = []
        for it in data["items"]:
            ps = "\n\n".join(f"[{i + 1}] {p[:1500]}" for i, p in enumerate(it["passages"]))
            msgs.append([{"role": "user", "content": JUDGE_PROMPT.format(passages=ps, question=it["question"])}])
        outs = llm.chat(msgs, sp, use_tqdm=True)
        for it, o in zip(data["items"], outs):
            it.setdefault("judges", {})[tag] = {"raw": o.outputs[0].text, "verdict": _parse(o.outputs[0].text)}
        json.dump(data, open(f"{OUT}/items_{ds}.json", "w"), indent=1)
        print(f"[judge] {tag} {ds} done")


def _wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def phase_report():
    rows = []
    for ds in DATASETS:
        data = json.load(open(f"{OUT}/items_{ds}.json"))
        judges = sorted({j for it in data["items"] for j in it.get("judges", {})})
        for g in GROUPS:
            its = [it for it in data["items"] if it["group"] == g]
            row = {"dataset": ds, "group": g, "n": len(its)}
            for j in judges:
                p, lo, hi = _wilson(sum(it["judges"][j]["verdict"] == "ANSWERABLE" for it in its), len(its))
                row[f"{j}_answerable"] = f"{p:.3f} [{lo:.3f}, {hi:.3f}]"
            if len(judges) >= 2:
                vs = [[it["judges"][j]["verdict"] for j in judges] for it in its]
                p, lo, hi = _wilson(sum(all(v == "ANSWERABLE" for v in x) for x in vs), len(its))
                row["both_answerable"] = f"{p:.3f} [{lo:.3f}, {hi:.3f}]"
                row["agreement"] = round(sum(len(set(x)) == 1 for x in vs) / len(its), 3)
            rows.append(row)
            print(row)
    with open(f"{OUT}/audit_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["prep", "judge", "report"])
    ap.add_argument("--judge", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ARGS = ap.parse_args()
    {"prep": phase_prep, "report": phase_report, "judge": lambda: phase_judge(ARGS.judge)}[ARGS.phase]()
