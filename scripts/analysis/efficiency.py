"""
Computational cost (Section 4.2.3).

--phase index    passage-index size of the gate (float32): prototypes x d, query projection head, and the
                 1,024-d raw-embedding index used by the retrieval-score gate; number of trainable parameters.
--phase latency  Table 4.3 from the end-to-end runs in results/latency/{ungated,rs_gold,ours}/{ds}/{model}_metrics.json
                 (scripts/05_efficiency.sh): skip ratio and the change of generation time (llm_inference_sec) and
                 total runtime (total_sec) relative to ungated RAG, averaged over the four LLMs; gate cost =
                 clf_load_predict_sec (checkpoint/encoder loading + scoring 1,000 queries).
--phase cputime  training time on the CPU (timing.clf_fit_sec of results/cpu_train_time, seed 0).

Usage: python -m scripts.analysis.efficiency --phase index|latency|cputime
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

DATASETS = os.environ.get("DATASETS", "hotpotqa musique 2wiki bioasq_factoid").split()
MODELS = ["Qwen_Qwen3-4B", "Qwen_Qwen3-8B", "google_gemma-3-4b-it", "meta-llama_Llama-3.1-8B-Instruct"]
CKPT = "results/contrastive_seeds/{ds}/infonce_d128_t0.1_e40_q_repel_a2m0_sp2024_ts0_origeval_v20/contrastive_{ds}"


def phase_index():
    import torch
    for ds in DATASETS:
        ck = torch.load(CKPT.format(ds=ds) + ".pt", map_location="cpu", weights_only=False)
        protos = ck["prototypes"]
        q_params = sum(v.numel() for v in ck["q_proj_state"].values())
        p_params = sum(v.numel() for v in ck["p_proj_state"].values())
        mb = lambda n: n * 4 / 1e6
        print(f"{ds:15s} prototypes {protos.shape[0]} x {protos.shape[1]}: index {mb(protos.size):.2f} MB, "
              f"+ query head ({q_params:,} params) {mb(protos.size + q_params):.2f} MB | "
              f"1,024-d index {mb(protos.shape[0] * 1024):.2f} MB | trainable params {q_params + p_params:,}")


def phase_latency():
    rows = []
    for ds in DATASETS:
        for m in MODELS:
            t = {p: json.load(open(f"results/latency/{p}/{ds}/{m}_metrics.json"))["timing"]
                 for p in ("ungated", "rs_gold", "ours")}
            for p in ("rs_gold", "ours"):
                g, u = t[p], t["ungated"]
                rows.append({"dataset": ds, "gate": p, "skip": g["n_skipped_by_clf"] / 1000,
                             "gen": g["llm_inference_sec"] / u["llm_inference_sec"] - 1,
                             "total": g["total_sec"] / u["total_sec"] - 1,
                             "gate_sec": g["clf_load_predict_sec"],
                             "gate_share": g["clf_load_predict_sec"] / g["total_sec"]})
    print(f"{'gate':8s} {'dataset':15s} skip%  gen%    total%  gate s  gate/total%")
    for p in ("ours", "rs_gold"):
        for ds in DATASETS + ["mean"]:
            rs = [r for r in rows if r["gate"] == p and ds in ("mean", r["dataset"])]
            a = {k: np.mean([r[k] for r in rs]) for k in ("skip", "gen", "total", "gate_sec", "gate_share")}
            print(f"{p:8s} {ds:15s} {a['skip'] * 100:5.1f} {a['gen'] * 100:+6.1f} {a['total'] * 100:+7.1f} "
                  f"{a['gate_sec']:6.1f} {a['gate_share'] * 100:6.1f}")


def phase_cputime():
    for f in sorted(glob.glob("results/cpu_train_time/*/*/contrastive_*_metrics.json")):
        m = json.load(open(f))
        print(f"{m['dataset']:15s} CPU training (incl. calibration) {m['timing']['clf_fit_sec']:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["index", "latency", "cputime"])
    a = ap.parse_args()
    {"index": phase_index, "latency": phase_latency, "cputime": phase_cputime}[a.phase]()
