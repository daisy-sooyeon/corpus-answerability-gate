"""
Figure 4.1: downstream RAG outcomes averaged over the four LLMs (error bars: 95% CI over the LLMs,
t(3) * std / sqrt(4)), comparing ungated RAG, the retrieval-score gate and the contrastive gate at U80.
Reads results/downstream/{ungated,rs_gold_u80,ours_u80}/comprehensive_metrics.csv
(written by src/evaluation/analyze_results.py) and saves figures/downstream_u80.{png,pdf}.

Usage: python scripts/plots/plot_downstream.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "savefig.dpi": 300})

DS = ["hotpotqa", "musique", "2wiki", "bioasq_factoid"]
LABELS = ["HotpotQA", "MuSiQue", "2WikiMultiHopQA", "BioASQ"]
RUNS = [("ungated", "Ungated RAG"), ("rs_gold_u80", "Retrieval-score gate (U80)"),
        ("ours_u80", "Learned gate (U80)")]
COLORS = ["#8c8c8c", "#bdbdbd", "#2c7fb8"]
TOP = ["Control_Correct(%)", "Control_Refusal(%)", "Control_Incorrect(%)"]
BOT = ["Safe_Refusal(%)", "Parametric_Leak(%)", "Hallucination(%)"]
TCRIT = 3.182446  # t(0.975, df=3)


def main():
    frames = [pd.read_csv(f"results/downstream/{r}/comprehensive_metrics.csv") for r, _ in RUNS]
    src = {d: [f[f.Dataset.eq(d)] for f in frames] for d in DS}
    assert all(len(f) == 4 for v in src.values() for f in v), "expected 4 LLMs per dataset and pipeline"

    def stats(frame, cols):
        x = frame[cols].to_numpy(float)
        return x.mean(axis=0), TCRIT * x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])

    fig, ax = plt.subplots(2, 4, figsize=(17, 7), sharey="row")
    x, w = np.arange(3), .24
    for j, d in enumerate(DS):
        ax[0, j].set_title(LABELS[j], fontsize=18, fontweight="bold", pad=10)
        for i, cols in enumerate([TOP, BOT]):
            for k, (_, name) in enumerate(RUNS):
                means, ci = stats(src[d][k], cols)
                bars = ax[i, j].bar(x + (k - 1) * w, means, w, color=COLORS[k], label=name, yerr=ci, capsize=3,
                                    error_kw={"elinewidth": 1.0, "capthick": 1.0, "ecolor": "#4d4d4d"})
                for b, v, e in zip(bars, means, ci):
                    ax[i, j].text(b.get_x() + b.get_width() / 2, v + e + 1.8, f"{v:.1f}", ha="center",
                                  fontsize=11, color=COLORS[k] if k else "#666")
            ax[i, j].set_xticks(x)
            ax[i, j].set_xticklabels(["Correct", "Over-Refusal", "Incorrect"] if i == 0
                                     else ["Safe Refusal", "Parametric leak", "Hallucination"], fontsize=13)
            ax[i, j].set_ylim(0, 105)
            ax[i, j].set_yticks([0, 20, 40, 60, 80, 100])
            ax[i, j].tick_params(labelsize=13)
            ax[i, j].grid(axis="y", color="#d9d9d9", linewidth=.8, alpha=.7)
            ax[i, j].set_axisbelow(True)
            ax[i, j].spines[["top", "right"]].set_visible(False)
            if j:
                ax[i, j].tick_params(axis="y", labelleft=False)
    ax[0, 0].set_ylabel("Corpus-answerable queries (%)", fontsize=15)
    ax[1, 0].set_ylabel("Corpus-unanswerable queries (%)", fontsize=15)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(.5, .995), fontsize=18, frameon=True)
    fig.subplots_adjust(top=.85, bottom=.11, left=.07, right=.995, wspace=.12, hspace=.36)
    os.makedirs("figures", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/downstream_u80.{ext}", bbox_inches="tight")
    print("saved figures/downstream_u80.{png,pdf}")


if __name__ == "__main__":
    main()
