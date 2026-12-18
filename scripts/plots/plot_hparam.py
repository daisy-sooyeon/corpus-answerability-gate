"""
Figure 4.2: unanswerable-class test F1 under one-at-a-time changes of the temperature, repulsion weight and
repulsion margin around the selected configuration (d=128, tau=0.1, 40 epochs, alpha=2, delta=0) on HotpotQA
and 2WikiMultiHopQA. Points = mean over train seeds 0-4, error bars = sample std (ddof=1).
The center point uses results/contrastive_seeds; the other points results/contrastive_hparam
(scripts/06_ablations.sh). Saves figures/hparam_sensitivity.{png,pdf}.

Usage: python scripts/plots/plot_hparam.py
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "savefig.dpi": 300})

DATASETS = {"2wiki": ("2WikiMultiHopQA", "#2c7fb8", "o"), "hotpotqa": ("HotpotQA", "#264653", "s")}
DATASETS = {k: v for k, v in DATASETS.items() if k in os.environ.get("DATASETS", "hotpotqa 2wiki").split()}
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0 1 2 3 4").split()]
CENTER = dict(t=0.1, a=2.0, m=0.0)
PANELS = [("t", [0.05, 0.07, 0.1, 0.15, 0.2, 0.3], r"Temperature $\tau$"),
          ("a", [0.5, 1.0, 2.0, 4.0, 8.0, 16.0], r"Repel weight $\alpha$"),
          ("m", [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2], r"Repel margin $\delta$")]


def _f1(ds, c, ts):
    tag = f"infonce_d128_t{c['t']:g}_e40_q_repel_a{c['a']:g}m{c['m']:g}_sp2024_ts{ts}_origeval_v20"
    root = "results/contrastive_seeds" if c == CENTER else "results/contrastive_hparam"
    return json.load(open(f"{root}/{ds}/{tag}/contrastive_{ds}_metrics.json"))["original"]["f1"]


def main():
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for j, (key, grid, xlabel) in enumerate(PANELS):
        x = np.arange(len(grid))
        for off, (ds, (label, color, marker)) in zip((-0.06, 0.06), DATASETS.items()):
            arr = [np.array([_f1(ds, {**CENTER, key: v}, ts) for ts in SEEDS]) for v in grid]
            ax[j].errorbar(x + off, [a.mean() for a in arr], yerr=[a.std(ddof=1) if len(a) > 1 else 0 for a in arr], color=color,
                           marker=marker, markersize=9 if marker == "o" else 8, linewidth=2.5, capsize=3,
                           elinewidth=1.1, label=label, zorder=3)
            print(ds, key, " ".join(f"{g:g}:{a.mean():.3f}±{a.std(ddof=1) if len(a) > 1 else 0:.3f}" for g, a in zip(grid, arr)))
        ax[j].set_xticks(x)
        ax[j].set_xticklabels([f"{g:g}" for g in grid], fontsize=12)
        ax[j].set_xlim(-0.5, len(grid) - 0.5)
        ax[j].set_xlabel(xlabel, fontsize=13)
        ax[j].grid(True, color="#d9d9d9", linewidth=.7)
        ax[j].spines[["top", "right"]].set_visible(False)
        ax[j].tick_params(labelsize=11)
    ax[0].set_ylabel("F1", fontsize=14)
    ax[0].set_ylim(.4, .9)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.08), fontsize=13, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, .94])
    os.makedirs("figures", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/hparam_sensitivity.{ext}", bbox_inches="tight")


if __name__ == "__main__":
    main()
