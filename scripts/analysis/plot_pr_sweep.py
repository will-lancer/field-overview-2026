#!/usr/bin/env python3
"""Plot Jev precision/recall vs cutoff (Opus labels) -> figures/validation/pr_sweep.png
Usage: uv run python scripts/analysis/plot_pr_sweep.py"""
import json
import matplotlib

from field_overview.data import need

need("data/annotations/classifier_check/pr_sweep_v1_opus.json")

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from field_overview import figstyle

figstyle.apply(8)
d = json.load(open("data/annotations/classifier_check/pr_sweep_v1_opus.json"))
fig, axes = plt.subplots(2, 1, figsize=(3.3, 3.7), sharex=True)
for ax, (src, title, cut) in zip(axes, [("arxiv", "arXiv (501k papers)", 0.8), ("lesswrong", "LessWrong (53k posts)", 0.65)]):
    c = [r[0] for r in d[src]]
    ax.plot(c, [r[1] for r in d[src]], color=figstyle.DEEP, lw=1.6, marker="o", ms=2.5, label="Precision")
    ax.plot(c, [r[2] for r in d[src]], color=figstyle.MID, lw=1.6, ls="--", marker="o", ms=2.5, label="Recall")
    ax.axvline(cut, color=figstyle.FADE, ls=":", lw=1)
    ax.text(cut + 0.01, 0.05, f"cutoff {cut}", color=figstyle.INK2, fontsize=7)
    figstyle.panel_title(ax, title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.yaxis.grid(True)
axes[1].set_xlabel("classifier cutoff")
axes[0].legend(loc="lower left", bbox_to_anchor=(0, 0.12))
fig.tight_layout()
fig.savefig("figures/validation/pr_sweep.png")
fig.savefig("figures/validation/pr_sweep.pdf")
print("ok")
