#!/usr/bin/env python3
"""Grid of the seed-0 UMAP layouts (min_dist 0) from the Modal sweep, coloured by source -> figures/umap/umap_grid.png"""
import json
import numpy as np
import matplotlib

from field_overview.data import need

need("data/intermediate/embeddings/uids.json", "data/intermediate/corpus/corpus.jsonl",
     "data/intermediate/embeddings/umap2d_jasper_nn15_md0.0.npy",
     "data/intermediate/embeddings/umap2d_jasper_nn40_md0.0.npy",
     "data/intermediate/embeddings/umap2d_jasper_nn100_md0.0.npy",
     "data/intermediate/embeddings/umap2d_jasper_nn250_md0.0.npy",
     "data/intermediate/embeddings/umap2d_jasper_nn400_md0.0.npy",
     "data/intermediate/embeddings/umap2d_jasper_nn600_md0.0.npy")

matplotlib.use("Agg")
import matplotlib.pyplot as plt

uids = json.load(open("data/intermediate/embeddings/uids.json"))
flag = {}
for l in open("data/intermediate/corpus/corpus.jsonl"):
    r = json.loads(l)
    if r["in_main"] or r["in_replication"]:
        flag[r["uid"]] = r["in_main"]
src = np.array([u.split(":")[0] for u in uids if flag[u]])
col = {"arxiv": "#2a78d6", "lw": "#eb6834", "af": "#6250d6", "blog": "#1baf7a", "an": "#eda100", "80k": "#e87ba4"}
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for ax, nn in zip(axes.flat, [15, 40, 100, 250, 400, 600]):
    Y = np.load(f"data/intermediate/embeddings/umap2d_jasper_nn{nn}_md0.0.npy").astype(np.float32)
    for s, c in col.items():
        m = src == s
        ax.scatter(Y[m, 0], Y[m, 1], s=0.3, c=c, alpha=0.5, linewidths=0, label=s, rasterized=True)
    ax.set_title(f"n_neighbors = {nn}", fontsize=11, loc="left"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", color=c, label=s) for s, c in col.items()]
fig.legend(handles=h, loc="lower center", ncol=6, frameon=False)
fig.suptitle("UMAP of the Jev-only corpus (Jasper embeddings, min_dist 0, seed 0), coloured by source", fontsize=12)
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
import pathlib; pathlib.Path("figures/umap").mkdir(parents=True, exist_ok=True)
fig.savefig("figures/umap/umap_grid.png", dpi=130)
print("ok")
