#!/usr/bin/env python3
"""Publication curve: how many authors have n main-dataset items, in doubling bins (all years, dated counted items, alias-merged names),
as in the Community section (median 1, mean 2.2, SD 4.6). Same item set and name cleaning as scripts/analysis/community.py.
Usage: uv run python scripts/analysis/publication_curve.py
Outputs: figures/community/publication_curve.{pdf,png}; prints the stats."""
import collections
import json
import pathlib
import statistics as st

import matplotlib
import numpy as np

from field_overview.data import need

need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/corpus/excluded_from_counts.json")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from field_overview.authors import names  # noqa: E402

from field_overview import figstyle  # noqa: E402

figstyle.apply()
INK, BLUE = figstyle.INK, figstyle.BLUE

S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
R = [r for r in S if r.get("in_main")]
FD = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"]
n = collections.Counter(a for r in R if r["uid"] not in FD and int(r.get("year") or 0)
                        for a in set(names(r.get("authors"))))
v = np.array(list(n.values()))
med, mean, sd = st.median(v), v.mean(), v.std()
print(f"authors {len(v):,}  median {med}  mean {mean:.2f}  sd {sd:.2f}  max {v.max()} "
      f"one item {np.mean(v == 1):.1%}  under five {np.mean(v < 5):.1%}  60+ {np.sum(v >= 60)}")

BINS = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 127), (128, None)]  # doubling bins
lab = [f"{a}" if a == b else f"{a}+" if b is None else f"{a}–{b}" for a, b in BINS]
cnt = [int(np.sum((v >= a) & ((v <= b) if b else True))) for a, b in BINS]

fig, ax = plt.subplots(figsize=(3.6, 2.3))
x = np.arange(len(BINS))
ax.bar(x, cnt, width=0.74, color=BLUE, zorder=2)
ax.set_yscale("log")
ax.set_ylim(1, max(cnt) * 2.5)
ax.yaxis.grid(True, zorder=0)
ax.tick_params(which="both", length=0)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:,.0f}"))
ax.set_xticks(x, lab, fontsize=7)
ax.set_xlabel("publications per author")
ax.set_ylabel("authors")
for i, c in enumerate(cnt):
    ax.text(i, c * 1.12, f"{c:,}", ha="center", va="bottom", fontsize=7.5, color=INK)

out = pathlib.Path("figures/community")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "publication_curve.pdf", facecolor="white")
fig.savefig(out / "publication_curve.png", facecolor="white")
print("wrote figures/community/publication_curve.{pdf,png}")
