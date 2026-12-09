#!/usr/bin/env python3
"""Theoretical alignment beyond agent foundations: where SLT, computational mechanics, natural abstractions, etc. sit.
Usage: uv run python scripts/analysis/plots_theory.py
Inputs: data/intermediate/corpus/theory_hits.jsonl (scripts/corpus/theory_extract.py), data/intermediate/corpus/main_items.jsonl (scripts/corpus/make_main_items.py),
maps/k-means/labels as in scripts/analysis/plots.py. Output: figures/theory/*.png, figures/theory_gallery.html."""
import collections
import gzip
import json
import pathlib
import random

import matplotlib
import numpy as np

from field_overview.data import need

need("data/intermediate/corpus/theory_hits.jsonl", "data/intermediate/embeddings/embed_input.jsonl.gz",
     "data/intermediate/corpus/main_items.jsonl", "data/intermediate/corpus/excluded_from_counts.json",
     "data/intermediate/embeddings/maps_main_jasper.json",
     "data/intermediate/embeddings/kmeans_labels_jasper.json", "data/annotations/area_names.json")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

OUT = pathlib.Path("figures/theory")
OUT.mkdir(parents=True, exist_ok=True)
from field_overview import figstyle  # noqa: E402
from field_overview.figstyle import INK, INK2, GRID, HAIR as AXIS  # noqa: E402
PAL = ["#1d4f7a", "#4f8cc0", "#a9cbea", "#8aa89b", "#c9b88f", "#b08fa8", "#d9a08c", "#7d8fa3"]  # calm categorical (subfields)
BGPT = figstyle.HAIR
SEQ = figstyle.SEQ
figstyle.apply()
plt.rcParams.update({"figure.dpi": 100})
FIGS = []


def save(fig, name, title, caption):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", dpi=300)  # vector (scatter layers rasterised) for the paper
    plt.close(fig)
    FIGS.append((f"theory/{name}.png", title, caption))
    print("wrote", name)


# ---------------------------------------------------------------- data
hits = [json.loads(l) for l in open("data/intermediate/corpus/theory_hits.jsonl")]
order = [json.loads(l)["uid"] for l in gzip.open("data/intermediate/embeddings/embed_input.jsonl.gz", "rt")]
jev = {json.loads(l)["uid"] for l in open("data/intermediate/corpus/main_items.jsonl")}
J = [u for u in order if u in jev]
EXC = set(json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"])  # duplicates, post-cutoff: not counted
idx = {u: i for i, u in enumerate(J) if u not in EXC}
M = json.load(open("data/intermediate/embeddings/maps_main_jasper.json"))
XY = np.array(M["umap2d"])
XY[[i for i, u in enumerate(J) if u in EXC]] = np.nan  # excluded items (duplicates, post-cutoff) are not drawn on the map either
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
k5, k9 = np.array(KM["5"]), np.array(KM["9"])
LAB = json.load(open("data/annotations/area_names.json"))
L9 = {int(k): v["label"] for k, v in LAB["9"].items()}
ORD5 = sorted(range(5), key=lambda c: -(k5 == c).sum())
parent = {c: collections.Counter(k5[k9 == c]).most_common(1)[0][0] for c in range(9)}
ORD9 = sorted(range(9), key=lambda c: (ORD5.index(parent[c]), -(k9 == c).sum()))
NUM = {c: i + 1 for i, c in enumerate(ORD9)}
SUBS = list(dict.fromkeys(s for h in hits for s in h["sub"]))
FORUM = {"lw", "af", "blog", "80k", "an"}


def n(sub, cond):
    return sum(1 for h in hits if sub in h["sub"] and cond(h))


# order subfields by main-dataset count
SUBS.sort(key=lambda s: -n(s, lambda h: h["uid"] in idx))

# ---------------------------------------------------------------- T1. funnel: mentioned vs kept by the filter
fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharey=True, gridspec_kw=dict(wspace=0.08))
yy = np.arange(len(SUBS))
for ax, (name, srcs) in zip(axs, (("Forums, blogs & podcasts", FORUM), ("arXiv", {"arxiv"}))):
    kept = np.array([n(s, lambda h: h["source"] in srcs and h["uid"] in idx) for s in SUBS])
    allv = np.array([n(s, lambda h: h["source"] in srcs and not h.get("short")) for s in SUBS])
    ax.barh(yy, allv, color=figstyle.ICE, height=0.72, label="mentions the subfield (not short)")
    ax.barh(yy, kept, color=figstyle.DEEP, height=0.72, label="kept as alignment research (headline corpus)")
    for i, (k, a) in enumerate(zip(kept, allv)):
        ax.text(a + max(allv) * 0.01, i, f"{k}/{a}" + (f"  ({k / a:.0%})" if a else ""), va="center", fontsize=7.5)
    figstyle.panel_title(ax, name)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(allv) * 1.25)
axs[0].set_yticks(yy, SUBS)
axs[0].invert_yaxis()
axs[0].legend(loc="lower right")
save(fig, "t1_funnel", "How much theory work the filter keeps",
     "Items mentioning each subfield (keyword match on title + first 2,000 characters) vs how many pass the "
     "alignment-research filter. arXiv candidates are a broad ML pool, so a low arXiv keep rate is expected; the "
     "forum keep rate is the telling one.")

# ---------------------------------------------------------------- T2. where they sit on the map
show = [s for s in SUBS if n(s, lambda h: h["uid"] in idx) >= 12][:8]
fig = plt.figure(figsize=(13, 8.5))
ax = fig.add_axes([0, 0, 0.7, 1])
ax.scatter(*XY.T, s=0.5, c=BGPT, lw=0, rasterized=True)
for c in ORD9:
    cx, cy = np.nanmedian(XY[k9 == c], 0)
    ax.text(cx, cy, str(NUM[c]), fontsize=16, color=figstyle.FADE, ha="center", va="center", zorder=1)
other = [idx[h["uid"]] for h in hits if h["uid"] in idx and not set(h["sub"]) & set(show)]
ax.scatter(*XY[other].T, s=9, c=figstyle.INK2, lw=0.4, edgecolor="white", label=f"other theory ({len(other)})", zorder=2)
for i, s in enumerate(show):
    p = [idx[h["uid"]] for h in hits if h["uid"] in idx and s in h["sub"]]
    ax.scatter(*XY[p].T, s=14, c=PAL[i], lw=0.5, edgecolor="white", label=f"{s} ({len(p)})", zorder=3)
ax.set_xticks([])
ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), markerscale=1.6, fontsize=8.5, title="Subfield (headline items)",
          title_fontsize=9, alignment="left")
key = "\n".join(f"{NUM[c]}. {L9[c]}" for c in ORD9)
fig.text(0.71, 0.08, "Grey numbers = k = 9 areas\n" + key, fontsize=8, color=INK2, va="bottom")
save(fig, "t2_map", "Theory subfields on the map",
     "Headline-corpus items mentioning each subfield, on the 2D UMAP. Grey numbers mark the k = 9 areas (same numbers "
     "as the 3D explorer).")

# ---------------------------------------------------------------- T3. subfield x k = 9 area
cnt = np.array([[sum(1 for h in hits if h["uid"] in idx and s in h["sub"] and k9[idx[h["uid"]]] == c) for c in ORD9]
                for s in SUBS], float)
keep = cnt.sum(1) > 0
cnt, subs = cnt[keep], [s for s, k in zip(SUBS, keep) if k]
row = cnt / cnt.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(12, 0.42 * len(subs) + 2.2))
ax.imshow(row, cmap=LinearSegmentedColormap.from_list("seq", SEQ), vmin=0, vmax=1, aspect="auto")
for i in range(len(subs)):
    for j in range(9):
        if cnt[i, j]:
            ax.text(j, i, f"{int(cnt[i, j])}", ha="center", va="center", fontsize=8,
                    color="white" if row[i, j] > 0.55 else INK)
ax.set_yticks(range(len(subs)), [f"{s} ({int(t)})" for s, t in zip(subs, cnt.sum(1))])
ax.set_xticks(range(9), [f"{NUM[c]}. {L9[c]}".replace(" & ", " &\n", 1) for c in ORD9], rotation=35, ha="left",
              fontsize=8)
ax.xaxis.tick_top()
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(-0.5, 9), minor=True)
ax.set_yticks(np.arange(-0.5, len(subs)), minor=True)
ax.grid(which="minor", color="white", lw=2)
ax.tick_params(which="minor", length=0)
save(fig, "t3_subfield_by_area", "Theory subfields by area",
     "Headline items only. Shading is the share of the subfield's items in each area; numbers are counts.")

# ---------------------------------------------------------------- T4. growth (every venue, any classifier outcome)
# Three keyword groups are general research areas (deep learning theory, active inference, category theory), not
# alignment subfields: on the arXiv they match thousands of papers unrelated to AI safety, so they are left out here.
GENERAL = {"Deep learning theory (general)", "Active inference / FEP", "Category theory"}
T4 = [h for h in hits if not h.get("short") and h.get("date") and h["date"] <= "2026-11-30" and set(h["sub"]) - GENERAL]
RANK = [s for s, _ in collections.Counter(s for h in T4 for s in h["sub"] if s not in GENERAL).most_common()]
top = RANK[:7]
# each publication is counted once: a publication mentioning several subfields goes to one of them at random
# (seeded by its id, so the figure is reproducible); subfields outside the legend are drawn as "other"
pick = [random.Random(h["uid"]).choice(sorted(set(h["sub"]) - GENERAL)) for h in T4]
first = [s if s in top else "other" for s in pick]
yrs = np.arange(2016, 2027)
fig, ax = plt.subplots(figsize=(10, 4.6))
bottom = np.zeros(len(yrs))
ST4 = {}
for i, s in enumerate(top + ["other"]):
    v = np.array([sum(1 for h, f in zip(T4, first) if f == s and int(h["year"] or 0) == y) for y in yrs])
    ST4[s] = dict(zip(yrs.tolist(), v.tolist()))
    ax.bar(yrs, v, bottom=bottom, color=PAL[i] if s != "other" else figstyle.FADE, width=0.8, label=s,
           edgecolor="white", linewidth=1)
    bottom += v
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.set_xticks(yrs)
ax.set_ylabel("publications per year")
ax.legend(loc="upper left")
ST4["n_publications"] = len(T4)
ST4["n_arxiv"] = sum(h["source"] == "arxiv" for h in T4)
ST4["n_pass_classifier"] = sum(bool(h["in_main"]) for h in T4)
json.dump(ST4, open("data/output/stats/theory_subfields.json", "w"), indent=1)
save(fig, "t4_growth", "Theory subfields over time",
     "The arXiv, LessWrong, the Alignment Forum, blogs and podcasts; all non-short items that mention each subfield, "
     "whether or not the classifier kept them. Each item is counted once: an item mentioning several subfields is counted "
     "under one of them, chosen at random.")

cards = "".join(f'<figure><h2>{t}</h2><img src="{f}" loading="lazy"><figcaption>{c}</figcaption></figure>'
                for f, t, c in FIGS)
pathlib.Path("figures/theory_gallery.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>Theoretical alignment — AI safety research 2026</title><style>
body{{font-family:system-ui,-apple-system,sans-serif;color:#191919;max-width:1150px;margin:32px auto;padding:0 20px}}
h1{{font-size:22px}} h2{{font-size:16px;margin:0 0 8px}} figure{{margin:0 0 48px}} img{{max-width:100%;border:1px solid #e7e7e7}}
figcaption{{color:#666;font-size:13px;margin-top:8px}} a{{color:#2370cd}}</style></head><body>
<h1>Theoretical alignment beyond agent foundations</h1><p><a href="gallery.html">← main gallery</a> ·
<a href="venues_gallery.html">venues</a></p>{cards}</body></html>""")
print("wrote figures/theory_gallery.html")
