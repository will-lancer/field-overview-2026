#!/usr/bin/env python3
"""All analysis figures for the headline (Jev-only) corpus, plus the 2022 replication. One command regenerates all.
Usage: uv run python scripts/analysis/plots.py
Inputs: data/intermediate/embeddings/embed_input.jsonl.gz (row order), data/intermediate/corpus/corpus.jsonl, data/intermediate/embeddings/{kmeans_labels_jasper,
maps_main_jasper,maps_replication2022_specter}.json, data/annotations/area_names.json, data/intermediate/embeddings/kmeans_sweep.csv.
Output: figures/main/*.png, figures/main/explorer_3d.html, figures/gallery.html
House style: dataviz reference palette (light), categorical slots in fixed order, max 8 hues (9 clusters -> small
multiples), thin marks, recessive grid, direct labels."""
import collections
import csv
import gzip
import html
import json
import pathlib
import re

import matplotlib
import numpy as np

from field_overview.data import need

need("data/intermediate/embeddings/embed_input.jsonl.gz", "data/intermediate/corpus/corpus.jsonl",
     "data/intermediate/embeddings/maps_main_jasper.json",
     "data/intermediate/embeddings/kmeans_labels_jasper.json", "data/annotations/area_names.json",
     "data/intermediate/corpus/excluded_from_counts.json",
     "data/intermediate/embeddings/maps_replication2022_specter.json",
     "data/intermediate/corpus/replication_mask.json", "data/intermediate/embeddings/kmeans_sweep.csv")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = pathlib.Path("figures/main")
OUT.mkdir(parents=True, exist_ok=True)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
from field_overview import figstyle  # noqa: E402
figstyle.apply()
INK, INK2, GRID, AXIS = figstyle.INK, figstyle.INK2, figstyle.GRID, figstyle.HAIR
BGPT = "#dcdcdc"  # grey background points of figure M1 only (colours locked)
SEQ = figstyle.SEQ
SRC_GROUP = {"arxiv": "arXiv", "af": "Alignment Forum", "lw": "LessWrong", "blog": "Blogs, podcasts & AN",
             "80k": "Blogs, podcasts & AN", "an": "Blogs, podcasts & AN"}
SRC_ORDER = ["arXiv", "Alignment Forum", "LessWrong", "Blogs, podcasts & AN"]
FIGS = []  # (file, title, caption) for the gallery


def save(fig, name, title, caption):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", dpi=300)  # vector (scatter layers rasterised) for the paper
    plt.close(fig)
    FIGS.append((f"main/{name}.png", title, caption))
    print("wrote", name)


def wrap(s, n=26):
    out, line = [], ""
    for w in s.split():
        if len(line) + len(w) + 1 > n and line:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return "\n".join(out + [line])


def strip_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- data
order = [json.loads(l)["uid"] for l in gzip.open("data/intermediate/embeddings/embed_input.jsonl.gz", "rt")]
rows = {}
for l in open("data/intermediate/corpus/corpus.jsonl"):
    r = json.loads(l)
    if r["in_main"] or r["in_replication"] or r["uid"] in set():
        rows[r["uid"]] = r
J = [u for u in order if rows.get(u, {}).get("in_main")]
R = [rows[u] for u in J]
M = json.load(open("data/intermediate/embeddings/maps_main_jasper.json"))
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
LAB = json.load(open("data/annotations/area_names.json"))
XY = np.array(M["umap2d"])
XYZ = np.array(M["umap3d"])
from field_overview.areas import k9, ORD9, NUM, L9, COL  # one numbering and colour per area, shared by all figures
assert len(k9) == len(J)
HKEY = LAB.get("hdbscan_key", "hdbscan_mcs150")
H = np.array(M[HKEY])
year = np.array([r["year"] or 0 for r in R])
src = np.array([SRC_GROUP[r["source"]] for r in R])
FD = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"]  # forum write-ups of arXiv papers: on the map, not counted
CNT = np.array([u not in FD for u in J])
year = np.where(CNT, year, 0)
src = np.where(CNT, src, "dup")
XY[~CNT] = np.nan  # excluded items (duplicates, post-cutoff) are not drawn on the map either
# venue view: every venue a piece of work appears on (copies included; src/field_overview/venue_copies.py)
from field_overview.venue_copies import exact_copies, NOTE as COPY_NOTE  # noqa: E402
UIDX = {u: i for i, u in enumerate(J)}
_ec = [r for r in exact_copies() if r["dup_of"] in UIDX]
src_v = np.concatenate([np.array([SRC_GROUP[r["source"]] if FD.get(u) != "post_cutoff" else "dup" for r, u in zip(R, J)]),
                        np.array([SRC_GROUP[r["source"]] for r in _ec], dtype=object)]).astype(str)
k9_v = np.concatenate([k9, np.array([k9[UIDX[r["dup_of"]]] for r in _ec], dtype=int)])
XYZ[~CNT] = np.nan
LH = {int(k): v["label"] for k, v in LAB.get("hdbscan", {}).items()}
NAME = {c: f"{NUM[c]}. {L9[c]}" for c in ORD9}
from field_overview.authors import names  # shared cleaner: aliases, handles, org bylines and scrape junk
YEARS = np.arange(2008, 2027)


def centroid_label(ax, pts, text, size=7.5, weight="bold"):
    cx, cy = np.nanmedian(pts, 0)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size, weight=weight, color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc=(1, 1, 1, 0.85), ec="none"))


# ---------------------------------------------------------------- 1. the nine areas as small multiples
fig, axs = plt.subplots(3, 3, figsize=(10, 9.3))  # shorter: two-line titles; must share a page with Fig 1
for ax, c in zip(axs.flat, ORD9):
    m = k9 == c
    ax.scatter(*XY[~m].T, s=0.6, c=BGPT, lw=0, rasterized=True)
    ax.scatter(*XY[m].T, s=1.0, c=COL[c], alpha=0.7, lw=0, rasterized=True)
    strip_axes(ax)
    figstyle.panel_title(ax, wrap(NAME[c], 26) + f"  ({(m & CNT).sum():,})", fontsize=16)  # legible at 0.69\textwidth
fig.tight_layout()
save(fig, "02_map_k9_facets", "The nine areas (k = 9), small multiples",
     "UMAP (n_neighbors 250) of Jasper embeddings. Each panel highlights one k-means k = 9 area; numbers and colours "
     "are the same in every figure, the 3D explorer and the video (related areas share a hue).")

# Paper Fig. 2 (above) keeps the original colours; every later figure uses the soft ones.
PAL = figstyle.PAL
COL = figstyle.pastel_areas(COL)

# ---------------------------------------------------------------- 3. HDBSCAN areas
if LH:
    nH = H.max() + 1
    parentH = {c: collections.Counter(k9[H == c]).most_common(1)[0][0] for c in range(nH)}
    ordH = sorted(range(nH), key=lambda c: (ORD9.index(parentH[c]), -(H == c).sum()))
    num = {c: i + 1 for i, c in enumerate(ordH)}
    fig = plt.figure(figsize=(13, 8.5))
    ax = fig.add_axes([0, 0, 0.64, 1])
    ax.scatter(*XY[H < 0].T, s=0.6, c=BGPT, lw=0, rasterized=True)
    for c in ordH:
        m = H == c
        ax.scatter(*XY[m].T, s=1.2, c=COL[parentH[c]], alpha=0.6, lw=0, rasterized=True)
    for c in ordH:
        centroid_label(ax, XY[H == c], str(num[c]), size=7.5)
    strip_axes(ax)
    ax.set_title(f"{nH} research areas found by HDBSCAN (grey = not assigned, {(H < 0).mean():.0%})")
    tx = fig.add_axes([0.66, 0.02, 0.34, 0.94])
    tx.axis("off")
    y, cur = 1.0, None
    step = 0.95 / (nH + 6)
    for c in ordH:
        if parentH[c] != cur:
            cur = parentH[c]
            y -= step * 0.6
            tx.text(0, y, NAME[cur], color=COL[cur], weight="bold", fontsize=8.5, va="top")
            y -= step
        tx.text(0.02, y, f"{num[c]:>2}  {LH[c]}  ({((H == c) & CNT).sum():,})", fontsize=8, va="top", color=INK)
        y -= step
    save(fig, "03_map_hdbscan", f"HDBSCAN research areas ({nH})",
         "HDBSCAN (min cluster size 150) on a 10-D UMAP of the Jasper embeddings. Colour and heading = the k = 9 "
         "area most of the topic's items belong to. Grey points are not assigned to any dense area.")

# ---------------------------------------------------------------- 4. map by source (facets)
fig, axs = plt.subplots(1, 4, figsize=(14, 4))
for i, (ax, g) in enumerate(zip(axs, SRC_ORDER)):
    m = src == g
    ax.scatter(*XY[~m].T, s=0.5, c=figstyle.BG_PTS, lw=0, rasterized=True)
    ax.scatter(*XY[m].T, s=0.9, c=figstyle.darken(PAL[i], 0.3), alpha=0.65, lw=0, rasterized=True)
    strip_axes(ax)
    figstyle.panel_title(ax, f"{g} ({m.sum():,})")
fig.tight_layout()
save(fig, "04_map_by_source", "Map by source",
     "Same map, one panel per source. arXiv and the forums occupy partly different regions (topic and format overlap).")

# ---------------------------------------------------------------- 5. map by era (facets = growth on the map)
eras = [(1990, 2015, "≤ 2015"), (2016, 2019, "2016–2019"), (2020, 2022, "2020–2022"), (2023, 2024, "2023–2024"),
        (2025, 2026, "2025–2026")]
fig, axs = plt.subplots(1, 5, figsize=(16, 3.8))
for ax, (a, b, name) in zip(axs, eras):
    m = (year >= a) & (year <= b)
    ax.scatter(*XY[~m].T, s=0.5, c=figstyle.BG_PTS, lw=0, rasterized=True)
    ax.scatter(*XY[m].T, s=0.9, c=figstyle.darken(figstyle.MID, 0.2), alpha=0.65, lw=0, rasterized=True)
    strip_axes(ax)
    figstyle.panel_title(ax, f"{name} ({m.sum():,})")
fig.tight_layout()
save(fig, "05_map_by_era", "Map by era",
     "Items published in each period, highlighted on the full map. Early work is concentrated in the forum regions; "
     "2025–26 fills the arXiv regions.")

# ---------------------------------------------------------------- 6. growth by source
fig, ax = plt.subplots(figsize=(9, 4.5))
bottom = np.zeros(len(YEARS))
for i, g in enumerate(SRC_ORDER):
    v = np.array([((year == y) & (src == g)).sum() for y in YEARS])
    ax.bar(YEARS, v, bottom=bottom, color=PAL[i], width=0.8, label=g, edgecolor="white", linewidth=1)
    bottom += v
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.set_xticks(YEARS[::2])
ax.set_ylabel("items per year")
ax.legend(loc="upper left")
ax.set_title("Growth of AI safety research, by source (headline corpus)")
for y, t in zip(YEARS, bottom):
    if y >= 2020:
        ax.text(y, t + bottom.max() * 0.01, f"{int(t):,}", ha="center", va="bottom", fontsize=7, color=INK2)
save(fig, "06_growth_by_source", "Growth by source",
     "Items per year in the headline corpus. 2026 runs to the 30 November cutoff. Counts are not yet corrected for "
     "per-era classifier precision/recall.")

# ---------------------------------------------------------------- 7. growth per area (small multiples)
fig, axs = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
for ax, c in zip(axs.flat, ORD9):
    m = k9 == c
    arx = np.array([((year == y) & m & (src == "arXiv")).sum() for y in YEARS])
    oth = np.array([((year == y) & m & (src != "arXiv")).sum() for y in YEARS])
    ax.bar(YEARS, oth, color=PAL[2], width=0.8, edgecolor="white", linewidth=0.8, label="forums, blogs, podcasts")
    ax.bar(YEARS, arx, bottom=oth, color=PAL[0], width=0.8, edgecolor="white", linewidth=0.8, label="arXiv")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    figstyle.panel_title(ax, wrap(NAME[c], 28))
    ax.set_xticks([2010, 2014, 2018, 2022, 2026])
axs.flat[0].legend(loc="upper left", fontsize=7)
fig.tight_layout()
save(fig, "07_growth_by_area", "Growth per area",
     "Each k = 9 area, items per year, split arXiv vs everything else. The y-axes are scaled independently.")

# ---------------------------------------------------------------- 8. share of each area over time
fig, ax = plt.subplots(figsize=(9.5, 4.8))
yrs = np.arange(2010, 2027)
tot = np.array([(year == y).sum() for y in yrs]).astype(float)
share = np.array([[((year == y) & (k9 == c)).sum() / max(t, 1) for y, t in zip(yrs, tot)] for c in ORD9])
ax.stackplot(yrs, share, colors=[COL[c] for c in ORD9], edgecolor="white", linewidth=0.8)
for i, c in enumerate(ORD9):
    mid = share[:i].sum(0)[-1] + share[i][-1] / 2
    ax.text(2026.3, mid, f"{NAME[c]}  {share[i][-1]:.0%}", va="center", fontsize=7.5, color=INK)
ax.set_xlim(2010, 2026)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.set_ylabel("share of items that year")
ax.set_title("Which areas the field's output goes to, by year")
save(fig, "08_share_by_area", "Area share over time",
     "Share of each year's counted items in each k = 9 area, stacked in area order (1 at the bottom); 2026 shares at "
     "the right. Years before 2010 have too few items to show. 2026 runs to the 30 November cutoff.")

# ---------------------------------------------------------------- 9. source mix per area
fig, ax = plt.subplots(figsize=(9, 4.8))
yy = np.arange(9)
left = np.zeros(9)
for i, g in enumerate(SRC_ORDER):
    v = np.array([((k9_v == c) & (src_v == g)).sum() / ((k9_v == c) & (src_v != "dup")).sum() for c in ORD9])
    ax.barh(yy, v, left=left, color=PAL[i], height=0.7, edgecolor="white", linewidth=1.5, label=g)
    for j, (l0, w) in enumerate(zip(left, v)):
        if w > 0.08:
            ax.text(l0 + w / 2, j, f"{w:.0%}", ha="center", va="center", fontsize=7,
                    color=figstyle.text_on(PAL[i]))
    left += v
ax.set_yticks(yy, [NAME[c] for c in ORD9])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
ax.set_title("Where each area is published", pad=24)
save(fig, "09_source_mix_by_area", "Source mix per area",
     "Share of each k = 9 area's items by source. Theory and strategy live on the forums; attacks, RLHF and agent "
     "safety live on arXiv. " + COPY_NOTE)

# ---------------------------------------------------------------- 10. top authors per area
fig, axs = plt.subplots(3, 3, figsize=(12, 10))
for ax, c in zip(axs.flat, ORD9):
    cnt = collections.Counter(a for r, l, ok in zip(R, k9, CNT) if l == c and ok for a in names(r["authors"]))
    top = cnt.most_common(8)[::-1]
    ax.barh(range(len(top)), [n for _, n in top], color=COL[c], height=0.65)
    ax.set_yticks(range(len(top)), [a[:24] for a, _ in top], fontsize=7.5)
    ax.set_title(wrap(NAME[c], 40), fontsize=9)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    for i, (_, n) in enumerate(top):
        ax.text(n, i, f" {n}", va="center", fontsize=7, color=INK2)
fig.suptitle("Most prolific authors in each area (items)", x=0.01, ha="left", fontsize=11, weight="bold")
fig.tight_layout()
save(fig, "10_top_authors", "Top authors per area",
     "Authors with the most items in each k = 9 area (aliases and LW handles merged). The 2026 analogue of "
     "Kirchner's Table 2.")

# ---------------------------------------------------------------- 11. 2022 replication map
Rp = json.load(open("data/intermediate/embeddings/maps_replication2022_specter.json"))
mask = json.load(open("data/intermediate/corpus/replication_mask.json"))["mask"]
rsel = [u for u, m in zip(order, mask) if m]
RXY, RL = np.array(Rp["umap2d"]), np.array(Rp["k5"])
KN = {int(k): v for k, v in LAB.get("replication2022", {}).items()}
if KN:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for i, c in enumerate(sorted(KN, key=lambda c: KN[c]["kirchner_cluster"])):
        m = RL == c
        ax.scatter(*RXY[m].T, s=2.5, c=PAL[i], alpha=0.6, lw=0, rasterized=True)
        centroid_label(ax, RXY[m], f"{KN[c]['kirchner_cluster']}. {KN[c]['name']}\n({m.sum():,}; Kirchner {KN[c]['kirchner_n']})", 8)
    strip_axes(ax)
    ax.set_title(f"Replication: Kirchner's recipe on items up to 2022-03-21 ({len(rsel):,} items)")
    save(fig, "11_replication_2022", "2022 replication",
         "SPECTER, k = 5, UMAP n_neighbors 250, the 2022 replication dataset (cut at their date). All five of their clusters "
         "reappear; names assigned by matching top authors to their Table 2.")
    # 12. where the 2022 clusters went in 2026
    KR = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_replication"]["9"]
    Kv = [u for u in order if rows.get(u, {}).get("in_replication")]
    pos = {u: i for i, u in enumerate(Kv)}
    L9K = {int(k): v["label"] for k, v in LAB.get("9_replication", LAB["9"]).items()}
    new = np.array([KR[pos[u]] for u in rsel])
    rowsK = sorted(KN, key=lambda c: KN[c]["kirchner_cluster"])
    colsK = sorted(range(9), key=lambda c: -(new == c).sum())
    mat = np.array([[((RL == a) & (new == b)).sum() / max((RL == a).sum(), 1) for b in colsK] for a in rowsK])
    fig, ax = plt.subplots(figsize=(10, 4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#ffffff"] + SEQ)
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] >= 0.05:
                ax.text(j, i, f"{mat[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if mat[i, j] > 0.5 else INK)
    ax.set_yticks(range(len(rowsK)), [f"{KN[c]['kirchner_cluster']}. {KN[c]['name']}" for c in rowsK])
    ax.set_xticks(range(9), [wrap(L9K[c], 16) for c in colsK], fontsize=7.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Where Kirchner's 2022 clusters sit in the 2026 fine map (same pre-2022 items; row = 100%)")
    save(fig, "12_2022_to_2026", "2022 clusters → 2026 areas",
         "Rows: the five 2022 clusters (replication). Columns: the 2026 k = 9 areas fitted on the full replication-rule "
         "corpus. Cells: share of the 2022 cluster's items landing in each 2026 area.")

# ---------------------------------------------------------------- 13. HDBSCAN vs k-means
if LH:
    mat = np.array([[((H == h) & (k9 == c)).sum() / max((H == h).sum(), 1) for c in ORD9] for h in ordH])
    fig, ax = plt.subplots(figsize=(8, 0.28 * nH + 1.8))
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(nH), [f"{num[h]}. {LH[h][:40]}" for h in ordH], fontsize=7.5)
    ax.set_xticks(range(9), [wrap(NAME[c], 16) for c in ORD9], fontsize=7, rotation=0)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Each HDBSCAN area sits mostly inside one k-means area (row = 100%)", pad=40)
    save(fig, "13_hdbscan_vs_kmeans", "HDBSCAN areas vs k-means areas",
         "Share of each HDBSCAN topic's items in each k = 9 area. A single dark cell per row means the topics nest "
         "inside the k = 9 areas.")

# ---------------------------------------------------------------- 14. k-means sweep
sw = list(csv.DictReader(open("data/intermediate/embeddings/kmeans_sweep.csv")))
ks = [int(r["k"]) for r in sw]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
axs[0].plot(ks, [float(r["stability_ari_mean"]) for r in sw], color=PAL[0], lw=2, marker="o", ms=4, label="mean")
axs[0].plot(ks, [float(r["stability_ari_min"]) for r in sw], color=PAL[0], lw=1, ls="--", label="worst pair")
axs[0].set_title("Stability under 80% resampling (ARI)")
axs[0].legend()
axs[1].plot(ks, [float(r["silhouette"]) for r in sw], color=PAL[1], lw=2, marker="o", ms=4)
axs[1].set_title("Silhouette (cosine)")
for ax in axs:
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("k")
    ax.axvline(9, color=AXIS, lw=1, zorder=0)
save(fig, "14_kmeans_sweep", "Choosing k",
     "k-means sweep (k = 5–30; computed on the corpus before the v3 genre filter). The grey line marks the chosen "
     "k = 9, the most stable value in the sweep (mean ARI 0.83).")

# ---------------------------------------------------------------- 15. Jev v1 vs v3 on forum items
v1 = np.array([r["classifier_score_v1"] for r in rows.values() if r["source"] != "arxiv" and r.get("classifier_score_v1") and r["classifier_score_v1"] >= 0.4])
v3 = np.array([r["classifier_score"] for r in rows.values() if r["source"] != "arxiv" and r.get("classifier_score_v1") and r["classifier_score_v1"] >= 0.4])
if len(v1):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    hb = ax.hexbin(v1, v3, gridsize=40, bins="log", cmap=cmap, mincnt=1, linewidths=0.2, edgecolors="white")
    ax.axhline(0.65, color=PAL[7], lw=1)
    ax.axvline(0.65, color=PAL[7], lw=1)
    ax.text(0.41, 0.05, "dropped by v3", fontsize=8, color=INK2)
    ax.text(0.70, 0.05, "dropped by v3\n(mostly news, announcements)", fontsize=8, color=INK2)
    ax.set_xlabel("Jev score, prompt v1")
    ax.set_ylabel("Jev score, prompt v3 (+ genre rule)")
    ax.set_title("Forum & blog items: v1 vs v3 scores")
    fig.colorbar(hb, ax=ax, label="items (log)", shrink=0.8)
    save(fig, "15_jev_v1_vs_v3", "Genre filter (v1 → v3)",
         "Non-arXiv items rescored with the v3 prompt. Red lines: the 0.65 cutoff. Items bottom-right were dropped "
         "(blind Opus check: 73% of them were news or community posts).")

# ---------------------------------------------------------------- gallery
cards = "\n".join(f'<figure><h2>{html.escape(t)}</h2><img src="{f}" loading="lazy"><figcaption>{html.escape(c)}'
                  f'</figcaption></figure>' for f, t, c in FIGS)
pathlib.Path("figures/gallery.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Field overview 2026 — figures</title>
<style>body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:#f9f9f9;color:#191919;margin:0;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}} p.sub{{color:#666;margin:0 0 20px}} figure{{background:#fff;margin:0 0 24px;padding:16px;
border-radius:8px;box-shadow:0 0 0 1px rgba(11,11,11,.1)}} figure h2{{font-size:14px;margin:0 0 8px}} img{{width:100%;height:auto}}
figcaption{{color:#666;font-size:13px;margin-top:8px}} a{{color:#2370cd}}</style></head><body>
<h1>Field overview 2026 — figures</h1><p class="sub">Headline corpus ({CNT.sum():,} items counted; duplicates and post-cutoff items excluded), Jasper embeddings.
Interactive 3D map: <a href="explorer_3d_k9.html">explorer_3d_k9.html</a> · Kirchner 2022 figures on our data: <a href="kirchner_gallery.html">kirchner_gallery.html</a> · <a href="venues_gallery.html">Venues</a> · <a href="theory_gallery.html">Theoretical alignment</a> · <a href="stats_gallery.html">Statistics</a> · <a href="then_now_gallery.html">Then vs now</a> · <a href="community_gallery.html">Community</a></p>{cards}</body></html>""")
print("wrote gallery")
