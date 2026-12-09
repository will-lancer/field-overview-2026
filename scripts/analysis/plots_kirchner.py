#!/usr/bin/env python3
"""Kirchner et al. 2022's figures and tables, redrawn on the 2026 data (headline Jev-only corpus, Jasper, k-means
k = 9, the areas used throughout). The schematics (Fig 2a, 4a, 4c) are left out: they would look the same on any data.
Usage:
  uv run python scripts/analysis/plots_kirchner.py
Output: figures/kirchner_k9/*.png and .pdf, figures/kirchner_gallery.html (with Tables 1 and 2 as HTML)."""
import collections
import csv
import glob
import gzip
import html
import json
import pathlib
import re

import matplotlib
import numpy as np

from field_overview.data import need

need("data/intermediate/embeddings/embed_input.jsonl.gz", "data/intermediate/corpus/corpus.jsonl",
     "data/intermediate/embeddings/maps_main_jasper.json", "data/intermediate/corpus/excluded_from_counts.json",
     "data/intermediate/embeddings/kmeans_sweep.csv", "data/annotations/classifier_check/key.jsonl",
     "data/annotations/classifier_check/labels_opus/")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
from field_overview import figstyle  # noqa: E402

INK, INK2, AXIS, BGPT = figstyle.INK, figstyle.INK2, figstyle.HAIR, figstyle.FADE
figstyle.apply()
# source colours: same slots as figures/main (arXiv 1, AF 2, LW 3, blogs/podcasts/AN 4)
SRC = {"arxiv": ("arXiv", PAL[0]), "af": ("Alignment Forum", PAL[1]), "lw": ("LessWrong", PAL[2]),
       "blog": ("Blogs, podcasts & AN", PAL[3]), "80k": ("Blogs, podcasts & AN", PAL[3]),
       "an": ("Blogs, podcasts & AN", PAL[3])}
GROUPS = [("arXiv", PAL[0]), ("Alignment Forum", PAL[1]), ("LessWrong", PAL[2]), ("Blogs, podcasts & AN", PAL[3])]
FIGS = []


def letter(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=11, va="bottom")


def strip(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name, title, caption):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", dpi=300)  # vector (scatter layers rasterised) for the paper
    plt.close(fig)
    FIGS.append((f"kirchner_k{K}/{name}.png", title, caption))
    print("wrote", name)


def area_key(fig, y=-0.02, x=0.5, ncol=3, loc="upper center", fs=8):
    """Colour-coded key of the nine areas, below the panels."""
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in ORD]
    return fig.legend(h, [f"{NUM[c]}  {LK[c]}" for c in ORD], loc=loc, bbox_to_anchor=(x, y), ncol=ncol,
                      fontsize=fs, handlelength=1.1, handleheight=1.1, columnspacing=1.6, handletextpad=0.5)


def gini(x):
    """Half the relative mean absolute difference (Kirchner's definition)."""
    x = np.asarray(x, float)
    n, mu = len(x), x.mean()
    return np.abs(x[:, None] - x[None, :]).sum() / (2 * n * n * mu)


# ------------------------------------------------------------------ data
order = [json.loads(l)["uid"] for l in gzip.open("data/intermediate/embeddings/embed_input.jsonl.gz", "rt")]
rows, sweep_ax, af_v1 = {}, [], []
for l in open("data/intermediate/corpus/corpus.jsonl"):
    r = json.loads(l)
    if r["source"] == "arxiv" and r["classifier_score"] is not None and not r["curated"]:
        sweep_ax.append(r["classifier_score"])
    if r["source"] == "af" and r.get("classifier_score_v1") is not None:
        af_v1.append(r["classifier_score_v1"])
    if r["in_main"] or r["in_replication"] or (r["source"] == "arxiv" and r["curated"]):
        r.pop("text", None)
        rows[r["uid"]] = r
J = [u for u in order if rows.get(u, {}).get("in_main")]
R = [rows[u] for u in J]
M = json.load(open("data/intermediate/embeddings/maps_main_jasper.json"))
XY = np.array(M["umap2d"])
K = 9  # the k-means areas used throughout (src/field_overview/areas.py)
from field_overview.areas import k9 as KK, ORD9 as ORD, NUM, L9 as LK, COL  # noqa: E402  same numbers and colours everywhere
assert len(KK) == len(J)
OUT = pathlib.Path(f"figures/kirchner_k{K}")
OUT.mkdir(parents=True, exist_ok=True)
year = np.array([r["year"] or 0 for r in R])
frac_year = np.array([int(r["date"][:4]) + (int(r["date"][5:7]) - 0.5) / 12 if r.get("date") else 0 for r in R])
src = np.array([SRC[r["source"]][0] for r in R])
from field_overview.authors import names  # shared cleaner: aliases, handles, org bylines and scrape junk
auth = [names(r["authors"]) for r in R]
FD = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"]  # forum write-ups of arXiv papers: on the map, not counted
CNT = np.array([u not in FD for u in J])
year = np.where(CNT, year, 0)
src = np.where(CNT, src, "dup")
auth = [a if c else [] for a, c in zip(auth, CNT)]
XY[~CNT] = np.nan  # excluded items (duplicates, post-cutoff) are not drawn on the map either
sweep_ax = np.array(sweep_ax)
af_v1 = np.array(af_v1)

# ------------------------------------------------------------------ Table 1 (HTML)
EXC = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))  # duplicates (exact handled upstream; fuzzy here) and post-cutoff items
t1 = collections.OrderedDict()
for r in rows.values():
    if not (r["in_main"] or r["in_replication"]):
        continue
    key = {"arxiv": "arXiv curated (level-0)" if r["curated"] else "arXiv updated (classifier sweep, cs.AI/LG/CL/CY)",
           "af": "Alignment Forum", "lw": "LessWrong (alignment posts)", "blog": f"Blogs: {r.get('org') or '?'}",
           "80k": "80,000 Hours podcast & articles", "an": "Alignment Newsletter summaries"}[r["source"]]
    t1.setdefault(key, [0, 0, 0])
    t1[key][0] += r["in_main"] and r["uid"] not in EXC["in_main"]
    t1[key][1] += r["in_replication"] and r["uid"] not in EXC["in_replication"]
    t1[key][2] += bool(r["in_replication"] and (r.get("date") or "9") <= "2022-03-21" and not r.get("short"))
K22 = {"Alignment Forum": "2,138", "LessWrong (alignment posts)": "28,252 (all LW, baseline)",
       "arXiv curated (level-0)": "707", "arXiv updated (classifier sweep, cs.AI/LG/CL/CY)": "4,621 (cs.AI, LR classifier)",
       "Alignment Newsletter summaries": "420"}
blog_rows = sorted([k for k in t1 if k.startswith("Blogs")], key=lambda k: -t1[k][1])
main_rows = [k for k in ["Alignment Forum", "LessWrong (alignment posts)", "arXiv curated (level-0)",
                         "arXiv updated (classifier sweep, cs.AI/LG/CL/CY)", "Alignment Newsletter summaries",
                         "80,000 Hours podcast & articles"] if k in t1]
table1 = ("<table><tr><th>source</th><th>2026 headline</th><th>2026, replication rule</th>"
          "<th>our replication (to 2022-03-21)</th><th>Kirchner 2022</th></tr>")
csv_rows = [["source", "2026_main_dataset", "2026_replication_rule", "replication_to_2022_03_21", "kirchner_2022"]]
for k in main_rows + blog_rows:
    table1 += (f"<tr><td>{html.escape(k)}</td><td>{t1[k][0]:,}</td><td>{t1[k][1]:,}</td><td>{t1[k][2]:,}</td>"
               f"<td>{K22.get(k, '')}</td></tr>")
    csv_rows.append([k, t1[k][0], t1[k][1], t1[k][2], K22.get(k, "")])
tot = [sum(v[i] for v in t1.values()) for i in range(3)]
table1 += (f"<tr class='tot'><td>Total</td><td>{tot[0]:,}</td><td>{tot[1]:,}</td><td>{tot[2]:,}</td><td></td></tr></table>")
csv_rows.append(["Total", *tot, ""])
N_UNDATED = sum(1 for r in rows.values() if r["in_main"] and r["uid"] not in EXC["in_main"] and not r.get("year"))
pathlib.Path("data/output/stats").mkdir(parents=True, exist_ok=True)
with open("data/output/stats/table1.csv", "w", newline="") as f:
    csv.writer(f).writerows(csv_rows)

# ------------------------------------------------------------------ Figure 1
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"wspace": 0.35})
bins = np.arange(2005, 2028)
ax = axs[0]
for g, c in GROUPS:
    v = year[src == g]
    h, _ = np.histogram(v, bins)
    ax.stairs(h, bins, fill=True, color=c, alpha=0.25)
    ax.stairs(h, bins, color=c, lw=1.6, label=g)
ax.set_xlabel("time (years)")
ax.set_ylabel("count")
ax.legend(loc="upper left")
letter(ax, "a")
ax = axs[1]
per = collections.Counter(a for al_ in auth for a in al_)
cnt = np.array(list(per.values()))
cap = 100
h, e = np.histogram(np.minimum(cnt, cap + 2), np.arange(0.5, cap + 4))
ax.stairs(h, e, fill=True, color=figstyle.BLUE)
ax.stairs(h, e, color=figstyle.DEEP, lw=1.2)
ax.set_yscale("log")
ax.set_xlabel("articles per researcher")
ax.set_ylabel("count")
ax.set_xticks([1, 50, cap + 1.5], ["1", "50", f">{cap}"])
top = [f"{a} ({n})" for a, n in per.most_common(8)]
ax.text(0.97, 0.97, "\n".join(top), transform=ax.transAxes, ha="right", va="top", fontsize=7,
        bbox=dict(boxstyle="square,pad=0.4", fc="white", ec=AXIS, lw=0.6))
figstyle.panel_title(ax, f"{len(per):,} researchers; {(cnt > cap).sum()} with > {cap} items")
letter(ax, "b")
ax = axs[2]
cap2 = 60
for g, c in [GROUPS[0], GROUPS[1], GROUPS[2]]:
    n = np.array([len(a) for a, s in zip(auth, src) if s == g and a])
    h, e = np.histogram(np.minimum(n, cap2 + 2), np.arange(0.5, cap2 + 4))
    ax.stairs(h, e, color=c, lw=1.4, label=f"{g} (median {np.median(n):.0f})")
ax.set_yscale("log")
ax.set_xlabel("researchers per article")
ax.set_ylabel("count")
ax.set_xticks([1, 30, cap2 + 1.5], ["1", "30", f">{cap2}"])
big = sorted(((len(a), r) for a, r in zip(auth, R)), key=lambda t: -t[0])[:3]
ax.text(0.97, 0.62, "\n".join(f"{(r['authors'] or ['?'])[0].split()[-1]} et al. {r['year']} ({n})" for n, r in big),
        transform=ax.transAxes, ha="right", va="top", fontsize=7,
        bbox=dict(boxstyle="square,pad=0.4", fc="white", ec=AXIS, lw=0.6))
ax.legend(loc="upper right")
letter(ax, "c")
save(fig, "fig1", "Figure 1 — articles over time, per researcher, researchers per article",
     "(a) Items per year by source. (b) Histogram of items per researcher (log y; aliases and LW handles merged); "
     "inset: the most prolific researchers. (c) Researchers per item by source (log y); inset: largest author lists.")

# ------------------------------------------------------------------ Figure 2 b–c (Kirchner's 2c, the map by date, is left
# out: the growth video shows it better)
sw = list(csv.DictReader(open("data/intermediate/embeddings/kmeans_sweep.csv")))
fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"wspace": 0.05})
ax = axs[0]
for g, c in GROUPS[::-1]:
    m = src == g
    ax.scatter(*XY[m].T, s=0.8, c=c, alpha=0.5, lw=0, rasterized=True)
for g, c in GROUPS:
    ax.scatter([], [], s=25, c=c, label=g)
ax.legend(loc="lower left", fontsize=7, markerscale=1)
strip(ax)
ax = axs[1]
for c in ORD[::-1]:
    ax.scatter(*XY[KK == c].T, s=0.8, c=COL[c], alpha=0.55, lw=0, rasterized=True)
pos = {c: np.nanmedian(XY[KK == c], 0) for c in ORD}
for c in ORD:
    ax.text(*pos[c], str(NUM[c]), ha="center", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", fc=(1, 1, 1, 0.8), ec="none"))
strip(ax)
area_key(fig, y=0.06)
save(fig, "fig2", "Figure 2 — the map by source and by cluster",
     "UMAP (n_neighbors 250) of Jasper embeddings. (b) Colour = source. (c) k-means k = 9, numbered as in the key. "
     "Kirchner's panel 2c (the map by date) is replaced by the growth video.")

# Paper Fig. 1 (fig2 above) keeps the original colours; every later figure uses the soft ones.
PAL = figstyle.PAL  # soft palette from here on (no orange); paper Figs 1-2 keep the originals
COL = figstyle.pastel_areas(COL)
SRC = {k: (n, figstyle.soft(c)) for k, (n, c) in SRC.items()}
GROUPS = [(n, figstyle.soft(c)) for n, c in GROUPS]

# ------------------------------------------------------------------ Table 2 (HTML)
t2 = "<table><tr>" + "".join(f"<th>cluster {NUM[c]}; N = {((KK == c) & CNT).sum():,}<br><i>({html.escape(LK[c])})</i></th>" for c in ORD) + "</tr>"
tops = {c: collections.Counter(a for a_, l in zip(auth, KK) if l == c for a in a_).most_common(8) for c in ORD}
for i in range(8):
    t2 += "<tr>" + "".join(f"<td>{html.escape(tops[c][i][0])} ({tops[c][i][1]})</td>" for c in ORD) + "</tr>"
t2 += "</table>"

# ------------------------------------------------------------------ Figure 3 a–e
fig = plt.figure(figsize=(17, 4.6))
gs = fig.add_gridspec(1, 5, width_ratios=[1.6, 1.1, 1.1, 1.0, 1.0], wspace=0.35)
ax = fig.add_subplot(gs[0])
for c in ORD[::-1]:
    ax.scatter(*XY[KK == c].T, s=0.6, c=COL[c], alpha=0.5, lw=0, rasterized=True)
pos = {c: np.nanmedian(XY[KK == c], 0) for c in ORD}
REP = (0.06, 0.05)
span = np.nanmax(XY, 0) - np.nanmin(XY, 0)
for _ in range(200):  # push overlapping labels apart
    for a in ORD:
        for b_ in ORD:
            if a < b_:
                d = pos[a] - pos[b_]
                if abs(d[0]) < REP[0] * span[0] and abs(d[1]) < REP[1] * span[1]:
                    step = np.array([0, 0.01 * span[1] * (1 if d[1] >= 0 else -1)])
                    pos[a] = pos[a] + step
                    pos[b_] = pos[b_] - step
for c in ORD:
    cx, cy = pos[c]
    ax.text(cx, cy, str(NUM[c]), ha="center", va="center", fontsize=9, linespacing=1.0,
            bbox=dict(boxstyle="round,pad=0.2", fc=(1, 1, 1, 0.8), ec="none"))
strip(ax)
letter(ax, "a")
yrs = np.arange(2012, 2027)
cnts = np.array([[((year == y) & (KK == c)).sum() for y in yrs] for c in ORD])
ax = fig.add_subplot(gs[1])
bottom = np.zeros(len(yrs))
for i, c in enumerate(ORD[::-1]):
    v = cnts[::-1][i]
    ax.stairs(bottom + v, np.append(yrs, 2027) - 0.5, baseline=bottom, fill=True, color=COL[c])
    bottom += v
ax.set_xlabel("time (years)")
ax.set_ylabel("count")
letter(ax, "b")
ax = fig.add_subplot(gs[2])
fr = cnts / np.maximum(cnts.sum(0), 1)
bottom = np.zeros(len(yrs))
for i, c in enumerate(ORD[::-1]):
    v = fr[::-1][i]
    ax.stairs(bottom + v, np.append(yrs, 2027) - 0.5, baseline=bottom, fill=True, color=COL[c])
    bottom += v
ax.set_ylim(0, 1)
ax.set_xlabel("time (years)")
ax.set_ylabel("fraction")
letter(ax, "c")
ax = fig.add_subplot(gs[3])
x = np.arange(K)
bottom = np.zeros(K)
from field_overview.venue_copies import exact_copies, NOTE as COPY_NOTE  # noqa: E402  venue view: copies on other venues count too
UIDX = {u: i for i, u in enumerate(J)}
_ec = [r for r in exact_copies() if r["dup_of"] in UIDX]
src_v = np.array([SRC[r["source"]][0] if FD.get(u) != "post_cutoff" else "dup" for r, u in zip(R, J)]
                 + [SRC[r["source"]][0] for r in _ec])
KK_v = np.concatenate([KK, np.array([KK[UIDX[r["dup_of"]]] for r in _ec], dtype=int)])
for g, col in GROUPS:
    v = np.array([((KK_v == c) & (src_v == g)).sum() / ((KK_v == c) & (src_v != "dup")).sum() for c in ORD])
    ax.bar(x, v, bottom=bottom, color=col, width=0.75, edgecolor="white", linewidth=0.8, label=g)
    bottom += v
ax.set_xticks(x, [str(NUM[c]) for c in ORD])
ax.set_xlabel("area")
ax.set_ylabel("fraction")
fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.62, -0.04), ncol=2,
           title="source")
letter(ax, "d")
ax = fig.add_subplot(gs[4])
rng = np.random.default_rng(0)
G, lo, hi = [], [], []
for c in ORD:
    per_c = np.array(list(collections.Counter(a for a_, l in zip(auth, KK) if l == c for a in a_).values()))
    G.append(gini(per_c))
    bs = [gini(rng.choice(per_c, len(per_c))) for _ in range(200)]
    lo.append(np.percentile(bs, 2.5))
    hi.append(np.percentile(bs, 97.5))
G = np.array(G)
ax.bar(x, G, color=[COL[c] for c in ORD], width=0.7)
ax.errorbar(x, G, yerr=[G - lo, np.array(hi) - G], fmt="none", ecolor=INK2, lw=0.8, capsize=2)
for i, g in enumerate(G):
    ax.text(i, hi[i] + 0.02, f"{g:.2f}", ha="center", fontsize=7, color=INK2)
ax.set_ylim(0, 1)
ax.set_xticks(x, [str(NUM[c]) for c in ORD])
ax.set_xlabel("area")
ax.set_ylabel("GINI coefficient")
letter(ax, "e")
area_key(fig, y=-0.04, x=0.11, loc="upper left")
save(fig, "fig3", "Figure 3 — what characterises each cluster",
     "(a) Clusters, numbered as in the key. (b) Items per year by cluster. (c) Fraction of each year's items by cluster. "
     "(d) Fraction of each cluster's items by source, counting copies on every venue (an arXiv paper and its blog "
     "or forum post count once each; Alignment Newsletter summaries do not). (e) Gini coefficient of items per researcher within each cluster "
     "(half the relative mean absolute difference), with 95% bootstrap intervals over researchers.")

# ------------------------------------------------------------------ Figure 4
key = {json.loads(l)["item"]: json.loads(l) for l in open("data/annotations/classifier_check/key.jsonl")}
opus = {}
for f in glob.glob("data/annotations/classifier_check/labels_opus/*.csv"):
    for r in csv.DictReader(open(f)):
        opus[r["item"]] = 1 if r["label"] == "in" else 0
nst = collections.Counter(k["stratum"] for k in key.values())
ids = [i for i, k in key.items() if k["source"] == "arxiv"]
w = np.array([key[i]["stratum_pop"] / nst[key[i]["stratum"]] for i in ids])
s = np.array([key[i]["classifier_score"] for i in ids])
y = np.array([opus[i] for i in ids])
level0 = np.array([r["classifier_score"] for r in rows.values() if r["source"] == "arxiv" and r["curated"] and r["classifier_score"] is not None])
figstyle.apply(base_size=12)  # Fig. 12 is printed at ~0.47x: larger text so it reads at print size
fig, (ax, bx, ex) = plt.subplots(1, 3, figsize=(12, 4.6), gridspec_kw={"wspace": 0.45})
b = np.linspace(0, 1, 26)
for vals, wt, lab, col in [(s[y == 1], w[y == 1], "arXiv sample, Opus: alignment research", figstyle.DEEP),
                           (s[y == 0], w[y == 0], "arXiv sample, Opus: not alignment research", figstyle.MID)]:
    h, _ = np.histogram(vals, b, weights=wt)
    ax.stairs(h / h.sum(), b, color=col, lw=1.5, label=lab)
    ax.stairs(h / h.sum(), b, color=col, fill=True, alpha=0.15)
h, _ = np.histogram(level0, b)
ax.stairs(h / h.sum(), b, color=PAL[0], lw=1.2, ls="--", label="arXiv curated\n(Kirchner, Stampy, Shallow Review)")
ax.set_xlabel("classifier score")
ax.set_ylabel("fraction")
ax.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.02), handlelength=1.0, handletextpad=0.5)
ax.set_ylim(0, 0.85)
letter(ax, "a")
ins = ax.inset_axes([0.3, 0.3, 0.3, 0.33])
th = np.linspace(1, 0, 201)
tpr = [(w * (y == 1) * (s >= t)).sum() / (w * (y == 1)).sum() for t in th]
fpr = [(w * (y == 0) * (s >= t)).sum() / (w * (y == 0)).sum() for t in th]
auc = np.trapezoid(tpr, fpr)
ins.plot(fpr, tpr, color=figstyle.DEEP, lw=1.2)
ins.plot([0, 1], [0, 1], color=figstyle.FADE, lw=0.8, ls=":")
ins.set_xlabel("false-positive rate", fontsize=8.5, labelpad=0)
ins.set_ylabel("true-positive rate", fontsize=8.5, labelpad=3)
ins.tick_params(labelsize=8)
ins.text(0.4, 0.15, f"AUC {auc:.3f}", fontsize=10)
b = np.linspace(0, 1, 51)
h, _ = np.histogram(sweep_ax, b)
bx.stairs(h / h.sum(), b, color=figstyle.FADE, fill=True, alpha=0.6)
bx.stairs(h / h.sum(), b, color=figstyle.MID, lw=1.2, label=f"arXiv sweep, cs.AI/LG/CL/CY\n({len(sweep_ax):,})")
h, _ = np.histogram(af_v1, b)
bx.stairs(h / h.sum(), b, color=PAL[1], fill=True, alpha=0.3)
bx.stairs(h / h.sum(), b, color=PAL[1], lw=1.2, label=f"Alignment Forum ({len(af_v1):,})")
bx.axvline(0.8, color=INK2, lw=0.9, ls="--")
bx.text(0.79, 0.55, "cutoff 0.8", ha="right", fontsize=10, transform=bx.get_xaxis_transform())
bx.set_ylim(0, None)
bx.set_xlabel("classifier score")
bx.set_ylabel("fraction")
bx.legend(loc="upper left", bbox_to_anchor=(0.09, 1.0), frameon=True, facecolor="white", edgecolor="none", framealpha=1)
letter(bx, "b")
bins = np.arange(2005, 2028)
src_raw = np.array([r["source"] for r in R])
added = np.array([r["added_by_classifier"] for r in R])
for lab, m, col in [("arXiv updated", (src_raw == "arxiv") & added, PAL[0]),
                    ("arXiv curated", (src_raw == "arxiv") & ~added, PAL[6]),
                    ("Alignment Forum", src_raw == "af", PAL[1])]:
    h, _ = np.histogram(year[m], bins)
    ex.stairs(h, bins, color=col, fill=True, alpha=0.25)
    ex.stairs(h, bins, color=col, lw=1.5, label=lab)
ex.set_xlabel("year")
ex.set_ylabel("publications per year")
ex.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
ex.legend(loc="upper left")
letter(ex, "c")
save(fig, "fig4", "Figure 4 — the classifier",
     f"(a) Classifier scores for the arXiv validation sample, split by blind Opus labels (weighted to the population), "
     f"and for the curated arXiv papers; inset: ROC against the Opus labels (AUC {auc:.3f}; Kirchner's logistic "
     f"regression: 0.75). (b) Classifier scores for the whole arXiv sweep and for Alignment Forum posts; dashed line: "
     f"the 0.8 cutoff. (c) Items per year: Alignment Forum, curated arXiv, and updated arXiv (papers the classifier "
     f"added).")

fig, (ax0, ax) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.04})
for c in ORD[::-1]:
    m = (KK == c) & ~added
    ax0.scatter(*XY[m].T, s=0.6, c=COL[c], alpha=0.7, lw=0, rasterized=True)
ax0.set_aspect("equal")
strip(ax0)
figstyle.panel_title(ax0, f"curated only ({(~added & CNT).sum():,} publications)")
ax.scatter(*XY[added].T, s=0.6, c=BGPT, lw=0, rasterized=True)
for c in ORD[::-1]:
    m = (KK == c) & ~added
    ax.scatter(*XY[m].T, s=1.0, c=COL[c], alpha=0.7, lw=0, rasterized=True)
ax.set_aspect("equal")
strip(ax)
figstyle.panel_title(ax, f"curated + updated arXiv in gray ({CNT.sum():,} publications)")
for a_, s_ in ((ax0, "d"), (ax, "e")):  # same height for both: the maps have different aspect boxes
    fig.text(a_.get_position().x0, 0.93, s_, fontsize=11, va="bottom")
area_key(fig, y=0.1, fs=11)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=BGPT)], [f"arXiv updated ({(added & CNT).sum():,})"], loc="upper center",
           bbox_to_anchor=(0.5, -0.07), handlelength=1.1, handleheight=1.1)
save(fig, "fig4_map", "Figure 4d, e — the map with and without the updated arXiv papers",
     "Same UMAP as Figure 2. Left: curated items only, coloured by area. Right: all items, with the updated arXiv papers "
     "(added by the classifier) in grey under the curated ones. Most additions land in the arXiv-heavy areas: jailbreaks & "
     "adversarial attacks (top left), preference learning & RLHF (bottom) and LLM behavior & evals (centre). Kirchner's "
     "Figure 4 has the same comparison.")
figstyle.apply()

# ------------------------------------------------------------------ Supplementary Figure 1: word clouds
from wordcloud import WordCloud  # noqa: E402

titles = collections.defaultdict(list)
for r, l in zip(R, KK):
    titles[l].append(r["title"] or "")
rm = {"will", "post", "problem", "example", "one", "sep", "ai", "agent", "human", "model", "models", "using",
      "via", "towards", "toward", "large", "language", "llm", "llms", "new", "based", "approach"}
fig, axs = plt.subplots(3, 3, figsize=(12, 10.5))
for ax, c in zip(np.ravel(axs), ORD):
    text = " ".join(titles[c]).lower()
    wc = WordCloud(width=600, height=520, background_color="white", stopwords=set(WordCloud().stopwords) | rm,
                   color_func=lambda *a, col=COL[c], **k: col, max_words=80, collocations=False,
                   font_path=str(figstyle.FONTS / "Baskerville.ttf"), prefer_horizontal=0.95, random_state=0).generate(text)
    ax.imshow(wc, interpolation="bilinear")
    strip(ax)
    figstyle.panel_title(ax, f"clu. {NUM[c]}: {LK[c]}")
save(fig, "supfig1", "Supplementary Figure 1 — word clouds",
     "Most frequent title words per cluster. As in Kirchner, words common to all clusters are removed (will, post, "
     "problem, example, one, AI, agent, human, model(s)), plus generic paper words (large, language, LLM(s), using…).")

# ------------------------------------------------------------------ gallery
cards = "\n".join(f'<figure><h2>{html.escape(t)}</h2><img src="{f}" loading="lazy"><figcaption>{html.escape(c)}'
                  f'</figcaption></figure>' for f, t, c in FIGS)
pathlib.Path("figures/kirchner_gallery.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Kirchner 2022 figures on 2026 data</title>
<style>body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:#f9f9f9;color:#191919;margin:0;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}} p.sub{{color:#666;margin:0 0 20px}} figure,section{{background:#fff;margin:0 0 24px;padding:16px;
border-radius:8px;box-shadow:0 0 0 1px rgba(11,11,11,.1)}} h2{{font-size:14px;margin:0 0 8px}} img{{width:100%;height:auto}}
figcaption,.cap{{color:#666;font-size:13px;margin-top:8px}} table{{border-collapse:collapse;font-size:13px;width:100%}}
th,td{{text-align:left;padding:4px 10px;border-bottom:1px solid #e7e7e7;font-variant-numeric:tabular-nums;vertical-align:top}}
th{{border-bottom:1px solid #c2c2c2}} tr.tot td{{font-weight:600;border-top:1px solid #c2c2c2}}</style></head><body>
<h1>Kirchner et al. 2022, every data figure redrawn on 2026 data</h1>
<p class="sub">Headline corpus ({CNT.sum():,} items counted; duplicates and post-cutoff items excluded), Jasper embeddings, UMAP n_neighbors 250, k-means k = 9.
Area numbers and colours are the same in every figure, the 3D explorer and the video (related areas share a hue).
Schematics (Fig 2a, 4a, 4c) are omitted.</p>
<section><h2>Table 1 — sources and item counts</h2>{table1}<p class="cap">Blog rows are per organisation. The 2022
LessWrong row was a baseline (all posts), not alignment research. Counts exclude fuzzy duplicates and items after
2026-11-30. {N_UNDATED} headline items (blog posts and newsletter summaries) have no date: they are counted here and in
all shares, but in no year.</p></section>
{cards.split('</figure>', 1)[0]}</figure>
{cards.split('</figure>', 1)[1].split('</figure>', 1)[0]}</figure>
<section><h2>Table 2 — researchers with the most items per cluster</h2>{t2}<p class="cap">Aliases and LessWrong handles
merged. Kirchner's 2022 Table 2 for comparison: agent alignment (Levine, Abbeel, Dragan, Russell, Armstrong); alignment
foundations (Armstrong, Garrabrant, Demski, Wentworth, “Diffractor”); tool alignment (Steinhardt, Hendrycks, Hubinger,
Christiano, Kohli); AI governance (Kokotajlo, Dafoe, Worley, Clark, Armstrong); value alignment (Armstrong, Byrnes,
Christiano, Ngo, Shah).</p></section>
{''.join(c + '</figure>' for c in cards.split('</figure>')[2:-1])}
<p class="sub"><a href="gallery.html">← main figure gallery</a></p></body></html>""")
print("wrote kirchner_gallery")
