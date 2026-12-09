#!/usr/bin/env python3
"""Highlight figures for the findings the paper leads with, on the main dataset
(in_main minus excluded_from_counts: 23,742 counted items). Areas: k-means k = 9, numbered and coloured as in the 3D explorer
and the Kirchner gallery. Authors: src/field_overview/authors.py.
  h1 leaders then and now       h2 largest area each year       h3 year-over-year growth and arXiv share
  h4 growth 2022 -> 2026         h5 topics that appeared / faded  h6 two author communities
  h7 forum shift (AF vs LW)      h8 continuity of authorship by venue
Usage: uv run python scripts/analysis/plots_findings.py
Output: figures/findings/*.png, data/output/stats/findings_figs.json (the numbers drawn)."""
import collections
import json
import pathlib

import matplotlib
import numpy as np

from field_overview.data import need

need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/corpus/excluded_from_counts.json",
     "data/intermediate/embeddings/kmeans_labels_jasper.json", "data/annotations/area_names.json",
     "data/intermediate/embeddings/maps_main_jasper.json", "data/output/stats/then_now.json")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from field_overview.authors import names  # noqa: E402

OUT = pathlib.Path("figures/findings")
OUT.mkdir(parents=True, exist_ok=True)
from field_overview import figstyle  # noqa: E402
from field_overview.figstyle import INK, INK2, GRID, HAIR as AXIS  # noqa: E402
figstyle.apply()
PAL = figstyle.PAL  # soft palette (no orange); Figs 1-2 keep the originals
plt.rcParams.update({"figure.dpi": 100})
FIGS, ST = [], {}


def save(fig, name, title, caption):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", dpi=300)  # vector (scatter layers rasterised) for the paper
    plt.close(fig)
    FIGS.append((f"findings/{name}.png", title, caption))
    print("wrote", name)


def shade(hexcol, f):
    rgb = np.array(matplotlib.colors.to_rgb(hexcol))
    rgb = rgb + (1 - rgb) * f if f > 0 else rgb * (1 + f)
    return matplotlib.colors.to_hex(rgb)


# ---------------------------------------------------------------- data
S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
EXC_WHY = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"]
EXC = set(EXC_WHY)
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
LAB = json.load(open("data/annotations/area_names.json"))
HDB = json.load(open("data/intermediate/embeddings/maps_main_jasper.json"))[LAB["hdbscan_key"]]
J = [r for r in S if r.get("in_main")]
assert len(J) == len(KM["9"]) == len(HDB)
k5, k9 = np.array(KM["5"]), np.array(KM["9"])
ORD5 = sorted(range(5), key=lambda c: -(k5 == c).sum())
parent = {c: collections.Counter(k5[k9 == c]).most_common(1)[0][0] for c in range(9)}
ORD9 = sorted(range(9), key=lambda c: (ORD5.index(parent[c]), -(k9 == c).sum()))
NUM = {c: i + 1 for i, c in enumerate(ORD9)}
L9 = {int(k): v["label"] for k, v in LAB["9"].items()}
SHORT = {c: L9[c].replace(" & ", " & ").replace("Alignment problem & research agendas", "Alignment problem & agendas")
         for c in range(9)}
FAM = {c: PAL[i] for i, c in enumerate(ORD5)}
SH = {1: [0.0], 2: [-0.25, 0.35], 3: [-0.3, 0.0, 0.4], 4: [-0.35, -0.1, 0.2, 0.45]}
COL = {}
for p in ORD5:
    kids = [c for c in ORD9 if parent[c] == p]
    for c, f in zip(kids, SH[len(kids)]):
        COL[c] = shade(FAM[p], f)
from field_overview.areas import COL  # noqa: E402  one distinct hue per area, shared by every figure and the video
COL = figstyle.pastel_areas(COL)
CNT = np.array([r["uid"] not in EXC for r in J])
H = [(r, int(a), int(t)) for r, a, t, c in zip(J, k9, HDB, CNT) if c]
year = lambda r: r.get("year") or 0
VEN = {"arxiv": "arXiv", "af": "Alignment Forum", "lw": "LessWrong", "blog": "Blogs & podcasts",
       "80k": "Blogs & podcasts", "an": "Alignment Newsletter"}
LAST = "2026 runs to the 30 November cutoff (11 months)."
AUTH = [(r, a, names(r["authors"])) for r, a, _ in H]
# venue view: copies of a piece of work on other venues (src/field_overview/venue_copies.py); used by h6 and h7 only
from field_overview.venue_copies import exact_copies, NOT_A_COPY, NOTE as COPY_NOTE  # noqa: E402
COPIES = [r for r, c in zip(J, CNT) if not c and EXC_WHY.get(r["uid"]) not in NOT_A_COPY] + exact_copies()
VAUTH = AUTH + [(r, None, names(r["authors"])) for r in COPIES]

# ---------------------------------------------------------------- h1 leaders then and now
def top(rows, n):
    c, area = collections.Counter(), collections.defaultdict(collections.Counter)
    for r, a, au in rows:
        for x in au:
            c[x] += 1
            area[x][a] += 1
    return [(x, k, area[x].most_common(1)[0][0]) for x, k in c.most_common(n)]


panels = [("All time", top(AUTH, 15)), ("Up to 2022", top([t for t in AUTH if 0 < year(t[0]) <= 2022], 15)),
          ("2025–26", top([t for t in AUTH if year(t[0]) >= 2025], 15))]
ST["h1_leaders"] = {t: [[x, k, f"{NUM[a]}. {L9[a]}"] for x, k, a in rows] for t, rows in panels}
fig, axs = plt.subplots(1, 3, figsize=(13, 5.2), gridspec_kw={"wspace": 0.75})
for ax, (t, rows) in zip(axs, panels):
    y = np.arange(len(rows))
    ax.barh(y, [k for _, k, _ in rows], color=[COL[a] for _, _, a in rows], height=0.7, edgecolor="white", lw=0.5)
    ax.set_yticks(y, [x for x, _, _ in rows])
    ax.invert_yaxis()
    for i, (_, k, _) in enumerate(rows):
        ax.text(k, i, f" {k}", va="center", fontsize=7.5, color=INK2)
    figstyle.panel_title(ax, t)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("items")
used = sorted({a for _, rows in panels for _, _, a in rows}, key=ORD9.index)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=COL[a]) for a in used], [f"{NUM[a]}. {L9[a]}" for a in used],
           loc="lower center", ncol=min(len(used), 4), bbox_to_anchor=(0.5, -0.2), title="bar colour = author's main area",
           title_fontsize=8)
save(fig, "h1_leaders", "The most prolific researchers, all time and now",
     "Items per researcher in the headline corpus (all authors of each item; aliases and forum handles merged, org "
     "bylines dropped). Bar colour is the area where the researcher has most items. The all-time list is a legacy of "
     "the forum era: Stuart Armstrong has most of his items before 2023. In 2025–26 the leaders are a mix of "
     "interpretability and control researchers (Nanda, Greenblatt, Roger) and academic ML-security groups.")

# ---------------------------------------------------------------- h2 largest area each year (rank and share)
yrs = list(range(2016, 2027))
cy = np.array([[sum(1 for r, a, _ in H if a == c and year(r) == y) for y in yrs] for c in ORD9])
share = cy / cy.sum(0)
rank = (-share).argsort(0).argsort(0) + 1
ST["h2_share_by_year"] = {f"{NUM[c]}. {L9[c]}": dict(zip(yrs, np.round(share[i], 3).tolist())) for i, c in
                          enumerate(ORD9)}
ST["h2_largest_by_year"] = {y: f"{NUM[ORD9[share[:, j].argmax()]]}. {L9[ORD9[share[:, j].argmax()]]}"
                            for j, y in enumerate(yrs)}
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("seq", figstyle.SEQ)
fig, ax = plt.subplots(figsize=(10.5, 4.6))
ax.imshow(share, cmap=SEQ, vmin=0, vmax=0.6, aspect="auto")
for i in range(9):
    for j in range(len(yrs)):
        v, r = share[i, j], rank[i, j]
        ax.text(j, i - 0.13, f"#{r}", ha="center", va="center", fontsize=8.5, weight="normal",
                color="white" if v > 0.3 else INK)
        ax.text(j, i + 0.22, f"{v:.0%}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.3 else INK2)
        if r == 1:
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=INK, lw=1.4))
ax.set_xticks(range(len(yrs)), [str(y) for y in yrs])
ax.set_yticks(range(9), [""] * 9)
for i, c in enumerate(ORD9):
    ax.text(-0.72, i, f"{NUM[c]}. {SHORT[c]}", ha="right", va="center", fontsize=8.5)
    ax.add_patch(plt.Rectangle((-0.66, i - 0.3), 0.1, 0.6, color=COL[c], clip_on=False))
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(len(yrs) + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(10) - 0.5, minor=True)
ax.grid(which="minor", color="white", lw=2)
ax.tick_params(which="minor", length=0)
save(fig, "h2_largest_area", "Which area is largest, year by year",
     "Each cell: the area's rank (#) and share (%) of that year's counted headline items; shade = share; box = the "
     "largest area that year. Agent foundations is the largest area every year to 2021, as in Kirchner's 2022 map; "
     "agendas lead in 2022 and risk arguments in 2023; from 2024 jailbreaks & adversarial attacks lead, and in 2026 "
     "jailbreaks, agent safety & control and LLM behavior & evals are within two points of each other. " + LAST)

# ---------------------------------------------------------------- h3 year-over-year growth and arXiv share
grp = lambda r: "arXiv" if r["source"] == "arxiv" else "Forums, blogs & podcasts"
per = {y: collections.Counter(grp(r) for r, _, _ in H if year(r) == y) for y in range(2015, 2027)}
G = ["arXiv", "Forums, blogs & podcasts"]
yrs3 = list(range(2017, 2027))
yoy = {g: [per[y][g] / per[y - 1][g] for y in yrs3] for g in G}
tot = [sum(per[y].values()) / sum(per[y - 1].values()) for y in yrs3]
ash = [per[y]["arXiv"] / sum(per[y].values()) for y in range(2016, 2027)]
ST["h3"] = {"per_year": {y: dict(per[y]) for y in range(2016, 2027)},
            "yoy": {g: dict(zip(yrs3, np.round(v, 2).tolist())) for g, v in yoy.items()},
            "yoy_total": dict(zip(yrs3, np.round(tot, 2).tolist())),
            "arxiv_share": dict(zip(range(2016, 2027), np.round(ash, 3).tolist()))}
fig, (ax, cx) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.25})
w = 0.38
for j, g in enumerate(G):
    ax.bar(np.arange(2016, 2027) + (j - 0.5) * w, [per[y][g] for y in range(2016, 2027)], width=w, color=PAL[j],
           label=g, edgecolor="white", lw=0.5)
for y in range(2017, 2027):
    t = sum(per[y].values()) / sum(per[y - 1].values())
    top_ = max(per[y].values())
    ax.text(y, top_ + 120, f"×{t:.1f}", ha="center", fontsize=7, color=INK)
ax.legend(loc="upper left")
figstyle.panel_title(ax, "Publications per year")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
cx.plot(range(2016, 2027), ash, color=PAL[0], lw=2, marker="o", ms=4)
for y, v in zip(range(2016, 2027), ash):
    if y % 2 == 0 or y == 2025:
        cx.text(y, v + 0.03, f"{v:.0%}", ha="center", fontsize=7.5)
cx.set_ylim(0, 1)
cx.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
figstyle.panel_title(cx, "arXiv share of the year's publications")
cx.yaxis.grid(True)
cx.set_axisbelow(True)
for a in (ax, cx):
    a.set_xticks(range(2016, 2027), [str(y) if y % 2 == 0 else "" for y in range(2016, 2027)])
save(fig, "h3_growth_yoy", "Year-over-year growth, and the move to arXiv",
     "Counted headline items. Left: items per year, arXiv vs forums, blogs and podcasts (AF, LessWrong, lab and org "
     "blogs, 80,000 Hours, Alignment Newsletter); ×-labels: the whole field's growth on the previous year. The field roughly doubled from 2021 to 2022 and again from 2025 to 2026 (with only 11 months "
     f"of 2026). arXiv went from {ash[6]:.0%} of items in 2022 to {ash[10]:.0%} in 2026. Right: arXiv's share of each year's items. " + LAST
     + f" Undated items ({sum(not year(r) for r, _, _ in H)}) are not shown.")

# ---------------------------------------------------------------- h4 growth multiples 2022 -> 2026 (main-dataset base)
TN = json.load(open("data/output/stats/then_now.json"))
gm = TN["growth_multiple_headline_base"]
rows = sorted(gm.items(), key=lambda kv: -kv[1][2])
cbyname = {f"{NUM[c]}. {L9[c]}": c for c in range(9)}
fig, ax = plt.subplots(figsize=(8.5, 4.4))
y = np.arange(len(rows))
ax.barh(y, [v[2] for _, v in rows], color=[COL[cbyname[k]] for k, _ in rows], height=0.68)
for i, (k, (t, n, m)) in enumerate(rows):
    ax.text(m * 1.08, i, f"×{m:.0f}" if m >= 10 else f"×{m:.1f}", va="center", fontsize=8.5, weight="normal")
    ax.text(m * 1.08 * (1.55 if m >= 10 else 1.75), i, f"{t:,} to {n:,}", va="center", fontsize=7.5, color=INK2)
ax.set_xscale("log")
ax.set_xlim(1, 500)
ax.set_xticks([1, 3, 10, 30, 100], ["×1", "×3", "×10", "×30", "×100"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks(y, [k for k, _ in rows])
ax.invert_yaxis()
ax.xaxis.grid(True)
ax.set_axisbelow(True)
save(fig, "h4_growth_multiple", "How much each area grew since Kirchner's snapshot",
     "Counted headline items in each k = 9 area at the end of the corpus (30 Nov 2026) divided by the items dated to "
     "21 March 2022, the end of Kirchner's data (log scale; labels: items then → now). Jailbreaks and LLM evals barely "
     "existed in 2022; agent foundations, the largest area then, grew least. With the broader 2022 "
     "replication set as the base, the multiples are smaller (then_now.json growth_multiple) but the order is similar.")

# ---------------------------------------------------------------- h4b growth multiples 2025 -> 2026
n25 = {c: sum(1 for r, a_, _ in H if a_ == c and year(r) == 2025) for c in ORD9}
n26 = {c: sum(1 for r, a_, _ in H if a_ == c and year(r) == 2026) for c in ORD9}
rows = sorted(ORD9, key=lambda c: -n26[c] / n25[c])
ST["h4b_2025_2026"] = {f"{NUM[c]}. {L9[c]}": [n25[c], n26[c], round(n26[c] / n25[c], 2)] for c in rows}
t25, t26 = sum(n25.values()), sum(n26.values())
ST["h4b_2025_2026"]["All"] = [t25, t26, round(t26 / t25, 2)]
fig, ax = plt.subplots(figsize=(8.5, 4.7))
m = [n26[c] / n25[c] for c in rows] + [t26 / t25]
lab = [f"{NUM[c]}. {L9[c]}" for c in rows] + ["Whole field"]
cols = [COL[c] for c in rows] + [figstyle.DEEP]
n_ = [(n25[c], n26[c]) for c in rows] + [(t25, t26)]
y = np.arange(len(rows)) + 0.0
y = np.append(y, len(rows) + 0.4)
ax.barh(y, m, color=cols, height=0.68)
for i in range(len(m)):
    ax.text(m[i] + 0.05, y[i], f"×{m[i]:.1f}", va="center", fontsize=8.5)
    ax.text(m[i] + 0.42, y[i], f"{n_[i][0]:,} to {n_[i][1]:,}", va="center", fontsize=7.5, color=INK2)
ax.axvline(1, color=AXIS, lw=0.8)
ax.set_xlim(0, max(m) + 1.2)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"×{v:g}"))
ax.set_yticks(y, lab)
ax.invert_yaxis()
ax.xaxis.grid(True)
ax.set_axisbelow(True)
save(fig, "h4b_growth_2025_2026", "How much each area grew from 2025 to 2026",
     f"Counted headline items dated 2026 divided by items dated 2025, per k = 9 area (labels: 2025 → 2026); bottom bar: "
     f"the whole field (×{t26 / t25:.1f}). 2026 runs to the 30 November cutoff, so a full year would be about 9% higher.")

# ---------------------------------------------------------------- h5 topics that appeared or faded (HDBSCAN)
TL = {int(k): (v["label"] if isinstance(v, dict) else v) for k, v in LAB["hdbscan"].items()}
o22 = {t: sum(1 for r, _, h in H if h == t and year(r) == 2022) for t in TL}
n26 = {t: sum(1 for r, _, h in H if h == t and year(r) == 2026) for t in TL}
ST["h5_topic_2022_only_vs_2026"] = {TL[t]: [o22[t], n26[t]] for t in TL}
order = sorted(TL, key=lambda t: (n26[t] + 1) / (o22[t] + 1))
fig, ax = plt.subplots(figsize=(9, 6.2))
for i, t in enumerate(order):
    a, b = o22[t], n26[t]
    up = b >= a
    col = figstyle.DEEP if up else figstyle.INK2
    ax.plot([a + 1, b + 1], [i, i], color=col, lw=1.6, alpha=0.6, zorder=1)
    ax.scatter([a + 1], [i], s=28, color="white", edgecolor=INK2, lw=1, zorder=3)
    ax.scatter([b + 1], [i], s=34, color=col, edgecolor="white", lw=1, zorder=4)
    ax.text(max(a, b) + 1, i, f"   {a} to {b:,}", va="center", fontsize=7.5, color=INK2)
ax.set_xscale("log")
ax.set_xticks([1, 3, 11, 31, 101, 301, 1001, 3001], ["0", "2", "10", "30", "100", "300", "1,000", "3,000"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlim(0.8, 4000)
ax.set_yticks(range(len(order)), [TL[t] for t in order])
ax.xaxis.grid(True)
ax.set_axisbelow(True)
ax.set_xlabel("items in the year (open circle = 2022, filled = 2026)")
save(fig, "h5_topics_new_and_fading", "Topics that appeared, and topics that faded",
     "HDBSCAN topics (min cluster size 150, on the 10-D UMAP of the headline corpus; about half of all items are "
     "noise and not shown). Open circle: counted items dated 2022; filled: 2026 (to 30 Nov). Sorted by the ratio. "
     "Agent runtime security, prompt injection, safety fine-tuning & refusal, emergent misalignment, CoT monitorability, "
     "evaluation awareness and reward hacking had essentially no items in 2022; Goodhart/impact/power-seeking is the "
     "one topic that shrank. The forum core (risk, strategy, agent foundations) is a single large topic.")

# ---------------------------------------------------------------- h6 two communities (forum vs arXiv authors)
def overlap(lo, hi):
    fa, aa = set(), set()
    for r, _, au in VAUTH:
        if lo <= year(r) <= hi:
            if r["source"] == "arxiv":
                aa.update(au)
            elif r["source"] in ("lw", "af"):
                fa.update(au)
    return len(fa - aa), len(fa & aa), len(aa - fa)


ov = {"Up to 2022": overlap(1, 2022), "2023–24": overlap(2023, 2024), "2025–26": overlap(2025, 2026)}
ST["h6_overlap"] = {k: {"forum_only": a, "both": b, "arxiv_only": c} for k, (a, b, c) in ov.items()}
figstyle.apply(base_size=12)  # printed at ~0.5x in the paper: larger text so it reads at print size
fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
ax = axs[0]
for i, (k, (a, b, c)) in enumerate(ov.items()):
    left = 0
    for v, col, lab in ((a, PAL[1], "LW/AF only"), (b, figstyle.FADE, "both"), (c, PAL[0], "arXiv only")):
        ax.barh(i, v, left=left, color=col, height=0.6, edgecolor="white", lw=1, label=lab if i == 0 else None)
        left += v
    ax.text(left, i, f"  LW/AF only {a:,} · both {b:,} · arXiv only {c:,}", va="center", fontsize=11, color=INK2)
ax.set_yticks(range(3), list(ov))
ax.invert_yaxis()
ax.set_xlim(0, 52000)
ax.set_xlabel("distinct authors in the era")
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.26))
ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
figstyle.panel_title(ax, "Authors by where they publish")
bx = axs[1]
x = np.arange(3)
fs = [b / (a + b) for a, b, c in ov.values()]
asx = [b / (b + c) for a, b, c in ov.values()]
bx.bar(x - 0.2, fs, width=0.38, color=PAL[1], label="of forum authors")
bx.bar(x + 0.2, asx, width=0.38, color=PAL[0], label="of arXiv authors")
for i in range(3):
    bx.text(i - 0.2, fs[i] + 0.005, f"{fs[i]:.0%}", ha="center", fontsize=11)
    bx.text(i + 0.2, asx[i] + 0.005, f"{asx[i]:.1%}", ha="center", fontsize=11)
bx.set_xticks(x, list(ov))
bx.set_yticks([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
bx.set_ylim(0, 0.33)
bx.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
bx.legend(loc="upper left")
figstyle.panel_title(bx, "Share who also publish on the other side")
save(fig, "h6_two_communities", "Two communities with little overlap",
     "Distinct authors (cleaned names) of counted headline items in each era, by whether they published on LessWrong/"
     "AF, on arXiv, or both in that era (blogs and podcasts left out). A forum write-up of an author's own arXiv paper "
     "counts as publishing on both. " + COPY_NOTE)
figstyle.apply()

# ---------------------------------------------------------------- h7 forum shift: AF vs LessWrong vs blogs
yrs7 = list(range(2016, 2027))
VROWS = [r for r, _, _ in H] + COPIES
# every Alignment Forum post is also on LessWrong, so it counts for both sites
ON = {"Alignment Forum": {"Alignment Forum"}, "LessWrong": {"LessWrong", "Alignment Forum"},
      "Blogs & podcasts": {"Blogs & podcasts"}}
vc = {v: [sum(1 for r in VROWS if VEN[r["source"]] in ON[v] and year(r) == y) for y in yrs7] for v in ON}
ST["h7_forums_per_year"] = {v: dict(zip(yrs7, c)) for v, c in vc.items()}
fig, ax = plt.subplots(figsize=(8, 4))
for j, (v, c) in enumerate(vc.items()):
    col = [PAL[1], PAL[2], figstyle.darken(PAL[3], 0.2)][j]  # AF, LessWrong, blogs: same slots as every source figure
    ax.plot(yrs7, c, color=col, lw=2, marker="o", ms=4, mec="white")
    ax.text(yrs7[-1] + 0.2, c[-1], f"{v} {c[-1]:,}", va="center", fontsize=8.5, color=INK)
    k22 = yrs7.index(2022)
    if v == "Alignment Forum":  # below-right of its point: above-left sits under the LessWrong line
        ax.text(2022.1, c[k22] - 40, f"{c[k22]:,}", ha="left", va="top", fontsize=7.5, color=INK2)
    else:
        ax.text(2021.85, c[k22] + 25, f"{c[k22]:,}", ha="right", fontsize=7.5, color=INK2)
ax.set_xlim(2015.6, 2028.2)
ax.set_xticks(yrs7, [str(y) if y % 2 == 0 else "" for y in yrs7])
ax.yaxis.grid(True)
ax.set_ylabel("counted publications")
save(fig, "h7_forum_shift", "The Alignment Forum faded; LessWrong carries the forum side",
     f"Headline items per year on the Alignment Forum (Alignment Forum posts are also on LessWrong and count for both), "
     f"LessWrong, and lab/org blogs and podcasts. AF research posts peaked in 2023 ({vc['Alignment Forum'][yrs7.index(2023)]:,}) "
     f"and in 2026 number {vc['Alignment Forum'][-1]:,}, while LessWrong alignment posts grew from "
     f"{vc['LessWrong'][yrs7.index(2022)]:,} in 2022 to {vc['LessWrong'][-1]:,}. " + COPY_NOTE + " " + LAST)

# ---------------------------------------------------------------- h8 continuity: items with a pre-2023 author
early = set(x for r, _, au in AUTH if 0 < year(r) <= 2022 for x in au)
cont = collections.defaultdict(lambda: [0, 0])
for r, _, au in AUTH:
    if year(r) >= 2025:
        v = VEN[r["source"]]
        cont[v][0] += any(x in early for x in au)
        cont[v][1] += 1
        cont["All"][0] += any(x in early for x in au)
        cont["All"][1] += 1
vo = [v for v in ("All", "Alignment Forum", "LessWrong", "Blogs & podcasts", "arXiv") if cont[v][1]]
ST["h8_items_with_early_author_2025_26"] = {v: [cont[v][0], cont[v][1], round(cont[v][0] / cont[v][1], 3)] for v in vo}
fig, ax = plt.subplots(figsize=(7.5, 2.8))
y = np.arange(len(vo))
vals = [cont[v][0] / cont[v][1] for v in vo]
ax.barh(y, vals, color=[figstyle.DEEP] + [PAL[1], PAL[3], PAL[2], PAL[0]][:len(vo) - 1], height=0.62)
for i, v in enumerate(vo):
    ax.text(vals[i] + 0.01, i, f"{vals[i]:.0%}  ({cont[v][0]:,} of {cont[v][1]:,})", va="center", fontsize=8)
ax.set_yticks(y, vo)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
save(fig, "h8_continuity", "How much of today's work comes from the 2022 community",
     "Share of counted 2025–26 headline items that have at least one author (cleaned names) who also has an item "
     "dated up to 2022. Most AF posts still come from the 2022 community; most arXiv papers do not.")

json.dump(ST, open("data/output/stats/findings_figs.json", "w"), indent=1, ensure_ascii=False)
json.dump(FIGS, open(OUT / "figs.json", "w"), indent=1, ensure_ascii=False)
