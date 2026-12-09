#!/usr/bin/env python3
"""Venue figures: publish rate per venue, and which research goes where.
Usage: uv run python scripts/analysis/plots_venues.py
Inputs: as scripts/analysis/plots.py. First run builds data/intermediate/corpus/main_items.jsonl and data/intermediate/corpus/venue_month_totals.json
(one pass over the 1 GB corpus); later runs reuse them.
Output: figures/venues/*.png and figures/venues_gallery.html."""
import collections
import gzip
import json
import pathlib

import matplotlib
import numpy as np

from field_overview.data import need

need("data/intermediate/corpus/main_items.jsonl", "data/intermediate/corpus/venue_month_totals.json",
     "data/intermediate/embeddings/embed_input.jsonl.gz", "data/intermediate/embeddings/kmeans_labels_jasper.json",
     "data/intermediate/embeddings/maps_main_jasper.json", "data/annotations/area_names.json",
     "data/intermediate/corpus/excluded_from_counts.json")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

OUT = pathlib.Path("figures/venues")
OUT.mkdir(parents=True, exist_ok=True)
from field_overview import figstyle  # noqa: E402
figstyle.apply()
PAL = figstyle.PAL  # soft palette (no orange); Figs 1-2 keep the originals
INK, INK2, GRID, AXIS = figstyle.INK, figstyle.INK2, figstyle.GRID, figstyle.HAIR
SEQ = ["#f4f8fd"] + figstyle.SEQ[1:]
VEN = {"arxiv": "arXiv", "af": "Alignment Forum", "lw": "LessWrong", "blog": "Blogs & podcasts",
       "80k": "Blogs & podcasts", "an": "Blogs & podcasts"}
VORD = ["arXiv", "Alignment Forum", "LessWrong", "Blogs & podcasts"]
VCOL = dict(zip(VORD, PAL))
FIGS = []


def save(fig, name, title, caption):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", dpi=300)  # vector (scatter layers rasterised) for the paper
    plt.close(fig)
    FIGS.append((f"venues/{name}.png", title, caption))
    print("wrote", name)


# ---------------------------------------------------------------- data (slim cache)
SLIM, TOT = pathlib.Path("data/intermediate/corpus/main_items.jsonl"), pathlib.Path("data/intermediate/corpus/venue_month_totals.json")
if not SLIM.exists() or not TOT.exists():
    tot = collections.Counter()
    with open(SLIM, "w") as f:
        for l in open("data/intermediate/corpus/corpus.jsonl"):
            r = json.loads(l)
            if r["source"] in ("lw", "af") and not r.get("short") and r.get("date"):
                tot[f'{r["source"]}|{r["date"][:7]}'] += 1
            if r["in_main"]:
                f.write(json.dumps({k: r.get(k) for k in ("uid", "source", "date", "year", "title")}) + "\n")
    TOT.write_text(json.dumps(tot))
rows = {r["uid"]: r for r in map(json.loads, open(SLIM))}
order = [json.loads(l)["uid"] for l in gzip.open("data/intermediate/embeddings/embed_input.jsonl.gz", "rt")]
J = [u for u in order if u in rows]
R = [rows[u] for u in J]
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
M = json.load(open("data/intermediate/embeddings/maps_main_jasper.json"))
LAB = json.load(open("data/annotations/area_names.json"))
k5, k9 = np.array(KM["5"]), np.array(KM["9"])
H = np.array(M[LAB["hdbscan_key"]])
LH = {int(k): v["label"] for k, v in LAB["hdbscan"].items()}
L9 = {int(k): v["label"] for k, v in LAB["9"].items()}
ven = np.array([VEN[r["source"]] for r in R])
month = np.array([(r["date"] or "0000-00")[:7] for r in R])
FD = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"]  # forum write-ups of arXiv papers: on the map, not counted
CNT = np.array([u not in FD for u in J])
ven = np.where(CNT, ven, "dup")
# venue view: every venue a piece of work appears on (copies included; src/field_overview/venue_copies.py)
from field_overview.venue_copies import exact_copies, NOTE as COPY_NOTE  # noqa: E402
UIDX = {u: i for i, u in enumerate(J)}
_ec = [r for r in exact_copies() if r["dup_of"] in UIDX]
ven_v = np.array([VEN[r["source"]] if FD.get(u) != "post_cutoff" else "dup" for r, u in zip(R, J)]
                 + [VEN[r["source"]] for r in _ec])
month_v = np.concatenate([month, np.array([(r["date"] or "0000-00")[:7] for r in _ec], dtype=month.dtype)])
year_v = np.array([int(r["year"] or 0) for r in R] + [int(r["year"] or 0) for r in _ec])
assert len(R) == len(k9)
# k=9 numbering as in figures/kirchner_k9 and the 3D explorer
ORD5 = sorted(range(5), key=lambda c: -(k5 == c).sum())
parent = {c: collections.Counter(k5[k9 == c]).most_common(1)[0][0] for c in range(9)}
ORD9 = sorted(range(9), key=lambda c: (ORD5.index(parent[c]), -(k9 == c).sum()))
NUM = {c: i + 1 for i, c in enumerate(ORD9)}
from field_overview.areas import COL  # noqa: E402  area colours shared by every figure
COL = figstyle.pastel_areas(COL)

MONTHS = [f"{y}-{m:02d}" for y in range(2014, 2027) for m in range(1, 13) if f"{y}-{m:02d}" <= "2026-11"]
mx = np.array([int(m[:4]) + (int(m[5:]) - 0.5) / 12 for m in MONTHS])


def per_month(mask, mon=None):
    c = collections.Counter((month if mon is None else mon)[mask])
    v = np.array([c.get(m, 0) for m in MONTHS], float)
    return np.convolve(v, np.ones(3) / 3, mode="same")  # 3-month rolling mean


def on(g):
    """Publications on venue g. Every Alignment Forum post is also on LessWrong, so it counts for both sites."""
    return (ven_v == g) | ((ven_v == "Alignment Forum") if g == "LessWrong" else False)


# ---------------------------------------------------------------- V1. publish rate, one axis
fig, ax = plt.subplots(figsize=(10, 4.8))
lab_y = {}
for g in VORD:
    v = per_month(on(g), month_v)
    ax.plot(mx[1:-1], v[1:-1], color=VCOL[g], lw=2)
    lab_y[g] = v[-2]
gap = 42  # min label separation in data units
ys = sorted(lab_y.items(), key=lambda t: t[1])
for i in range(1, len(ys)):
    if ys[i][1] - ys[i - 1][1] < gap:
        ys[i] = (ys[i][0], ys[i - 1][1] + gap)
for g, y in ys:
    ax.text(mx[-2] + 0.12, y, f"{g}  {lab_y[g]:.0f}/mo", color=INK, va="center")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.set_xlim(2014, 2026.9)
ax.set_ylabel("publications per month (3-month rolling mean)")
save(fig, "v1_rate_by_venue", "Publish rate by venue",
     "Items per month in the headline corpus, 3-month rolling mean, through November 2026. "
     "Direct labels give the latest rate. Alignment Forum posts are also on LessWrong and count for both. " + COPY_NOTE)

# ---------------------------------------------------------------- V2. publish rate, own scales
fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
for ax, g in zip(axs.flat, VORD):
    v = per_month(on(g), month_v)
    ax.fill_between(mx[1:-1], v[1:-1], color=VCOL[g], alpha=0.18, lw=0)
    ax.plot(mx[1:-1], v[1:-1], color=VCOL[g], lw=2)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    figstyle.panel_title(ax, f"{g}  ({on(g).sum():,} publications)", fontsize=15)
    ax.set_xlim(2014, 2026.9)
    ax.set_ylim(0)
for ax in axs[:, 0]:
    ax.set_ylabel("publications per month")
fig.tight_layout()
save(fig, "v2_rate_by_venue_facets", "Publish rate by venue (own scales)",
     "Same data as above; the y-axes are scaled independently so the shape of the smaller venues is visible. " + COPY_NOTE)

# ---------------------------------------------------------------- V3. share of each forum that is alignment research
T = json.loads(TOT.read_text())
fig, ax = plt.subplots(figsize=(10, 4))
for s, g in (("af", "Alignment Forum"), ("lw", "LessWrong")):
    num = per_month(ven == g)
    den = np.array([T.get(f"{s}|{m}", 0) for m in MONTHS], float)
    den = np.convolve(den, np.ones(3) / 3, mode="same")
    ok = (den >= 5) & (mx >= (2018.5 if s == "af" else 2014))  # AF launched mid-2018; earlier posts are imports
    sh = np.where(ok, num / np.maximum(den, 1), np.nan)
    ax.plot(mx[1:-1], sh[1:-1], color=VCOL[g], lw=2)
    last = np.where(ok[:-1])[0][-1]
    ax.text(mx[last] + 0.12, sh[last], f"{g}  {sh[last]:.0%}", fontsize=8, va="center")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.set_ylim(0, 1)
ax.set_xlim(2014, 2026.9)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
ax.set_ylabel("share of the venue's posts")
ax.set_title("How much of each forum is alignment research")
save(fig, "v3_forum_signal_share", "Share of each forum that is alignment research",
     "Posts that pass the Jev filter divided by all non-short posts on that venue, per month (3-month rolling). "
     "AF posts that are also on LessWrong count only under AF, so the LessWrong line is LessWrong-only posts. AF starts at its mid-2018 launch.")

# ---------------------------------------------------------------- V4. which research goes where (k = 9 x venue)
cnt = np.array([[((k9 == c) & (ven == g)).sum() for g in VORD] for c in ORD9], float)
row = cnt / cnt.sum(1, keepdims=True)                      # P(venue | area)
lift = row / (cnt.sum(0) / cnt.sum())                      # vs the venue's overall share
names = [f"{NUM[c]}. {L9[c]}" for c in ORD9]
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(wspace=0.05))
cm_seq = LinearSegmentedColormap.from_list("seq", SEQ)
cm_div = LinearSegmentedColormap.from_list("div", ["#d4572a", "#f2a37f", "#ececec", "#7fb2ee", "#1757ac"])
ax = axs[0]
ax.imshow(row, cmap=cm_seq, vmin=0, vmax=1, aspect="auto")
for i in range(9):
    for j in range(4):
        ax.text(j, i, f"{row[i, j]:.0%}\n{int(cnt[i, j]):,}", ha="center", va="center", fontsize=7.5,
                color="white" if row[i, j] > 0.55 else INK)
ax.set_yticks(range(9), names)
ax.set_title("Where each area is published (row = 100%)")
ax2 = axs[1]
ll = np.log2(np.clip(lift, 1 / 16, 16))
ax2.imshow(ll, cmap=cm_div, norm=TwoSlopeNorm(0, -4, 4), aspect="auto")
for i in range(9):
    for j in range(4):
        ax2.text(j, i, f"×{lift[i, j]:.1f}" if lift[i, j] >= 0.1 else "×<0.1", ha="center", va="center",
                 fontsize=8, color="white" if abs(ll[i, j]) > 2.6 else INK)
ax2.set_yticks([])
ax2.set_title("Over- / under-representation vs the venue's overall share")
for a in axs:
    a.set_xticks(range(4), [g.replace(" & ", " &\n").replace("ment F", "ment\nF") for g in VORD])
    a.xaxis.tick_top()
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xticks(np.arange(-0.5, 4), minor=True)
    a.set_yticks(np.arange(-0.5, 9), minor=True)
    a.grid(which="minor", color="white", lw=2)
    a.tick_params(which="minor", length=0)
save(fig, "v4_area_by_venue", "Which research is published where (k = 9)",
     "Left: share of each area's items on each venue (rows sum to 100%), with counts. Right: that share divided by "
     "the venue's share of the whole corpus; blue = the venue carries more of this area than its size predicts, "
     "orange = less. Area numbers match the 3D explorer and the Kirchner k = 9 figures.")

# ---------------------------------------------------------------- V5. finer topics (HDBSCAN) by venue
nH = H.max() + 1
topics = [c for c in range(nH)] + [-1]
lab = {**LH, -1: "Unclustered (noise)"}
shares = {c: np.array([((H == c) & (ven == g)).sum() for g in VORD], float) for c in topics}
topics = sorted(range(nH), key=lambda c: -shares[c][0] / shares[c].sum()) + [-1]
fig, ax = plt.subplots(figsize=(10, 7.5))
yy = np.arange(len(topics))
left = np.zeros(len(topics))
for j, g in enumerate(VORD):
    v = np.array([shares[c][j] / shares[c].sum() for c in topics])
    ax.barh(yy, v, left=left, color=VCOL[g], height=0.72, edgecolor="white", linewidth=1.5, label=g)
    for i, (l0, w) in enumerate(zip(left, v)):
        if w > 0.07:
            ax.text(l0 + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=7,
                    color=figstyle.text_on(VCOL[g]))
    left += v
ax.set_yticks(yy, [f"{lab[c]}  ({int(shares[c].sum()):,})" for c in topics])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
ax.set_title("Where each fine topic is published (HDBSCAN topics, sorted by arXiv share)", pad=24)
save(fig, "v5_topic_by_venue", "Which research is published where (HDBSCAN topics)",
     "21 HDBSCAN topics plus the unclustered remainder, each split by venue. Sorted from most arXiv-heavy to most "
     "forum-heavy. Counts in brackets.")

# ---------------------------------------------------------------- V6. venue mix of each area over time
fig, axs = plt.subplots(3, 3, figsize=(12, 8.2), sharex=True, sharey=True, gridspec_kw={"hspace": 0.3, "wspace": 0.08})
yrs = np.arange(2016, 2027)
year = np.array([int(r["year"] or 0) for r in R])
MIN_N = 30  # years with fewer items in the area are drawn faded
V6 = {}
k9_v = np.concatenate([k9, np.array([k9[UIDX[r["dup_of"]]] for r in _ec], dtype=int)])
for ax, c in zip(axs.flat, ORD9):
    m = k9_v == c
    cnt = np.array([[(m & (year_v == y) & (ven_v == g)).sum() for y in yrs] for g in VORD], float)
    tot = cnt.sum(0)
    sh = cnt / np.maximum(tot, 1)
    V6[f"{NUM[c]}. {L9[c]}"] = {int(y): dict(zip(VORD, cnt[:, j].astype(int).tolist())) for j, y in enumerate(yrs)}
    bot = np.zeros(len(yrs))
    for g, v in zip(VORD, sh):
        for j in range(len(yrs)):
            ax.bar(yrs[j], v[j], bottom=bot[j], width=0.8, color=VCOL[g], alpha=1 if tot[j] >= MIN_N else 0.3,
                   edgecolor="white", linewidth=0.8)
        bot += v
    figstyle.panel_title(ax, f"     {NUM[c]}. {L9[c].replace(' & research agendas', ' & agendas')}", pad=6)
    ax.add_patch(plt.Rectangle((0.0, 1.04), 0.025, 0.065, transform=ax.transAxes, color=COL[c], clip_on=False))
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([2016, 2018, 2020, 2022, 2024, 2026])
json.dump(V6, open("data/output/stats/venue_mix.json", "w"), indent=1)
handles = [plt.Rectangle((0, 0), 1, 1, color=VCOL[g]) for g in VORD]
fig.legend(handles, VORD, ncol=4, loc="lower left", bbox_to_anchor=(0.01, 0.925), handlelength=1.1, handleheight=1.1)
save(fig, "v6_venue_mix_over_time", "Venue mix of each area over time",
     f"Share of each k = 9 area's items per year by venue, 2016–2026. Years with fewer than {MIN_N} items in "
     "the area are faded. Counts in "
     "data/output/stats/venue_mix.json. Copies of a piece of work take its area. " + COPY_NOTE)

# ---------------------------------------------------------------- gallery
cards = "".join(f'<figure><h2>{t}</h2><img src="{f}" loading="lazy"><figcaption>{c}</figcaption></figure>'
                for f, t, c in FIGS)
pathlib.Path("figures/venues_gallery.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>Venues — AI safety research 2026</title><style>
body{{font-family:system-ui,-apple-system,sans-serif;color:#191919;max-width:1150px;margin:32px auto;padding:0 20px}}
h1{{font-size:22px}} h2{{font-size:16px;margin:0 0 8px}} figure{{margin:0 0 48px}} img{{max-width:100%;border:1px solid #e7e7e7}}
figcaption{{color:#666;font-size:13px;margin-top:8px}} a{{color:#2370cd}}</style></head><body>
<h1>Venues: where AI safety research is published</h1><p><a href="gallery.html">← main gallery</a> ·
<a href="theory_gallery.html">theoretical alignment →</a></p>{cards}</body></html>""")
print("wrote figures/venues_gallery.html")
