#!/usr/bin/env python3
"""Community shifts on the headline corpus: author movement between areas, newcomers, retention, and the
co-authorship network per era. Authors are alias-merged (data/intermediate/corpus/author_aliases.json); duplicates removed.
Usage: uv run python scripts/analysis/community.py
Outputs: data/output/stats/community.json, figures/community/*.png, figures/community_gallery.html."""
import collections
import itertools
import json
import pathlib
import re

import matplotlib
import networkx as nx
import numpy as np

from field_overview.data import need

need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/embeddings/kmeans_labels_jasper.json",
     "data/annotations/area_names.json", "data/intermediate/corpus/excluded_from_counts.json")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

OUT = pathlib.Path("figures/community")
OUT.mkdir(parents=True, exist_ok=True)
from field_overview import figstyle  # noqa: E402
from field_overview.figstyle import INK, INK2, GRID, HAIR as AXIS  # noqa: E402
SEQ = figstyle.SEQ
figstyle.apply()
PAL = figstyle.PAL  # soft palette (no orange); Figs 1-2 keep the originals
plt.rcParams.update({"figure.dpi": 100})
FIGS, ST = [], {}


def save(fig, name, title, caption):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", dpi=300)  # vector (scatter layers rasterised) for the paper
    plt.close(fig)
    FIGS.append((f"community/{name}.png", title, caption))
    print("wrote", name)


def shade(hexcol, f):
    rgb = np.array(matplotlib.colors.to_rgb(hexcol))
    rgb = rgb + (1 - rgb) * f if f > 0 else rgb * (1 + f)
    return matplotlib.colors.to_hex(rgb)


S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
R = [r for r in S if r.get("in_main")]
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
k5, k9 = np.array(KM["5"]), np.array(KM["9"])
assert len(R) == len(k9)
LAB = json.load(open("data/annotations/area_names.json"))
L9 = {int(k): v["label"] for k, v in LAB["9"].items()}
ORD5 = sorted(range(5), key=lambda c: -(k5 == c).sum())
FAM = {c: PAL[i] for i, c in enumerate(ORD5)}
parent = {c: collections.Counter(k5[k9 == c]).most_common(1)[0][0] for c in range(9)}
ORD9 = sorted(range(9), key=lambda c: (ORD5.index(parent[c]), -(k9 == c).sum()))
NUM = {c: i + 1 for i, c in enumerate(ORD9)}
SH = {1: [0.0], 2: [-0.25, 0.35], 3: [-0.3, 0.0, 0.4], 4: [-0.35, -0.1, 0.2, 0.45]}
COL = {}
for p in ORD5:
    kids = [c for c in ORD9 if parent[c] == p]
    for c, f in zip(kids, SH[len(kids)]):
        COL[c] = shade(FAM[p], f)
from field_overview.areas import COL  # noqa: E402  one distinct hue per area, shared by every figure and the video
COL = figstyle.pastel_areas(COL)
FD = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"]
from field_overview.authors import names  # shared cleaner: aliases, handles, org bylines and scrape junk
ERAS = ["≤ 2022", "2023–24", "2025–26"]
era_of = lambda y: None if not y else (0 if y <= 2022 else 1 if y <= 2024 else 2)
items = []  # (era, area, authors, source)
for r, c in zip(R, k9):
    if r["uid"] in FD:
        continue
    e = era_of(int(r.get("year") or 0))
    au = sorted(set(names(r.get("authors"))))
    if e is not None and au:
        items.append((e, int(c), au, r["source"]))

# per author per era: area counts
AE = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for e, c, au, _ in items:
    for a in au:
        AE[a][e][c] += 1
prim = lambda cnt: cnt.most_common(1)[0][0]

# ---------------------------------------------------------------- C1. author movement ≤2022 -> 2025-26
MIN = 3
movers = [(prim(v[0]), prim(v[2])) for a, v in AE.items() if sum(v[0].values()) >= MIN and sum(v[2].values()) >= MIN]
T = np.array([[sum(1 for x, y in movers if x == i and y == j) for j in ORD9] for i in ORD9], float)
rowp = T / np.maximum(T.sum(1, keepdims=True), 1)
stay = np.trace(T) / T.sum()
ST["movement"] = dict(n_authors=len(movers), stayed_same_area=round(float(stay), 3),
                      matrix={f"{NUM[i]}. {L9[i]}": {f"{NUM[j]}": int(T[a, b]) for b, j in enumerate(ORD9)}
                              for a, i in enumerate(ORD9)})
fig, ax = plt.subplots(figsize=(10.5, 6.5))
ax.imshow(rowp, cmap=LinearSegmentedColormap.from_list("s", SEQ), vmin=0, vmax=1, aspect="auto")
for i in range(9):
    for j in range(9):
        if T[i, j]:
            ax.text(j, i, f"{int(T[i, j])}", ha="center", va="center", fontsize=8,
                    color="white" if rowp[i, j] > 0.55 else INK)
ax.set_yticks(range(9), [f"{NUM[c]}. {L9[c]} ({int(T[k].sum())})" for k, c in enumerate(ORD9)])
ax.set_xticks(range(9), [f"{NUM[c]}" for c in ORD9])
ax.xaxis.tick_top()
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, 9), minor=True)
ax.set_yticks(np.arange(-0.5, 9), minor=True)
ax.grid(which="minor", color="white", lw=2)
ax.tick_params(which="minor", length=0)
ax.set_xlabel("main area in 2025–26")
ax.xaxis.set_label_position("top")
ax.set_ylabel("main area up to 2022")
save(fig, "c1_author_movement", "Author movement between areas",
     f"Authors with at least {MIN} headline items up to 2022 and at least {MIN} in 2025–26. Rows: the area most of "
     "their early items fall in; columns: their main area now. Numbers are authors; shading is the row share. Forum "
     "handles and real names are only partly merged (alias table), so some forum-to-arXiv moves are missed.")

# ---------------------------------------------------------------- C2. newcomers and retention
first = {}
for e, _, au, _ in items:  # first era with an item (AE lookups elsewhere create empty eras, so don't use its keys)
    for a in au:
        first[a] = min(first.get(a, 9), e)
# each 2025-26 author is counted once, in the area most of their 2025-26 items fall in (their main area), so the
# overall first-time share is the weighted mean of the bars and matches the per-area rates quoted in the paper
main_now = collections.defaultdict(list)
for a, v in AE.items():
    if v.get(2):
        main_now[prim(v[2])].append(first[a] == 2)
NEW = {c: (sum(main_now[c]) / max(len(main_now[c]), 1), len(main_now[c])) for c in ORD9}
early = [a for a, v in AE.items() if sum(v[0].values()) >= MIN]
ret = sum(1 for a in early if AE[a].get(2)) / len(early)
ST["newcomers_2025_26"] = {f"{NUM[c]}. {L9[c]}": [round(NEW[c][0], 3), NEW[c][1]] for c in ORD9}
ST["retention"] = dict(early_authors=len(early), still_active_2025_26=round(ret, 3))
eras_n = [len({a for e, _, aa, _ in items if e == k for a in aa}) for k in range(3)]
ST["authors_per_era"] = dict(zip(ERAS, eras_n))
# drawn near paper width (5.5 in) so text stays legible once scaled to \textwidth
_rc = plt.rc_context({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
                      "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
_rc.__enter__()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw=dict(width_ratios=[1.45, 1]))
ax = axs[0]
v = np.array([NEW[c][0] for c in ORD9])
ax.barh(range(9), v, color=[COL[c] for c in ORD9], height=0.7)
for i, c in enumerate(ORD9):
    ax.text(v[i] + 0.02, i, f"{v[i]:.0%} of {NEW[c][1]:,}", va="center", fontsize=9)
ax.set_yticks(range(9), [f"{NUM[c]}. {L9[c]}" for c in ORD9])
ax.invert_yaxis()
ax.set_xlim(0, 1.25)
ax.set_xticks([0, 0.5, 1])
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("share of the area's 2025–26 authors\nwith no earlier publication")
figstyle.panel_title(ax, "First-time authors in each area, 2025–26", fontsize=10)
ax = axs[1]
ax.bar(range(3), eras_n, color=figstyle.BLUE, width=0.6)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x else "0"))
for i, n in enumerate(eras_n):
    ax.text(i, n + max(eras_n) * 0.02, f"{n:,}", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, max(eras_n) * 1.12)
ax.set_xticks(range(3), ERAS)
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.set_ylabel("distinct authors")
figstyle.panel_title(ax, "Number of distinct authors over time", fontsize=10)
fig.tight_layout()
_rc.__exit__(None, None, None)
save(fig, "c2_newcomers", "First-time authors and retention",
     "Left: first-time authors, i.e. the share of each area's 2025–26 authors (each counted in their main area) who have no headline item in any earlier year. Right: "
     "distinct authors per era (eras are 2+ years long except ≤ 2022).")

# ---------------------------------------------------------------- C3. co-authorship network per era
NET = {}
graphs = {}
for k in range(3):
    G = nx.Graph()
    for e, c, au, _ in items:
        if e != k or len(au) > 25:
            if e == k:
                G.add_nodes_from(au)
            continue
        G.add_nodes_from(au)
        G.add_edges_from(itertools.combinations(au, 2))
    lcc = max(nx.connected_components(G), key=len)
    solo = sum(1 for _, d in G.degree() if d == 0)
    NET[ERAS[k]] = dict(authors=G.number_of_nodes(), edges=G.number_of_edges(),
                        mean_degree=round(2 * G.number_of_edges() / G.number_of_nodes(), 2),
                        largest_component_share=round(len(lcc) / G.number_of_nodes(), 3),
                        isolated_share=round(solo / G.number_of_nodes(), 3),
                        clustering=round(nx.average_clustering(G), 3))
    graphs[k] = G
ST["coauthorship"] = NET
# area mixing: share of co-author pairs whose main areas (that era) differ
for k in range(3):
    mainA = {a: prim(AE[a][k]) for a in graphs[k].nodes if AE[a][k]}
    ed = [(u, v) for u, v in graphs[k].edges if u in mainA and v in mainA]
    NET[ERAS[k]]["cross_area_edge_share"] = round(sum(mainA[u] != mainA[v] for u, v in ed) / max(len(ed), 1), 3)
fig, axs = plt.subplots(1, 4, figsize=(15, 3.4))
for ax, (key, lab) in zip(axs, (("mean_degree", "mean co-authors per author"),
                                 ("largest_component_share", "share in the largest connected group"),
                                 ("isolated_share", "share who never co-author (solo)"),
                                 ("cross_area_edge_share", "co-author pairs across areas"))):
    vals = [NET[e][key] for e in ERAS]
    ax.bar(range(3), vals, color=figstyle.BLUE, width=0.6)
    for i, x in enumerate(vals):
        ax.text(i, x * 1.02, f"{x:.0%}" if x <= 1 and key != "mean_degree" else f"{x:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(3), ERAS)
    figstyle.panel_title(ax, lab)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "c3_network_stats", "Co-authorship network by era",
     "Graph per era: authors are nodes; an edge joins two authors who share an item (items with > 25 authors are "
     "skipped). 'Across areas' compares each author's main area in that era. Forum posts are mostly single-author, "
     "which drives the solo share.")

# network drawings: top authors per era
fig, axs = plt.subplots(1, 3, figsize=(18, 6.4))
for k, ax in enumerate(axs):
    G = graphs[k]
    cnt = {a: sum(AE[a][k].values()) for a in G.nodes}
    top = sorted(cnt, key=lambda a: -cnt[a])[:250]
    H = G.subgraph(top).copy()
    H.remove_nodes_from([n for n, d in dict(H.degree()).items() if d == 0])
    pos = nx.spring_layout(H, seed=0, k=0.35, iterations=200)
    nx.draw_networkx_edges(H, pos, ax=ax, width=0.4, edge_color=figstyle.FADE, alpha=0.7)
    xs = np.array([pos[n] for n in H.nodes])
    ax.scatter(xs[:, 0], xs[:, 1], s=[8 + 3 * cnt[n] ** 0.9 for n in H.nodes],
               c=[COL[prim(AE[n][k])] for n in H.nodes], lw=0.5, edgecolor="white", zorder=3)
    for n in sorted(H.nodes, key=lambda n: -cnt[n])[:12]:
        ax.text(*pos[n], n, fontsize=6.5, ha="center", va="bottom", zorder=4,
                bbox=dict(boxstyle="round,pad=0.1", fc=(1, 1, 1, 0.7), ec="none"))
    figstyle.panel_title(ax, f"{ERAS[k]}: top {len(top)} authors by items ({H.number_of_nodes()} with a co-author among them)")
    ax.axis("off")
handles = [plt.Line2D([], [], marker="o", ls="", color=COL[c], label=f"{NUM[c]}. {L9[c]}") for c in ORD9]
fig.legend(handles=handles, ncol=5, loc="lower left", bbox_to_anchor=(0.01, -0.06), fontsize=8)
save(fig, "c4_network_maps", "Who works with whom, by era",
     "The 250 most prolific authors of each era, joined if they share an item in that era; colour = their main area "
     "then; size = items. Spring layout, so tightly linked groups sit together.")

json.dump(ST, open("data/output/stats/community.json", "w"), indent=1, ensure_ascii=False)
cards = "".join(f'<figure><h2>{t}</h2><img src="{f}" loading="lazy"><figcaption>{c}</figcaption></figure>'
                for f, t, c in FIGS)
pathlib.Path("figures/community_gallery.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>Community shifts — AI safety research 2026</title><style>
body{{font-family:system-ui,-apple-system,sans-serif;color:#191919;max-width:1150px;margin:32px auto;padding:0 20px}}
h1{{font-size:22px}} h2{{font-size:16px;margin:0 0 8px}} figure{{margin:0 0 48px}} img{{max-width:100%;border:1px solid #e7e7e7}}
figcaption{{color:#666;font-size:13px;margin-top:8px}} a{{color:#2370cd}}</style></head><body>
<h1>Community shifts</h1><p><a href="gallery.html">← main gallery</a></p>{cards}</body></html>""")
print(json.dumps({k: ST[k] for k in ("retention", "authors_per_era", "coauthorship")}, indent=1, ensure_ascii=False))
print("stayed", ST["movement"]["stayed_same_area"], "n", ST["movement"]["n_authors"])
