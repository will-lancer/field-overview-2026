#!/usr/bin/env python3
"""Then vs now: Kirchner's 2022 clusters (our replication, SPECTER, k = 5, items to 2022-03-21) against the 2026
main-dataset areas (Jasper, k = 9).
Each 2022 item gets a 2026 area by nearest main-dataset k = 9 centroid in Jasper space (so every 2022 item is placed,
including ones the 2026 classifier drops). Usage: uv run python scripts/analysis/then_now.py
Outputs: data/output/stats/then_now.json, figures/then_now/*.png, figures/then_now_gallery.html."""
import collections
import json
import pathlib

import matplotlib
import numpy as np

from field_overview.data import need

need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/embeddings/emb_jasper.npy",
     "data/annotations/area_names.json", "data/intermediate/embeddings/kmeans_labels_jasper.json",
     "data/intermediate/corpus/replication_mask.json",
     "data/intermediate/embeddings/maps_replication2022_specter.json",
     "data/intermediate/corpus/excluded_from_counts.json", "data/intermediate/embeddings/maps_main_jasper.json")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402

OUT = pathlib.Path("figures/then_now")
OUT.mkdir(parents=True, exist_ok=True)
from field_overview import figstyle  # noqa: E402
from field_overview.figstyle import INK, INK2, GRID, HAIR as AXIS  # noqa: E402
BGPT = figstyle.HAIR
figstyle.apply()
PAL = figstyle.PAL  # soft palette (no orange); Figs 1-2 keep the originals
plt.rcParams.update({"figure.dpi": 100})
FIGS, ST = [], {}


def save(fig, name, title, caption):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", dpi=300)  # vector (scatter layers rasterised) for the paper
    plt.close(fig)
    FIGS.append((f"then_now/{name}.png", title, caption))
    print("wrote", name)


def shade(hexcol, f):
    rgb = np.array(matplotlib.colors.to_rgb(hexcol))
    rgb = rgb + (1 - rgb) * f if f > 0 else rgb * (1 + f)
    return matplotlib.colors.to_hex(rgb)


S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
E = np.load("data/intermediate/embeddings/emb_jasper.npy").astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)
LAB = json.load(open("data/annotations/area_names.json"))
L9 = {int(k): v["label"] for k, v in LAB["9"].items()}
RK = {int(k): v for k, v in LAB["replication2022"].items()}
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
k5, k9 = np.array(KM["5"]), np.array(KM["9"])
JR = np.where([bool(r.get("in_main")) for r in S])[0]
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

mask = np.array(json.load(open("data/intermediate/corpus/replication_mask.json"))["mask"], bool)
RR = np.where(mask)[0]
R22 = np.array(json.load(open("data/intermediate/embeddings/maps_replication2022_specter.json"))["k5"])
XY22 = np.array(json.load(open("data/intermediate/embeddings/maps_replication2022_specter.json"))["umap2d"])
assert len(RR) == len(R22)
cent = np.stack([E[JR[k9 == c]].mean(0) for c in range(9)])
cent /= np.linalg.norm(cent, axis=1, keepdims=True)
A26 = (E[RR] @ cent.T).argmax(1)
# sanity: agreement with the actual main-dataset label where the 2022 item is also in the main dataset
pos = {int(i): j for j, i in enumerate(JR)}
both = [(a, k9[pos[int(i)]]) for i, a in zip(RR, A26) if int(i) in pos]
ST["nearest_centroid_agreement"] = round(float(np.mean([a == b for a, b in both])), 3)
ST["n_2022"] = int(len(RR))
ST["n_2022_in_headline"] = len(both)
K_ORDER = sorted(range(5), key=lambda k: RK[k]["kirchner_cluster"])  # K1..K5
KCOL = {k: [figstyle.soft(x) for x in ["#6a4ce2", "#008a17", "#ec4647", "#8a8a8a", "#ee7fac"]][i] for i, k in enumerate(K_ORDER)}
KNAME = {k: f"K{RK[k]['kirchner_cluster']}: {RK[k]['name']}" for k in range(5)}
flow = np.array([[((R22 == k) & (A26 == c)).sum() for c in ORD9] for k in K_ORDER])
ST["flow"] = {KNAME[k]: {f"{NUM[c]}. {L9[c]}": int(flow[i, j]) for j, c in enumerate(ORD9)}
              for i, k in enumerate(K_ORDER)}

# ---------------------------------------------------------------- alluvial: 2022 clusters -> 2026 areas, + growth
year = np.array([int(S[i].get("year") or 0) for i in JR])
FD = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"]
CNT = np.array([S[i]["uid"] not in FD for i in JR])
now = np.array([((k9 == c) & CNT).sum() for c in ORD9])
then = flow.sum(0)
fig = plt.figure(figsize=(14, 7.5))
ax = fig.add_axes([0, 0, 0.62, 0.92])
gap = 0.012
tot = flow.sum()
L = {}
y = 1.0
for i, k in enumerate(K_ORDER):
    h = flow[i].sum() / tot * (1 - gap * 4)
    L[k] = [y - h, y]
    y -= h + gap
Rt = {}
y = 1.0
for j, c in enumerate(ORD9):
    h = flow[:, j].sum() / tot * (1 - gap * 8)
    Rt[c] = [y - h, y]
    y -= h + gap
xl, xr, w = 0.0, 1.0, 0.05
lcur = {k: L[k][1] for k in K_ORDER}
rcur = {c: Rt[c][1] for c in ORD9}
for i, k in enumerate(K_ORDER):
    for j, c in enumerate(ORD9):
        h = flow[i, j] / tot * (1 - gap * 4)
        hr = flow[i, j] / tot * (1 - gap * 8)
        if flow[i, j] == 0:
            continue
        y0, y1 = lcur[k], rcur[c]
        verts = [(xl + w, y0), (0.5, y0), (0.5, y1), (xr - w, y1), (xr - w, y1 - hr), (0.5, y1 - hr), (0.5, y0 - h),
                 (xl + w, y0 - h), (xl + w, y0)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
                 Path.CURVE4, Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(verts, codes), fc=KCOL[k], ec="none", alpha=0.35))
        lcur[k] -= h
        rcur[c] -= hr
for k in K_ORDER:
    ax.add_patch(plt.Rectangle((xl, L[k][0]), w, L[k][1] - L[k][0], color=KCOL[k]))
    ax.text(xl - 0.01, np.mean(L[k]), f"{KNAME[k]}\n({(R22 == k).sum():,})", ha="right", va="center", fontsize=14)
for c in ORD9:
    ax.add_patch(plt.Rectangle((xr - w, Rt[c][0]), w, Rt[c][1] - Rt[c][0], color=COL[c]))
    ax.text(xr + 0.01, np.mean(Rt[c]), f"{NUM[c]}. {L9[c]}  ({then[ORD9.index(c)]:,})", ha="left", va="center",
            fontsize=14)
ax.set_xlim(-0.85, 2.75)  # room for labels large enough to read at the paper's width
ax.set_ylim(-0.02, 1.02)
ax.axis("off")
ax.text(xl + w, 1.05, "Kirchner 2022 clusters (replication)", fontsize=14, ha="right", color=INK2)
ax.text(xr - w, 1.05, "2026 areas (nearest centroid)", fontsize=14, color=INK2)
ax2 = fig.add_axes([0.74, 0.08, 0.24, 0.8])
mult = now / np.maximum(then, 1)
yy = np.arange(9)
ax2.barh(yy, mult, color=[COL[c] for c in ORD9], height=0.65)
for i, m in enumerate(mult):
    ax2.text(m * 1.05, i, f"×{m:.0f}" if m >= 10 else f"×{m:.1f}", va="center", fontsize=8)
ax2.set_xscale("log")
ax2.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax2.set_yticks(yy, [str(NUM[c]) for c in ORD9])
ax2.invert_yaxis()
ax2.xaxis.grid(True)
ax2.set_axisbelow(True)
ax2.set_xlabel("2026 publications ÷ 2022 publications (log)")
figstyle.panel_title(ax2, "How much each area grew")
ST["growth_multiple"] = {f"{NUM[c]}. {L9[c]}": [int(t), int(n), round(float(m), 1)]
                         for c, t, n, m in zip(ORD9, then, now, mult)}
# the same multiple with a main-dataset-only base (counted main-dataset items dated to 2022-03-21): the replication set is the
# broader 2022 replication dataset, so this base is smaller and the multiples larger
d22 = np.array([(S[i].get("date") or "9999") <= "2022-03-21" for i in JR])
then_h = np.array([((k9 == c) & CNT & d22).sum() for c in ORD9])
ST["growth_multiple_headline_base"] = {f"{NUM[c]}. {L9[c]}": [int(t), int(n), round(float(n / max(t, 1)), 1)]
                                       for c, t, n in zip(ORD9, then_h, now)}
ST["growth_multiple_note"] = ("growth_multiple: base = 2022 replication dataset (items to 2022-03-21, placed by "
                              "nearest centroid). growth_multiple_headline_base: base = counted headline items dated "
                              "to 2022-03-21. Both: [2022 items, 2026 headline items, multiple].")
save(fig, "tn1_flow", "Then vs now: where Kirchner's 2022 clusters went",
     f"Left: our replication of Kirchner's five 2022 clusters ({len(RR):,} items to 2022-03-21, SPECTER, k = 5). Each "
     f"item is placed in its nearest 2026 headline area (Jasper k = 9 centroid); band width = items. Nearest-centroid "
     f"agrees with the actual 2026 label for {ST['nearest_centroid_agreement']:.0%} of the {len(both):,} 2022 items "
     f"that are also in the headline corpus. Right: each area's 2026 size (headline, duplicates removed) divided by "
     f"its 2022 size in the replication set (a broader pool than the headline corpus; with a headline-only base the "
     f"multiples are larger, see then_now.json growth_multiple_headline_base).")

# ---------------------------------------------------------------- maps: 2022 map, and the 2022 field inside the 2026 map
XY = np.array(json.load(open("data/intermediate/embeddings/maps_main_jasper.json"))["umap2d"])
assert len(XY) == len(CNT)
XY[~CNT] = np.nan  # excluded items (duplicates, post-cutoff) are not drawn on the map either
fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
ax = axs[0]
for k in K_ORDER:
    m = R22 == k
    ax.scatter(*XY22[m].T, s=2, c=KCOL[k], lw=0, alpha=0.7, rasterized=True, label=KNAME[k])
    cx, cy = np.median(XY22[m], 0)
    ax.text(cx, cy, f"K{RK[k]['kirchner_cluster']}", fontsize=18, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc=(1, 1, 1, 0.8), ec="none"))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, markerscale=6, fontsize=12.5, frameon=False,
          columnspacing=1.2, handletextpad=0.2)
figstyle.panel_title(ax, f"2022 ({len(RR):,} publications)", fontsize=15)
ax = axs[1]
ax.scatter(*XY.T, s=0.4, c=BGPT, lw=0, rasterized=True)
inv = {int(i): j for j, i in enumerate(RR)}
pts = [(pos[int(i)], R22[inv[int(i)]]) for i in RR if int(i) in pos]
for k in K_ORDER:
    p = [a for a, b in pts if b == k]
    ax.scatter(*XY[p].T, s=2, c=KCOL[k], lw=0, alpha=0.8, rasterized=True)
for c in ORD9:
    cx, cy = np.nanmedian(XY[k9 == c], 0)
    ax.text(cx, cy, str(NUM[c]), fontsize=20, color=figstyle.INK2, ha="center", va="center")
figstyle.panel_title(ax, f"2026 ({int(CNT.sum()):,} publications; the {sum(bool(CNT[a]) for a, _ in pts):,} from 2022 colored)",
                  fontsize=15)  # counts of what is drawn: excluded items are NaN
for a in axs:
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
save(fig, "tn2_maps", "2022 map and 2026 map",
     "Left: our replication of Kirchner et al.'s 2022 map, coloured by their five clusters. Right: today's headline map in grey, "
     "with the 2022 items that are still in the headline corpus coloured by their 2022 cluster. The 2022 field now "
     "occupies the right-hand (forum/theory) side; the whole left half — jailbreaks, RLHF, LLM evals, agent safety — "
     "is new. Grey numbers mark the 2026 areas: " + "; ".join(f"{NUM[c]} {L9[c]}" for c in ORD9) + ".")

json.dump(ST, open("data/output/stats/then_now.json", "w"), indent=1, ensure_ascii=False)
cards = "".join(f'<figure><h2>{t}</h2><img src="{f}" loading="lazy"><figcaption>{c}</figcaption></figure>'
                for f, t, c in FIGS)
pathlib.Path("figures/then_now_gallery.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>Then vs now — AI safety research 2026</title><style>
body{{font-family:system-ui,-apple-system,sans-serif;color:#191919;max-width:1150px;margin:32px auto;padding:0 20px}}
h1{{font-size:22px}} h2{{font-size:16px;margin:0 0 8px}} figure{{margin:0 0 48px}} img{{max-width:100%;border:1px solid #e7e7e7}}
figcaption{{color:#666;font-size:13px;margin-top:8px}} a{{color:#2370cd}}</style></head><body>
<h1>Then vs now: 2022 → 2026</h1><p><a href="gallery.html">← main gallery</a></p>{cards}</body></html>""")
print(json.dumps({k: ST[k] for k in ("nearest_centroid_agreement", "n_2022", "n_2022_in_headline", "growth_multiple", "growth_multiple_headline_base")},
                 indent=1, ensure_ascii=False))
