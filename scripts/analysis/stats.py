#!/usr/bin/env python3
"""Statistics: error-corrected growth, doubling times, and bootstrap CIs on Gini and area shares.
Usage: uv run python scripts/analysis/stats.py
Corrected growth: the 960-item validation sample is stratified by Jev v1 score band (and era above 0.65). Each band's
share labelled "in" by the blind Opus labels, times the number of items in that band and year, estimates how many
items each year are truly alignment research (whatever the classifier says). 95% CIs: bootstrap of labels within
strata (1,000 draws). Below 0.65 the sample has no era split, so those bands assume the same P(in) in every era.
Counts exclude exact and fuzzy duplicates (data/intermediate/corpus/excluded_from_counts.json).
Outputs: data/output/stats/stats.json, figures/stats/*.png, figures/stats_gallery.html."""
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

need("data/output/stats/band_counts.json", "data/output/stats/arxiv_category_counts.json",
     "data/annotations/classifier_check/key.jsonl", "data/annotations/classifier_check/labels_opus/",
     "data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/corpus/excluded_from_counts.json",
     "data/intermediate/embeddings/uids.json", "data/intermediate/embeddings/kmeans_labels_jasper.json",
     "data/annotations/area_names.json", "data/intermediate/embeddings/embed_input.jsonl.gz")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = pathlib.Path("figures/stats")
OUT.mkdir(parents=True, exist_ok=True)
pathlib.Path("data/output/stats").mkdir(parents=True, exist_ok=True)
from field_overview import figstyle  # noqa: E402
from field_overview.figstyle import INK, INK2, GRID, HAIR as AXIS  # noqa: E402
figstyle.apply()
PAL = figstyle.PAL  # soft palette (no orange); Figs 1-2 keep the originals
plt.rcParams.update({"figure.dpi": 100})
FIGS, TABLES, STATS = [], [], {}
rng = np.random.default_rng(0)
B = 1000


def save(fig, name, title, caption):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", dpi=300)  # vector (scatter layers rasterised) for the paper
    plt.close(fig)
    FIGS.append((f"stats/{name}.png", title, caption))
    print("wrote", name)


def gini(x):
    """Half the relative mean absolute difference: sum_ij |xi - xj| / (2 n^2 mean)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    i = np.arange(1, n + 1)
    return float(((2 * i - n - 1) * x).sum() / (n * x.sum()))


for _ in range(5):  # check against the O(n^2) definition
    t = rng.integers(1, 50, rng.integers(2, 60))
    ref = np.abs(t[:, None] - t[None, :]).sum() / (2 * len(t) ** 2 * t.mean())
    assert abs(gini(t) - ref) < 1e-9

# ---------------------------------------------------------------- band counts (one pass over the corpus, cached)
EDGES = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.9, 1.0001]
BN = ["0.00-0.10", "0.10-0.20", "0.20-0.30", "0.30-0.40", "0.40-0.50", "0.50-0.65", "0.65-0.80", "0.80-0.90",
      "0.90-1.00"]


def stratum(src, p, year):
    b = BN[np.searchsorted(EDGES, p, side="right") - 1]
    if float(b[:4]) >= 0.65:
        b += ":2024+" if year >= 2024 else ":pre2024"
    return f"{src}:{b}"


BC = pathlib.Path("data/output/stats/band_counts.json")
if not BC.exists():
    bc = collections.Counter()
    for l in open("data/intermediate/corpus/corpus.jsonl"):
        r = json.loads(l)
        y = int(r.get("year") or 0)
        if (r.get("date") or "") > "2026-11-30":
            continue
        if r["source"] == "arxiv" and r.get("classifier_score") is not None:
            bc[f'{stratum("arxiv", r["classifier_score"], y)}|{y}'] += 1
        elif r["source"] in ("lw", "af") and not r.get("short") and r.get("classifier_score_v1") is not None:
            bc[f'{stratum("lesswrong", r["classifier_score_v1"], y)}|{y}'] += 1
    BC.write_text(json.dumps(bc))
bc = json.loads(BC.read_text())

# ---------------------------------------------------------------- validation labels per stratum
key = {json.loads(l)["item"]: json.loads(l) for l in open("data/annotations/classifier_check/key.jsonl")}
lab = {}
for f in sorted(glob.glob("data/annotations/classifier_check/labels_opus/batch_*.csv")):
    for r in csv.DictReader(open(f)):
        lab[r["item"]] = 1 if r["label"].strip() == "in" else 0
SL = collections.defaultdict(list)
for it, k in key.items():
    if it in lab and k["source"] in ("arxiv", "lesswrong"):
        SL[k["stratum"]].append(lab[it])
SL = {s: np.array(v) for s, v in SL.items()}

YEARS = np.arange(2014, 2027)


def est_true(src, pin):
    """Estimated truly-in items per year for a source, from per-stratum P(in)."""
    out = np.zeros(len(YEARS))
    for k, n in bc.items():
        s, y = k.split("|")
        y = int(y)
        if s.startswith(src + ":") and YEARS[0] <= y <= YEARS[-1]:
            out[y - YEARS[0]] += n * pin[s]
    return out


def boot_true(src):
    point = est_true(src, {s: v.mean() for s, v in SL.items()})
    draws = np.array([est_true(src, {s: rng.choice(v, len(v)).mean() for s, v in SL.items()}) for _ in range(B)])
    return point, np.percentile(draws, 2.5, 0), np.percentile(draws, 97.5, 0), draws


# observed main-dataset counts (deduped), from the slim union
S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
FD = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"]
order = json.load(open("data/intermediate/embeddings/uids.json"))
J = [i for i, r in enumerate(S) if r.get("in_main")]
R = [S[i] for i in J]
CNT = np.array([r["uid"] not in FD for r in R])
year = np.array([int(r.get("year") or 0) for r in R])
srcs = np.array([r["source"] for r in R])


def observed(sset):
    return np.array([((year == y) & np.isin(srcs, list(sset)) & CNT).sum() for y in YEARS])


# ---------------------------------------------------------------- S1. corrected growth
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
growth = {}
for ax, (src, sset, name, col) in zip(axs, (("arxiv", {"arxiv"}, "arXiv (cs.AI/LG/CL/CY)", PAL[0]),
                                            ("lesswrong", {"lw", "af"}, "LessWrong + Alignment Forum", PAL[2]))):
    pt, lo, hi, draws = boot_true(src)
    obs = observed(sset)
    ax.fill_between(YEARS, lo, hi, color=col, alpha=0.2, lw=0)
    ax.plot(YEARS, pt, color=col, lw=2, label="estimated truly alignment research (95% CI)")
    ax.plot(YEARS, obs, color=INK2, lw=1.5, ls="--", marker="o", ms=3, label="headline corpus (classifier-kept)")
    ax.set_yscale("log")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title(name)
    ax.set_ylabel("items per year (log)")
    ax.set_xticks(YEARS[::2])
    ax.legend(loc="upper left")
    growth[src] = dict(years=YEARS.tolist(), observed=obs.tolist(), est=pt.round(1).tolist(),
                       lo=lo.round(1).tolist(), hi=hi.round(1).tolist())
    # doubling time 2020-2025 (full years), log-linear fit
    m = (YEARS >= 2020) & (YEARS <= 2025)
    dt = lambda v: 1 / np.polyfit(YEARS[m], np.log2(np.maximum(v[m], 1)), 1)[0]
    dts = np.array([dt(d) for d in draws])
    growth[src]["doubling_years_2020_2025"] = [round(dt(pt), 2), round(np.percentile(dts, 2.5), 2),
                                               round(np.percentile(dts, 97.5), 2)]
    growth[src]["doubling_years_observed"] = round(dt(obs), 2)
    ax.text(0.98, 0.04, f"doubling time 2020–25: {dt(pt):.2f} y (95% CI {np.percentile(dts, 2.5):.2f}–"
            f"{np.percentile(dts, 97.5):.2f})", transform=ax.transAxes, ha="right", fontsize=8, color=INK)
plt.close(fig)  # the per-source panels above only feed the numbers; the figure compares with other fields
STATS["growth"] = growth
# S1: growth of the field (classifier-corrected) next to established arXiv categories (scripts/analysis/arxiv_category_counts.py)
REFC = json.load(open("data/output/stats/arxiv_category_counts.json"))
m = (YEARS >= 2020) & (YEARS <= 2025)
rate = lambda v: 2 ** np.polyfit(YEARS[m], np.log2(np.maximum(np.asarray(v, float)[m], 1)), 1)[0] - 1  # growth per year
SER = [("AI safety on arXiv", np.array(growth["arxiv"]["est"]), PAL[0], "arxiv"),
       ("AI safety on LessWrong + AF", np.array(growth["lesswrong"]["est"]), PAL[2], "lesswrong")]
GREYS = {"cs.LG": "#5b6b7a", "cs.AI": "#8fa9c4", "hep-th": "#a8a0bd", "math.AG": "#b8a98c"}
for cat, col in GREYS.items():
    SER.append((f"arXiv {cat} (all papers)", np.array([REFC[cat].get(str(y), np.nan) for y in YEARS], float), col, None))
# drawn near paper width (5.5 in) so text stays legible once scaled to \textwidth
_rc = plt.rc_context({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})
_rc.__enter__()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 4.2), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.95})
yy = (YEARS >= 2016) & (YEARS <= 2025)
i20 = list(YEARS).index(2020)
for name, v, col, key in SER:
    ax.plot(YEARS[yy], v[yy] / v[i20], color=col, lw=2.2 if key else 1.6, marker="o", ms=3.5, mec="white", mew=0.8)
    if key:
        lo, hi = np.array(growth[key]["lo"]), np.array(growth[key]["hi"])
        ax.fill_between(YEARS[yy], lo[yy] / v[i20], hi[yy] / v[i20], color=col, alpha=0.15, lw=0)
lab_y = sorted(((np.log10(v[list(YEARS).index(2025)] / v[i20]), name) for name, v, _, _ in SER))
for _ in range(50):  # push end labels apart (log10 units)
    for j in range(1, len(lab_y)):
        if lab_y[j][0] - lab_y[j - 1][0] < 0.11:
            lab_y[j] = (lab_y[j - 1][0] + 0.11, lab_y[j][1])
for ly, name in lab_y:
    ax.text(2025.25, 10 ** ly, name.replace(" (all papers)", ""), va="center", fontsize=8.5, color=INK)
ax.set_yscale("log")
ax.set_yticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"])
ax.minorticks_off()
ax.set_xlim(2015.6, 2025.4)
ax.set_xticks(range(2016, 2026, 2))
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.set_ylabel("publications per year, relative to 2020 (log)")
figstyle.panel_title(ax, "Growth since 2020", fontsize=10.5)
rows = []
for name, v, col, key in SER:
    r = rate(v)
    if key:
        dlo, dhi = growth[key]["doubling_years_2020_2025"][2], growth[key]["doubling_years_2020_2025"][1]
        ci = (2 ** (1 / dlo) - 1, 2 ** (1 / dhi) - 1)
    else:
        ci = None
    rows.append((name, r, col, ci))
STATS["growth_comparison_2020_2025"] = {n: {"growth_per_year": round(r, 3),
                                             "doubling_years": round(1 / np.log2(1 + r), 2) if r > 0 else None}
                                         for n, r, _, _ in rows}
y = np.arange(len(rows))
bx.barh(y, [r for _, r, _, _ in rows], color=[c for _, _, c, _ in rows], height=0.62)
for i, (n, r, c, ci) in enumerate(rows):
    if ci:
        bx.errorbar(r, i, xerr=[[r - ci[0]], [ci[1] - r]], fmt="none", ecolor=INK, lw=0.9, capsize=2.5)
    dt_ = f"doubles every {1 / np.log2(1 + r):.1f} y" if r > 0.02 else ("flat" if r > -0.02 else "shrinking")
    bx.text(max(r, 0) + (ci[1] - r if ci else 0) + 0.04, i, f"{r:+.0%} a year\n{dt_}", va="center", fontsize=8.5,
            linespacing=1.1)
bx.set_yticks(y, [n.replace(" (all", "\n(all").replace(" on ", "\non ") for n, _, _, _ in rows])
bx.invert_yaxis()
bx.axvline(0, color=AXIS, lw=0.8)
bx.set_xlim(min(0, min(r for _, r, _, _ in rows)) - 0.05, max(r for _, r, _, _ in rows) * 1.75)
bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
bx.xaxis.grid(True)
bx.set_axisbelow(True)
figstyle.panel_title(bx, "Average growth per year, 2020–2025", fontsize=10.5)
_rc.__exit__(None, None, None)
gl, gf = rows[0][1], rows[1][1]
save(fig, "s1_corrected_growth", "AI safety research grows far faster than established fields",
     "AI safety items per year, corrected for classifier error (estimated number truly alignment research, from the "
     "blind-labelled validation sample; bands: 95% bootstrap CI), next to all papers in four arXiv categories "
     "(including cross-lists): machine learning (cs.LG), AI (cs.AI), high-energy theory (hep-th) and algebraic geometry "
     "(math.AG). Left: items per year relative to 2020. Right: average growth per year from a log-linear fit over "
     f"2020–2025 (full years), with the doubling time. AI safety on arXiv doubled about every "
     f"{1 / np.log2(1 + gl):.1f} years and on the forums every {1 / np.log2(1 + gf):.1f} years; hep-th and math.AG "
     "grew by a few percent a year. arXiv counts: arXiv API, December 2026.")

# ---------------------------------------------------------------- precision/recall per era at the locked cutoffs
pr = {}
for src, cut in (("arxiv", 0.8), ("lesswrong", 0.65)):
    for era in ("pre2024", "2024+"):
        ys = [y for y in YEARS if (y >= 2024) == (era == "2024+")]

        def pr_of(pin):
            tp = fn = acc = 0.0
            for k, n in bc.items():
                s, y = k.split("|")
                if not s.startswith(src + ":") or int(y) not in ys:
                    continue
                lo_ = float(s.split(":")[1][:4])
                if lo_ >= cut:
                    tp += n * pin[s]
                    acc += n
                else:
                    fn += n * pin[s]
            return tp / acc, tp / (tp + fn)

        p0 = pr_of({s: v.mean() for s, v in SL.items()})
        dr = np.array([pr_of({s: rng.choice(v, len(v)).mean() for s, v in SL.items()}) for _ in range(300)])
        pr[f"{src}|{era}"] = dict(precision=[round(p0[0], 3), *np.percentile(dr[:, 0], [2.5, 97.5]).round(3).tolist()],
                                  recall=[round(p0[1], 3), *np.percentile(dr[:, 1], [2.5, 97.5]).round(3).tolist()])
STATS["precision_recall_v1"] = pr
rows_ = "".join(f"<tr><td>{k.split('|')[0]}</td><td>{k.split('|')[1]}</td><td>{v['precision'][0]:.2f} "
                f"({v['precision'][1]:.2f}–{v['precision'][2]:.2f})</td><td>{v['recall'][0]:.2f} ({v['recall'][1]:.2f}–"
                f"{v['recall'][2]:.2f})</td></tr>" for k, v in pr.items())
TABLES.append(("Precision and recall by era (Jev v1 at the locked cutoffs; 95% bootstrap CI)",
               f"<table><tr><th>source</th><th>era</th><th>precision</th><th>recall</th></tr>{rows_}</table>"
               "<p class='note'>Forums are calibrated on v1 scores; the headline forum filter is v3, which raised "
               "LessWrong precision from 0.80 to 0.93 at the same recall on the validation test half.</p>"))

# ---------------------------------------------------------------- areas, authors
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
k5, k9 = np.array(KM["5"]), np.array(KM["9"])
LAB = json.load(open("data/annotations/area_names.json"))
L9 = {int(k): v["label"] for k, v in LAB["9"].items()}
ORD5 = sorted(range(5), key=lambda c: -(k5 == c).sum())
parent = {c: collections.Counter(k5[k9 == c]).most_common(1)[0][0] for c in range(9)}
ORD9 = sorted(range(9), key=lambda c: (ORD5.index(parent[c]), -(k9 == c).sum()))
NUM = {c: i + 1 for i, c in enumerate(ORD9)}
assert order == [json.loads(l)["uid"] for l in gzip.open("data/intermediate/embeddings/embed_input.jsonl.gz", "rt")]  # rows align with k-means
assert len(R) == len(k9)
from field_overview.authors import names  # shared cleaner: aliases, handles, org bylines and scrape junk
auth = [names(r["authors"]) if c else [] for r, c in zip(R, CNT)]

ERAS = [("≤ 2022", lambda y: (y > 0) & (y <= 2022)), ("2023–24", lambda y: (y >= 2023) & (y <= 2024)),
        ("2025–26", lambda y: y >= 2025)]


def gini_ci(mask):
    per = np.array(list(collections.Counter(a for i in np.where(mask)[0] for a in auth[i]).values()))
    if len(per) < 5:
        return [np.nan] * 3
    bs = [gini(rng.choice(per, len(per))) for _ in range(B)]
    return [round(gini(per), 3), round(np.percentile(bs, 2.5), 3), round(np.percentile(bs, 97.5), 3)]


G = {}
for c in ORD9:
    G[c] = {"all": gini_ci((k9 == c) & CNT)}
    for en, ef in ERAS:
        G[c][en] = gini_ci((k9 == c) & CNT & ef(year))
G["all"] = {"all": gini_ci(CNT), **{en: gini_ci(CNT & ef(year)) for en, ef in ERAS}}
STATS["gini"] = {(f"{NUM[c]}. {L9[c]}" if c != "all" else "whole corpus"): v for c, v in G.items()}

fig, ax = plt.subplots(figsize=(10, 5.4))
labels = [f"{NUM[c]}. {L9[c]}" for c in ORD9] + ["Whole corpus"]
keys = ORD9 + ["all"]
yy = np.arange(len(keys))
for j, (en, _) in enumerate(ERAS):
    off = (j - 1) * 0.22
    v = np.array([G[k][en] for k in keys], float)
    ax.errorbar(v[:, 0], yy + off, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=5, color=PAL[j],
                elinewidth=1.4, capsize=0, label=en)
ax.set_yticks(yy, labels)
ax.invert_yaxis()
ax.xaxis.grid(True)
ax.set_axisbelow(True)
ax.set_xlabel("Gini coefficient of items per researcher (0 = everyone equal)")
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), title="era")
ax.set_title("How concentrated each area is on a few authors, by era (95% bootstrap CI)")
save(fig, "s2_gini_by_era", "Author concentration (Gini) by area and era",
     "Gini of items per researcher within each k = 9 area, separately for three eras, with 95% CIs from 1,000 "
     "bootstrap resamples of researchers. Duplicates removed; author aliases merged.")

# area shares by era with CI (bootstrap items)
SH = {}
fig, ax = plt.subplots(figsize=(10, 5))
for j, (en, ef) in enumerate(ERAS):
    idx = np.where(CNT & ef(year))[0]
    lab_e = k9[idx]
    pt = np.array([(lab_e == c).mean() for c in ORD9])
    bs = np.array([[(d == c).mean() for c in ORD9] for d in (rng.choice(lab_e, len(lab_e)) for _ in range(B))])
    lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    SH[en] = {f"{NUM[c]}. {L9[c]}": [round(a, 4), round(b, 4), round(d, 4)] for c, a, b, d in zip(ORD9, pt, lo, hi)}
    SH[en]["n"] = int(len(idx))
    off = (j - 1) * 0.22
    ax.errorbar(pt, np.arange(9) + off, xerr=[pt - lo, hi - pt], fmt="o", ms=5, color=PAL[j], elinewidth=1.4,
                label=f"{en} (n = {len(idx):,})")
ax.set_yticks(range(9), [f"{NUM[c]}. {L9[c]}" for c in ORD9])
ax.invert_yaxis()
ax.xaxis.grid(True)
ax.set_axisbelow(True)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("share of the era's items")
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax.set_title("Share of each area by era (95% bootstrap CI)")
STATS["area_share_by_era"] = SH
save(fig, "s3_area_share_by_era", "Area shares by era",
     "Share of each era's headline items in each k = 9 area. Intervals are 95% bootstrap CIs (resampling items); "
     "they are narrow because n is large, so most shifts are real, not noise. Not corrected for per-era classifier "
     "error.")

json.dump(STATS, open("data/output/stats/stats.json", "w"), indent=1, ensure_ascii=False)

# ---------------------------------------------------------------- gallery
g = STATS["growth"]
summary = (f"<p><b>Doubling time 2020–25 (estimated true counts):</b> arXiv {g['arxiv']['doubling_years_2020_2025'][0]} "
           f"years (95% CI {g['arxiv']['doubling_years_2020_2025'][1]}–{g['arxiv']['doubling_years_2020_2025'][2]}); "
           f"LW + AF {g['lesswrong']['doubling_years_2020_2025'][0]} years (95% CI "
           f"{g['lesswrong']['doubling_years_2020_2025'][1]}–{g['lesswrong']['doubling_years_2020_2025'][2]}).</p>")
gt = "<table><tr><th>area</th>" + "".join(f"<th>{e}</th>" for e in ["all"] + [e for e, _ in ERAS]) + "</tr>"
for k, v in STATS["gini"].items():
    gt += f"<tr><td>{html.escape(k)}</td>" + "".join(
        f"<td>{v[e][0]:.2f} ({v[e][1]:.2f}–{v[e][2]:.2f})</td>" for e in ["all"] + [e for e, _ in ERAS]) + "</tr>"
TABLES.append(("Gini by area and era (95% CI)", gt + "</table>"))
cards = "".join(f'<figure><h2>{t}</h2><img src="{f}" loading="lazy"><figcaption>{c}</figcaption></figure>'
                for f, t, c in FIGS)
tabs = "".join(f"<h2>{t}</h2>{h}" for t, h in TABLES)
pathlib.Path("figures/stats_gallery.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>Statistics — AI safety research 2026</title><style>
body{{font-family:system-ui,-apple-system,sans-serif;color:#191919;max-width:1150px;margin:32px auto;padding:0 20px}}
h1{{font-size:22px}} h2{{font-size:16px;margin:24px 0 8px}} figure{{margin:0 0 48px}} img{{max-width:100%;border:1px solid #e7e7e7}}
figcaption,.note{{color:#666;font-size:13px;margin-top:8px}} a{{color:#2370cd}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border-bottom:1px solid #e7e7e7;padding:4px 10px;text-align:left;font-variant-numeric:tabular-nums}}
</style></head><body><h1>Statistics</h1><p><a href="gallery.html">← main gallery</a></p>{summary}{cards}{tabs}</body></html>""")
print("wrote figures/stats_gallery.html")
print(json.dumps({k: STATS["growth"][k]["doubling_years_2020_2025"] for k in STATS["growth"]}),
      json.dumps(STATS["precision_recall_v1"]))
