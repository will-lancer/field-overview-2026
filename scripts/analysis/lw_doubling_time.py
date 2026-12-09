#!/usr/bin/env python3
"""Doubling time of AI safety posts on LessWrong alone and on the Alignment Forum alone.

stats.py reports one doubling time for LessWrong and the Alignment Forum together. This script uses the same method
(error-corrected counts per year from the validation sample, log-linear fit over 2020-2025, bootstrap of labels
within strata for the 95% CI) but counts each forum separately. The validation strata are shared by the two forums,
so both use the same P(in) per score band. The combined number is printed as a check against stats.py.
Needs data/intermediate/corpus/corpus.jsonl (not in git, see the README). Output: data/output/stats/lw_doubling_time.json.
Usage: uv run python scripts/analysis/lw_doubling_time.py
"""
import collections
import csv
import glob
import json

import numpy as np

from field_overview.data import need

need("data/intermediate/corpus/corpus.jsonl", "data/annotations/classifier_check/key.jsonl",
     "data/annotations/classifier_check/labels_opus/")

EDGES = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.9, 1.0001]
BN = ["0.00-0.10", "0.10-0.20", "0.20-0.30", "0.30-0.40", "0.40-0.50", "0.50-0.65", "0.65-0.80", "0.80-0.90",
      "0.90-1.00"]
YEARS = np.arange(2020, 2026)  # full years, as in stats.py
B = 1000
rng = np.random.default_rng(0)


def stratum(p, year):
    b = BN[np.searchsorted(EDGES, p, side="right") - 1]
    if float(b[:4]) >= 0.65:
        b += ":2024+" if year >= 2024 else ":pre2024"
    return f"lesswrong:{b}"


# items per (stratum, year), for each forum
bc = {"lw": collections.Counter(), "af": collections.Counter()}
for l in open("data/intermediate/corpus/corpus.jsonl"):
    r = json.loads(l)
    y = int(r.get("year") or 0)
    if (r.get("date") or "") > "2026-11-30":
        continue
    if r["source"] in bc and not r.get("short") and r.get("classifier_score_v1") is not None:
        bc[r["source"]][(stratum(r["classifier_score_v1"], y), y)] += 1
bc["lw+af"] = bc["lw"] + bc["af"]

# validation labels per stratum
key = {json.loads(l)["item"]: json.loads(l) for l in open("data/annotations/classifier_check/key.jsonl")}
lab = {}
for f in sorted(glob.glob("data/annotations/classifier_check/labels_opus/batch_*.csv")):
    for r in csv.DictReader(open(f)):
        lab[r["item"]] = 1 if r["label"].strip() == "in" else 0
SL = collections.defaultdict(list)
for it, k in key.items():
    if it in lab and k["source"] == "lesswrong":
        SL[k["stratum"]].append(lab[it])
SL = {s: np.array(v) for s, v in SL.items()}


def est_true(counts, pin):
    return np.array([sum(n * pin[s] for (s, y), n in counts.items() if y == yy) for yy in YEARS])


def doubling(v):
    return 1 / np.polyfit(YEARS, np.log2(np.maximum(v, 1)), 1)[0]


OUT = {}
for name, counts in bc.items():
    est = est_true(counts, {s: v.mean() for s, v in SL.items()})
    dts = [doubling(est_true(counts, {s: rng.choice(v, len(v)).mean() for s, v in SL.items()})) for _ in range(B)]
    OUT[name] = {"years": YEARS.tolist(), "est": est.round(1).tolist(),
                 "doubling_years_2020_2025": [round(doubling(est), 2), round(np.percentile(dts, 2.5), 2),
                                              round(np.percentile(dts, 97.5), 2)]}
    d = OUT[name]["doubling_years_2020_2025"]
    print(f"{name:6s} doubling time 2020-25: {d[0]} y (95% CI {d[1]}-{d[2]})")
json.dump(OUT, open("data/output/stats/lw_doubling_time.json", "w"), indent=1)
