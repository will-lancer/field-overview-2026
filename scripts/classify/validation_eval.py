#!/usr/bin/env python3
"""Score Jev against the blind Sonnet labels (data/annotations/classifier_check/labels_sonnet/*.csv + key.jsonl).

For arXiv and LW, the sample is stratified by Jev score band. Each stratum's share labelled "in" is
weighted by its population size, which gives the estimated number of true positives in every band.
From those we get precision and recall at each band-edge cutoff, with 95% bootstrap CIs (resampled
within strata). Also reports precision before 2024 vs from 2024, the blogs/80k checks, and the
Kirchner curated-list stratum.
"""
import collections
import csv
import glob
import json
import random
import sys

from field_overview.data import need

need("data/annotations/classifier_check/labels_sonnet/", "data/annotations/classifier_check/key.jsonl")

random.seed(0)
LABELS = sys.argv[1] if len(sys.argv) > 1 else "data/annotations/classifier_check/labels_sonnet"
key = {json.loads(l)["item"]: json.loads(l) for l in open("data/annotations/classifier_check/key.jsonl")}
lab = {}
for f in sorted(glob.glob(f"{LABELS}/batch_*.csv")):
    for r in csv.DictReader(open(f)):
        lab[r["item"]] = r
print(f"labelled {len(lab)} / {len(key)}")

strata = collections.defaultdict(list)  # stratum -> list of 0/1
pop = {}
for it, k in key.items():
    if it in lab:
        strata[k["stratum"]].append(1 if lab[it]["label"].strip() == "in" else 0)
        pop[k["stratum"]] = k["stratum_pop"]


def lo_of(s):  # "arxiv:0.65-0.80:pre2024" -> 0.65
    return float(s.split(":")[1].split("-")[0])


def estimate(src, st):
    """Return {cutoff: (precision, recall, n_accepted_est_true)} from per-stratum P(in) dict st."""
    keys = [s for s in st if s.startswith(src + ":")]
    tp_band = {s: pop[s] * st[s] for s in keys}
    total_true = sum(tp_band.values())
    out = {}
    for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.9):
        acc = [s for s in keys if lo_of(s) >= c - 1e-9]
        n_acc = sum(pop[s] for s in acc)
        tp = sum(tp_band[s] for s in acc)
        out[c] = (tp / n_acc, tp / total_true if total_true else float("nan"), tp)
    return out


point = {s: sum(v) / len(v) for s, v in strata.items()}
boots = []
for _ in range(2000):
    boots.append({s: sum(random.choices(v, k=len(v))) / len(v) for s, v in strata.items()})

for src in ("arxiv", "lesswrong"):
    if not any(s.startswith(src) for s in strata):
        continue
    print(f"\n== {src} ==   per band: P(in) [n]")
    for s in sorted((s for s in strata if s.startswith(src)), key=lambda s: (-lo_of(s), s)):
        print(f"  {s:32s} {point[s]:.2f}  [n={len(strata[s])}, pop={pop[s]}]")
    est = estimate(src, point)
    bs = [estimate(src, b) for b in boots]
    print("  cutoff  precision (95% CI)     recall (95% CI)        est. true papers kept / total")
    tot = sum(pop[s] * point[s] for s in strata if s.startswith(src))
    for c, (p, r, tp) in est.items():
        pc = sorted(b[c][0] for b in bs); rc = sorted(b[c][1] for b in bs)
        print(f"  {c:.2f}    {p:.2f} ({pc[50]:.2f}-{pc[1949]:.2f})       {r:.2f} ({rc[50]:.2f}-{rc[1949]:.2f})"
              f"       {tp:,.0f} / {tot:,.0f}")
    for era in ("pre2024", "2024+"):
        ks = [s for s in strata if s.startswith(src) and s.endswith(era)]
        n_acc = sum(pop[s] for s in ks)
        if n_acc:
            print(f"  precision >=0.65, {era}: {sum(pop[s] * point[s] for s in ks) / n_acc:.2f}")

for s in sorted(strata):
    if s.split(":")[0] in ("blogs", "80000hours", "kirchner_l0"):
        print(f"{s:24s} P(in) {point[s]:.2f}  [n={len(strata[s])}]")
