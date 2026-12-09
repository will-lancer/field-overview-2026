#!/usr/bin/env python3
"""Robustness of the headline numbers to the classifier cutoffs.

Recomputes the paper's main numbers on the main dataset with stricter Jev cutoffs: the arXiv cutoff alone, the
cutoff for everything else alone, and both together. Areas are the k = 9 areas of the paper (not re-clustered).
Only stricter cutoffs are swept, because items below the paper's cutoffs (0.8 arXiv, 0.65 everything else) were
never embedded. Output: data/output/stats/cutoff_sweep.json and a table on stdout.
Usage: python3 scripts/analysis/cutoff_sweep.py
"""
import collections
import json

from field_overview.authors import names  # shared cleaner: aliases, handles, org bylines and scrape junk

from field_overview.data import need

need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/corpus/excluded_from_counts.json",
     "data/intermediate/embeddings/kmeans_labels_jasper.json", "data/annotations/area_names.json")

S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
EXC = set(json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"])
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]["9"]
LAB = json.load(open("data/annotations/area_names.json"))["9"]
EMPIRICAL = {"LLM behavior & alignment evals", "Preference learning & RLHF", "Mechanistic interpretability",
             "Jailbreaks & adversarial attacks", "Agent safety & AI control"}
J = [r for r in S if r.get("in_main")]
assert len(J) == len(KM)
for r, a in zip(J, KM):
    r["area"] = LAB[str(a)]["label"]
H = [r for r in J if r["uid"] not in EXC and r.get("year")]  # dated main-dataset items


def numbers(R):
    year = collections.Counter(int(r["year"]) for r in R)
    r26 = [r for r in R if int(r["year"]) == 2026]
    r22 = [r for r in R if int(r["year"]) == 2022]
    first, count, recent = {}, collections.Counter(), set()
    for r in R:
        for a in names(r["authors"]):
            first[a] = min(first.get(a, 9999), int(r["year"]))
            count[a] += 1
            if int(r["year"]) >= 2025:
                recent.add(a)
    pct = lambda x, n: round(100 * x / n, 1)
    return {"items": len(R),
            "growth_per_year_pct": round(100 * ((year[2026] / year[2022]) ** 0.25 - 1), 1),
            "share_2026_pct": pct(year[2026], len(R)),
            "share_2025_26_pct": pct(year[2025] + year[2026], len(R)),
            "empirical_2026_pct": pct(sum(r["area"] in EMPIRICAL for r in r26), len(r26)),
            "arxiv_2026_pct": pct(sum(r["source"] == "arxiv" for r in r26), len(r26)),
            "arxiv_2022_pct": pct(sum(r["source"] == "arxiv" for r in r22), len(r22)),
            "first_time_authors_2025_26_pct": pct(sum(first[a] >= 2025 for a in recent), len(recent)),
            "authors_under_5_pct": pct(sum(v < 5 for v in count.values()), len(count))}


def keep(arxiv, other):
    return [r for r in H if r["classifier_score"] >= (arxiv if r["source"] == "arxiv" else other)]


SWEEPS = {"arxiv_only": [(t, 0.65) for t in (0.8, 0.85, 0.9, 0.95)],
          "other_only": [(0.8, t) for t in (0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)],
          "both": [(0.8, 0.65), (0.9, 0.8), (0.95, 0.9)]}
out = {name: [{"arxiv_cutoff": a, "other_cutoff": o, **numbers(keep(a, o))} for a, o in grid]
       for name, grid in SWEEPS.items()}
json.dump(out, open("data/output/stats/cutoff_sweep.json", "w"), indent=1)
cols = [k for k in out["both"][0] if k not in ("arxiv_cutoff", "other_cutoff")]
for name, rows in out.items():
    print(f"\n{name}\n" + "arxiv other " + " ".join(c.replace("_pct", "") for c in cols))
    for r in rows:
        print(f"{r['arxiv_cutoff']:<5} {r['other_cutoff']:<5} " + " ".join(f"{r[c]:>{len(c.replace('_pct', ''))}}" for c in cols))
