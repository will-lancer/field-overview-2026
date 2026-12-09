"""Headline numbers quoted in the paper: one pass over the headline corpus.

Headline corpus = in_main minus excluded_from_counts["in_main"] (duplicates, post-cutoff). Areas: k-means k = 9 on Jasper embeddings,
numbered as in the 3D explorer. Authors: src/field_overview/authors.py (aliases and handles
merged; org bylines and scrape junk dropped), all authors per item. Output: data/output/stats/findings_numbers.json (and a
readable dump on stdout), data/output/authors_main_dataset.csv (items per author in the headline corpus).
Usage: python3 scripts/analysis/findings_numbers.py
"""
import collections
import json
import re
import statistics

from field_overview.data import need

need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/corpus/excluded_from_counts.json",
     "data/intermediate/embeddings/kmeans_labels_jasper.json", "data/annotations/area_names.json")

S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
EXC = set(json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"])
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
LAB = json.load(open("data/annotations/area_names.json"))
from field_overview.authors import names  # shared cleaner: aliases, handles, org bylines and scrape junk

J = [r for r in S if r.get("in_main")]
assert len(J) == len(KM["9"])
k5, k9 = KM["5"], KM["9"]
cnt5 = collections.Counter(k5)
ORD5 = sorted(range(5), key=lambda c: -cnt5[c])
parent = {c: collections.Counter(a for a, b in zip(k5, k9) if b == c).most_common(1)[0][0] for c in range(9)}
cnt9 = collections.Counter(k9)
ORD9 = sorted(range(9), key=lambda c: (ORD5.index(parent[c]), -cnt9[c]))
NAME9 = {c: f"{i + 1}. {LAB['9'][str(c)]['label']}" for i, c in enumerate(ORD9)}
VEN = {"arxiv": "arXiv", "af": "Alignment Forum", "lw": "LessWrong", "blog": "Blogs & orgs", "80k": "80,000 Hours",
       "an": "Alignment Newsletter"}
H = [(r, a9, a5) for r, a9, a5 in zip(J, k9, k5) if r["uid"] not in EXC]
OUT = {"n_headline": len(H)}


def era(y):
    if not y:
        return "undated"
    return "≤ 2022" if y <= 2022 else ("2023–24" if y <= 2024 else "2025–26")


# ---- corpus by venue, and by era
OUT["by_venue"] = dict(collections.Counter(VEN[r["source"]] for r, _, _ in H).most_common())
OUT["by_era"] = dict(collections.Counter(era(r["year"] or 0) for r, _, _ in H))
OUT["share_2025_26"] = round(OUT["by_era"].get("2025–26", 0) / len(H), 3)

# ---- per year, total and by venue group; year-over-year growth
yrs = range(2016, 2027)
per = {y: collections.Counter() for y in yrs}
for r, _, _ in H:
    if r["year"] in per:
        per[r["year"]]["arXiv" if r["source"] == "arxiv" else "forums+blogs"] += 1
OUT["per_year"] = {y: {"total": sum(per[y].values()), **per[y]} for y in yrs}
OUT["yoy_total"] = {y: round(OUT["per_year"][y]["total"] / OUT["per_year"][y - 1]["total"], 2) for y in yrs if y > 2016}
OUT["yoy_arxiv"] = {y: round(per[y]["arXiv"] / max(per[y - 1]["arXiv"], 1), 2) for y in yrs if y > 2016}
OUT["yoy_forums"] = {y: round(per[y]["forums+blogs"] / max(per[y - 1]["forums+blogs"], 1), 2) for y in yrs if y > 2016}
OUT["arxiv_share_by_year"] = {y: round(per[y]["arXiv"] / max(sum(per[y].values()), 1), 3) for y in yrs}

# ---- areas: sizes, shares, venue mix, area mix per venue, per-year growth
OUT["area9"] = {NAME9[c]: sum(1 for _, a, _ in H if a == c) for c in ORD9}
vm = collections.defaultdict(collections.Counter)
for r, a, _ in H:
    vm[NAME9[a]][VEN[r["source"]]] += 1
OUT["venue_mix_per_area"] = {k: {v: round(n / sum(c.values()), 3) for v, n in c.most_common()} for k, c in vm.items()}
am = collections.defaultdict(collections.Counter)
for r, a, _ in H:
    am[VEN[r["source"]]][NAME9[a]] += 1
OUT["area_mix_per_venue"] = {v: {k: round(n / sum(c.values()), 3) for k, n in c.most_common()} for v, c in am.items()}
ay = collections.defaultdict(collections.Counter)
for r, a, _ in H:
    ay[NAME9[a]][r["year"]] += 1
OUT["area_per_year"] = {k: {y: c[y] for y in range(2018, 2027)} for k, c in ay.items()}
OUT["top_area_by_year"] = {y: max(ay, key=lambda k: ay[k][y]) for y in range(2016, 2027)}

# ---- authors
items_per = collections.Counter()
per_area = collections.defaultdict(collections.Counter)
per_era = collections.defaultdict(collections.Counter)
nauth = collections.defaultdict(list)
for r, a, _ in H:
    au = names(r["authors"])
    nauth[VEN[r["source"]]].append(len(r["authors"] or []))
    for x in set(au):
        items_per[x] += 1
        per_area[NAME9[a]][x] += 1
        per_era[era(r["year"] or 0)][x] += 1
vals = list(items_per.values())
OUT["authors"] = {"distinct": len(items_per), "share_lt5": round(sum(v < 5 for v in vals) / len(vals), 3),
                  "share_1": round(sum(v == 1 for v in vals) / len(vals), 3), "n_ge60": sum(v >= 60 for v in vals),
                  "max": max(vals), "top15": items_per.most_common(15)}
OUT["top_per_area"] = {k: per_area[k].most_common(5) for k in OUT["area9"]}
OUT["top_per_era"] = {e: per_era[e].most_common(8) for e in ("≤ 2022", "2023–24", "2025–26")}
OUT["authors_per_item"] = {v: {"median": statistics.median(x), "mean": round(statistics.mean(x), 2),
                               "single": round(sum(n == 1 for n in x) / len(x), 3), "max": max(x), "n": len(x)}
                           for v, x in nauth.items()}
# headline author table (the older data/intermediate/corpus/authors.csv is the alias-building table over all scraped rows)
import csv
yrs_of = collections.defaultdict(list)
ven_of = collections.defaultdict(collections.Counter)
for r, _, _ in H:
    for x in names(r["authors"]):
        if r["year"]:
            yrs_of[x].append(r["year"])
        ven_of[x][VEN[r["source"]]] += 1
with open("data/output/authors_main_dataset.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["author", "items", "first_year", "last_year", "venues"])
    for x, n in items_per.most_common():
        y = yrs_of[x]
        w.writerow([x, n, min(y) if y else "", max(y) if y else "",
                    "; ".join(f"{v} {k}" for v, k in ven_of[x].most_common())])
OUT["undated_note"] = ("items without a date are counted in totals, venue and area shares and author counts, but in no "
                       "year or era")
json.dump(OUT, open("data/output/stats/findings_numbers.json", "w"), indent=1, ensure_ascii=False)
for k, v in OUT.items():
    print(f"## {k}\n{json.dumps(v, ensure_ascii=False)}\n")
