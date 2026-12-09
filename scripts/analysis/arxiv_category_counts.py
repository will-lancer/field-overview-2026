#!/usr/bin/env python3
"""Yearly arXiv submission counts for reference categories (hep-th, math.AG, cs.AI, cs.LG), to compare the alignment
field's doubling time with established fields, and for the union of cs.AI, cs.LG, cs.CL and cs.CY (the categories the
corpus sweeps), to get the share of those papers that is AI safety. Counts include cross-lists (arXiv API `cat:` query); 2026 runs to
30 November, like the corpus. Output: data/output/stats/arxiv_category_counts.json. Usage: python3 scripts/analysis/arxiv_category_counts.py"""
import json
import pathlib
import re
import time
import urllib.request

from field_overview.data import need

need()

UNION = "cs.AI|LG|CL|CY"  # papers in any of the four categories the corpus sweeps, each counted once
CATS = ["hep-th", "math.AG", "cs.AI", "cs.LG", UNION]
OUT = pathlib.Path("data/output/stats/arxiv_category_counts.json")
res = json.load(open(OUT)) if OUT.exists() else {}
for cat in CATS:
    for y in range(2014, 2027):
        if str(y) in res.get(cat, {}):
            continue
        end = "202611302359" if y == 2026 else f"{y}12312359"
        sel = "%28cat:cs.AI+OR+cat:cs.LG+OR+cat:cs.CL+OR+cat:cs.CY%29" if cat == UNION else f"cat:{cat}"
        q = f"{sel}+AND+submittedDate:[{y}01010000+TO+{end}]"
        url = f"https://export.arxiv.org/api/query?search_query={q}&max_results=1"
        for attempt in range(4):
            try:
                txt = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "field-overview-stats/1.0"}),
                                             timeout=60).read().decode()
                n = int(re.search(r"<opensearch:totalResults[^>]*>(\d+)<", txt).group(1))
                break
            except Exception as e:  # noqa: BLE001
                print("retry", cat, y, e)
                time.sleep(10)
        else:
            continue
        res.setdefault(cat, {})[str(y)] = n
        print(cat, y, n, flush=True)
        OUT.write_text(json.dumps(res, indent=1))
        time.sleep(3)
