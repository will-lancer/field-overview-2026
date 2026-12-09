#!/usr/bin/env python3
"""Write two small files, so that the venue and theory figures do not have to read the whole 1 GB corpus.
Run it again whenever build_corpus.py has been run.
Usage: uv run python scripts/corpus/make_main_items.py
Outputs:
  data/intermediate/corpus/main_items.jsonl          the items of the main dataset (ID, source, date, title)
  data/intermediate/corpus/venue_month_totals.json   LessWrong and Alignment Forum posts per month, on any topic"""
import collections
import json

from field_overview.data import need

need("data/intermediate/corpus/corpus.jsonl")

tot = collections.Counter()
with open("data/intermediate/corpus/main_items.jsonl", "w") as f:
    for l in open("data/intermediate/corpus/corpus.jsonl"):
        r = json.loads(l)
        if r["source"] in ("lw", "af") and not r.get("short") and r.get("date"):
            tot[f'{r["source"]}|{r["date"][:7]}'] += 1
        if r["in_main"]:
            f.write(json.dumps({k: r.get(k) for k in ("uid", "source", "date", "year", "title")}) + "\n")
open("data/intermediate/corpus/venue_month_totals.json", "w").write(json.dumps(tot))
print("wrote main_items.jsonl and venue_month_totals.json")
