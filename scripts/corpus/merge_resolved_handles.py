#!/usr/bin/env python3
"""Add the forum handles with a confirmed real name to the author alias table.

Run after author_aliases.py and resolve_handles_evidence.py. Reads data/annotations/author_handles_resolved.csv and, for
every row with status "confirmed", makes the handle an alias of the real name in data/intermediate/corpus/author_aliases.json.
Rows with any other status (pseudonym, probable, unknown) are left alone, so those authors keep their handle.
If the real name is already spelled some way in the corpus (for example on an arXiv paper), that spelling is shown.
"""
import collections
import csv
import json
import re
import unicodedata

from field_overview.data import need

need("data/intermediate/corpus/author_aliases.json", "data/intermediate/corpus/embedded_items.jsonl",
     "data/annotations/author_handles_resolved.csv")

P = "data/intermediate/corpus/author_aliases.json"
al = json.load(open(P))
A, D = al["alias_to_canonical_key"], al["canonical_display"]
norm = lambda n: " ".join(re.sub(r"[^a-z ]+", " ", n.lower()).split())  # same as authors._norm
plain = lambda n: norm(unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode())

spell = collections.defaultdict(collections.Counter)  # accent-free name -> spellings in the corpus
for l in open("data/intermediate/corpus/embedded_items.jsonl"):
    for a in json.loads(l).get("authors") or []:
        if a and " " in a.strip():
            spell[plain(a)][" ".join(a.split())] += 1

n = 0
for r in csv.DictReader(open("data/annotations/author_handles_resolved.csv")):
    hk = norm(r["handle"])
    if r["status"] != "confirmed" or not hk or hk in A or hk in D:
        continue
    name = spell[plain(r["name"])].most_common(1)[0][0] if spell[plain(r["name"])] else r["name"]
    ck = A.get(norm(name), norm(name))
    if ck == hk:
        continue
    A[hk] = ck
    D.setdefault(ck, name)
    n += 1
json.dump(al, open(P, "w"), indent=1)
print(f"added {n} handles; {len(A)} aliases in all")
