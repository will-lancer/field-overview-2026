#!/usr/bin/env python3
"""Slim copy of the embedded union (in_main or in_replication), in embedding row order, for fast analysis.
Output: data/intermediate/corpus/embedded_items.jsonl (one row per row of data/intermediate/embeddings/emb_jasper.npy)."""
import json

from field_overview.data import need

need("data/intermediate/embeddings/uids.json", "data/intermediate/corpus/corpus.jsonl")

uids = json.load(open("data/intermediate/embeddings/uids.json"))
pos = {u: i for i, u in enumerate(uids)}
out = [None] * len(uids)
KEEP = ("uid", "source", "title", "date", "year", "authors", "url", "in_main", "in_replication", "added_by_classifier", "curated",
        "short", "dup_of", "classifier_score", "karma", "seed_source")
for l in open("data/intermediate/corpus/corpus.jsonl"):
    r = json.loads(l)
    i = pos.get(r["uid"])
    if i is not None:
        out[i] = {k: r.get(k) for k in KEEP}
missing = sum(o is None for o in out)
with open("data/intermediate/corpus/embedded_items.jsonl", "w") as f:
    for u, o in zip(uids, out):
        f.write(json.dumps(o or {"uid": u, "missing": True}, ensure_ascii=False) + "\n")
print("rows", len(out), "missing", missing)
