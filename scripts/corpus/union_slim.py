#!/usr/bin/env python3
"""Slim copy of the embedded union (in_jev or in_kirchner), in embedding row order, for fast analysis.
Output: data/corpus/union_slim.jsonl (one row per row of data/embeddings/emb_jasper.npy)."""
import json
uids = json.load(open("data/embeddings/uids.json"))
pos = {u: i for i, u in enumerate(uids)}
out = [None] * len(uids)
KEEP = ("uid", "source", "title", "date", "year", "authors", "url", "in_jev", "in_kirchner", "jev_added", "curated",
        "short", "dup_of", "jev_p", "score", "seed_source")
for l in open("data/corpus/corpus.jsonl"):
    r = json.loads(l)
    i = pos.get(r["uid"])
    if i is not None:
        out[i] = {k: r.get(k) for k in KEEP}
missing = sum(o is None for o in out)
with open("data/corpus/union_slim.jsonl", "w") as f:
    for u, o in zip(uids, out):
        f.write(json.dumps(o or {"uid": u, "missing": True}, ensure_ascii=False) + "\n")
print("rows", len(out), "missing", missing)
