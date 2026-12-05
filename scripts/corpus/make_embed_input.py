#!/usr/bin/env python3
"""Write data/embeddings/embed_input.jsonl.gz: every item in either corpus version (in_jev or in_kirchner), with current flags.
Row order is stable: items already in data/embeddings/uids.json keep their position (even if no longer in either
version, so existing embedding rows stay aligned); new items are appended. Prints how many rows need embedding."""
import gzip
import json
import pathlib

uids = json.loads(pathlib.Path("data/embeddings/uids.json").read_text()) if pathlib.Path("data/embeddings/uids.json").exists() else []
rows = {}
for l in open("data/corpus/corpus.jsonl"):
    r = json.loads(l)
    rows[r["uid"]] = r
have = set(uids)
new = [u for u, r in rows.items() if (r["in_jev"] or r["in_kirchner"]) and u not in have]
order = uids + new
keep = ("uid", "source", "title", "text", "year", "in_jev", "in_kirchner", "jev_added", "short", "tags")
with gzip.open("data/embeddings/embed_input.jsonl.gz", "wt") as f:
    for u in order:
        r = rows[u]
        f.write(json.dumps({k: r.get(k) for k in keep}, ensure_ascii=False) + "\n")
print(json.dumps({"n_rows": len(order), "already_embedded": len(uids), "to_embed": len(new)}))
