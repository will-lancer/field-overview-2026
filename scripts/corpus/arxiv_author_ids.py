#!/usr/bin/env python3
"""Author IDs for the corpus's arXiv papers, from Semantic Scholar, so that different people with the same name
are not counted as one author.

For every arXiv item in the headline corpus, asks the Semantic Scholar batch API for the paper's authors: each
comes with an authorId that Semantic Scholar has already disambiguated (two people called "Yang Liu" get two IDs).
Output: data/intermediate/corpus/arxiv_author_ids.jsonl, one line per paper: {"uid", "authors": [{"authorId", "name"}, ...]}
(authors null if Semantic Scholar does not know the paper). Reruns skip papers already fetched.
Usage: python3 scripts/corpus/arxiv_author_ids.py
"""
import json
import pathlib
import time
import urllib.error
import urllib.request

from field_overview.data import need

need("data/intermediate/corpus/excluded_from_counts.json", "data/intermediate/corpus/embedded_items.jsonl")

OUT = pathlib.Path("data/intermediate/corpus/arxiv_author_ids.jsonl")
URL = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=externalIds,authors.authorId,authors.name"
EXC = set(json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"])
uids = [r["uid"] for r in map(json.loads, open("data/intermediate/corpus/embedded_items.jsonl"))
        if r.get("in_main") and r["source"] == "arxiv" and r["uid"] not in EXC]
done = {json.loads(l)["uid"] for l in open(OUT)} if OUT.exists() else set()
todo = [u for u in uids if u not in done]
print(len(uids), "arXiv papers,", len(todo), "to fetch", flush=True)
with open(OUT, "a") as f:
    for i in range(0, len(todo), 500):
        batch = todo[i:i + 500]
        body = json.dumps({"ids": ["ARXIV:" + u.split(":", 1)[1] for u in batch]}).encode()
        req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json",
                                                              "User-Agent": "corpus-author-ids/1.0"})
        for attempt in range(12):
            try:
                res = json.loads(urllib.request.urlopen(req, timeout=120).read())
                break
            except urllib.error.HTTPError as e:  # 429 = shared rate limit; wait and try again
                print("retry", i, e.code, flush=True)
                time.sleep(20 * (attempt + 1))
            except Exception as e:  # noqa: BLE001
                print("retry", i, e, flush=True)
                time.sleep(20)
        else:
            raise SystemExit(f"gave up at batch {i}")
        assert len(res) == len(batch)
        for u, p in zip(batch, res):
            f.write(json.dumps({"uid": u, "authors": p and p.get("authors")}) + "\n")
        f.flush()
        print(i + len(batch), "/", len(todo), "found", sum(1 for p in res if p), flush=True)
        time.sleep(5)
