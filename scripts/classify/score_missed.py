#!/usr/bin/env python3
"""Score the corpus items the overnight sweep missed, with prompt v1: curated-list papers outside the sweep,
and Alignment Newsletter summaries (title + summary text). Writes data/intermediate/scores/{curated_extra,an}_scores.jsonl."""
import json
import pathlib
from concurrent.futures import ThreadPoolExecutor

from field_overview import jev  # noqa: E402

from field_overview.data import need

need("data/intermediate/scores/", "data/raw/arxiv_curated/", "data/raw/alignment_newsletter/summaries.jsonl")

sw = {json.loads(l)["id"] for l in open("data/intermediate/scores/arxiv_scores.jsonl")}
dl = {json.loads(l)["arxiv_id"] for l in open("data/raw/arxiv_curated/dl/classifier_scores.jsonl")}
jobs = {"curated_extra": [], "an": []}
for l in open("data/raw/arxiv_curated/curated.jsonl"):
    r = json.loads(l)
    if r["arxiv_id"] not in sw and r["arxiv_id"] not in dl:
        jobs["curated_extra"].append((r["arxiv_id"], r["title"], r["abstract"] or ""))
for l in open("data/raw/alignment_newsletter/summaries.jsonl"):
    r = json.loads(l)
    jobs["an"].append((r["id"], r["title"] or "", (r["summary_text"] or "")[:3000]))
key, tokens = jev.api_key(), 0
for name, items in jobs.items():
    out = pathlib.Path(f"data/intermediate/scores/{name}_scores.jsonl")
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [it for it in items if it[0] not in done]
    with ThreadPoolExecutor(8) as ex, out.open("a") as fh:
        for it, (p, u) in zip(todo, ex.map(lambda it: jev.classify(it[1], it[2], key), todo)):
            fh.write(json.dumps({"id": it[0], "classifier_score": round(p, 4)}) + "\n")
            tokens += u.get("input_tokens", 0)
    print(name, len(todo), "scored")
print(f"{tokens:,} tokens = ${tokens * 0.042 / 1e6:.3f}")
