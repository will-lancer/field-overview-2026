#!/usr/bin/env python3
"""Rescore non-arXiv corpus items (LW, AF, blogs, 80k, AN) with prompt v3 (v1 + genre rule: newsletters, roundups,
announcements and community posts are out). Only items with v1 score >= 0.4 are rescored; the rest stay out.
arXiv keeps its v1 scores (v3 changes nothing there that matters: papers are not newsletters).
Input text is exactly what v1 saw (title + text[:3000] from corpus.jsonl). Output: data/intermediate/scores/nonarxiv_prompt_v3_scores.jsonl."""
import json
import pathlib
from concurrent.futures import ThreadPoolExecutor

from field_overview import jev  # noqa: E402

from field_overview.data import need

need("data/intermediate/corpus/corpus.jsonl")

OUT = pathlib.Path("data/intermediate/scores/nonarxiv_prompt_v3_scores.jsonl")
todo = []
for l in open("data/intermediate/corpus/corpus.jsonl"):
    r = json.loads(l)
    if r["source"] != "arxiv" and r.get("classifier_score") is not None and r["classifier_score"] >= 0.4:
        todo.append((r["uid"], r["title"] or "", r["text"] or ""))
done = {json.loads(l)["uid"] for l in OUT.open()} if OUT.exists() else set()
todo = [t for t in todo if t[0] not in done]
key, tokens, n = jev.api_key(), 0, 0
with ThreadPoolExecutor(16) as ex, OUT.open("a") as fh:
    for t, (p, u) in zip(todo, ex.map(lambda t: jev.classify(t[1], t[2], key, question=jev.QUESTION_V3), todo)):
        fh.write(json.dumps({"uid": t[0], "classifier_score_v3": round(p, 4)}) + "\n")
        tokens += u.get("input_tokens", 0)
        n += 1
        if n % 2000 == 0:
            print(n, f"${tokens * 0.042 / 1e6:.2f}", flush=True)
print(f"done {n}; {tokens:,} tokens = ${tokens * 0.042 / 1e6:.3f}", flush=True)
