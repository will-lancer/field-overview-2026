#!/usr/bin/env python3
"""Evidence for who is behind each forum handle, from sources the person published themselves.

Step 1 (this script): for every LessWrong / Alignment Forum author in the headline corpus, fetch the public
LessWrong profile (username, display name, the "full name" field, bio, job title, organisation, links).
Output: local/author_handles/profiles.jsonl, one line per forum user id. Reruns skip users already fetched.
Usage: python3 scripts/corpus/resolve_handles.py
"""
import json
import pathlib
import subprocess
import time

from field_overview.data import need

need("data/intermediate/corpus/excluded_from_counts.json", "data/intermediate/corpus/embedded_items.jsonl",
     "data/raw/lesswrong/posts.jsonl", "data/raw/alignmentforum/posts.jsonl")

OUT = pathlib.Path("local/author_handles/profiles.jsonl")
EXC = set(json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"])
keep = {r["uid"] for r in map(json.loads, open("data/intermediate/corpus/embedded_items.jsonl"))
        if r.get("in_main") and r["uid"] not in EXC and r["source"] in ("lw", "af")}
ids = {}  # LessWrong user id -> author string as it appears in the corpus
for f in ("data/raw/lesswrong/posts.jsonl", "data/raw/alignmentforum/posts.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if f"lw:{r['id']}" in keep or f"af:{r['id']}" in keep:
            for a, i in zip(r.get("authors") or [], r.get("author_ids") or []):
                if a and i:
                    ids[i] = a
done = {json.loads(l)["id"] for l in open(OUT)} if OUT.exists() else set()
todo = [i for i in ids if i not in done]
print(len(ids), "forum users,", len(todo), "to fetch", flush=True)
FIELDS = ("username displayName slug fullName htmlBio website githubProfileURL linkedinProfileURL "
          "twitterProfileURL blueskyProfileURL jobTitle organization")
with open(OUT, "a") as f:
    for s in range(0, len(todo), 40):
        batch = todo[s:s + 40]
        q = "{" + " ".join(f'u{n}: user(input:{{selector:{{_id:"{i}"}}}}){{ result{{ {FIELDS} }} }}'
                           for n, i in enumerate(batch)) + "}"
        for attempt in range(5):
            out = subprocess.run(["curl", "-s", "-m", "60", "https://www.lesswrong.com/graphql", "-H",
                                  "Content-Type: application/json", "-H", "User-Agent: Mozilla/5.0", "--data",
                                  json.dumps({"query": q})], capture_output=True, text=True).stdout
            try:
                data = json.loads(out)["data"]
                break
            except Exception:  # noqa: BLE001
                print("retry", s, out[:200], flush=True)
                time.sleep(15)
        else:
            raise SystemExit(f"gave up at {s}")
        for n, i in enumerate(batch):
            f.write(json.dumps({"id": i, "corpus_name": ids[i], **((data.get(f"u{n}") or {}).get("result") or {})}) + "\n")
        f.flush()
        print(s + len(batch), "/", len(todo), flush=True)
        time.sleep(1)
