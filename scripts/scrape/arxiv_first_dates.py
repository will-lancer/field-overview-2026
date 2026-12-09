#!/usr/bin/env python3
"""First-submission (v1) dates for the arXiv papers in the corpus, from the arXiv API (`published`).

The OAI-PMH harvest (harvest_arxiv_oai.py) stores `created`, which for a revised paper is the date of its latest
version, not of its first. build_corpus.py uses the dates written here instead.

Input: data/intermediate/embeddings/uids.json (the arXiv papers in either corpus version).
Output: data/raw/arxiv_sweep/first_dates.json {arxiv_id: "YYYY-MM-DD"}. Resumable: rerun to fetch what is missing.
Usage: python3 scripts/scrape/arxiv_first_dates.py
"""
import json
import pathlib
import re
import time
import urllib.request

from field_overview.data import need

need("data/intermediate/embeddings/uids.json")

OUT = pathlib.Path("data/raw/arxiv_sweep/first_dates.json")
BATCH = 200
ids = sorted(u.split(":", 1)[1] for u in json.load(open("data/intermediate/embeddings/uids.json")) if u.startswith("arxiv:"))
res = json.load(open(OUT)) if OUT.exists() else {}
todo = [i for i in ids if i not in res]
print(len(ids), "arXiv papers,", len(todo), "to fetch", flush=True)
ENTRY = re.compile(r"<entry>.*?</entry>", re.S)
for s in range(0, len(todo), BATCH):
    batch = todo[s:s + BATCH]
    url = f"https://export.arxiv.org/api/query?id_list={','.join(batch)}&max_results={len(batch)}"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "arxiv-first-dates/1.0"})
            txt = urllib.request.urlopen(req, timeout=120).read().decode()
            got = {}
            for e in ENTRY.findall(txt):
                i = re.search(r"<id>https?://arxiv\.org/abs/(.+?)(?:v\d+)?</id>", e)
                p = re.search(r"<published>(\d{4}-\d{2}-\d{2})", e)
                if i and p:
                    got[i.group(1)] = p.group(1)
            if len(got) < 0.9 * len(batch):
                raise RuntimeError(f"only {len(got)} of {len(batch)} entries")
            break
        except Exception as e:  # noqa: BLE001
            print("retry", s, e, flush=True)
            time.sleep(15 * (attempt + 1))
    else:
        continue
    res.update({i: got[i] for i in batch if i in got})
    OUT.write_text(json.dumps(res, indent=0, sort_keys=True))
    print(s + len(batch), "/", len(todo), flush=True)
    time.sleep(3)
print("have", len(res), "missing", len([i for i in ids if i not in res]))
