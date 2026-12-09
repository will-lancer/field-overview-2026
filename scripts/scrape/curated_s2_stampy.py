"""Stream StampyAI arxiv.jsonl and extract arXiv IDs -> data/raw/arxiv_curated/dl/stampy_ids.json"""
import json, re, urllib.request

from field_overview.data import need

need()

URL = "https://huggingface.co/datasets/StampyAI/alignment-research-dataset/resolve/main/arxiv.jsonl"
OUT = "data/raw/arxiv_curated/dl/stampy_ids.json"
ID = re.compile(r'arxiv\.org/(?:abs|pdf)/([a-z\-]+(?:\.[A-Za-z]{2})?/\d{7}|\d{4}\.\d{4,5})', re.I)
req = urllib.request.Request(URL, headers={"User-Agent": "field-overview-2026 research scraper"})
res, n, keys, bad = {}, 0, set(), 0
with urllib.request.urlopen(req, timeout=300) as r:
    for line in r:
        n += 1
        try: d = json.loads(line)
        except Exception: bad += 1; continue
        if n == 1: print(sorted(d.keys()))
        cand = " ".join(str(d.get(k, "")) for k in ("url", "id", "source_url", "link"))
        m = ID.search(cand)
        if not m:
            bad += 1; continue
        i = re.sub(r'v\d+$', '', m.group(1))
        res[i] = {"title": d.get("title"), "date": d.get("date_published")}
print(n, len(res), "unparsed", bad)
json.dump(res, open(OUT, "w"))
