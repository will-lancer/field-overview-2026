"""Source 1 (Kirchner/moirage curated Zotero CSV, fetched from GitHub; the-eye.eu has an expired TLS cert) and source 4 (local AF posts)."""
import csv, json, re, urllib.request

from field_overview.data import need

need("data/raw/alignmentforum/posts.jsonl")

D = "data/raw/arxiv_curated/dl/"
ID = re.compile(r'arxiv\.org/(?:abs|pdf|html)/((?:[a-z\-]+(?:\.[A-Za-z]{2})?/\d{7})|\d{4}\.\d{4,5})', re.I)
def norm(i): return re.sub(r'v\d+$', '', i.strip().rstrip('.'), flags=re.I).replace('.pdf', '')
csv.field_size_limit(10**9)
rows = list(csv.DictReader(open(D + "ai-alignment-papers.csv", encoding="utf-8")))
s1 = set()
for r in rows:
    for m in ID.findall(r["Url"]): s1.add(norm(m))
s1_abs_only = {norm(x.split('/abs/')[1]) for r in rows for x in [r["Url"]] if "arxiv.org/abs/" in x}
s4 = {}
for l in open("data/raw/alignmentforum/posts.jsonl"):
    d = json.loads(l)
    for m in ID.findall(d.get("text") or ""): s4.setdefault(norm(m), []).append(d["id"])
print("s1", len(s1), "abs-only (repo code rule)", len(s1_abs_only), "s4", len(s4))
json.dump({"s1": sorted(s1), "s4": {k: v[:5] for k, v in s4.items()}}, open(D + "s1_s4_ids.json", "w"))
