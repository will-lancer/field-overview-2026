"""Fetch arXiv metadata (id_list, 100/call, >=3 s apart) for IDs listed in a JSON file; cache in data/raw/arxiv_curated/dl/meta_cache.jsonl.
usage: curated_meta.py ids.json   (ids.json = list of IDs)"""
import json, os, re, sys, time, urllib.request, urllib.error
import xml.etree.ElementTree as ET

from field_overview.data import need

need()

D = "data/raw/arxiv_curated/dl/"
CACHE = D + "meta_cache.jsonl"
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
def load():
    c = {}
    if os.path.exists(CACHE):
        for l in open(CACHE): d = json.loads(l); c[d["arxiv_id"]] = d
    return c
def fetch(batch):
    url = "https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(batch)
    for att in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "field-overview-2026 research scraper"})
            with urllib.request.urlopen(req, timeout=120) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503): time.sleep(30 * (att + 1)); continue
            raise
        except Exception: time.sleep(10)
    raise RuntimeError("arXiv API failed")
def parse(xml):
    out = {}
    for e in ET.fromstring(xml).findall("a:entry", NS):
        eid = e.find("a:id", NS).text
        if "/api/errors" in eid: continue
        i = re.sub(r'v\d+$', '', eid.split("/abs/")[1])
        out[i] = {"arxiv_id": i, "title": " ".join(e.find("a:title", NS).text.split()),
                  "abstract": " ".join((e.find("a:summary", NS).text or "").split()),
                  "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)],
                  "categories": [c.get("term") for c in e.findall("a:category", NS)],
                  "date": e.find("a:published", NS).text[:10]}
    return out
if __name__ == "__main__":
    ids = json.load(open(sys.argv[1])); cache = load()
    todo = [i for i in ids if i not in cache]
    missing = set(json.load(open(D + "meta_missing.json"))) if os.path.exists(D + "meta_missing.json") else set()
    todo = [i for i in todo if i not in missing]
    print(len(ids), "ids;", len(todo), "to fetch", flush=True)
    for k in range(0, len(todo), 100):
        b = todo[k:k + 100]; t0 = time.time()
        got = parse(fetch(b))
        with open(CACHE, "a") as f:
            for d in got.values(): f.write(json.dumps(d) + "\n")
        for i in b:
            if i not in got: missing.add(i)
        json.dump(sorted(missing), open(D + "meta_missing.json", "w"))
        print(k, len(got), "of", len(b), flush=True)
        time.sleep(max(0, 3.2 - (time.time() - t0)))
