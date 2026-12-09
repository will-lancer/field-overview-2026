"""Assemble curated.jsonl, candidates_rejected.jsonl, meta.json."""
import json, collections

from field_overview.data import need

need("data/raw/arxiv_curated/")

D = "data/raw/arxiv_curated/"
L = D + "dl/"
a = json.load(open(L + "s1_s4_ids.json")); st = json.load(open(L + "stampy_ids.json"))
sh = json.load(open(L + "shallow_ids.json")); labs = json.load(open(L + "labs_raw.json"))
meta = {}
for l in open(L + "meta_cache.jsonl"): d = json.loads(l); meta[d["arxiv_id"]] = d
jev = {}
for l in open(L + "classifier_scores.jsonl"): d = json.loads(l); jev[d["arxiv_id"]] = d["classifier_score"]
src = collections.defaultdict(set)
for i in a["s1"]: src[i].add("kirchner2022_level0")
for i in st: src[i].add("stampyai_arxiv")
for yr, ids in sh["editions"].items():
    for i in ids: src[i].add(f"shallow_review_{yr}")
for i in a["s4"]: src[i].add("alignmentforum_links")
for org, o in labs.items():
    for i in o["ids"]: src[i].add(f"lab_{org}")
CUR = lambda s: s.startswith(("kirchner", "stampy", "shallow"))
acc, rej, nometa = [], [], []
for i, s in sorted(src.items()):
    if i not in meta: nometa.append(i); continue
    m = meta[i]; curated = any(CUR(x) for x in s)
    rec = {**m, "seed_sources": sorted(s), "classifier_score": jev.get(i)}
    if curated or (rec["classifier_score"] is not None and rec["classifier_score"] >= 0.90): acc.append(rec)
    elif rec["classifier_score"] is not None: rej.append(rec)
    else: nometa.append(i)
with open(D + "curated.jsonl", "w") as f:
    for r in acc: f.write(json.dumps(r) + "\n")
with open(D + "candidates_rejected.jsonl", "w") as f:
    for r in rej: f.write(json.dumps(r) + "\n")
def count(key):
    c = collections.Counter()
    for r in acc:
        for s in r["seed_sources"]:
            if key(s): c[s] += 1
    return dict(c)
raw = collections.Counter(); 
for i, s in src.items():
    for x in s: raw[x] += 1
def grp(x): return "lab" if x.startswith("lab_") else x
sets = collections.defaultdict(set)
for i, s in src.items():
    for x in s: sets[grp(x) if not x.startswith("shallow") else "shallow_review_any"].add(i)
names = sorted(sets); overlaps = {}
for x in names:
    for y in names:
        if x < y: overlaps[f"{x} & {y}"] = len(sets[x] & sets[y])
accset = {r["arxiv_id"] for r in acc}
byyear = collections.Counter(r["date"][:4] for r in acc)
srcstat = {o: v["status"] for o, v in labs.items()}
out = {
 "total_curated": len(acc), "rejected_candidates": len(rej), "ids_without_metadata_dropped": sorted(nometa),
 "unique_ids_raw_per_source": {k: len(v) for k, v in sets.items()},
 "raw_ids_per_source_detail": dict(raw),
 "accepted_per_source_detail": count(lambda s: True),
 "accepted_by_classifier_only": sum(1 for r in acc if not any(CUR(x) for x in r["seed_sources"])),
 "accepted_by_curated_sources": sum(1 for r in acc if any(CUR(x) for x in r["seed_sources"])),
 "per_year_submission": dict(sorted(byyear.items())),
 "overlaps_raw_pairwise": overlaps,
 "lab_crawl_status": srcstat,
 "skipped_pages": {o: s["blocked"] for o, s in srcstat.items() if s["blocked"]},
 "other_notes": {"the_eye_eu": "expired TLS certificate; released jsonl not downloaded; Kirchner list taken from GitHub data/raw/ai-alignment-papers.csv (arXiv abs URLs; the repo's arxiv_papers.py builds level 0 from it)",
                 "shallow_review_2026": "no 2026 edition found on LW as of 2026-12-02",
                 "classifier_unchecked_file": None},
}
json.dump(out, open(D + "meta.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("total_curated","rejected_candidates","accepted_by_classifier_only","per_year_submission","unique_ids_raw_per_source","ids_without_metadata_dropped")}, indent=1))
