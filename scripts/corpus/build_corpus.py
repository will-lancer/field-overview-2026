#!/usr/bin/env python3
"""Assemble the analysis corpus: one row per item from every source, with Jev scores and inclusion flags.

Sources: AF/LW posts (LessWrong scrape; af=True posts are source "af"), arXiv (sweep + curated lists),
lab/org blogs, 80,000 Hours, Alignment Newsletter summaries.

Flags:
  in_main       the main dataset: Jev >= cutoff for every source (arXiv 0.8 on prompt v1, everything else 0.65 on
               prompt v3, which also excludes newsletters, roundups, announcements and community posts)
  in_replication  replication rule (as in Kirchner et al. 2022): AF posts, curated-list papers (Kirchner / StampyAI / Shallow Review lists)
               and AN summaries are in automatically; everything else needs Jev >= cutoff
  added_by_classifier    arXiv paper that is only in because of the sweep (not on a curated list)
  short        text <= 500 chars (the 2022 recipe drops these before embedding)
Cross-source duplicates (same normalized title, >= 4 words, or an AN summary pointing at an arXiv id) keep one
canonical item per version, preferring arxiv > af > lw > blog > 80k > an; the others get dup_of and are not counted.
Titles listed in data/annotations/title_fixes.csv are corrected at the end, after the duplicate check.

Outputs: data/intermediate/corpus/corpus.jsonl, data/intermediate/corpus/meta.json
"""
import collections
import csv
import datetime as dt
import json
import pathlib
import re
import unicodedata

from field_overview.data import need

need("data/intermediate/scores/", "data/raw/arxiv_sweep/first_dates.json", "data/raw/arxiv_sweep/records.jsonl",
     "data/raw/alignmentforum/posts.jsonl", "data/raw/lesswrong/posts.jsonl", "data/raw/arxiv_curated/",
     "data/raw/blogs/", "data/raw/alignment_newsletter/summaries.jsonl", "data/raw/80000hours/podcast.jsonl",
     "data/raw/80000hours/articles.jsonl")

CUT = {"arxiv": 0.8}
DEFAULT_CUT = 0.65
PRIORITY = {"arxiv": 0, "af": 1, "lw": 2, "blog": 3, "80k": 4, "an": 5}
OUT = pathlib.Path("data/intermediate/corpus")
OUT.mkdir(parents=True, exist_ok=True)


def scores(path, idkey="id"):
    return {json.loads(l)[idkey]: json.loads(l)["classifier_score"] for l in open(path)} if pathlib.Path(path).exists() else {}


def norm_title(t):
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode().lower()
    t = re.sub(r"^\s*(\[[^\]]*\]\s*|(linkpost|paper|new paper|preprint|arxiv)\s*:\s*)+", "", t)
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return " ".join(t.split())


def iso(d):
    return (d or "")[:10] or None


# The OAI-PMH harvest's `created` is the date of a paper's latest version. Use the first-submission date instead:
# from the arXiv API for every paper in the corpus (scripts/scrape/arxiv_first_dates.py), and for the papers that
# did not pass the classifier the month in the arXiv identifier (YYMM), which is all the statistics need.
FIRST = json.load(open("data/raw/arxiv_sweep/first_dates.json"))


def first_date(arxiv_id, fallback):
    if arxiv_id in FIRST:
        return FIRST[arxiv_id]
    m = re.match(r"(?:[a-z-]+(?:\.[A-Z]{2})?/)?(\d\d)(\d\d)", arxiv_id)
    if m and 1 <= int(m.group(2)) <= 12:
        return f"{'19' if m.group(1) >= '91' else '20'}{m.group(1)}-{m.group(2)}"
    return fallback


rows = []
# --- forums
lw_s, af_ids = scores("data/intermediate/scores/lesswrong_scores.jsonl"), set()
for l in open("data/raw/alignmentforum/posts.jsonl"):
    af_ids.add(json.loads(l)["id"])
for l in open("data/raw/lesswrong/posts.jsonl"):
    r = json.loads(l)
    src = "af" if r["id"] in af_ids else "lw"
    text = r["text"] or ""
    rows.append({"source": src, "source_id": r["id"], "title": r["title"], "text": text[:3000],
                 "n_chars": len(text), "date": iso(r["date"]), "authors": r["authors"], "url": r["url"],
                 "tags": r["tags"], "karma": r["score"], "classifier_score": lw_s.get(r["id"]), "curated": src == "af"})
# --- arXiv: sweep + curated lists
ax_s = scores("data/intermediate/scores/arxiv_scores.jsonl")
for k, v in scores("data/raw/arxiv_curated/dl/classifier_scores.jsonl", "arxiv_id").items():
    ax_s.setdefault(k, v)
ax_s.update({k: v for k, v in scores("data/intermediate/scores/curated_extra_scores.jsonl").items() if k not in ax_s})
lvl0 = {}
for l in open("data/raw/arxiv_curated/curated.jsonl"):
    r = json.loads(l)
    lvl0[r["arxiv_id"]] = r
CUR = lambda s: s.startswith(("kirchner", "stampy", "shallow"))  # same rule as curated_build.py
seen = set()
for l in open("data/raw/arxiv_sweep/records.jsonl"):
    r = json.loads(l)
    if r["arxiv_id"] in seen:
        continue
    seen.add(r["arxiv_id"])
    lv = lvl0.get(r["arxiv_id"])
    rows.append({"source": "arxiv", "source_id": r["arxiv_id"], "title": r["title"], "text": r["abstract"] or "",
                 "n_chars": len(r["abstract"] or ""), "date": first_date(r["arxiv_id"], r["created"]),
                 "authors": r["authors"],
                 "url": f"https://arxiv.org/abs/{r['arxiv_id']}", "categories": r["categories"],
                 "seed_sources": lv["seed_sources"] if lv else [], "classifier_score": ax_s.get(r["arxiv_id"]),
                 "curated": bool(lv and any(CUR(s) for s in lv["seed_sources"]))})
for i, r in lvl0.items():
    if i in seen:
        continue
    rows.append({"source": "arxiv", "source_id": i, "title": r["title"], "text": r["abstract"] or "",
                 "n_chars": len(r["abstract"] or ""), "date": first_date(i, iso(r["date"])),
                 "authors": r["authors"], "url": f"https://arxiv.org/abs/{i}", "categories": r["categories"], "seed_sources": r["seed_sources"],
                 "classifier_score": ax_s.get(i), "curated": any(CUR(s) for s in r["seed_sources"])})
# --- blogs, 80k
bl_s = scores("data/intermediate/scores/blogs_scores.jsonl")
for f in sorted(pathlib.Path("data/raw/blogs").glob("*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        text = r.get("text") or ""
        rows.append({"source": "blog", "source_id": r["id"], "org": r["org"], "title": r["title"], "text": text[:3000],
                     "n_chars": len(text), "date": iso(r["date"]), "authors": r.get("authors") or [], "url": r["url"],
                     "classifier_score": bl_s.get(r["id"]), "curated": False})
ek_s = scores("data/intermediate/scores/80000hours_scores.jsonl")
for f in ("podcast", "articles"):
    for l in open(f"data/raw/80000hours/{f}.jsonl"):
        r = json.loads(l)
        text = r.get("text") or ""
        rows.append({"source": "80k", "source_id": r["id"], "kind": r.get("kind") or f, "title": r["title"],
                     "text": text[:3000], "n_chars": len(text), "date": iso(r["date"]),
                     "authors": r.get("guests_or_authors") or [], "url": r["url"], "classifier_score": ek_s.get(r["id"]),
                     "curated": False})
# --- Alignment Newsletter
an_s = scores("data/intermediate/scores/an_scores.jsonl")
for l in open("data/raw/alignment_newsletter/summaries.jsonl"):
    r = json.loads(l)
    text = r["summary_text"] or ""
    m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", r.get("url") or "")
    rows.append({"source": "an", "source_id": r["id"], "title": r["title"], "text": text[:3000], "n_chars": len(text),
                 "date": iso(r["date"]), "authors": r.get("authors") or [], "url": r.get("url"),
                 "an_arxiv_id": m.group(1) if m else None, "classifier_score": an_s.get(r["id"]), "curated": True})

# --- flags. Non-arXiv items use prompt v3 (v1 + genre rule, 2026-12-03) where rescored; items with v1 < 0.4 were
# not rescored and stay below the cutoff. arXiv keeps v1. The v1 score is kept as classifier_score_v1.
V3 = {json.loads(l)["uid"]: json.loads(l)["classifier_score_v3"] for l in open("data/intermediate/scores/nonarxiv_prompt_v3_scores.jsonl")} \
    if pathlib.Path("data/intermediate/scores/nonarxiv_prompt_v3_scores.jsonl").exists() else {}
for n, r in enumerate(rows):
    r["uid"] = f"{r['source']}:{r['source_id']}"
    r["classifier_score_v1"] = r["classifier_score"]
    if r["source"] != "arxiv" and r["classifier_score"] is not None and V3:
        r["classifier_score"] = V3.get(r["uid"], min(r["classifier_score"], 0.4))
    r["year"] = int(r["date"][:4]) if r.get("date") else None
    p = r["classifier_score"]
    r["passes_cutoff"] = p is not None and p >= CUT.get(r["source"], DEFAULT_CUT)
    r["short"] = r["n_chars"] <= 500
    r["added_by_classifier"] = r["source"] == "arxiv" and not r["curated"]
    r["in_main"] = r["passes_cutoff"]
    r["in_replication"] = r["curated"] or r["passes_cutoff"]

# --- cross-source dedupe, per version
groups = collections.defaultdict(list)
for r in rows:
    if r["source"] == "an" and r["an_arxiv_id"]:
        groups["arxiv:" + r["an_arxiv_id"]].append(r)
        continue
    t = norm_title(r["title"])
    if len(t.split()) >= 4:
        groups["t:" + t].append(r)
for r in rows:
    if r["source"] == "arxiv":
        g = groups.get("arxiv:" + r["source_id"])
        if g is not None and r not in g:
            g.append(r)
n_dup = collections.Counter()
for g in groups.values():
    if len({r["source"] for r in g}) < 2:
        continue  # only dedupe across sources (same-title posts within LW are kept)
    g.sort(key=lambda r: (PRIORITY[r["source"]], r["date"] or "9999"))
    for flag in ("in_main", "in_replication"):
        kept = [r for r in g if r[flag]]
        for r in kept[1:]:
            if r["source"] == kept[0]["source"]:
                continue
            r[flag] = False
            r.setdefault("dup_of", kept[0]["uid"])
            n_dup[flag] += 1

# --- titles corrected by hand: on these pages the scraper took the name of the site instead of the title of the post.
# This comes after the duplicate check on purpose. The clusters and maps were computed on the items of each dataset,
# so a corrected title must not change which items are in it.
fixes = {r["uid"]: r["title"] for r in csv.DictReader(open("data/annotations/title_fixes.csv"))}
for r in rows:
    r["title"] = fixes.get(r["uid"], r["title"])

with open(OUT / "corpus.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

def tab(flag):
    c = collections.Counter(r["source"] for r in rows if r[flag])
    return dict(c), sum(c.values())

meta = {"built": dt.datetime.now().isoformat(timespec="seconds"), "n_rows": len(rows),
        "cutoffs": {"arxiv": 0.8, "other": DEFAULT_CUT}, "unscored": sum(r["classifier_score"] is None for r in rows),
        "in_main": tab("in_main"), "in_replication": tab("in_replication"), "dedup_removed": dict(n_dup),
        "in_main_added_by_classifier": sum(r["in_main"] and r["added_by_classifier"] for r in rows),
        "in_main_short": sum(r["in_main"] and r["short"] for r in rows)}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
