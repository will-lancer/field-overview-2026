#!/usr/bin/env python3
"""Copies of counted items on other venues, for the venue figures.

Research counts (growth, areas, authors' output, Gini) count each piece of work once: when the same work is on arXiv
and on a blog or forum, the copy is dropped (exact title match in build_corpus.py, priority arxiv > af > lw > blog >
80k > an; same-author write-ups in exclude_from_counts.py). But "where does work appear" should count every venue it appears
on, so the venue figures add the copies back:
  - fuzzy copies: in the main-dataset embedding (so they have their own area), excluded from counts by excluded_from_counts.json
    (this includes the hand-checked copies on another venue from data/annotations/repeated_works.csv);
  - exact copies: not embedded; they take the area of the item they duplicate (dup_of).
Alignment Newsletter summaries are not counted as copies: they summarise other people's work rather than being a
place the authors published it. Items dated after the 2026-11-30 cutoff stay out, and so does a second copy of a work
on the same venue (value "repeat" in excluded_from_counts.json).
Usage: from field_overview.venue_copies import exact_copies, fuzzy_copy_uids, NOTE (caption sentence)
Cache: data/intermediate/corpus/venue_copies.json (rebuilt when corpus.jsonl or excluded_from_counts.json changes)."""
import json
import pathlib

from .data import need

need("data/intermediate/corpus/corpus.jsonl", "data/intermediate/corpus/excluded_from_counts.json")

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORPUS, EXCL = ROOT / "data/intermediate/corpus/corpus.jsonl", ROOT / "data/intermediate/corpus/excluded_from_counts.json"
CACHE = ROOT / "data/intermediate/corpus/venue_copies.json"
CUT = "2026-11-30"
KEEP = ("uid", "source", "date", "year", "authors", "title", "dup_of", "org")
NOT_A_COPY = ("post_cutoff", "repeat")  # reasons in excluded_from_counts.json that leave an item out of the venue figures too
NOTE = ("Work that appears on several venues (e.g. an arXiv paper and its lab-blog or forum post) counts once on each "
        "venue; Alignment Newsletter summaries do not count as copies.")


def _build():
    exc = json.load(open(EXCL))["in_main"]
    exact = []
    for line in open(CORPUS):
        r = json.loads(line)
        if r["source"] == "an" or r["in_main"] or not r.get("dup_of") or not r.get("passes_cutoff"):
            continue
        if (r.get("date") or "") > CUT:
            continue
        exact.append({k: r.get(k) for k in KEEP})
    fuzzy = sorted(u for u, why in exc.items() if why not in NOT_A_COPY)
    out = {"stamp": [CORPUS.stat().st_mtime, EXCL.stat().st_mtime], "exact": exact, "fuzzy": fuzzy}
    CACHE.write_text(json.dumps(out, ensure_ascii=False))
    return out


def _load():
    if CACHE.exists():
        d = json.load(open(CACHE))
        if d["stamp"] == [CORPUS.stat().st_mtime, EXCL.stat().st_mtime]:
            return d
    return _build()


def exact_copies():
    """Exact-title copies (not embedded): dicts with uid, source, date, year, authors, title, dup_of (a main-dataset uid)."""
    return _load()["exact"]


def fuzzy_copy_uids():
    """Main-dataset (embedded) items that are same-author write-ups of an arXiv paper: on the map, not in research counts."""
    return set(_load()["fuzzy"])


if __name__ == "__main__":
    import collections
    e = exact_copies()
    print(len(e), "exact copies", collections.Counter(r["source"] for r in e), "|", len(fuzzy_copy_uids()), "fuzzy")
