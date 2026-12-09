#!/usr/bin/env python3
"""Scrape all posts from a ForumMagnum site (Alignment Forum, LessWrong, EA Forum) via GraphQL.

Event posts are excluded (as in Kirchner et al. 2022). The scraper paginates in
calendar-month windows (`after` inclusive, `before` exclusive) and splits a window
in half if it hits the per-query limit. Posts are deduped by id.

Usage:
  python scripts/scrape/scrape_forum.py --site af   # -> data/raw/alignmentforum/posts.jsonl
  python scripts/scrape/scrape_forum.py --site lw   # -> data/raw/lesswrong/posts.jsonl
  python scripts/scrape/scrape_forum.py --site ea   # -> data/raw/eaforum/posts.jsonl
"""
import argparse
import datetime as dt
import json
import pathlib
import time
import urllib.error
import urllib.request

from field_overview.data import need

need()

SITES = {
    "af": ("https://www.alignmentforum.org/graphql", "alignmentforum", True, dt.date(2014, 1, 1)),
    "lw": ("https://www.lesswrong.com/graphql", "lesswrong", False, dt.date(2006, 1, 1)),
    "ea": ("https://forum.effectivealtruism.org/graphql", "eaforum", False, dt.date(2011, 1, 1)),
}
LIMIT = 2000
FIELDS = """
      _id title slug pageUrl postedAt af isEvent question shortform
      baseScore afBaseScore voteCount commentCount afCommentCount wordCount
      user { _id displayName username }
      coauthors { _id displayName username }
      tags { name }
      contents { markdown }
"""


def query(af_only):
    af = "af: true," if af_only else ""
    return ("query($after: String, $before: String) { posts(input: {terms: {view: \"new\", "
            f"{af} limit: {LIMIT}, after: $after, before: $before}}}}) {{ results {{ {FIELDS} }} }} }}")


def gql(api, q, variables, retries=6):
    body = json.dumps({"query": q, "variables": variables}).encode()
    req = urllib.request.Request(api, data=body, headers={
        "Content-Type": "application/json", "User-Agent": "field-overview-2026 research scraper"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.load(r)
            if d.get("errors"):
                raise RuntimeError(d["errors"])
            return d["data"]["posts"]["results"]
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500 and e.code != 429:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from e
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
        if attempt == retries - 1:
            raise err
        wait = 5 * 2 ** attempt
        print(f"  retry {attempt + 1} ({err!r}); sleep {wait}s", flush=True)
        time.sleep(wait)


def months(start, end):
    d = start
    while d <= end:
        nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield d, nxt
        d = nxt


def fetch_window(api, q, a, b):
    res = gql(api, q, {"after": a.isoformat(), "before": b.isoformat()})
    time.sleep(0.5)
    if len(res) < LIMIT:
        return res
    if (b - a).days <= 1:
        raise RuntimeError(f"single day {a} hit limit {LIMIT}")
    mid = a + (b - a) / 2
    return fetch_window(api, q, a, mid) + fetch_window(api, q, mid, b)


def normalize(p, source):
    authors = ([p["user"]] if p.get("user") else []) + (p.get("coauthors") or [])
    return {
        "id": p["_id"], "source": source, "title": p["title"], "url": p["pageUrl"],
        "date": p["postedAt"],
        "authors": [a.get("displayName") or a.get("username") for a in authors],
        "author_ids": [a["_id"] for a in authors],
        "tags": [t["name"] for t in (p.get("tags") or [])],
        "af": p.get("af"), "is_question": p.get("question"), "is_shortform": bool(p.get("shortform")),
        "score": p.get("baseScore"), "af_score": p.get("afBaseScore"), "vote_count": p.get("voteCount"),
        "comment_count": p.get("commentCount"), "af_comment_count": p.get("afCommentCount"),
        "word_count": p.get("wordCount"), "text": (p.get("contents") or {}).get("markdown") or "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", choices=SITES, required=True)
    args = ap.parse_args()
    api, source, af_only, start = SITES[args.site]
    out = pathlib.Path(f"data/raw/{source}/posts.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    q = query(af_only)

    posts, n_events = {}, 0
    for a, b in months(start, dt.date.today()):
        res = fetch_window(api, q, a, b)
        for p in res:
            if p.get("isEvent"):
                n_events += 1
                continue
            posts[p["_id"]] = normalize(p, source)
        if res:
            print(f"{a:%Y-%m}: {len(res):5d} posts (total {len(posts)})", flush=True)

    rows = sorted(posts.values(), key=lambda r: r["date"])
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"scraped_at": dt.datetime.now(dt.timezone.utc).isoformat(), "site": args.site, "api": api,
            "n_posts": len(rows), "n_events_excluded": n_events}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
