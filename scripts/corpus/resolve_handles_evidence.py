#!/usr/bin/env python3
"""Step 2 of resolving forum handles: combine the evidence and decide which handles have a public real name.

Reads the LessWrong profiles from resolve_handles.py, the handle's own posts (papers they link, podcast titles),
and the public GitHub profile with the same handle. A handle is "confirmed" only on evidence the person published:
  full_name      the "full name" field of their LessWrong profile (two or more words);
  name_shaped    the handle is a corpus author's name with the space removed (janleike -> Jan Leike);
  own_paper      the handle abbreviates the name of an author of an arXiv paper linked from their own post;
  github         their GitHub profile (same handle) gives a name that the handle abbreviates, or that is an author
                 of a paper linked from their own post.
"probable" = a GitHub profile with the same handle gives a name, with nothing else to back it. Everything else is
"unresolved". Output: data/annotations/author_handles_resolved.csv and the evidence packets for unresolved handles in
local/author_handles/unresolved.jsonl.
Usage: python3 scripts/corpus/resolve_handles_evidence.py
"""
import collections
import csv
import html
import json
import pathlib
import re
import subprocess
import time
import urllib.request

from field_overview.authors import names  # noqa: E402

from field_overview.data import need

need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/corpus/excluded_from_counts.json",
     "data/raw/lesswrong/posts.jsonl", "data/raw/alignmentforum/posts.jsonl")

sq = lambda s: re.sub(r"[^a-z]", "", s.lower())
realname = lambda s: bool(s) and len(s.split()) >= 2 and all(re.search(r"[A-Za-z]", t) for t in s.split())


def abbreviates(handle, name):
    """True if the handle is built from the name: full name squashed, or a prefix of the first name followed by a
    prefix of the last name (evhub, jsteinhardt, kitft), at least five letters in all."""
    h, t = sq(handle), [sq(x) for x in name.split() if sq(x)]
    if len(t) < 2 or len(h) < 5:
        return False
    if h == "".join(t) or h == t[0] + t[-1]:
        return True
    first, rest = t[0], t[1:]
    for i in range(1, len(first) + 1):
        if h.startswith(first[:i]):
            tail = h[i:]
            if len(tail) >= 2 and (rest[-1].startswith(tail) or "".join(x[0] for x in rest) == tail
                                   or "".join(rest).startswith(tail)):
                if i == len(first) or len(tail) >= 3:
                    return True
    return False


S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
EXC = set(json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"])
H = [r for r in S if r.get("in_main") and r["uid"] not in EXC]
paper_authors = {r["uid"].split(":", 1)[1]: r["authors"] for r in S if r["source"] == "arxiv"}
corpus_real = collections.defaultdict(set)
for r in H:
    if r["source"] == "arxiv":
        for n in names(r["authors"] or []):
            if " " in n:
                corpus_real[sq(n)].add(n)
P = {}
for l in open("local/author_handles/profiles.jsonl"):
    r = json.loads(l)
    P[r["corpus_name"]] = r
raw = {}
for f in ("data/raw/lesswrong/posts.jsonl", "data/raw/alignmentforum/posts.jsonl"):
    for l in open(f):
        r = json.loads(l)
        raw[r["id"]] = r
posts = collections.defaultdict(list)
for r in H:
    if r["source"] in ("lw", "af"):
        for a in r["authors"] or []:
            if a in P:
                posts[a].append(r)
handles = [a for a in posts if " " not in a.replace("_", " ").strip()]
print(len(handles), "one-word handles", flush=True)

# papers linked from the handle's own posts
linked = collections.defaultdict(set)
for a in handles:
    for r in posts[a]:
        t = (raw.get(r["uid"].split(":", 1)[1]) or {}).get("text") or ""
        linked[a] |= set(re.findall(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", t))
need = sorted({i for a in handles for i in linked[a] if i not in paper_authors})
AX = pathlib.Path("local/author_handles/arxiv_cache.json")
cache = json.load(open(AX)) if AX.exists() else {}
for s in range(0, len(need), 100):
    batch = [i for i in need[s:s + 100] if i not in cache]
    if not batch:
        continue
    url = "https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(batch)
    try:
        txt = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "corpus-author-ids/1.0"}),
                                     timeout=90).read().decode()
    except Exception as e:  # noqa: BLE001
        print("arxiv fetch failed", s, e, flush=True)
        continue
    for ent in txt.split("<entry>")[1:]:
        m = re.search(r"<id>http://arxiv.org/abs/(\d{4}\.\d{4,5})", ent)
        if m:
            cache[m.group(1)] = [html.unescape(x) for x in re.findall(r"<name>([^<]+)</name>", ent)]
    AX.write_text(json.dumps(cache))
    time.sleep(3)
paper_authors.update(cache)

# GitHub profile with the same handle (only asked for handles that are not settled by the first two rules)
GH = pathlib.Path("local/author_handles/github_cache.json")
gh = json.load(open(GH)) if GH.exists() else {}
rows, unresolved = [], []
for a in sorted(handles, key=lambda a: -len(posts[a])):
    p = P[a]
    cands = sorted({n for i in linked[a] for n in (paper_authors.get(i) or []) if n and abbreviates(a, n)})
    status = name = ev = ""
    if realname(p.get("fullName") or ""):
        status, name, ev = "confirmed", p["fullName"].strip(), "full_name: LessWrong profile"
    elif len(sq(a)) >= 8 and sq(a) in corpus_real:
        status, name, ev = "confirmed", sorted(corpus_real[sq(a)])[0], "name_shaped: equals a corpus author's name"
    elif len(cands) == 1:
        ids_ = [i for i in linked[a] if cands[0] in (paper_authors.get(i) or [])]
        status, name, ev = "confirmed", cands[0], f"own_paper: arXiv {ids_[0]} linked from their post"
    else:
        if a not in gh and re.fullmatch(r"[A-Za-z0-9-]{4,39}", a):
            out = subprocess.run(["gh", "api", f"users/{a}", "--jq", "[.name,.blog,.bio,.company]|@json"],
                                 capture_output=True, text=True).stdout.strip()
            try:
                gh[a] = json.loads(out)
            except Exception:  # noqa: BLE001
                gh[a] = None
            if not isinstance(gh[a], list):  # no such GitHub user
                gh[a] = None
            if len(gh) % 50 == 0:
                GH.write_text(json.dumps(gh))
                print("github", len(gh), flush=True)
        g = gh[a][0] if isinstance(gh.get(a), list) else None
        all_linked = {n for i in linked[a] for n in (paper_authors.get(i) or [])}
        if realname(g or "") and (abbreviates(a, g) or g in all_linked):
            status, name, ev = "confirmed", g.strip(), "github: profile name matches the handle or a linked paper"
        elif realname(g or "") and len(sq(a)) >= 6:
            status, name, ev = "probable", g.strip(), "github: same handle, nothing else to back it"
        else:
            status = "unresolved"
    rows.append({"handle": a, "items": len(posts[a]), "status": status, "name": name, "evidence": ev,
                 "profile": f"https://www.lesswrong.com/users/{p.get('slug') or ''}"})
    if status != "confirmed":
        bio = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(p.get("htmlBio") or ""))).strip()
        unresolved.append({"handle": a, "items": len(posts[a]), "status": status, "github_name": name,
                           "lw_full_name_field": p.get("fullName"), "bio": bio[:600],
                           "links": [p.get(k) for k in ("website", "githubProfileURL", "linkedinProfileURL",
                                                        "twitterProfileURL", "blueskyProfileURL") if p.get(k)],
                           "job": [p.get("jobTitle"), p.get("organization")],
                           "posts": [{"title": r["title"], "url": r["url"], "year": r["year"], "authors": r["authors"],
                                      "start": ((raw.get(r["uid"].split(":", 1)[1]) or {}).get("text") or "")[:500]}
                                     for r in sorted(posts[a], key=lambda r: -(r.get("score") or 0))[:4]],
                           "linked_paper_authors": {i: paper_authors.get(i) for i in sorted(linked[a])[:6]}})
GH.write_text(json.dumps(gh))
with open("data/annotations/author_handles_resolved.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
with open("local/author_handles/unresolved.jsonl", "w") as f:
    for u in unresolved:
        f.write(json.dumps(u) + "\n")
c = collections.Counter((r["status"], r["evidence"].split(":")[0]) for r in rows)
print(dict(c))
print("items covered by confirmed handles:", sum(r["items"] for r in rows if r["status"] == "confirmed"), "of",
      sum(r["items"] for r in rows))
