#!/usr/bin/env python3
"""First-pass author alias table for the corpus (items in either version).

1. Automatic merges: names identical after normalization (case, accents, punctuation, spacing).
2. Review candidates among the top 1,500 authors by item count: pairs with the same surname and compatible
   first names (same first initial, one is an initial or a prefix of the other, e.g. "J. Steinhardt" /
   "Jacob Steinhardt", "Dan Hendrycks" / "Daniel Hendrycks").
Outputs (data/intermediate/corpus/):
  authors.csv               canonical name, n_items, sources, variants
  author_alias_review.csv   name_a, name_b, n_a, n_b, sources_a, sources_b, merge (y/n), why
"""
import collections
import csv
import json
import re
import unicodedata


from field_overview.data import need

need("data/intermediate/corpus/corpus.jsonl", "data/annotations/author_handles_map.csv")

def norm(n):
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z ]+", " ", n).split())


items = collections.Counter()
srcs = collections.defaultdict(collections.Counter)
variants = collections.defaultdict(collections.Counter)
for l in open("data/intermediate/corpus/corpus.jsonl"):
    r = json.loads(l)
    if not (r["in_main"] or r["in_replication"]):
        continue
    for a in r.get("authors") or []:
        if not a or not norm(a):
            continue
        k = norm(a)
        items[k] += 1
        srcs[k][r["source"]] += 1
        variants[k][a] += 1

with open("data/intermediate/corpus/authors.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["canonical", "n_items", "sources", "variants"])
    for k, n in items.most_common():
        w.writerow([variants[k].most_common(1)[0][0], n, ";".join(f"{s}:{c}" for s, c in srcs[k].most_common()),
                    " | ".join(v for v in variants[k] if v != variants[k].most_common(1)[0][0])])

top = [k for k, _ in items.most_common(1500)]
by_last = collections.defaultdict(list)
for k in items:
    parts = k.split()
    if len(parts) >= 2:
        by_last[parts[-1]].append(k)


NICK = [("dan", "daniel"), ("sam", "samuel"), ("matt", "matthew"), ("mike", "michael"), ("chris", "christopher"),
        ("alex", "alexander"), ("ben", "benjamin"), ("tom", "thomas"), ("nick", "nicholas"), ("will", "william"),
        ("jim", "james"), ("joe", "joseph"), ("dave", "david"), ("steve", "steven"), ("steve", "stephen"),
        ("rob", "robert"), ("bob", "robert"), ("andy", "andrew"), ("jon", "jonathan"), ("tony", "anthony"),
        ("ed", "edward"), ("kate", "katherine"), ("liz", "elizabeth"), ("rick", "richard"), ("rich", "richard"),
        ("josh", "joshua"), ("zach", "zachary"), ("jake", "jacob"), ("max", "maximilian"), ("greg", "gregory"),
        ("jeff", "jeffrey"), ("pete", "peter"), ("tim", "timothy"), ("vlad", "vladimir"), ("nate", "nathan")]
NICK = {frozenset(p) for p in NICK}


def compatible(a, b):
    """Same surname; first names equal, an initial of each other, or a known nickname pair; middles may differ."""
    if a == b:
        return False
    fa, fb = a.split()[0], b.split()[0]
    if fa == fb:
        return True  # middle name / initial differs ("Anca D. Dragan" / "Anca Dragan")
    if (len(fa) == 1 and fb.startswith(fa)) or (len(fb) == 1 and fa.startswith(fb)):
        return True
    return frozenset((fa, fb)) in NICK


pairs = set()
for k in top:
    parts = k.split()
    if len(parts) < 2:
        continue
    for o in by_last[parts[-1]]:
        if compatible(k, o) and items[o] >= 2:
            pairs.add(tuple(sorted((k, o))))
# Merge rule (user, 2026-12-03): Western middle-name / initial / nickname variants are the same person. East Asian
# names are kept apart when the match rests on an initial or a hyphenated given name (e.g. "J. Zhu" vs "Jun-Yan Zhu").
EA = set("""li wang zhang liu chen yang huang zhao wu zhou xu sun ma zhu hu guo he lin luo gao zheng liang xie song
tang han feng deng cao peng zeng xiao tian dong pan yuan cai jiang yu du ye cheng wei su lu ding ren shen yao jin
qian fan fu kim lee park choi jung kang cho yoon jang lim shin han oh seo kwon hwang ahn song nguyen tran le pham
hoang huynh phan vu vo dang bui do ngo duong ly tanaka suzuki takahashi watanabe ito yamamoto nakamura kobayashi""".split())


def east_asian_risky(a, b, raw_a, raw_b):
    last = a.split()[-1]
    if last not in EA:
        return False
    fa, fb = a.split()[0], b.split()[0]
    return len(fa) == 1 or len(fb) == 1 or "-" in raw_a.split()[0] or "-" in raw_b.split()[0] or \
        len(a.split()) != len(b.split())


parent = {}


def find(x):
    while parent.get(x, x) != x:
        x = parent[x]
    return x


with open("data/intermediate/corpus/author_alias_review.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name_a", "name_b", "n_a", "n_b", "sources_a", "sources_b", "merge", "why"])
    for a, b in sorted(pairs, key=lambda p: -(items[p[0]] + items[p[1]])):
        ra, rb = variants[a].most_common(1)[0][0], variants[b].most_common(1)[0][0]
        risky = east_asian_risky(a, b, ra, rb)
        if not risky:
            big, small = (a, b) if items[a] >= items[b] else (b, a)
            parent[find(small)] = find(big)
        w.writerow([ra, rb, items[a], items[b], ";".join(srcs[a]), ";".join(srcs[b]),
                    "n" if risky else "y", "East Asian name, initial/hyphen" if risky else "auto"])
# LW handles -> real names (hand map, data/annotations/author_handles_map.csv; pseudonymous or unsure handles left as is)
for r in csv.DictReader(open("data/annotations/author_handles_map.csv")):
    hk, rk = norm(r["handle"]), norm(r["real_name"])
    if hk in items:
        variants[rk][r["real_name"]] += 1000  # make the real name the display form
        items.setdefault(rk, 0)
        parent[find(hk)] = find(rk)
aliases = {k: find(k) for k in items if find(k) != k}
json.dump({"alias_to_canonical_key": aliases,
           "canonical_display": {c: variants[c].most_common(1)[0][0] for c in set(aliases.values())}},
          open("data/intermediate/corpus/author_aliases.json", "w"), indent=1)
print(f"merged {len(aliases)} aliases; kept apart {sum(1 for a, b in pairs if find(a) != find(b))} pairs")
# LW handles (one token, no real name): mapped to real names by hand
with open("data/intermediate/corpus/author_handles_review.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["handle", "n_items", "sources", "real_name"])
    for k, n in items.most_common():
        if len(k.split()) == 1 and n >= 5:
            w.writerow([variants[k].most_common(1)[0][0], n, ";".join(srcs[k]), ""])
print(f"{len(items):,} distinct authors after normalization; {len(pairs)} review pairs")
