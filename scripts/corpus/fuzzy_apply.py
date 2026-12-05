#!/usr/bin/env python3
"""Turn fuzzy candidates into the duplicate map used by every counting analysis.
Rule (set by inspecting samples, 2026-12-03): duplicate if cosine >= 0.90, or cosine >= 0.85 and title word-Jaccard
>= 0.4 (on words longer than 3 letters). The forum/blog item is the duplicate; the arXiv paper is kept. Only applies
within a corpus version when both items are in it. Items stay on the map and in the clusters; they are dropped from
counts (growth, authors, Gini, shares).
Also excludes items dated after the 2026-11-30 cutoff (the scrapes ran on 2026-12-02), value "post_cutoff".
Output: data/corpus/count_exclude.json {version: {uid: kept_uid or "post_cutoff"}}, and the counted totals written into
data/corpus/meta.json under "counted" (the in_jev / in_kirchner entries there are before these exclusions)."""
import json
import re

tok = lambda s: {w for w in re.findall(r"[a-z]+", (s or "").lower()) if len(w) > 3}
jac = lambda a, b: len(tok(a) & tok(b)) / max(1, len(tok(a) | tok(b)))
out = {"in_jev": {}, "in_kirchner": {}}
for l in open("data/corpus/fuzzy_candidates.jsonl"):
    c = json.loads(l)
    if not (c["cos"] >= 0.90 or (c["cos"] >= 0.85 and jac(c["ft"], c["at"]) >= 0.4)):
        continue
    if c["f_jev"] and c["a_jev"]:
        out["in_jev"][c["f"]] = c["a"]
    if c["f_kir"] and c["a_kir"]:
        out["in_kirchner"][c["f"]] = c["a"]
for l in open("data/corpus/union_slim.jsonl"):
    r = json.loads(l)
    if (r.get("date") or "") > "2026-11-30":
        for v in out:
            if r.get(v):
                out[v][r["uid"]] = "post_cutoff"
json.dump(out, open("data/corpus/count_exclude.json", "w"), indent=0)
import collections
cnt = {v: collections.Counter() for v in out}
undated = collections.Counter()
for l in open("data/corpus/union_slim.jsonl"):
    r = json.loads(l)
    for v in out:
        if r.get(v) and r["uid"] not in out[v]:
            cnt[v][r["source"]] += 1
            undated[v] += not r.get("year")
meta = json.load(open("data/corpus/meta.json"))
meta["counted"] = {"note": "items counted in every statistic: version minus count_exclude.json (fuzzy duplicates of "
                           "arXiv papers, items after 2026-11-30). The headline corpus is in_jev.",
                   **{v: [dict(cnt[v].most_common()), sum(cnt[v].values())] for v in out},
                   "undated": dict(undated), "excluded": {v: len(out[v]) for v in out}}
json.dump(meta, open("data/corpus/meta.json", "w"), indent=2)
print({k: len(v) for k, v in out.items()})
