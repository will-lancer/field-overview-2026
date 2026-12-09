#!/usr/bin/env python3
"""Turn fuzzy candidates into the duplicate map used by every counting analysis.
Rule (set by inspecting samples, 2026-12-03): duplicate if cosine >= 0.90, or cosine >= 0.85 and title word-Jaccard
>= 0.4 (on words longer than 3 letters). The forum/blog item is the duplicate; the arXiv paper is kept. Only applies
within a corpus version when both items are in it. Items stay on the map and in the clusters; they are dropped from
counts (growth, authors, Gini, shares).
Also excludes, in the main dataset, the works that are listed twice under the same title and that the title check of
build_corpus.py does not catch (short titles, and copies within one source). They were checked by hand and are in
data/annotations/repeated_works.csv. A copy on another venue gets the uid of the copy that is kept, like the duplicates
above; a copy on the same venue, or a newsletter summary, gets the value "repeat" and is left out of the venue figures too.
Also excludes items dated after the 2026-11-30 cutoff (the scrapes ran on 2026-12-02), value "post_cutoff".
Output: data/intermediate/corpus/excluded_from_counts.json {version: {uid: kept_uid, "repeat" or "post_cutoff"}}, and the counted totals written into
data/intermediate/corpus/meta.json under "counted" (the in_main / in_replication entries there are before these exclusions)."""
import csv
import json
import re

from field_overview.data import need

need("data/intermediate/corpus/duplicate_candidates.jsonl", "data/intermediate/corpus/embedded_items.jsonl",
     "data/intermediate/corpus/meta.json")

tok = lambda s: {w for w in re.findall(r"[a-z]+", (s or "").lower()) if len(w) > 3}
jac = lambda a, b: len(tok(a) & tok(b)) / max(1, len(tok(a) | tok(b)))
out = {"in_main": {}, "in_replication": {}}
for l in open("data/intermediate/corpus/duplicate_candidates.jsonl"):
    c = json.loads(l)
    if not (c["cos"] >= 0.90 or (c["cos"] >= 0.85 and jac(c["ft"], c["at"]) >= 0.4)):
        continue
    if c["f_main"] and c["a_main"]:
        out["in_main"][c["f"]] = c["a"]
    if c["f_replication"] and c["a_replication"]:
        out["in_replication"][c["f"]] = c["a"]
VENUE = {"arxiv": "arXiv", "af": "Alignment Forum", "lw": "LessWrong", "blog": "Blogs", "80k": "Blogs", "an": "Blogs"}
source = {json.loads(l)["uid"]: json.loads(l)["source"] for l in open("data/intermediate/corpus/embedded_items.jsonl")}
for r in csv.DictReader(open("data/annotations/repeated_works.csv")):
    other_venue = source[r["uid"]] != "an" and VENUE[source[r["uid"]]] != VENUE[source[r["same_work_as"]]]
    out["in_main"].setdefault(r["uid"], r["same_work_as"] if other_venue else "repeat")
for l in open("data/intermediate/corpus/embedded_items.jsonl"):
    r = json.loads(l)
    if (r.get("date") or "") > "2026-11-30":
        for v in out:
            if r.get(v):
                out[v][r["uid"]] = "post_cutoff"
json.dump(out, open("data/intermediate/corpus/excluded_from_counts.json", "w"), indent=0)
import collections
cnt = {v: collections.Counter() for v in out}
undated = collections.Counter()
for l in open("data/intermediate/corpus/embedded_items.jsonl"):
    r = json.loads(l)
    for v in out:
        if r.get(v) and r["uid"] not in out[v]:
            cnt[v][r["source"]] += 1
            undated[v] += not r.get("year")
meta = json.load(open("data/intermediate/corpus/meta.json"))
meta["counted"] = {"note": "items counted in every statistic: version minus excluded_from_counts.json (fuzzy duplicates of "
                           "arXiv papers, works listed twice, items after 2026-11-30). The main dataset is in_main.",
                   **{v: [dict(cnt[v].most_common()), sum(cnt[v].values())] for v in out},
                   "undated": dict(undated), "excluded": {v: len(out[v]) for v in out}}
json.dump(meta, open("data/intermediate/corpus/meta.json", "w"), indent=2)
print({k: len(v) for k, v in out.items()})
