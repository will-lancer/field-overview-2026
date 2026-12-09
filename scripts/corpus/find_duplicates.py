#!/usr/bin/env python3
"""Find forum/blog write-ups of arXiv papers that the exact-title dedupe missed.
Candidate = a forum/blog item and an arXiv item in the embedded union with Jasper cosine >= 0.80, at least one shared
author (alias-resolved), and dates within 400 days. Output: data/intermediate/corpus/duplicate_candidates.jsonl (best arXiv match per
forum item). The threshold is set after inspecting samples; scripts/corpus/exclude_from_counts.py writes the final map."""
import json
import re
import unicodedata

import numpy as np
from datetime import date

from field_overview.data import need

need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/embeddings/emb_jasper.npy",
     "data/intermediate/corpus/author_aliases.json")

S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
E = np.load("data/intermediate/embeddings/emb_jasper.npy").astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)
al = json.load(open("data/intermediate/corpus/author_aliases.json"))


def strip(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


_norm = lambda n: " ".join(re.sub(r"[^a-z ]+", " ", strip(n).lower()).split())


def keys(authors):
    out = set()
    for a in authors or []:
        n = _norm(a)
        c = al["canonical_display"].get(al["alias_to_canonical_key"].get(n), a)
        p = _norm(c).split()
        if len(p) >= 2:
            out.add(p[0][0] + " " + p[-1])  # first initial + surname
        elif p:
            out.add(p[0])
    return out


def d(s):
    try:
        return date.fromisoformat((s or "")[:10])
    except ValueError:
        return None


F = [i for i, r in enumerate(S) if r.get("source") in ("af", "lw", "blog") and not r.get("dup_of")]
A = np.array([i for i, r in enumerate(S) if r.get("source") == "arxiv"])
EA = E[A]
akeys = {int(i): keys(S[i]["authors"]) for i in A}
out = []
for s in range(0, len(F), 2048):
    blk = F[s:s + 2048]
    sim = E[blk] @ EA.T
    top = np.argsort(-sim, axis=1)[:, :5]
    for bi, i in enumerate(blk):
        fk = keys(S[i]["authors"])
        best = None
        for t in top[bi]:
            c = float(sim[bi, t])
            if c < 0.80:
                break
            j = int(A[t])
            shared = fk & akeys[j]
            di, dj = d(S[i]["date"]), d(S[j]["date"])
            gap = abs((di - dj).days) if di and dj else None
            if shared and gap is not None and gap <= 400:
                best = dict(f=S[i]["uid"], a=S[j]["uid"], cos=round(c, 4), shared=sorted(shared), gap=gap,
                            ft=S[i]["title"], at=S[j]["title"], fsrc=S[i]["source"],
                            f_main=S[i]["in_main"], a_main=S[j]["in_main"], f_replication=S[i]["in_replication"],
                            a_replication=S[j]["in_replication"])
                break
        if best:
            out.append(best)
with open("data/intermediate/corpus/duplicate_candidates.jsonl", "w") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
print("forum items", len(F), "candidates", len(out))
cs = np.array([o["cos"] for o in out])
for t in (0.8, 0.85, 0.88, 0.9, 0.92, 0.95):
    print(t, int((cs >= t).sum()))
