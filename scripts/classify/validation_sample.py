#!/usr/bin/env python3
"""Build the blind, score-stratified validation sample for checking Jev (cutoff tuning).

Strata (per source arXiv and LW):
  accepted bands [0.9,1], [0.8,0.9), [0.65,0.8): 60 each, half created before 2024 and half from 2024 on
  rejected bands [0.5,0.65), [0.4,0.5), [0.3,0.4), [0.2,0.3), [0.1,0.2): 40 each
  [0,0.1): 40
Plus blogs and 80k: 30 each (15 >= 0.65, 15 < 0.65), and 60 papers from Kirchner's 2022 curated list
that Jev scored < 0.65 (to tell rubric disagreement apart from Jev errors).

Outputs (data/annotations/classifier_check/):
  batches/batch_XX.jsonl  blind items {item, title, text} in shuffled order, 30 per batch (no source, no score)
  key.jsonl               {item, source, id, classifier_score, stratum, weight_pop, year}
"""
import collections
import json
import pathlib
import random

from field_overview.data import need

need("data/intermediate/scores/", "data/raw/arxiv_sweep/records.jsonl", "data/raw/lesswrong/posts.jsonl",
     "data/raw/arxiv_curated/", "data/raw/blogs/", "data/raw/80000hours/podcast.jsonl",
     "data/raw/80000hours/articles.jsonl")

random.seed(2026)
OUT = pathlib.Path("data/annotations/classifier_check")
(OUT / "batches").mkdir(parents=True, exist_ok=True)
CUT = 0.65
BANDS = [(0.9, 1.01, 60, True), (0.8, 0.9, 60, True), (0.65, 0.8, 60, True), (0.5, 0.65, 40, False),
         (0.4, 0.5, 40, False), (0.3, 0.4, 40, False), (0.2, 0.3, 40, False), (0.1, 0.2, 40, False),
         (0.0, 0.1, 40, False)]


def scores(src):
    return {json.loads(l)["id"]: json.loads(l)["classifier_score"] for l in open(f"data/intermediate/scores/{src}_scores.jsonl")}


def load_texts(path, idkey, fn, wanted=None):
    out = {}
    for l in open(path):
        r = json.loads(l)
        if wanted is None or r[idkey] in wanted:
            out[r[idkey]] = fn(r)
    return out


ax_s, lw_s = scores("arxiv"), scores("lesswrong")
ax_year = load_texts("data/raw/arxiv_sweep/records.jsonl", "arxiv_id", lambda r: int(r["created"][:4]))
lw_year = load_texts("data/raw/lesswrong/posts.jsonl", "id", lambda r: int(r["date"][:4]))

picked = []  # (source, id, classifier_score, stratum, pop_size)
for src, sc, yr in (("arxiv", ax_s, ax_year), ("lesswrong", lw_s, lw_year)):
    for lo, hi, n, split in BANDS:
        pool = [i for i, p in sc.items() if lo <= p < hi]
        name = f"{src}:{lo:.2f}-{min(hi, 1):.2f}"
        if split:
            old = [i for i in pool if yr[i] < 2024]
            new = [i for i in pool if yr[i] >= 2024]
            for tag, sub in (("pre2024", old), ("2024+", new)):
                for i in random.sample(sub, n // 2):
                    picked.append((src, i, sc[i], f"{name}:{tag}", len(sub)))
        else:
            for i in random.sample(pool, n):
                picked.append((src, i, sc[i], name, len(pool)))

for src in ("blogs", "80000hours"):
    sc = scores(src)
    hi_pool = [i for i, p in sc.items() if p >= CUT]
    lo_pool = [i for i, p in sc.items() if p < CUT]
    for tag, pool in (("acc", hi_pool), ("rej", lo_pool)):
        for i in random.sample(pool, 15):
            picked.append((src, i, sc[i], f"{src}:{tag}", len(pool)))

# Kirchner 2022 curated-list arXiv papers that Jev rejects
kir = set(json.load(open("data/raw/arxiv_curated/dl/s1_s4_ids.json"))["s1"])
kjs = {}
for l in open("data/raw/arxiv_curated/dl/classifier_scores.jsonl"):
    r = json.loads(l)
    kjs[r["arxiv_id"]] = r["classifier_score"]
for i, p in ax_s.items():
    kjs.setdefault(i, p)
already = {(s, i) for s, i, *_ in picked}
kpool = [i for i in kir if i in kjs and kjs[i] < CUT and ("arxiv", i) not in already]
for i in random.sample(kpool, 60):
    picked.append(("kirchner_l0", i, kjs[i], "kirchner_l0:rej", len(kpool)))

# texts
need = collections.defaultdict(set)
for s, i, *_ in picked:
    need[s].add(i)
texts = {}
ax_ids = need["arxiv"] | need["kirchner_l0"]
ax_t = load_texts("data/raw/arxiv_sweep/records.jsonl", "arxiv_id", lambda r: (r["title"], r["abstract"]), ax_ids)
for f in ("data/raw/arxiv_curated/curated.jsonl", "data/raw/arxiv_curated/candidates_rejected.jsonl"):
    for k, v in load_texts(f, "arxiv_id", lambda r: (r["title"], r.get("abstract") or ""), ax_ids).items():
        ax_t.setdefault(k, v)
for i in ax_ids:
    texts[("arxiv", i)] = texts[("kirchner_l0", i)] = ax_t[i]
for k, v in load_texts("data/raw/lesswrong/posts.jsonl", "id", lambda r: (r["title"], (r["text"] or "")[:3000]),
                       need["lesswrong"]).items():
    texts[("lesswrong", k)] = v
for f in sorted(pathlib.Path("data/raw/blogs").glob("*.jsonl")):
    for k, v in load_texts(f, "id", lambda r: (r["title"], (r.get("text") or "")[:3000]), need["blogs"]).items():
        texts[("blogs", k)] = v
for f in ("data/raw/80000hours/podcast.jsonl", "data/raw/80000hours/articles.jsonl"):
    for k, v in load_texts(f, "id", lambda r: (r["title"], (r.get("text") or "")[:3000]), need["80000hours"]).items():
        texts[("80000hours", k)] = v

random.shuffle(picked)
with open(OUT / "key.jsonl", "w") as kf:
    batch = []
    for n, (s, i, p, stratum, pop) in enumerate(picked):
        item = f"v{n:04d}"
        title, text = texts[(s, i)]
        kf.write(json.dumps({"item": item, "source": s, "id": i, "classifier_score": p, "stratum": stratum,
                             "stratum_pop": pop}) + "\n")
        batch.append({"item": item, "title": title, "text": text})
        if len(batch) == 30 or n == len(picked) - 1:
            (OUT / "batches" / f"batch_{n // 30:02d}.jsonl").write_text(
                "".join(json.dumps(b, ensure_ascii=False) + "\n" for b in batch))
            batch = []
print(len(picked), "items;", collections.Counter(s for s, *_ in picked))
