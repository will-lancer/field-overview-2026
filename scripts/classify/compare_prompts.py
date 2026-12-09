#!/usr/bin/env python3
"""Score the 960 validation items with a Jev prompt version and compare it with v1, using the Opus labels.

Usage: python scripts/classify/compare_prompts.py v2
Writes data/annotations/classifier_check/prompt_<ver>_scores.jsonl (resumable). Compares against v1 = the sweep scores in key.jsonl.
Estimates are weighted by stratum (weight = stratum population / items sampled in it), so they hold for
the full arXiv / LW populations. Items are split into dev (even item number) and test (odd); prompts are
tuned on dev and judged on test, to avoid overfitting to the labels.
"""
import collections
import csv
import glob
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

from field_overview import jev  # noqa: E402

from field_overview.data import need

need("data/annotations/classifier_check/key.jsonl", "data/annotations/classifier_check/batches/",
     "data/annotations/classifier_check/labels_opus/")

VER = sys.argv[1]
Q = getattr(jev, f"QUESTION_{VER.upper()}")
OUT = pathlib.Path(f"data/annotations/classifier_check/prompt_{VER}_scores.jsonl")
key = {json.loads(l)["item"]: json.loads(l) for l in open("data/annotations/classifier_check/key.jsonl")}
items = {}
for f in glob.glob("data/annotations/classifier_check/batches/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        items[r["item"]] = r
opus = {}
for f in glob.glob("data/annotations/classifier_check/labels_opus/*.csv"):
    for r in csv.DictReader(open(f)):
        opus[r["item"]] = 1 if r["label"] == "in" else 0

done = {json.loads(l)["item"]: json.loads(l)["p"] for l in OUT.open()} if OUT.exists() else {}
todo = [i for i in items if i not in done]
if todo:
    k = jev.api_key()
    tokens = 0
    with ThreadPoolExecutor(8) as ex, OUT.open("a") as fh:
        for i, (p, u) in zip(todo, ex.map(lambda i: jev.classify(items[i]["title"], items[i]["text"], k, question=Q), todo)):
            fh.write(json.dumps({"item": i, "p": round(p, 4)}) + "\n")
            done[i] = p
            tokens += u.get("input_tokens", 0)
    print(f"scored {len(todo)} items, {tokens:,} tokens = ${tokens * 0.042 / 1e6:.3f}")

n_in = collections.Counter(k["stratum"] for k in key.values())
w = {i: k["stratum_pop"] / n_in[k["stratum"]] for i, k in key.items()}


def auc(pairs):  # pairs of (score, label, weight)
    pos = [(s, wt) for s, y, wt in pairs if y]
    neg = [(s, wt) for s, y, wt in pairs if not y]
    num = sum(wp * wn * ((sp > sn) + 0.5 * (sp == sn)) for sp, wp in pos for sn, wn in neg)
    return num / (sum(wp for _, wp in pos) * sum(wn for _, wn in neg))


def pr(ids, score, c):
    tp = sum(w[i] for i in ids if score[i] >= c and opus[i])
    acc = sum(w[i] for i in ids if score[i] >= c)
    pos = sum(w[i] for i in ids if opus[i])
    return (tp / acc if acc else float("nan")), tp / pos


v1 = {i: k["classifier_score"] for i, k in key.items()}
for src in ("arxiv", "lesswrong"):
    for split, par in (("dev", 0), ("test", 1)):
        ids = [i for i in key if key[i]["source"] == src and int(i[1:]) % 2 == par]
        print(f"\n== {src} [{split}, n={len(ids)}]  weighted AUC  v1 {auc([(v1[i], opus[i], w[i]) for i in ids]):.3f}"
              f"   {VER} {auc([(done[i], opus[i], w[i]) for i in ids]):.3f}")
        print("  cutoff   v1 P / R        " + f"{VER} P / R")
        for c in (0.5, 0.65, 0.8, 0.9):
            a, b = pr(ids, v1, c), pr(ids, done, c)
            print(f"  {c:.2f}     {a[0]:.2f} / {a[1]:.2f}     {b[0]:.2f} / {b[1]:.2f}")
for src in ("blogs", "80000hours", "kirchner_l0"):
    ids = [i for i in key if key[i]["source"] == src]
    agree = lambda s: sum((s[i] >= 0.65) == bool(opus[i]) for i in ids)
    print(f"{src:12s} agreement with Opus at 0.65: v1 {agree(v1)}/{len(ids)}  {VER} {agree(done)}/{len(ids)}")
