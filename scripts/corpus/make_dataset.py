#!/usr/bin/env python3
"""Write the dataset as one table: data/ai_safety_publications_2026.csv, one row per publication in the paper's main
dataset (23,878 rows). Columns are described in the README ("The dataset in one file").
Usage (from the repository root): python scripts/corpus/make_dataset.py
Inputs: data/corpus/union_slim.jsonl, data/corpus/count_exclude.json, data/embeddings/kmeans_labels_jasper.json,
data/embeddings/maps_in_jev_jasper.json, data/clusters/labels_jev.json."""
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from areas import L9, NUM, k9  # noqa: E402
from authors_common import names  # noqa: E402

SOURCE = {"arxiv": "arXiv", "lw": "LessWrong", "af": "Alignment Forum", "blog": "Blog", "80k": "80,000 Hours",
          "an": "Alignment Newsletter"}
rows = [json.loads(l) for l in open(ROOT / "data/corpus/union_slim.jsonl")]
main = [r for r in rows if r.get("in_jev")]  # same order as the k-means labels and the map
excluded = json.load(open(ROOT / "data/corpus/count_exclude.json"))["in_jev"]  # duplicates, items after the cutoff
xy = json.load(open(ROOT / "data/embeddings/maps_in_jev_jasper.json"))["umap2d"]
assert len(main) == len(k9) == len(xy)

out = ROOT / "data/ai_safety_publications_2026.csv"
n = 0
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "source", "title", "authors", "date", "url", "classifier_score", "area", "area_name",
                "map_x", "map_y"])
    for r, c, (x, y) in zip(main, k9, xy):
        if r["uid"] in excluded:
            continue
        w.writerow([r["uid"], SOURCE[r["source"]], " ".join((r["title"] or "").split()),
                    "; ".join(names(r["authors"] or [])), r["date"] or "", r["url"] or "", r["jev_p"],
                    NUM[int(c)], L9[int(c)], round(x, 3), round(y, 3)])
        n += 1
print(f"wrote {out.relative_to(ROOT)}: {n:,} rows")
