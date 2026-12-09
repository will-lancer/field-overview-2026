#!/usr/bin/env python3
"""Write the dataset as one table: data/ai_safety_publications_2026.csv, one row per publication in the paper's main
dataset (23,881 rows). Columns are described in the README ("The dataset in one file").
Usage: python scripts/corpus/make_dataset.py
Inputs: data/intermediate/corpus/embedded_items.jsonl, data/intermediate/corpus/excluded_from_counts.json, data/intermediate/embeddings/kmeans_labels_jasper.json,
data/intermediate/embeddings/maps_main_jasper.json, data/annotations/area_names.json."""
import csv
import json
import pathlib

from field_overview.data import need

need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/corpus/excluded_from_counts.json",
     "data/intermediate/embeddings/maps_main_jasper.json")

ROOT = pathlib.Path(__file__).resolve().parents[2]
from field_overview.areas import L9, NUM, k9  # noqa: E402
from field_overview.authors import names  # noqa: E402

SOURCE = {"arxiv": "arXiv", "lw": "LessWrong", "af": "Alignment Forum", "blog": "Blog", "80k": "80,000 Hours",
          "an": "Alignment Newsletter"}
rows = [json.loads(l) for l in open(ROOT / "data/intermediate/corpus/embedded_items.jsonl")]
main = [r for r in rows if r.get("in_main")]  # same order as the k-means labels and the map
excluded = json.load(open(ROOT / "data/intermediate/corpus/excluded_from_counts.json"))["in_main"]  # duplicates, items after the cutoff
xy = json.load(open(ROOT / "data/intermediate/embeddings/maps_main_jasper.json"))["umap2d"]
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
                    "; ".join(names(r["authors"] or [])), r["date"] or "", r["url"] or "", r["classifier_score"],
                    NUM[int(c)], L9[int(c)], round(x, 3), round(y, 3)])
        n += 1
print(f"wrote {out.relative_to(ROOT)}: {n:,} rows")
