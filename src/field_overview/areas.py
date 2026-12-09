"""The nine research areas (k-means k = 9 on Jasper embeddings, headline corpus): one numbering and one colour per area,
shared by every figure. Numbers and colours match the 3D explorer, the Kirchner figures and the video.
Each area has its own hue (AREA_COL). Usage: from field_overview.areas import k9, ORD9, NUM, L9, COL, area_name
"""
import collections
import json
import pathlib

import numpy as np

from .data import need

need("data/intermediate/embeddings/kmeans_labels_jasper.json", "data/annotations/area_names.json")

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_KM = json.load(open(ROOT / "data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
_LAB = json.load(open(ROOT / "data/annotations/area_names.json"))
k9 = np.array(_KM["9"])
_grp = np.array(_KM["5"])  # used only to put related areas next to each other and give them one hue family
_GORD = sorted(range(5), key=lambda g: -(_grp == g).sum())
_fam = {c: collections.Counter(_grp[k9 == c]).most_common(1)[0][0] for c in range(9)}
ORD9 = sorted(range(9), key=lambda c: (_GORD.index(_fam[c]), -(k9 == c).sum()))
NUM = {c: i + 1 for i, c in enumerate(ORD9)}
L9 = {int(k): v["label"] for k, v in _LAB["9"].items()}
SUMMARY = {int(k): v.get("summary", "") for k, v in _LAB["9"].items()}


# One distinct hue per area, chosen so areas that touch on the map differ most (OKLab); replaces the shades-of-one-hue
# scheme, whose neighbours (1/2/3, 4/5) were too close (user, 2026-12-03).
AREA_COL = {1: "#257de0", 2: "#c2369b", 3: "#b8a4f7", 4: "#9bd14b", 5: "#ec4647", 6: "#38c6f4", 7: "#2fa84f", 8: "#f2a600", 9: "#ee7fac"}
COL = {c: AREA_COL[NUM[c]] for c in ORD9}


def area_name(c):
    return f"{NUM[c]}. {L9[c]}"
