"""Growth video, step 1: AlignedUMAP in 3D over cumulative half-year slices of the main dataset (Modal, CPU).

Each slice holds every counted main-dataset item published up to that half-year's end (duplicates and post-cutoff items
excluded); consecutive slices are tied item-to-item, so the map drifts smoothly as the field grows. Inputs are the
Jasper embeddings reduced to 50 dims by PCA (fit on all main-dataset items). Slices start once they hold min_n items.

Usage:
  uv run modal run scripts/video/modal_aligned.py --frac 0.1   # test
  uv run modal run scripts/video/modal_aligned.py --frac 1.0   # full
Output: data/intermediate/video/aligned_{tag}.npz (per-slice 3D coordinates; item uids in date order; slice end dates).
"""
import io
import json
import pathlib

import modal

app = modal.App("field-overview-2026-aligned")
img = modal.Image.debian_slim(python_version="3.12").pip_install("umap-learn==0.5.7", "numpy", "scikit-learn==1.6.1")


@app.function(image=img, cpu=4, memory=32768, timeout=6 * 3600)  # AlignedUMAP with a seed runs single-threaded
def aligned(X_bytes: bytes, ends: list, n_neighbors: int, n_epochs: int):
    import time

    import numpy as np
    import umap

    X = np.load(io.BytesIO(X_bytes))
    slices = [X[:e] for e in ends]
    rel = [{i: i for i in range(a)} for a in ends[:-1]]  # cumulative: item i keeps its index in the next slice
    t = time.time()
    m = umap.AlignedUMAP(n_neighbors=n_neighbors, n_components=3, min_dist=0.1, metric="euclidean",
                         alignment_regularisation=0.01, alignment_window_size=3, n_epochs=n_epochs,
                         random_state=0).fit(slices, relations=rel)
    print(f"AlignedUMAP: {len(slices)} slices, {ends[-1]} items, {time.time() - t:.0f}s", flush=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, *[e.astype(np.float32) for e in m.embeddings_])
    return buf.getvalue()


@app.local_entrypoint()
def main(frac: float = 0.1, n_neighbors: int = 30, n_epochs: int = 200):
    import numpy as np
    from sklearn.decomposition import PCA

    from field_overview.data import need
    need("data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/corpus/excluded_from_counts.json",
         "data/intermediate/embeddings/emb_jasper.npy")

    S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
    EXC = json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"]
    E = np.load("data/intermediate/embeddings/emb_jasper.npy").astype(np.float32)
    rows = [i for i, r in enumerate(S) if r.get("in_main") and r["uid"] not in EXC and r.get("date")]
    X50 = PCA(50, random_state=0).fit_transform(E[rows]).astype(np.float32)
    rng = np.random.default_rng(0)
    keep = np.sort(rng.choice(len(rows), int(round(len(rows) * frac)), replace=False)) if frac < 1 else np.arange(len(rows))
    rows = [rows[k] for k in keep]
    X50 = X50[keep]
    dates = np.array([S[i]["date"][:10] for i in rows])
    o = np.argsort(dates, kind="stable")
    rows, X50, dates = [rows[k] for k in o], X50[o], dates[o]
    min_n = max(4 * n_neighbors, int(1500 * frac))
    cut = [f"{y}-{md}" for y in range(2008, 2027) for md in ("06-30", "12-31")] + ["2026-11-30"]
    cut = [c for c in cut if c <= "2026-11-30"]
    ends, labels = [], []
    for c in cut:
        e = int((dates <= c).sum())
        if e >= min_n and (not ends or e > ends[-1]):
            ends.append(e)
            labels.append(c)
    if ends[-1] != len(rows):
        ends.append(len(rows))
        labels.append(dates[-1])
    print(f"{len(rows)} items, {len(ends)} slices from {labels[0]} ({ends[0]} items) to {labels[-1]}")
    buf = io.BytesIO()
    np.save(buf, X50)
    out = aligned.remote(buf.getvalue(), ends, n_neighbors, n_epochs)
    Z = np.load(io.BytesIO(out))
    emb = [Z[f"arr_{k}"] for k in range(len(ends))]
    tag = f"f{int(frac * 100)}"
    pathlib.Path("data/intermediate/video").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"data/intermediate/video/aligned_{tag}.npz", ends=np.array(ends), labels=np.array(labels),
                        uids=np.array([S[i]["uid"] for i in rows]), dates=dates,
                        **{f"s{k:02d}": e for k, e in enumerate(emb)})
    print("wrote", f"data/intermediate/video/aligned_{tag}.npz")
