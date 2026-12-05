"""GPU jobs on Modal: embeddings (Jasper-600M, SPECTER, SPECTER2), bake-off, UMAP sweep, k-means stability sweep.

Usage (from field-overview-2026/):
  modal run scripts/embed/modal_gpu.py --stage embed     # 3 embeddings in parallel (H100)
  modal run scripts/embed/modal_gpu.py --stage sweep     # bake-off, then UMAP and k-means sweeps fanned out (L4)
  modal run scripts/embed/modal_gpu.py --stage all
  modal run scripts/embed/modal_gpu.py --stage final     # final k-means (k = 5, 9), both corpus versions
  modal run scripts/embed/modal_gpu.py --stage maps      # UMAP 2D/3D (nn 250), HDBSCAN check, 2022 SPECTER replication
  modal run scripts/embed/modal_gpu.py --stage replication   # only the 2022 SPECTER replication
Input:  data/embeddings/embed_input.jsonl.gz (28,948 union items), uploaded to the Modal volume "field-overview-2026".
Output: data/embeddings/ (emb_*.npy fp16, L2-normalized; uids.json; bakeoff.json; umap_sweep.csv;
        kmeans_sweep.csv; umap2d_*.npy for seed 0).
"""
import json
import pathlib

import modal

app = modal.App("field-overview-2026")
vol = modal.Volume.from_name("field-overview-2026", create_if_missing=True)
hf = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLS = {"/vol": vol, "/root/.cache/huggingface": hf}
LOCAL_IN = pathlib.Path("data/embeddings/embed_input.jsonl.gz")
LOCAL_OUT = pathlib.Path("data/embeddings")

st_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.6.0", "transformers>=4.51,<5", "sentence-transformers>=4.1", "accelerate", "numpy")
ad_image = modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.6.0", "adapters", "numpy")
cu_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "cuml-cu12==25.10.*", "scikit-learn==1.6.1", "numpy", extra_index_url="https://pypi.nvidia.com")


def _rows():
    import gzip
    return [json.loads(l) for l in gzip.open("/vol/embed_input.jsonl.gz", "rt")]


def _save(name, emb, start=0):
    """Normalize and save; with start > 0, append to the first `start` rows of the existing file (incremental)."""
    import numpy as np
    emb = np.asarray(emb, dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    if start:
        emb = np.vstack([np.load(f"/vol/out/emb_{name}.npy")[:start].astype(np.float32), emb])
    pathlib.Path("/vol/out").mkdir(exist_ok=True)
    np.save(f"/vol/out/emb_{name}.npy", emb.astype(np.float16))
    vol.commit()
    print(name, emb.shape, flush=True)


def _cls_embed(tok, model, rows, name, start=0):
    import numpy as np
    import torch
    model = model.cuda().half().eval()
    texts = [(r["title"] or "") + tok.sep_token + (r["text"] or "") for r in rows]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            idx = order[i:i + 128]
            b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=512, return_tensors="pt",
                    return_token_type_ids=False).to("cuda")
            out[idx] = model(**b).last_hidden_state[:, 0, :].float().cpu().numpy()
    _save(name, out, start)


@app.function(image=st_image, gpu="H100", volumes=VOLS, timeout=3600)
def embed_specter(start=0):
    """2022 replication model: title [SEP] text, CLS token, 512 tokens. start > 0: embed only rows[start:] and append."""
    from transformers import AutoModel, AutoTokenizer
    vol.reload()
    _cls_embed(AutoTokenizer.from_pretrained("allenai/specter"), AutoModel.from_pretrained("allenai/specter"),
               _rows()[start:], "specter", start)


@app.function(image=ad_image, gpu="H100", volumes=VOLS, timeout=3600)
def embed_specter2():
    """SPECTER2 base + proximity adapter (the card's recommended setup for paper similarity / clustering)."""
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/specter2_base")
    model = AutoAdapterModel.from_pretrained("allenai/specter2_base")
    model.load_adapter("allenai/specter2", source="hf", load_as="specter2", set_active=True)
    _cls_embed(tok, model, _rows(), "specter2")


@app.function(image=st_image, gpu="H100", volumes=VOLS, timeout=3600)
def embed_jasper(start=0):
    """Jasper-Token-Compression-600M: documents without a prompt, compression_ratio 0.8, up to 1024 tokens."""
    import torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("infgrad/Jasper-Token-Compression-600M", trust_remote_code=True, device="cuda",
                            model_kwargs={"torch_dtype": torch.bfloat16, "attn_implementation": "sdpa",
                                          "trust_remote_code": True},
                            tokenizer_kwargs={"padding_side": "left"})
    m.max_seq_length = 1024
    vol.reload()
    texts = [(r["title"] or "") + "\n\n" + (r["text"] or "") for r in _rows()[start:]]
    _save("jasper", m.encode(texts, batch_size=64, normalize_embeddings=True, compression_ratio=0.8,
                             show_progress_bar=False), start)


@app.function(image=cu_image, cpu=8, memory=16384, volumes=VOLS, timeout=1800)
def bakeoff():
    """Share of each AF/LW post's 10 nearest neighbours that share a specific topic tag."""
    import collections
    import numpy as np
    vol.reload()
    rows = _rows()
    fi = [i for i, r in enumerate(rows) if r["source"] in ("af", "lw") and r["tags"]]
    cnt = collections.Counter(t for i in fi for t in set(rows[i]["tags"]))
    specific = {t for t, c in cnt.items() if 5 <= c <= 0.10 * len(fi)}
    fi = [i for i in fi if set(rows[i]["tags"]) & specific]
    tags = [set(rows[i]["tags"]) & specific for i in fi]
    rng = np.random.default_rng(0)
    res = {"n_posts": len(fi), "n_specific_tags": len(specific),
           "random_baseline": float(np.mean([bool(tags[a] & tags[b]) for a, b in rng.integers(0, len(fi), (20000, 2))
                                             if a != b]))}
    for name in ("specter", "specter2", "jasper"):
        X = np.load(f"/vol/out/emb_{name}.npy").astype(np.float32)[fi]
        hits = []
        for s in range(0, len(fi), 2048):
            sim = X[s:s + 2048] @ X.T
            sim[np.arange(sim.shape[0]), np.arange(s, s + sim.shape[0])] = -2
            nn = np.argpartition(-sim, 10, axis=1)[:, :10]
            hits += [np.mean([bool(tags[s + a] & tags[b]) for b in row]) for a, row in enumerate(nn)]
        res[name] = float(np.mean(hits))
    res["winner"] = max(("specter", "specter2", "jasper"), key=lambda n: res[n])
    pathlib.Path("/vol/out/bakeoff.json").write_text(json.dumps(res, indent=1))
    vol.commit()
    return res


def _X(win):
    import numpy as np
    vol.reload()
    rows = _rows()
    E = np.load(f"/vol/out/emb_{win}.npy").astype(np.float32)
    return E[np.array([r["in_jev"] for r in rows])]


@app.function(image=cu_image, gpu="L4", volumes=VOLS, timeout=3600)
def umap_runs(win, nn):
    """One n_neighbors value: min_dist {0, 0.1} x seeds {0, 1, 2}. Trustworthiness and kNN preservation on 5k points."""
    import cuml
    import numpy as np
    from sklearn.manifold import trustworthiness
    from sklearn.neighbors import NearestNeighbors
    X = _X(win)
    S = np.random.default_rng(1).choice(len(X), 5000, replace=False)
    knn = lambda A: NearestNeighbors(n_neighbors=16).fit(A).kneighbors(A, return_distance=False)[:, 1:]
    hi = knn(X[S])
    out = []
    for md in (0.0, 0.1):
        for seed in (0, 1, 2):
            Y = cuml.UMAP(n_neighbors=nn, min_dist=md, n_components=2, random_state=seed, init="spectral").fit_transform(X)
            Y = np.asarray(Y.get() if hasattr(Y, "get") else Y)
            pres = float(np.mean([len(set(a) & set(b)) / 15 for a, b in zip(hi, knn(Y[S]))]))
            out.append({"embedding": win, "n_neighbors": nn, "min_dist": md, "seed": seed,
                        "trustworthiness": float(trustworthiness(X[S], Y[S], n_neighbors=15)), "knn_preserved": pres})
            if seed == 0:
                np.save(f"/vol/out/umap2d_{win}_nn{nn}_md{md}.npy", Y.astype(np.float16))
    vol.commit()
    return out


@app.function(image=cu_image, gpu="L4", volumes=VOLS, timeout=3600)
def kmeans_k(win, k):
    """Full fit (inertia, silhouette on 10k) + 10 fits on 80% subsamples; stability = pairwise ARI on shared points."""
    import cuml
    import numpy as np
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    X = _X(win)
    n = len(X)
    rng = np.random.default_rng(2)
    lab = lambda m: np.asarray(m.labels_.get() if hasattr(m.labels_, "get") else m.labels_)
    full = cuml.KMeans(n_clusters=k, random_state=0, n_init=5).fit(X)
    S = rng.choice(n, 10000, replace=False)
    sil = float(silhouette_score(X[S], lab(full)[S], metric="cosine"))
    labs = []
    for i in range(10):
        s = np.sort(rng.choice(n, int(0.8 * n), replace=False))
        L = np.full(n, -1)
        L[s] = lab(cuml.KMeans(n_clusters=k, random_state=i + 1, n_init=3).fit(X[s]))
        labs.append(L)
    aris = [adjusted_rand_score(labs[a][(labs[a] >= 0) & (labs[b] >= 0)], labs[b][(labs[a] >= 0) & (labs[b] >= 0)])
            for a in range(10) for b in range(a + 1, 10)]
    return {"embedding": win, "k": k, "inertia": float(full.inertia_), "silhouette": sil,
            "stability_ari_mean": float(np.mean(aris)), "stability_ari_min": float(np.min(aris))}


@app.function(image=cu_image, gpu="L4", volumes=VOLS, timeout=3600)
def final_kmeans(win, version, ks):
    """Final k-means fits (n_init=10, seed 0) on one corpus version ('in_jev' or 'in_kirchner'). Returns labels per k
    aligned to that version's rows (in uids.json order)."""
    import cuml
    import numpy as np
    vol.reload()
    rows = _rows()
    E = np.load(f"/vol/out/emb_{win}.npy").astype(np.float32)
    X = E[np.array([r[version] for r in rows])]
    out = {}
    for k in ks:
        m = cuml.KMeans(n_clusters=k, random_state=0, n_init=10).fit(X)
        out[k] = np.asarray(m.labels_.get() if hasattr(m.labels_, "get") else m.labels_).astype(int).tolist()
    return out


@app.function(image=cu_image, gpu="L4", volumes=VOLS, timeout=3600)
def final_maps(emb, name, mask, ks=(), hdb=False):
    """Maps for one item set (mask over uids.json rows): UMAP 2D and 3D (n_neighbors 250, min_dist 0, seed 0),
    optional k-means labels (n_init 10, seed 0) and an HDBSCAN robustness check (on a 10-D UMAP, n_neighbors 30)."""
    import cuml
    import numpy as np
    vol.reload()
    E = np.load(f"/vol/out/emb_{emb}.npy").astype(np.float32)[np.array(mask)]
    arr = lambda a: np.asarray(a.get() if hasattr(a, "get") else a)
    out = {"n": int(len(E))}
    for d in (2, 3):
        Y = arr(cuml.UMAP(n_neighbors=250, min_dist=0.0, n_components=d, random_state=0, init="spectral").fit_transform(E))
        out[f"umap{d}d"] = Y.astype(np.float32).round(4).tolist()
    for k in ks:
        out[f"k{k}"] = arr(cuml.KMeans(n_clusters=k, random_state=0, n_init=10).fit(E).labels_).astype(int).tolist()
    if hdb:
        Z = arr(cuml.UMAP(n_neighbors=30, min_dist=0.0, n_components=10, random_state=0, init="spectral").fit_transform(E))
        for mcs in (50, 150, 400):
            out[f"hdbscan_mcs{mcs}"] = arr(cuml.HDBSCAN(min_cluster_size=mcs, min_samples=10).fit(Z).labels_).astype(int).tolist()
    return out


def _download(prefix=""):
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    for e in vol.listdir("/out"):
        name = pathlib.Path(e.path).name
        if name.startswith(prefix) and not (LOCAL_OUT / name).exists():
            with open(LOCAL_OUT / name, "wb") as f:
                for chunk in vol.read_file(e.path):
                    f.write(chunk)


@app.local_entrypoint()
def main(stage: str = "all"):
    import csv
    import gzip
    if stage in ("embed", "all"):
        with vol.batch_upload(force=True) as b:
            b.put_file(str(LOCAL_IN), "/embed_input.jsonl.gz")
        LOCAL_OUT.mkdir(parents=True, exist_ok=True)
        (LOCAL_OUT / "uids.json").write_text(json.dumps([json.loads(l)["uid"] for l in gzip.open(LOCAL_IN, "rt")]))
        calls = [f.spawn() for f in (embed_specter, embed_specter2, embed_jasper)]
        for c in calls:
            c.get()
        _download("emb_")
        print("embeddings done", flush=True)
    if stage in ("sweep", "all"):
        res = bakeoff.remote()
        print("bakeoff", res, flush=True)
        (LOCAL_OUT / "bakeoff.json").write_text(json.dumps(res, indent=1))
        win = res["winner"]
        km = list(kmeans_k.map([win] * 26, range(5, 31)))
        um = [r for rs in umap_runs.map([win] * 9, [15, 30, 40, 60, 100, 150, 250, 400, 600]) for r in rs]
        for name, rows in (("kmeans_sweep.csv", km), ("umap_sweep.csv", um)):
            with open(LOCAL_OUT / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
        _download("umap2d_")
        print("sweeps done", flush=True)
    if stage == "update":  # corpus flags changed: upload the new input, embed only the appended rows, then refit below
        n_old = len(json.loads((LOCAL_OUT / "uids.json").read_text()))
        with vol.batch_upload(force=True) as b:
            b.put_file(str(LOCAL_IN), "/embed_input.jsonl.gz")
        (LOCAL_OUT / "uids.json").write_text(json.dumps([json.loads(l)["uid"] for l in gzip.open(LOCAL_IN, "rt")]))
        for c in [embed_jasper.spawn(n_old), embed_specter.spawn(n_old)]:
            c.get()
        for n in ("jasper", "specter"):
            (LOCAL_OUT / f"emb_{n}.npy").unlink(missing_ok=True)
        _download("emb_")
        print("incremental embeddings done", flush=True)
        stage = "final+maps"
    if stage in ("final", "final+maps"):
        win = json.loads((LOCAL_OUT / "bakeoff.json").read_text())["winner"]
        res = dict(zip(("in_jev", "in_kirchner"), final_kmeans.map([win] * 2, ["in_jev", "in_kirchner"], [[5, 9]] * 2)))
        (LOCAL_OUT / f"kmeans_labels_{win}.json").write_text(json.dumps(res))
        print("final k-means done", flush=True)
    if stage in ("maps", "final+maps", "replication"):
        rows = [json.loads(l) for l in gzip.open(LOCAL_IN, "rt")]
        meta = json.loads(pathlib.Path("data/corpus/replication_mask.json").read_text())
        jobs = [("jasper", "in_jev", [r["in_jev"] for r in rows], (), True),
                ("jasper", "in_kirchner", [r["in_kirchner"] for r in rows], (), True),
                ("specter", "replication2022", meta["mask"], (5,), False)]
        if stage == "replication":
            jobs = jobs[2:]
        for (emb, name, *_), res in zip(jobs, final_maps.starmap(jobs)):
            (LOCAL_OUT / f"maps_{name}_{emb}.json").write_text(json.dumps(res))
            print("maps done", name, res["n"], flush=True)
