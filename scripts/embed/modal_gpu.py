"""GPU jobs on Modal: embeddings (Jasper-600M, SPECTER, SPECTER2), bake-off, UMAP sweep, k-means stability sweep.

Usage:
  modal run scripts/embed/modal_gpu.py --stage embed     # 3 embeddings in parallel (H100)
  modal run scripts/embed/modal_gpu.py --stage sweep     # bake-off, then UMAP and k-means sweeps fanned out (L4)
  modal run scripts/embed/modal_gpu.py --stage all
  modal run scripts/embed/modal_gpu.py --stage stability # k-means stability, 50 subsample fits per k (L4)
  modal run scripts/embed/modal_gpu.py --stage ktests    # every test of k (100 fits each, k = 2..30, Jasper and SPECTER)
  modal run scripts/embed/modal_gpu.py --stage final     # final k-means (k = 5, 9), both corpus versions
  modal run scripts/embed/modal_gpu.py --stage maps      # UMAP 2D/3D (nn 250), HDBSCAN check, 2022 SPECTER replication
  modal run scripts/embed/modal_gpu.py --stage replication   # only the 2022 SPECTER replication
Input:  data/intermediate/embeddings/embed_input.jsonl.gz (28,948 union items), uploaded to the Modal volume "field-overview-2026".
Output: data/intermediate/embeddings/ (emb_*.npy fp16, L2-normalized; uids.json; bakeoff.json; umap_sweep.csv;
        kmeans_sweep.csv; kmeans_stability.csv; k_tests.csv; ktests/*.npz; umap2d_*.npy for seed 0).
"""
import json
import pathlib

import modal

app = modal.App("field-overview-2026")
vol = modal.Volume.from_name("field-overview-2026", create_if_missing=True)
hf = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLS = {"/vol": vol, "/root/.cache/huggingface": hf}
LOCAL_IN = pathlib.Path("data/intermediate/embeddings/embed_input.jsonl.gz")
LOCAL_OUT = pathlib.Path("data/intermediate/embeddings")

# The model versions (Hugging Face commits) the published embeddings were made with, on 2026-12-03.
REV = {"infgrad/Jasper-Token-Compression-600M": "e1373068c35fba2a37568da4eb4105377e17eae9",
       "allenai/specter": "81cbfb43d4fc2e728d5b4201ce14987db8d0854c",
       "allenai/specter2_base": "3447645e1def9117997203454fa4495937bfbd83"}
# (the SPECTER2 adapter, allenai/specter2, was at commit 2081559630a80fc5851d8f798a05ba81e9468089)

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
    name = "allenai/specter"
    _cls_embed(AutoTokenizer.from_pretrained(name, revision=REV[name]), AutoModel.from_pretrained(name, revision=REV[name]),
               _rows()[start:], "specter", start)


@app.function(image=ad_image, gpu="H100", volumes=VOLS, timeout=3600)
def embed_specter2():
    """SPECTER2 base + proximity adapter (the card's recommended setup for paper similarity / clustering)."""
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer
    name = "allenai/specter2_base"
    tok = AutoTokenizer.from_pretrained(name, revision=REV[name])
    model = AutoAdapterModel.from_pretrained(name, revision=REV[name])
    model.load_adapter("allenai/specter2", source="hf", load_as="specter2", set_active=True)
    _cls_embed(tok, model, _rows(), "specter2")


@app.function(image=st_image, gpu="H100", volumes=VOLS, timeout=3600)
def embed_jasper(start=0):
    """Jasper-Token-Compression-600M: documents without a prompt, compression_ratio 0.8, up to 1024 tokens."""
    import torch
    from sentence_transformers import SentenceTransformer
    name = "infgrad/Jasper-Token-Compression-600M"
    m = SentenceTransformer(name, revision=REV[name], trust_remote_code=True, device="cuda",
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
    return E[np.array([r["in_main"] for r in rows])]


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
def kmeans_stability(win, k, runs=50):
    """`runs` fits on 80% subsamples; pairwise ARI on shared points, with a 95% CI of the mean (bootstrap over fits)."""
    import cuml
    import numpy as np
    from sklearn.metrics import adjusted_rand_score
    X = _X(win)
    n = len(X)
    rng = np.random.default_rng(2)
    labs = []
    for i in range(runs):
        s = np.sort(rng.choice(n, int(0.8 * n), replace=False))
        m = cuml.KMeans(n_clusters=k, random_state=i + 1, n_init=3).fit(X[s])
        L = np.full(n, -1)
        L[s] = np.asarray(m.labels_.get() if hasattr(m.labels_, "get") else m.labels_)
        labs.append(L)
    A = np.full((runs, runs), np.nan)
    for a in range(runs):
        for b in range(a + 1, runs):
            sh = (labs[a] >= 0) & (labs[b] >= 0)
            A[a, b] = A[b, a] = adjusted_rand_score(labs[a][sh], labs[b][sh])
    boot = np.random.default_rng(0)
    means = []
    for _ in range(1000):
        idx = boot.choice(runs, runs)
        means.append(np.nanmean(A[np.ix_(idx, idx)]))  # a fit paired with itself is nan, so it drops out
    return {"embedding": win, "k": k, "runs": runs, "n": n, "ari_mean": float(np.nanmean(A)),
            "ari_min": float(np.nanmin(A)), "ari_ci95_lo": float(np.percentile(means, 2.5)),
            "ari_ci95_hi": float(np.percentile(means, 97.5))}


def _null(X, seed=0):
    """Structureless reference data: one Gaussian with the mean and covariance of X (in X's principal axes, which
    is the same thing for k-means). Any 'stability' k-means shows here comes from the shape of the cloud alone."""
    import numpy as np
    Xc = X - X.mean(0)
    w = np.clip(np.linalg.eigvalsh((Xc.T @ Xc).astype(np.float64) / len(X)), 0, None)
    return (np.random.default_rng(seed).standard_normal(X.shape) * np.sqrt(w)).astype(np.float32)


@app.function(image=cu_image, gpu="L4", volumes=VOLS, timeout=7200)
def k_tests(emb, k, runs=100):
    """Every test of k we run, for one embedding and one k. All agreement scores are adjusted Rand indices (ARI).
    sub3 / sub10: `runs` fits on random 80% subsamples (n_init 3 / 10), all pairs compared on shared points.
    split: `runs` random splits into two halves; fit each half (n_init 10), label half B by the nearest centre of
           half A, compare with half B's own fit. No item is shared between the two fits.
    seed: `runs` fits on all the data with one initialisation each (different seeds), all pairs compared.
    null3: as sub3 (50 fits) on structureless Gaussian data with the same covariance.
    best: the lowest-inertia fit on all the data (n_init 20): inertia, silhouette (cosine, all items), Calinski-
          Harabasz and Davies-Bouldin. Labels of the seed, sub10 and best fits are saved to the volume."""
    import time
    import cuml
    import numpy as np
    from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score, calinski_harabasz_score,
                                 davies_bouldin_score, silhouette_score)
    t0 = time.time()
    vol.reload()
    rows = _rows()
    E = np.load(f"/vol/out/emb_{emb}.npy").astype(np.float32)
    assert len(E) == len(rows), (len(E), len(rows))
    X = np.ascontiguousarray(E[np.array([r["in_main"] for r in rows])])
    n = len(X)
    get = lambda a: np.asarray(a.get() if hasattr(a, "get") else a)
    fit = lambda D, seed, ni: cuml.KMeans(n_clusters=k, random_state=seed, n_init=ni).fit(D)

    def pairs(labs, tag, out, n_boot=1000):
        """Mean pairwise ARI over fits (on items both fits labelled), with a bootstrap-over-fits 95% CI."""
        R = len(labs)
        A = np.full((R, R), np.nan)
        for a in range(R):
            for b in range(a + 1, R):
                sh = (labs[a] >= 0) & (labs[b] >= 0)
                A[a, b] = A[b, a] = adjusted_rand_score(labs[a][sh], labs[b][sh])
        boot = np.random.default_rng(0)
        means = []
        for _ in range(n_boot):
            idx = boot.choice(R, R)
            means.append(np.nanmean(A[np.ix_(idx, idx)]))  # a fit paired with itself is nan, so it drops out
        v = A[np.triu_indices(R, 1)]
        out.update({f"{tag}_mean": float(v.mean()), f"{tag}_median": float(np.median(v)), f"{tag}_min": float(v.min()),
                    f"{tag}_lo": float(np.percentile(means, 2.5)), f"{tag}_hi": float(np.percentile(means, 97.5)),
                    f"{tag}_frac_above_0.9": float((v > 0.9).mean())})
        return A

    def subsample(D, ni, R, seed):
        rng = np.random.default_rng(seed)
        labs = []
        for i in range(R):
            s = np.sort(rng.choice(n, int(0.8 * n), replace=False))
            L = np.full(n, -1, dtype=np.int16)
            L[s] = get(fit(D[s], i + 1, ni).labels_)
            labs.append(L)
        return labs

    out = {"embedding": emb, "k": k, "runs": runs, "n": n}
    # 80% subsamples, n_init 3 (as in the original sweep) and 10 (as in the paper's final fit)
    sub3 = subsample(X, 3, runs, 2)
    pairs(sub3, "sub3", out)
    sub10 = subsample(X, 10, runs, 3)
    pairs(sub10, "sub10", out)
    prng = np.random.default_rng(5)  # a second agreement score on 300 random pairs, as a check on the ARI
    pp = [prng.choice(runs, 2, replace=False) for _ in range(300)]
    out["sub10_ami_mean"] = float(np.mean([adjusted_mutual_info_score(
        sub10[a][(sub10[a] >= 0) & (sub10[b] >= 0)], sub10[b][(sub10[a] >= 0) & (sub10[b] >= 0)]) for a, b in pp]))
    out["t_sub"] = time.time() - t0
    # disjoint halves
    rng = np.random.default_rng(4)
    sp = []
    for i in range(runs):
        perm = rng.permutation(n)
        a, b = perm[: n // 2], perm[n // 2:]
        ca = get(fit(X[a], 2 * i + 1, 10).cluster_centers_)
        lb = get(fit(X[b], 2 * i + 2, 10).labels_)
        pred = np.argmin((ca ** 2).sum(1)[None, :] - 2 * X[b] @ ca.T, axis=1)
        sp.append(adjusted_rand_score(lb, pred))
    sp = np.array(sp)
    bm = [np.random.default_rng(j).choice(sp, len(sp)).mean() for j in range(1000)]
    out.update({"split_mean": float(sp.mean()), "split_min": float(sp.min()), "split_lo": float(np.percentile(bm, 2.5)),
                "split_hi": float(np.percentile(bm, 97.5))})
    out["t_split"] = time.time() - t0
    # all the data, one initialisation per fit
    seeds, inert = [], []
    for i in range(runs):
        m = fit(X, 1000 + i, 1)
        seeds.append(get(m.labels_).astype(np.int16))
        inert.append(float(m.inertia_))
    pairs(seeds, "seed", out)
    out.update({"seed_inertia_min": float(np.min(inert)), "seed_inertia_max": float(np.max(inert))})
    # structureless reference
    N = _null(X)
    pairs(subsample(N, 3, 50, 2), "null3", out)
    best_null = fit(N, 0, 5)
    out["null_inertia"] = float(best_null.inertia_)
    out["t_null"] = time.time() - t0
    # best fit on all the data
    best = fit(X, 0, 20)
    bl = get(best.labels_).astype(np.int16)
    out.update({"inertia": float(best.inertia_), "silhouette_cosine_full": float(silhouette_score(X, bl, metric="cosine")),
                "calinski_harabasz": float(calinski_harabasz_score(X, bl)),
                "davies_bouldin": float(davies_bouldin_score(X, bl)),
                "smallest_cluster": int(np.bincount(bl, minlength=k).min())})
    import os
    os.makedirs("/vol/out/ktests", exist_ok=True)
    np.savez_compressed(f"/vol/out/ktests/{emb}_k{k}.npz", seed=np.array(seeds), seed_inertia=np.array(inert),
                        sub10=np.array(sub10), best=bl)
    out["t_total"] = time.time() - t0
    with open(f"/vol/out/ktests/{emb}_k{k}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    return out


@app.function(image=cu_image, gpu="L4", volumes=VOLS, timeout=3600)
def final_kmeans(win, version, ks):
    """Final k-means fits (n_init=10, seed 0) on one corpus version ('in_main' or 'in_replication'). Returns labels per k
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

    from field_overview.data import need
    need(str(LOCAL_IN), "data/intermediate/corpus/replication_mask.json")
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
    if stage == "stability":  # k-means stability with 50 subsample fits per k (the sweep above uses 10)
        km = list(kmeans_stability.map(["jasper"] * 26, range(5, 31)))
        with open(LOCAL_OUT / "kmeans_stability.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=km[0].keys())
            w.writeheader()
            w.writerows(km)
        for r in km:
            print(r, flush=True)
    if stage == "ktests-probe":  # one k, to check the code and the run time before the full fan-out
        print(k_tests.remote("jasper", 30), flush=True)
    if stage == "ktests":  # every test of k, 100 fits each, k = 2..30, on Jasper and on SPECTER
        args = [(e, k) for e in ("jasper", "specter") for k in range(2, 31)]
        res = list(k_tests.starmap(args, return_exceptions=True))
        ok = [r for r in res if isinstance(r, dict)]
        for a_, r in zip(args, res):
            if not isinstance(r, dict):
                print("FAILED", a_, repr(r)[:300], flush=True)
        with open(LOCAL_OUT / "k_tests.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ok[0].keys())
            w.writeheader()
            w.writerows(ok)
        (LOCAL_OUT / "ktests").mkdir(exist_ok=True)
        for e in vol.listdir("/out/ktests"):
            name = pathlib.Path(e.path).name
            if name.startswith("jasper_") and name.endswith(".npz"):
                with open(LOCAL_OUT / "ktests" / name, "wb") as f:
                    for chunk in vol.read_file(e.path):
                        f.write(chunk)
        print("k tests done:", len(ok), "of", len(args), flush=True)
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
        res = dict(zip(("in_main", "in_replication"), final_kmeans.map([win] * 2, ["in_main", "in_replication"], [[5, 9]] * 2)))
        (LOCAL_OUT / f"kmeans_labels_{win}.json").write_text(json.dumps(res))
        print("final k-means done", flush=True)
    if stage in ("maps", "final+maps", "replication"):
        rows = [json.loads(l) for l in gzip.open(LOCAL_IN, "rt")]
        meta = json.loads(pathlib.Path("data/intermediate/corpus/replication_mask.json").read_text())
        jobs = [("jasper", "main", [r["in_main"] for r in rows], (), True),
                ("jasper", "replication", [r["in_replication"] for r in rows], (), True),
                ("specter", "replication2022", meta["mask"], (5,), False)]
        if stage == "replication":
            jobs = jobs[2:]
        for (emb, name, *_), res in zip(jobs, final_maps.starmap(jobs)):
            (LOCAL_OUT / f"maps_{name}_{emb}.json").write_text(json.dumps(res))
            print("maps done", name, res["n"], flush=True)
